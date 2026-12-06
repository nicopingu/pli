"""PLI 7: the MLX video engine (port of PipeNetwork/minimax-h3-mlx, src/pli/gen/h3mlx) behind h3.c's command line.

The video child runs ``h3`` with ``-d MODEL -p PROMPT -o OUT.mp4 [--width W --height H] [--seconds S | --frames F]
[--steps N] [--seed N] [--first-frame IMG] [--last-frame IMG] [--lora FILE@FORCE ...] [--ssd-streaming]`` and reads
``phase done/total`` lines on its error output. A video model whose catalogue entry names this program (« h3 »:
``python -m pli.gen.h3mlx_cli`` through the « h3_args » list, see child_video.py) gets the same contract:

    python -m pli.gen.h3mlx_cli -d FL2VA_DIR --transformer MLX_DIT_DIR [--te-bits 4] -p ... -o ...

- ``-d``: the released FL2VA directory (text encoder, VAEs, model_index.json); ``--transformer``: the MLX DiT (a
  published 4/6/8-bit build carries its ``quant_config.json``; default ``-d``/transformer, bf16).
- The text encoder (Qwen3-VL-32B cut after layer 50, 47 GiB in bf16) runs in its own process that exits before the DiT
  loads, so both are never resident together. ``--te-bits 4`` (or 8) quantizes it at load, one layer at a time (the bf16
  weights of a layer are freed once its quantized copy is evaluated): about a quarter of the memory, an approximation
  of the conditioning that the person chooses (default 0: bf16, as released).
- LoRA (``--lora FILE@FORCE``, repeatable): files in h3.c's native layout (tools/pli-lora-natif: ``T.lora_up`` [out, R]
  already times alpha/rank, ``T.lora_down_t`` [in, R]) are added beside each matmul: y = W x + force · up (down_tᵀ x).
  Nothing is merged into the weights, so a quantized DiT takes them, several at once, each with its force.
- ``--ssd-streaming`` (PLI 7.6): the DiT's blocks are read from the disk one at a time (h3mlx/flux_ssd.py), each
  denoising step reads them again; the transformer directory should be on the internal SSD.
- ``--reuse``, ``--layers`` and ``--core-reuse`` work as in h3.c (reuse.py, layers.py).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

FPS = 24
TEXT_LAYERS_DEFAULT = None        # the port's own (TEXT_ENCODER_LAYER)


def progress(phase: str, done: int, total: int) -> None:
    print(f"{phase} {done}/{total}", file=sys.stderr, flush=True)


def read_lora(value: str) -> tuple[str, float]:
    file, _, force = value.rpartition("@")
    if not file:
        return value, 1.0
    try:
        return file, float(force)
    except ValueError:
        return value, 1.0


# ---------------------------------------------------------------- text encoder (own process)

def encode_text(root: Path, prompt: str, output: str, bits: int, images: list[str], flux: bool = False) -> None:
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    from pli.gen.h3mlx import text_encoder as te_mod

    class Encoder(te_mod.MiniMaxH3TextEncoder):
        def _load_weights(self, model_dir, dtype, verbose):          # noqa: D401 - same loading, quantized at load
            if flux:
                # PLI 7.6.9 (te_flux.py): the language stack is read layer by layer at the call; only the vision tower,
                # for images, is loaded here
                if self.vision is not None:
                    from mlx.utils import tree_flatten, tree_unflatten
                    attendus = {k for k, _ in tree_flatten(self.vision.parameters())}
                    v = {}
                    for shard in sorted(glob.glob(str(Path(model_dir) / "*.safetensors"))):
                        for key, t in mx.load(shard).items():
                            target = self._wanted(key)
                            if target is not None and target[0] == "vision" and target[1] in attendus:
                                v[target[1]] = t.astype(dtype)
                    self.vision.update(tree_unflatten(list(v.items())))
                    mx.eval(self.vision.parameters())
                self.skipped_tensors = 0
                return None
            if not bits:
                return super()._load_weights(model_dir, dtype, verbose)
            import glob
            from mlx.utils import tree_flatten, tree_unflatten
            attendus = {"language": {k for k, _ in tree_flatten(self.language.parameters())},
                        "vision": set() if self.vision is None else {k for k, _ in tree_flatten(self.vision.parameters())}}
            buckets: dict[str, dict[str, Any]] = {"language": {}, "vision": {}}
            for shard in sorted(glob.glob(str(Path(model_dir) / "*.safetensors"))):
                for key, t in mx.load(shard).items():               # lazy: nothing read before evaluation
                    target = self._wanted(key)
                    if target is not None and target[1] in attendus[target[0]]:
                        buckets[target[0]][target[1]] = t.astype(dtype)
            for name, module in (("language", self.language), ("vision", self.vision)):
                if module is not None:
                    manque = sorted(attendus[name] - buckets[name].keys())
                    if manque:
                        raise KeyError(f"{name} encoder missing {len(manque)} tensors, e.g. {manque[:4]}.")
                    module.update(tree_unflatten(list(buckets[name].items())))
            # PLI 7.6 (first run with the real weights, 28/11: peak 59.6 GiB): these references kept every bf16 tensor
            # alive once read, so the layer-by-layer evaluation below freed nothing; the modules hold them now
            buckets.clear()
            del buckets
            nn.quantize(self.language, group_size=64, bits=bits,
                        class_predicate=lambda _p, m: isinstance(m, nn.Linear))
            layers = getattr(self.language, "layers", [])
            for i, layer in enumerate(layers):                      # one layer's bf16 at a time
                mx.eval(layer.parameters())
                mx.clear_cache()
                progress("load text_encoder", i + 1, len(layers) + 1)
            mx.eval(self.language.parameters())
            if self.vision is not None:
                mx.eval(self.vision.parameters())
            self.skipped_tensors = 0

    progress("load text_encoder", 0, 1)
    t0 = time.perf_counter()
    imgs = [_image(p) for p in images] or None
    import glob
    te = Encoder(root / "text_encoder", dtype=mx.bfloat16, load_vision=bool(imgs))
    if flux:
        from pli.gen.h3mlx import te_flux
        te_flux.enable(te.language, root / "text_encoder")
    progress("load text_encoder", 1, 1)
    emb, tags = te.encode(prompt, imgs)
    mx.eval(emb)
    progress("encode", 1, 1)
    np.savez(output, emb=np.array(emb.astype(mx.float32)), tags=np.asarray(tags))
    peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    if flux:
        from pli.gen.h3mlx import te_flux
        te_flux.close(te.language)
    print(f"[h3mlx] text encoder {time.perf_counter() - t0:.1f} s, peak {peak() / 2**30:.1f} GiB "
          f"({'bf16 read layer by layer' if flux else 'bf16' if not bits else f'{bits}-bit'})", file=sys.stderr, flush=True)


def _image(path: str):
    from PIL import Image
    return Image.open(os.path.expanduser(path)).convert("RGB")


# ---------------------------------------------------------------- LoRA beside the matmuls

def _module(root: Any, path: str) -> tuple[Any, str] | None:
    """(parent, attribute or index) of a dotted module path inside an MLX module tree, or None."""

    parts = path.split(".")
    courant = root
    for p in parts[:-1]:
        if isinstance(courant, (list, tuple)) and p.isdigit():
            courant = courant[int(p)]
        elif hasattr(courant, p):
            courant = getattr(courant, p)
        elif isinstance(courant, dict) and p in courant:
            courant = courant[p]
        else:
            return None
    return courant, parts[-1]


def apply_lora(model: Any, files: list[tuple[str, float]]) -> int:
    """Wraps every matmul a LoRA file touches; returns the number of wrapped modules."""

    import mlx.core as mx
    import mlx.nn as nn

    class WithLora(nn.Module):
        def __init__(self, base, deltas):
            super().__init__()
            self.base = base
            self._deltas = deltas                       # [(down_t [in, R], up [out, R], force)], not trained

        def __call__(self, x):
            y = self.base(x)
            for down_t, up, force in self._deltas:
                y = y + (force * ((x @ down_t.astype(x.dtype)) @ up.T.astype(x.dtype))).astype(y.dtype)
            return y

    paires: dict[str, list[tuple[Any, Any, float]]] = {}
    for file, force in files:
        poids = mx.load(os.path.expanduser(file))
        for key in poids:
            if not key.endswith(".lora_up"):
                continue
            base = key[: -len(".lora_up")]
            down = poids.get(base + ".lora_down_t")
            if down is None:
                continue
            name = base[: -len(".weight")] if base.endswith(".weight") else base
            paires.setdefault(name, []).append((down, poids[key], float(force)))
    done_items = 0
    for name, deltas in paires.items():
        hit = _module(model, name)
        if hit is None:
            print(f"[h3mlx] LoRA target {name} not in the DiT: skipped", file=sys.stderr, flush=True)
            continue
        parent, attr = hit
        target = parent[int(attr)] if isinstance(parent, list) and attr.isdigit() else getattr(parent, attr, None)
        if target is None:
            continue
        envelope = WithLora(target, deltas)
        if isinstance(parent, list) and attr.isdigit():
            parent[int(attr)] = envelope
        else:
            setattr(parent, attr, envelope)
        done_items += 1
    return done_items


# ---------------------------------------------------------------- generation

def follow_steps(dit: Any, total: int) -> None:
    """Prints « denoise i/total » after each forward of the DiT: its class becomes a subclass whose call counts (the
    pipeline also reads its parameters and config and drops its adaln projections: the object itself must stay)."""

    import mlx.core as mx
    count = [0]
    base = type(dit)

    def call(self, *args, **kw):
        output = base.__call__(self, *args, **kw)
        mx.eval(output)
        count[0] += 1
        progress("denoise", count[0], total)
        return output
    dit.__class__ = type(base.__name__ + "AvecProgres", (base,), {"__call__": call})


def fl2va_dir(d: str) -> Path:
    """-d as h3.c takes it (the MiniMax-H3 root) or the FL2VA folder itself: the folder holding text_encoder/."""

    root = Path(os.path.expanduser(d))
    for trial in (root, root / "FL2VA"):
        if (trial / "text_encoder").is_dir():
            return trial
    return root


def generate(a: argparse.Namespace) -> int:
    import numpy as np
    import mlx.core as mx
    from pli.gen.h3mlx.load import load_audio_vae, load_dit, load_video_vae
    from pli.gen.h3mlx.media import save_mp4
    from pli.gen.h3mlx.pipeline import MiniMaxH3Pipeline, PipelineConfig

    root = fl2va_dir(a.d)
    transformer = Path(os.path.expanduser(a.transformer)) if a.transformer else root / "transformer"
    images = [p for p in (a.first_frame, a.last_frame) if p]
    with tempfile.TemporaryDirectory(prefix="pli-h3mlx-") as tmp:
        cond = os.path.join(tmp, "cond.npz")
        prompt_f = os.path.join(tmp, "prompt.txt")
        Path(prompt_f).write_text(a.p, encoding="utf-8")
        argv = [sys.executable, "-m", "pli.gen.h3mlx_cli", "te", "-d", str(root), "--prompt-file", prompt_f,
                "--sortie", cond, "--te-bits", str(a.te_bits), *[x for img in images for x in ("--image", img)],
                *(["--te-stream"] if a.te_stream else [])]
        code = subprocess.call(argv)                  # its memory goes back to the system when it exits
        if code != 0 or not os.path.exists(cond):
            print(f"[h3mlx] text encoder failed (code {code})", file=sys.stderr, flush=True)
            return code or 1
        z = np.load(cond)

    class Conditioning:
        def encode(self, prompt, images=None):
            return mx.array(z["emb"]).astype(mx.bfloat16), z["tags"]

    progress("load transformer", 0, 1)
    t0 = time.perf_counter()
    dit = load_dit(transformer, stream=bool(a.ssd_streaming))
    progress("load transformer", 1, 1)
    if a.lora:
        n = apply_lora(dit, [read_lora(x) for x in a.lora])
        print(f"[h3mlx] {len(a.lora)} LoRA beside {n} matmuls", file=sys.stderr, flush=True)
    if a.ssd_streaming:
        from pli.gen.h3mlx import flux_ssd
        r_ssd = flux_ssd.enable(dit, transformer, residents=int(a.resident_blocks or 0),
                                 memory_gb=float(a.stream_memory) if a.stream_memory else None,
                                 blocks_dir=os.path.expanduser(a.stream_blocks) if a.stream_blocks else None)
        print(f"[h3mlx] DiT read from the disk block by block: {r_ssd['resident_blocks']} blocks kept "
              f"({r_ssd['gib_resident']} GiB), {r_ssd['gib_per_step']} GiB read a step, "
              f"{r_ssd['gib_adaln_once']} GiB once (AdaLN)", file=sys.stderr, flush=True)
    progress("load vae", 0, 1)
    vv, av = load_video_vae(root / "video_vae"), load_audio_vae(root / "audio_vae")
    progress("load vae", 1, 1)
    pipe = MiniMaxH3Pipeline(dit, Conditioning(), vv, av, PipelineConfig.from_model_index(root / "model_index.json"))
    total = int(a.steps)
    follow_steps(dit, total)
    seconds = a.frames / FPS if a.frames else (a.seconds or 5.0)
    kw: dict[str, Any] = {"duration_seconds": seconds, "num_inference_steps": total, "seed": int(a.seed),
                          "drop_adaln": True, "verbose": False, "noise": a.noise, "reuse": int(a.reuse or 1),
                          "layers": a.layers, "core_reuse": int(a.core_reuse or 1)}
    if a.width and a.height:
        kw.update(width=int(a.width), height=int(a.height))
    if images:
        kw.update(images=[_image(p) for p in images],
                  keyframe_anchors=tuple(x for x, p in (("first", a.first_frame), ("last", a.last_frame)) if p))
    r = pipe("", **kw)
    if getattr(pipe, "running", None) is not None:
        sautes = sorted(set(range(len(dit.blocks))) - set(pipe.running))
        print(f"[h3mlx] {len(pipe.running)} blocks run, skipped: {' '.join(map(str, sautes))}", file=sys.stderr, flush=True)
    peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    print(f"[h3mlx] {time.perf_counter() - t0:.1f} s, {r.seconds_per_step:.1f} s per step, peak {peak() / 2**30:.1f} GiB",
          file=sys.stderr, flush=True)                  # before the encoding: a failed encoding keeps the timing
    progress("encode video", 0, 1)
    save_mp4(Path(a.o), r.video, r.fps, r.audio, r.sample_rate)
    progress("encode video", 1, 1)
    if a.ssd_streaming:
        from pli.gen.h3mlx import flux_ssd
        print(f"[h3mlx] {flux_ssd.read_gib(dit)} GiB read from the disk", file=sys.stderr, flush=True)
        flux_ssd.close(dit)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pli-h3mlx", description=__doc__.splitlines()[0])
    p.add_argument("-d", required=True, help="released FL2VA directory (text encoder, VAEs, model_index.json)")
    p.add_argument("-p", default="", help="prompt")
    p.add_argument("-o", help="output .mp4")
    p.add_argument("--transformer", help="MLX DiT directory (default: -d/transformer)")
    p.add_argument("--te-bits", type=int, default=0, choices=(0, 4, 8), help="text encoder quantized at load (0: bf16)")
    p.add_argument("--te-stream", action="store_true",
                   help="text encoder in bf16 read from the disk layer by layer, as h3.c (PLI 7.6.9; --te-bits ignored)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--seconds", type=float)
    p.add_argument("--frames", type=int)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--seed", type=int, default=42, help="as h3.c's default")
    p.add_argument("--noise", choices=("h3c", "mlx"), default="h3c",
                   help="starting noise: h3.c's generator (the same seed gives h3.c's clip) or MLX's (PLI 7.6.6)")
    p.add_argument("--first-frame")
    p.add_argument("--last-frame")
    p.add_argument("--lora", action="append", default=[], help="FILE@FORCE, native layout (pli-lora-natif)")
    p.add_argument("--ssd-streaming", action="store_true", help="DiT blocks read from the disk one at a time (PLI 7.6)")
    p.add_argument("--resident-blocks", type=int, default=0, help="with --ssd-streaming: the first N blocks stay in memory")
    p.add_argument("--stream-blocks", default=None,
                   help="with --ssd-streaming: folder of a copy of the blocks on a fast disk (AdaLN read from --transformer)")
    p.add_argument("--stream-memory", type=float, default=None,
                   help="with --ssd-streaming: GB the kept blocks may use (as many as fit, from the first)")
    p.add_argument("--reuse", type=int, default=1, choices=(1, 2, 3),
                   help="as h3.c: DiT evaluated at the first and last steps and every N steps, the velocity carried in between (PLI 7.6.6)")
    p.add_argument("--layers", type=int, default=None,
                   help="as h3.c: run N of the 50 blocks, those with the smallest AdaLN gates skipped (PLI 7.6.7)")
    p.add_argument("--core-reuse", type=int, default=1, choices=range(1, 7), metavar="1..6",
                   help="as h3.c: the block stack every N steps, its effect added in between (PLI 7.6.7)")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["te"]:
        q = argparse.ArgumentParser()
        q.add_argument("-d", required=True)
        q.add_argument("--prompt-file", required=True)
        q.add_argument("--output", "--sortie", dest='output', required=True)
        q.add_argument("--te-bits", type=int, default=0)
        q.add_argument("--image", action="append", default=[])
        q.add_argument("--te-stream", action="store_true")
        b = q.parse_args(argv[1:])
        encode_text(fl2va_dir(b.d), Path(b.prompt_file).read_text(encoding="utf-8"), b.output, b.te_bits, b.image,
                      flux=b.te_stream)
        return 0
    a = parser().parse_args(argv)
    if not a.o:
        parser().error("-o OUT.mp4 is required")
    return generate(a)


if __name__ == "__main__":
    sys.exit(main())
