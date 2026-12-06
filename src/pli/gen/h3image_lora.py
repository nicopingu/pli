"""LoRA for MiniMax-H3-Image (h3image class of child_image.py), PLI 7.6 (Nicolas 28/11/2026: "il ne faut pas fermer les
portes aux modeles et aux lora").

The DiT of minimax_h3_mlx keeps its block linears 4-bit (MLX affine): a LoRA is not merged into them, it runs beside
them: y = W x + force * alpha / rank * B (A x), on the six linears of each of the 50 blocks. The DiT is built again for
each generation (pipeline.py), so the LoRA of a request is attached while its blocks load (DiT._load_block) and the
patch is taken off at the end.

Formats read:
  * kohya / fizgig (``lora_unet_blocks_{i}_{attn_qkv_proj|attn_out_proj|mlp_fc1|mlp_fc2}.lora_down.weight``,
    ``.lora_up.weight``, ``.alpha``): the fused qkv_proj is split in three (to_q, to_k, to_v, 7168 rows each);
  * diffusers / PEFT (``transformer_blocks.{i}.{attn.to_q|...}.lora_A.weight`` and ``lora_B.weight``, optional
    ``.alpha``), with or without a ``transformer.`` or ``diffusion_model.`` prefix.
"""

from __future__ import annotations

import contextlib
import os
import re
from typing import Any

KOHYA = {"attn_qkv_proj": ("attn.to_q", "attn.to_k", "attn.to_v"), "attn_out_proj": ("attn.to_out.0",),
         "mlp_fc1": ("ff.net.0.proj",), "mlp_fc2": ("ff.net.2",)}
LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
_RE_KOHYA = re.compile(r"^lora_unet_blocks_(\d+)_(attn_qkv_proj|attn_out_proj|mlp_fc1|mlp_fc2)\.(lora_down\.weight|lora_up\.weight|alpha)$")
_RE_PEFT = re.compile(r"^(?:transformer\.|diffusion_model\.)?transformer_blocks\.(\d+)\.(" +
                      "|".join(re.escape(x) for x in LINEARS) + r")\.(lora_A\.weight|lora_B\.weight|alpha)$")
_cache: dict[tuple, dict] = {}


def read(path: str, mx: Any) -> dict[tuple[int, str], tuple[Any, Any, float]]:
    """{(block, linear): (A (r, in), B (out, r), alpha / rank)} of a LoRA file (cached by path and mtime)."""

    key = (path, os.path.getmtime(path))
    if key in _cache:
        return _cache[key]
    raw = mx.load(path)
    chunks: dict[tuple[int, str], dict[str, Any]] = {}
    for k, v in raw.items():
        m = _RE_KOHYA.match(k)
        if m:
            chunks.setdefault((int(m.group(1)), "k:" + m.group(2)), {})[{"lora_down.weight": "A", "lora_up.weight": "B",
                                                                            "alpha": "alpha"}[m.group(3)]] = v
            continue
        m = _RE_PEFT.match(k)
        if m:
            chunks.setdefault((int(m.group(1)), m.group(2)), {})[{"lora_A.weight": "A", "lora_B.weight": "B",
                                                                    "alpha": "alpha"}[m.group(3)]] = v
    if not chunks:
        raise ValueError(f"{path}: no MiniMax-H3-Image LoRA key (kohya lora_unet_blocks_N_... or transformer_blocks.N....lora_A)")
    out: dict[tuple[int, str], tuple[Any, Any, float]] = {}
    for (block, target), p in chunks.items():
        if "A" not in p or "B" not in p:
            raise ValueError(f"{path}: block {block} {target}: down/A or up/B missing")
        a, b = p["A"].astype(mx.bfloat16), p["B"].astype(mx.bfloat16)
        rang = a.shape[0]
        scale = (float(p["alpha"].item()) / rang) if "alpha" in p else 1.0
        if target.startswith("k:"):
            names = KOHYA[target[2:]]
            if len(names) == 3:
                if b.shape[0] % 3:
                    raise ValueError(f"{path}: block {block} qkv_proj: {b.shape[0]} rows, not 3 x n")
                n = b.shape[0] // 3
                for j, name in enumerate(names):
                    out[(block, name)] = (a, b[j * n:(j + 1) * n], scale)
            else:
                out[(block, names[0])] = (a, b, scale)
        else:
            out[(block, target)] = (a, b, scale)
    mx.eval([x for t in out.values() for x in t[:2]])
    _cache.clear()                       # one LoRA set in memory at a time: the next request reads its own
    _cache[key] = out
    return out


def qlinear_with_lora(base: Any) -> Any:
    """The DiT's qlinear, plus the LoRA a layer dict carries under "lora" (nothing changes without it)."""

    def qlinear(x, layer):
        y = base(x, layer)
        for a, b, s in layer.get("lora", ()):
            y = y + (s * ((x @ a.T) @ b.T)).astype(y.dtype)
        return y

    qlinear.pli_lora = True
    return qlinear


@contextlib.contextmanager
def attacher(dit_module: Any, loras: list[tuple[str, float]], mx: Any):
    """For the time of a generation: the DiT blocks carry the LoRA ``loras`` ([(path, force)]); then taken off."""

    if not loras:
        yield
        return
    sets = [(read(path, mx), float(force)) for path, force in loras]
    if not getattr(dit_module.qlinear, "pli_lora", False):
        dit_module.qlinear = qlinear_with_lora(dit_module.qlinear)
    origin = dit_module.DiT._load_block

    def _load_block(self, i):
        layers = origin(self, i)
        for jeu, force in sets:
            for name in LINEARS:
                t = jeu.get((i, name))
                if t is not None:
                    layers[name] = {**layers[name], "lora": [*layers[name].get("lora", ()), (t[0], t[1], t[2] * force)]}
        return layers

    dit_module.DiT._load_block = _load_block
    try:
        yield
    finally:
        dit_module.DiT._load_block = origin
