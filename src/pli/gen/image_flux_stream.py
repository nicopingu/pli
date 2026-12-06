"""Weights of FLUX 3 Klein read from the SSD, one block at a time (PLI 5 image child, option « stream_disque »).

By default mflux keeps every weight it needs in memory for the whole generation: transformer (about 9 GiB used by a
txt2img run out of 10.3 GiB on disk) and, during the encoding, the text encoder (about 6.7 GiB used out of 8.3).
Here each transformer block (0.23 GiB) and each text-encoder layer (0.19 GiB) is read from the safetensors files just
before it runs, evaluated, then dropped; a thread reads the next blocks while the GPU works. The computation is
the same operation by operation (same bfloat16 weights, same order): only the residency of the weights changes.

Same idea as `--ssd-streaming` of h3.c (video): the price is reading the weights again at every denoising step.

Standalone like child_image.py (does not import pli); mlx, numpy and mflux are imported when `activer_flux3klein` runs.
The weights are read with F_NOCACHE (macOS): the page cache does not keep them, so the memory saved is really saved.

    rapport = activer_flux3klein(modele, "/chemin/flux-3-image-klein")     # after Flux3Klein(...), before generating
    modele.callbacks.register(rapport.rappel)                               # drops the read-ahead at the end of the loop
    ...
    rapport.fermer()                                                        # when the model is unloaded
"""

from __future__ import annotations

import fcntl
import glob
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)          # 48 on macOS
CHUNK = 64 * 1024**2                               # one pread at most
GIO = 1024**3
# safetensors dtype -> (numpy dtype read from the file, mlx dtype name given back by the cast)
_DTYPES = {"BF16": ("uint16", "bfloat16"), "F16": ("float16", None), "F32": ("float32", None),
           "U32": ("uint32", None), "I32": ("int32", None), "U8": ("uint8", None)}
# checkpoint prefixes tried in front of a module path (the text encoder of the checkpoint is a Qwen3-VL)
_PREFIXES = ("", "model.language_model.", "language_model.model.", "language_model.", "model.")
# names of the modules that wrap a Linear (LoRA, LoKr, fusion): the checkpoint knows only the Linear itself
_ENVELOPES = ("linear", "base_linear")


class Index:
    """All the tensors of a component directory (every *.safetensors): name -> (file, absolute offset, bytes, dtype, shape)."""

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.tenseurs: dict[str, tuple[str, int, int, str, tuple[int, ...]]] = {}
        files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"{directory}: no .safetensors file")
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for name, v in header.items():
                if name == "__metadata__":
                    continue
                start, end = v["data_offsets"]
                self.tenseurs[name] = (f, 8 + n + start, end - start, v["dtype"], tuple(v["shape"]))

    def find(self, path: str, forme: tuple[int, ...], dtype_mx: Any) -> str | None:
        """Checkpoint name of the module parameter `chemin` (shape and dtype must agree), or None."""
        parts = path.split(".")
        variants = [path]
        no_model = [p for p in parts[:-1] if p not in _ENVELOPES] + parts[-1:]
        if no_model != parts:
            variants.append(".".join(no_model))
        for v in list(variants):
            if ".to_out." in v:
                variants.append(v.replace(".to_out.", ".to_out.0."))
        for v in variants:
            for p in _PREFIXES:
                t = self.tenseurs.get(p + v)
                if t is not None and t[4] == tuple(forme) and _dtype_mx(t[3]) == dtype_mx:
                    return p + v
        return None


def _dtype_mx(st_name: str):
    import mlx.core as mx
    return {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32, "U32": mx.uint32, "I32": mx.int32,
            "U8": mx.uint8}.get(st_name)


def read_tensor(t: tuple[str, int, int, str, tuple[int, ...]]):
    """The bytes of a tensor read from the disk without filling the page cache (numpy array of the raw type)."""
    import numpy as np
    file, start, nbytes, dtype_st, forme = t
    raw = np.empty(nbytes, dtype=np.uint8)
    view = memoryview(raw)
    fd = os.open(file, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        read_from = 0
        while read_from < nbytes:
            r = os.preadv(fd, [view[read_from:read_from + CHUNK]], start + read_from)  # PLI needs Python 3.12; nosemgrep: python.lang.compatibility.python37.python37-compatibility-os1
            if r <= 0:
                raise OSError(f"{file}: read cut at {read_from} of {nbytes} bytes")
            read_from += r
    finally:
        os.close(fd)
    return raw.view(np.dtype(_DTYPES[dtype_st][0])).reshape(forme)


def to_mlx(tableau, dtype_st: str):
    import mlx.core as mx
    a = mx.array(tableau)
    target = _DTYPES[dtype_st][1]
    return a.view(getattr(mx, target)) if target else a


@dataclass
class Flux:
    """Read-ahead of the blocks of one component: `ordre[i]` is the list of tensors of the i-th block to be run."""

    order: list[list[tuple[str, int, int, str, tuple[int, ...]]]]
    depth: int = 2
    cyclic: bool = False                          # transformer: the first block follows the last (next step)
    tokens_read: int = 0                                    # bytes read from the disk
    _futurs: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _pool: ThreadPoolExecutor | None = None
    _ferme: bool = False

    def _read_block(self, pos: int):
        return [read_tensor(t) for t in self.order[pos]]

    def _submit(self, pos: int) -> None:
        if self._ferme or pos in self._futurs:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pli-stream")
        self._futurs[pos] = self._pool.submit(self._read_block, pos)

    def take(self, pos: int):
        """Raw arrays of block `pos` (blocking), after launching the reads of the next `profondeur` blocks."""
        n = len(self.order)
        with self._lock:
            self._ferme = False
            for k in range(self.depth + 1):
                p = pos + k
                if p >= n:
                    if not self.cyclic:
                        break
                    p %= n
                self._submit(p)
            future = self._futurs.pop(pos)
        raw = future.result()
        self.tokens_read += sum(t[2] for t in self.order[pos])
        return raw

    def end(self) -> None:
        """Drops the read-ahead (end of the denoising loop, unloading): nothing is kept in memory by a stopped run."""
        with self._lock:
            self._ferme = True
            for f in self._futurs.values():
                f.cancel()
            self._futurs.clear()
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


class Block:
    """Stands in for a module of mflux (a block or a layer): same call, weights present only while it runs."""

    def __init__(self, block, flux: Flux, pos: int, paths: list[str], tenseurs: list, ignorer: bool = False) -> None:
        self.block, self.flux, self.pos = block, flux, pos
        self.paths, self.dtypes = paths, [t[3] for t in tenseurs]
        self.ignorer = ignorer                      # layer whose output nobody reads: passed through
        self._empty = None

    def _set(self, values: list) -> None:
        from mlx.utils import tree_unflatten
        self.block.update(tree_unflatten(list(zip(self.paths, values))))

    def __call__(self, *args, **kwargs):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        if self.ignorer:
            return (args[0], None)
        if self._empty is None:
            self._empty = [mx.zeros((1,), dtype=_dtype_mx(d)) for d in self.dtypes]
        raw = self.flux.take(self.pos)
        self._set([to_mlx(b, d) for b, d in zip(raw, self.dtypes)])
        del raw
        output = self.block(*args, **kwargs)
        feuilles = [a for _, a in tree_flatten(output) if isinstance(a, mx.array)]
        mx.eval(*feuilles)
        self._set(self._empty)                    # the weights of this block are released here
        return output


class Embedding:
    """Same for the token embedding of the text encoder (0.7 GiB, used once per prompt)."""

    def __init__(self, module, flux: Flux, pos: int, tensor: tuple) -> None:
        self.module, self.flux, self.pos, self.path, self.dtype = module, flux, pos, "weight", tensor[3]

    def __call__(self, ids):
        import mlx.core as mx
        from mlx.utils import tree_unflatten
        raw = self.flux.take(self.pos)
        self.module.update(tree_unflatten([(self.path, to_mlx(raw[0], self.dtype))]))
        del raw
        output = self.module(ids)
        mx.eval(output)
        self.module.update(tree_unflatten([(self.path, mx.zeros((1, 1), dtype=output.dtype))]))
        return output


@dataclass
class Rapport:
    """What `activer_flux3klein` did (reported by the child process in its answer and by the tests)."""

    blocks_transformer: int = 0
    layers_encoder: int = 0
    layers_ignorees: int = 0
    bytes_lus_par_pas: int = 0                    # bytes of the transformer read at each denoising step
    bytes_encoder: int = 0                       # bytes of the text encoder read once per prompt
    bytes_restes: int = 0                         # parameters of those blocks left in memory (no checkpoint tensor)
    flux: list = field(default_factory=list)

    def reminder(self):
        return _LoopEnd(self)

    def close(self) -> None:
        for f in self.flux:
            f.end()

    def resume(self) -> dict[str, Any]:
        return {"stream_blocks": self.blocks_transformer, "stream_te_layers": self.layers_encoder,
                "stream_gib_per_step": round(self.bytes_lus_par_pas / GIO, 2),
                "stream_gib_encoder": round(self.bytes_encoder / GIO, 2),
                "stream_gio_restes": round(self.bytes_restes / GIO, 3)}


class _LoopEnd:
    """mflux callback (AfterLoopCallback): the read-ahead of the next step is useless once the loop is over."""

    def __init__(self, rapport: Rapport) -> None:
        self._rapport = rapport

    def call_after_loop(self, seed, prompt, latents, config):
        for f in self._rapport.flux:
            f.end()


def _preparer(block, prefix: str, index: Index):
    """(relative paths, tensors, bytes left in memory) of the parameters of `bloc` that the checkpoint holds."""
    from mlx.utils import tree_flatten
    paths, tenseurs, restes = [], [], 0
    for path, a in tree_flatten(block.parameters()):
        name = index.find(prefix + path, tuple(a.shape), a.dtype)
        if name is None:
            restes += a.nbytes
        else:
            paths.append(path)
            tenseurs.append(index.tenseurs[name])
    return paths, tenseurs, restes


def enable_flux3klein(model, model_path: str, depth: int = 2) -> Rapport:
    """Replaces the blocks of the transformer and the layers of the text encoder of a Flux3Klein by streamed ones.

    The 5 `image_cond` blocks (reference images, unused by txt2img) are left alone: they stay lazy and are never read.
    The layers of the text encoder after the last one the prompt encoder reads (OUTPUT_LAYERS) are skipped: mflux
    never evaluates them either."""

    from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder

    rapport = Rapport()
    tr, te = model.transformer, model.text_encoder
    index_tr = Index(os.path.join(model_path, "transformer"))
    index_te = Index(os.path.join(model_path, "text_encoder"))

    # transformer: forward order of Flux3Transformer.__call__ (txt then image block of each depth, then the single blocks)
    order = []
    for d in range(len(tr.txt_mode_blocks)):
        order.append((f"txt_mode_blocks.{d}.", tr.txt_mode_blocks, d))
        order.append((f"mode_blocks.image.{d}.", tr.mode_blocks["image"], d))
    for k in range(len(tr.single_transformer_blocks)):
        order.append((f"single_transformer_blocks.{k}.", tr.single_transformer_blocks, k))
    prep = [(_preparer(listing[i], prefix, index_tr), listing, i) for prefix, listing, i in order]
    flux_tr = Flux([p[0][1] for p in prep], depth=depth, cyclic=True)
    for pos, ((paths, tenseurs, restes), listing, i) in enumerate(prep):
        listing[i] = Block(listing[i], flux_tr, pos, paths, tenseurs)
        rapport.bytes_restes += restes
        rapport.bytes_lus_par_pas += sum(t[2] for t in tenseurs)
    rapport.blocks_transformer = len(prep)

    # text encoder: embedding, then the layers up to the last one that is read; one pass per prompt, no cycle
    utiles = max(Flux3PromptEncoder.OUTPUT_LAYERS)
    emb_path = "embed_tokens.weight"
    emb_name = index_te.find(emb_path, tuple(te.embed_tokens.weight.shape), te.embed_tokens.weight.dtype)
    if emb_name is None:
        raise RuntimeError("text encoder: embed_tokens.weight not found in the checkpoint")
    chunks = [[index_te.tenseurs[emb_name]]]
    layers = []
    for i, layer in enumerate(te.layers):
        if i >= utiles:
            layers.append((None, None, None, i))
            rapport.layers_ignorees += 1
            continue
        paths, tenseurs, restes = _preparer(layer, f"layers.{i}.", index_te)
        chunks.append(tenseurs)
        layers.append((paths, tenseurs, restes, i))
        rapport.bytes_restes += restes
        rapport.bytes_encoder += sum(t[2] for t in tenseurs)
    flux_te = Flux(chunks, depth=depth, cyclic=False)
    rapport.bytes_encoder += index_te.tenseurs[emb_name][2]
    te.embed_tokens = Embedding(te.embed_tokens, flux_te, 0, index_te.tenseurs[emb_name])
    pos = 1
    for paths, tenseurs, _, i in layers:
        if paths is None:
            te.layers[i] = Block(te.layers[i], flux_te, 0, [], [], ignorer=True)
        else:
            te.layers[i] = Block(te.layers[i], flux_te, pos, paths, tenseurs)
            pos += 1
            rapport.layers_encoder += 1
    rapport.flux = [flux_tr, flux_te]
    return rapport
