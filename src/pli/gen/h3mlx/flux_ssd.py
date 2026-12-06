"""PLI 7.6 (lot 6, Nicolas 28/11: « avance sur le reste video ssd »): the MLX video DiT read from the SSD, one block
at a time (h3.c's ``--ssd-streaming``, for the MLX port).

The 50 blocks of the DiT are the bulk of its memory (the 4-bit build: 11.5 GB once the AdaLN projections are dropped).
Here each block's weights are read from the safetensors files just before the block runs, evaluated with it, then
dropped; threads read the next blocks while the GPU works (several reads at once: the internal SSD of c3po gives about
3 GB/s to one reader and 9 to 10 GB/s to four). The computation is the same, operation by operation: only the
residency of the weights changes. The price is reading the blocks again at every denoising step, so the weights must
sit on a fast disk (the internal SSD; not the Intenso, a hard disk).

The AdaLN projections are read once, for the modulation cache of the run (the pipeline builds it before the loop),
then never again. The other weights of the DiT (patch projections, time embedder, token refiner, final layer: small)
stay in memory. LoRA wrappers (h3mlx_cli.appliquer_lora: ``AvecLora.base``) are seen through: the base weights are
streamed, the LoRA deltas stay in memory.

    dit = load_dit(transformer, stream=True)          # the blocks' weights are not read
    appliquer_lora(dit, ...)                          # optional
    rapport = activer(dit, transformer)               # the blocks read on demand from now on
    rapport = activer(dit, transformer, residents=20) # by stages: the first 20 blocks stay in memory, the rest is read

By stages (Nicolas, PLI 7.1 track: « chargé par étages selon le réglage, la mémoire libre ou la demande »): the first
``residents`` blocks are read once, at their first use, and kept; only the others are read again at each step.
``residents_pour(memoire_go, ...)`` gives how many fit in a memory budget.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from pli.gen.image_flux_stream import GIO, Flux, Index, _dtype_mx, read_tensor, to_mlx

ADALN = "adaln_proj."
LECTEURS = 4                                    # reads at once (SSD: 3 GB/s for one, 9 to 10 for four)
_pool: ThreadPoolExecutor | None = None
_lock_pool = threading.Lock()


def _readers() -> ThreadPoolExecutor:
    global _pool
    with _lock_pool:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=LECTEURS, thread_name_prefix="pli-h3mlx-ssd")
        return _pool


class ParallelStream(Flux):
    """Flux whose block is read tensor by tensor in parallel (the internal SSD wants several reads at once)."""

    def _read_block(self, pos: int):
        return list(_readers().map(read_tensor, self.order[pos]))


def checkpoint_key(prefix: str, path: str) -> str:
    """Checkpoint name of a module parameter: a LoRA wrapper's ``base`` is not in the checkpoint."""

    return prefix + ".".join(p for p in path.split(".") if p != "base")


class _Weights:
    """The parameters of one module that are streamed: paths, dtypes and the stand-ins put back after use."""

    def __init__(self, module: Any, paths: list[str], tenseurs: list) -> None:
        self.module, self.paths, self.tenseurs = module, paths, tenseurs
        self.empty = [mx.zeros((1,), dtype=_dtype_mx(t[3])) for t in tenseurs]

    def put(self, raw: list | None) -> None:
        values = self.empty if raw is None else [to_mlx(b, t[3]) for b, t in zip(raw, self.tenseurs)]
        self.module.update(tree_unflatten(list(zip(self.paths, values))))

    def nbytes(self) -> int:
        return sum(t[2] for t in self.tenseurs)


class _AdalnSSD:
    """``block.adaln_proj`` of a streamed block: its weights are read for the call (the modulation cache), then dropped."""

    def __init__(self, block: "SSDBlock") -> None:
        self._block = block

    @property
    def linear(self) -> Any:                     # drop_adaln_weights reaches the layer itself
        return self._block.block.adaln_proj.linear

    def __call__(self, temb: mx.array):
        b = self._block
        b.adaln.put(b.flux_adaln.take(b.pos))
        output = b.block.adaln_proj(temb)
        mx.eval(*[a for _, a in tree_flatten(output) if isinstance(a, mx.array)])
        b.adaln.put(None)
        return output


class SSDBlock:
    """Stands in for a TransformerBlock: same call and attributes, its weights present only while it runs (a resident
    block keeps them after its first call)."""

    def __init__(self, block: Any, pos: int, flux: Flux, flux_adaln: Flux, body: _Weights, adaln: _Weights,
                 resident: bool = False, pos_flux: int | None = None) -> None:
        self.block, self.pos, self.flux, self.flux_adaln, self.body, self.adaln = block, pos, flux, flux_adaln, body, adaln
        self.pos_flux = pos if pos_flux is None else pos_flux     # its place in the read-ahead of its flux
        self.resident, self.loaded = resident, False

    @property
    def adaln_proj(self) -> _AdalnSSD:
        return _AdalnSSD(self)

    def __getattr__(self, name: str) -> Any:      # anything else: the block itself (only called for missing names)
        return getattr(self.__dict__["block"], name)

    def __call__(self, *args: Any, **kwargs: Any):
        if not self.loaded:
            self.body.put(self.flux.take(self.pos_flux))
            self.loaded = self.resident
        output = self.block(*args, **kwargs)
        mx.eval(*[a for _, a in tree_flatten(output) if isinstance(a, mx.array)])
        if not self.resident:
            self.body.put(None)               # the weights of this block are released here
        return output


def residents_for(memory_gb: float, bytes_par_bloc: list[int], margin_gb: float = 1.0) -> int:
    """How many blocks (from the first) can stay in memory in ``memoire_go`` GB, keeping ``marge_go`` for the read-ahead."""

    rest, n = (memory_gb - margin_gb) * 1e9, 0
    for o in bytes_par_bloc:
        if o > rest:
            break
        rest -= o
        n += 1
    return n


def enable(dit: Any, directory: str | Path, depth: int = 2, residents: int = 0,
            memory_gb: float | None = None, blocks_dir: str | Path | None = None) -> dict[str, Any]:
    """Replaces the blocks of ``dit`` by streamed ones; returns what is read at each step and once per run.
    ``residents``: the first blocks kept in memory once read; ``memoire_go``: as many as fit in that budget;
    ``dossier_blocs``: a copy of the blocks' tensors (AdaLN excepted) on a fast disk, read at every step, while the
    AdaLN projections, read once, stay in ``dossier`` (tools: copie-blocs-h3mlx)."""

    index_adaln = Index(str(directory))
    index = Index(str(blocks_dir)) if blocks_dir else index_adaln
    body, adaln, blocks = [], [], []
    for i, b in enumerate(dit.blocks):
        if isinstance(b, SSDBlock):
            raise ValueError("the DiT is already streamed")
        parts: dict[bool, tuple[list[str], list]] = {False: ([], []), True: ([], [])}
        for path, a in tree_flatten(b.parameters()):
            key = checkpoint_key(f"blocks.{i}.", path)
            t = (index_adaln if path.startswith(ADALN) else index).tenseurs.get(key)
            if t is None:
                raise KeyError(f"{key}: not in the checkpoint of {blocks_dir if blocks_dir and not path.startswith(ADALN) else directory}")
            if tuple(t[4]) != tuple(a.shape):
                raise ValueError(f"{key}: shape {t[4]} in the checkpoint, {tuple(a.shape)} in the DiT")
            ch, te = parts[path.startswith(ADALN)]
            ch.append(path)
            te.append(t)
        body.append(_Weights(b, *parts[False]))
        adaln.append(_Weights(b, *parts[True]))
        blocks.append(b)
    if memory_gb is not None:
        residents = residents_for(memory_gb, [p.nbytes() for p in body])
    residents = max(0, min(int(residents), len(blocks)))
    # two read-aheads: the resident blocks, read once (no cycle), and the streamed ones, read at every step (the
    # cycle goes from the last block to the first streamed one)
    flux_res = ParallelStream([p.tenseurs for p in body[:residents]], depth=depth, cyclic=False)
    flux = ParallelStream([p.tenseurs for p in body[residents:]], depth=depth, cyclic=True)
    flux_adaln = ParallelStream([p.tenseurs for p in adaln], depth=depth, cyclic=False)
    for i, b in enumerate(blocks):
        body[i].put(None)                     # the weights the DiT was built with (lazy or loaded) are dropped
        adaln[i].put(None)
        r = i < residents
        dit.blocks[i] = SSDBlock(b, i, flux_res if r else flux, flux_adaln, body[i], adaln[i], resident=r,
                                pos_flux=i if r else i - residents)
    dit._flux_ssd = (flux, flux_res, flux_adaln)
    par_pas = sum(p.nbytes() for p in body[residents:])
    return {"blocks": len(blocks), "resident_blocks": residents, "gib_per_step": round(par_pas / GIO, 2),
            "gib_resident": round(sum(p.nbytes() for p in body[:residents]) / GIO, 2),
            "gib_adaln_once": round(sum(p.nbytes() for p in adaln) / GIO, 2), "readers": LECTEURS,
            "read_ahead": depth}


def keep(dit: Any, running: set[int]) -> dict[str, Any]:
    """PLI 7.6.7 (--layers): only the blocks in ``actifs`` are read from now on; the read-ahead skips the others. Called
    after the modulation cache (the AdaLN projections of every block are read for it) and before the first forward."""

    flux, flux_res, flux_adaln = dit._flux_ssd
    blocks = list(dit.blocks)
    res = [b for b in blocks if b.resident and b.pos in running]
    tokens_read = [b for b in blocks if not b.resident and b.pos in running]
    flux.end()
    flux_res.end()
    n_res = ParallelStream([b.body.tenseurs for b in res], depth=flux_res.depth, cyclic=False)
    n_lus = ParallelStream([b.body.tenseurs for b in tokens_read], depth=flux.depth, cyclic=True)
    n_res.tokens_read, n_lus.tokens_read = flux_res.tokens_read, flux.tokens_read
    for k, b in enumerate(res):
        b.flux, b.pos_flux = n_res, k
    for k, b in enumerate(tokens_read):
        b.flux, b.pos_flux = n_lus, k
    dit._flux_ssd = (n_lus, n_res, flux_adaln)
    return {"blocks": len(res) + len(tokens_read), "gib_per_step": round(sum(b.body.nbytes() for b in tokens_read) / GIO, 2)}


def read_gib(dit: Any) -> float:
    """GiB read from the disk so far by the streamed blocks (0 if the DiT is not streamed)."""

    f = getattr(dit, "_flux_ssd", None)
    return round(sum(x.tokens_read for x in f) / GIO, 2) if f else 0.0


def close(dit: Any) -> None:
    """Drops the read-ahead (end of the run): nothing is kept in memory by a finished generation."""

    for x in getattr(dit, "_flux_ssd", None) or ():
        x.end()
