"""PLI 7.6.9 (Nicolas 29/11 10 h 26 : « l'écart h3mlx et h3c… ya un truc bizarre »): the text encoder of h3mlx read from the
disk layer by layer, in bf16, as h3.c does.

Measured on the fox clip: the DiT steps of h3mlx (8 bits) and of h3.c take the same time; the gap was the text encoder.
h3mlx read the 50 bf16 layers of the Qwen3-VL-32B conditioner (about 50 GB) and quantized them to 8 bits at every run:
12 to 31 s and 25.6 GiB, against 8.9 s and 2.7 GiB for h3.c, which reads each bf16 layer just before it runs. Here the
same: each decoder layer (and the token embedding) is read just before its call, run, then dropped, with the next layers
read ahead by several readers (flux_ssd.FluxParallele). The computation is the bf16 encoder's, operation by operation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

from pli.gen.h3mlx.flux_ssd import GIO, ParallelStream, _Weights
from pli.gen.image_flux_stream import Index

PREFIX = "model.language_model."


class _ReadResult:
    """Stands in for a module of the language stack: same call and attributes, its weights present only while it runs."""

    def __init__(self, module: Any, flux: ParallelStream, pos: int, poids: _Weights) -> None:
        self.__dict__.update(module=module, flux=flux, pos=pos, poids=poids)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["module"], name)

    def __call__(self, *args: Any, **kwargs: Any):
        self.poids.put(self.flux.take(self.pos))
        output = self.module(*args, **kwargs)
        mx.eval(*[a for _, a in tree_flatten(output) if isinstance(a, mx.array)])
        self.poids.put(None)
        return output


def _weights(module: Any, prefix: str, index: Index) -> _Weights:
    paths, tenseurs = [], []
    for path, a in tree_flatten(module.parameters()):
        t = index.tenseurs.get(prefix + path)
        if t is None:
            if "rotary" in path or path.split(".")[-1].startswith("_"):
                continue                          # computed at build (rotary frequencies), not in the checkpoint
            raise KeyError(f"{prefix + path}: not in the text encoder checkpoint")
        if tuple(t[4]) != tuple(a.shape):
            raise ValueError(f"{prefix + path}: shape {t[4]} in the checkpoint, {tuple(a.shape)} in the encoder")
        paths.append(path)
        tenseurs.append(t)
    return _Weights(module, paths, tenseurs)


def enable(language: Any, directory: str | Path, depth: int = 3) -> dict[str, Any]:
    """Replaces ``language.embed_tokens`` and ``language.layers[i]`` by modules read from ``dossier`` when called."""

    index = Index(str(directory))
    modules = [("embed_tokens.", language.embed_tokens)] + [(f"layers.{i}.", c) for i, c in enumerate(language.layers)]
    poids = [_weights(m, PREFIX + p, index) for p, m in modules]
    flux = ParallelStream([p.tenseurs for p in poids], depth=depth, cyclic=False)
    for p in poids:
        p.put(None)                             # the lazily built weights are never evaluated
    language.embed_tokens = _ReadResult(language.embed_tokens, flux, 0, poids[0])
    for i in range(len(language.layers)):
        language.layers[i] = _ReadResult(language.layers[i], flux, i + 1, poids[i + 1])
    language.__dict__["_pli_flux_te"] = flux
    return {"modules": len(poids), "gib": round(sum(p.nbytes() for p in poids) / GIO, 2)}


def close(language: Any) -> None:
    f = language.__dict__.get("_pli_flux_te")
    if f is not None:
        f.end()
