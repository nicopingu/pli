"""Text LoRA served without fusion (PLI 7.6.12, decision of 2026-12-02 at 13:12: PLI serves text LoRAs without forcing
their fusion into the weights, unless the speed loss is large).

``PLI_LORA_TEXT`` (or ``--lora-text``) names an mlx-lm adapter folder: ``adapters.safetensors`` with ``<module>.lora_a``
(in, r) and ``<module>.lora_b`` (r, out) per adapted linear layer, and ``adapter_config.json`` whose
``lora_parameters.scale`` scales the product (mlx-lm's LoRALinear: ``y = W x + scale * (x @ a) @ b``). Keys are matched
on their ``layers.<i>.<path>`` part, so an adapter trained on mlx-lm's model (``language_model.model.layers...``) finds the
same layers in PLI's tree.

Each adapted module keeps its weights untouched (quantized, stacked or relaid out as before) and gets ``_pli_lora`` =
(a, b, scale). Two routes add the low-rank term:
  - its class is swapped for a subclass whose ``__call__`` adds it: every path that calls the module (prompt prefill
    through mlx-lm's forward, routers, fallbacks);
  - ``delta()`` for the kernels that read the weights themselves (``kernels/qwen/dense/v1/row_matmul.project`` and
    ``project_stack``: the row decoder of the verify and decode rounds).
Paths that read an adapted module's weights through neither route (the 27B's lane kernels, the Neural Engine part of
the prefill FFN) are listed by ``unsupported()`` so a family can refuse the adapter or route those layers to the GPU.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import mlx.core as mx

ATTR = "_pli_lora"
_CLASSES: dict[type, type] = {}


def folder() -> str:
    return os.environ.get("PLI_LORA_TEXT", "").strip()


def read(path: str | Path) -> tuple[dict[str, tuple[mx.array, mx.array]], float]:
    """{``layers.<i>.<module>``: (a, b)} and the scale of an mlx-lm adapter folder."""

    path = Path(path)
    weights = mx.load(str(path / "adapters.safetensors"))
    scale = 20.0
    cfg = path / "adapter_config.json"
    if cfg.is_file():
        params = json.loads(cfg.read_text()).get("lora_parameters") or {}
        scale = float(params.get("scale", scale))
    pairs: dict[str, dict[str, mx.array]] = {}
    for key, value in weights.items():
        m = re.search(r"(layers\.\d+\..+)\.(lora_a|lora_b)$", key)
        if m is None:
            continue
        pairs.setdefault(m[1], {})[m[2]] = value
    return {k: (v["lora_a"], v["lora_b"]) for k, v in pairs.items() if "lora_a" in v and "lora_b" in v}, scale


def _lora_class(cls: type) -> type:
    sub = _CLASSES.get(cls)
    if sub is None:
        def __call__(self: Any, x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
            y = cls.__call__(self, x, *args, **kwargs)
            a, b, s = self.__dict__[ATTR]
            return y + (s * ((x @ a) @ b)).astype(y.dtype)

        sub = _CLASSES[cls] = type(f"LoRA{cls.__name__}", (cls,), {"__call__": __call__, "_pli_lora_base": cls})
    return sub


def _unwrap(layer: Any) -> Any:
    """A decoder layer behind a plain-object hook (DFlash's _LayerHook keeps it in ``_layer``): mlx's named_modules stops
    at such an object, so its modules would be missed (layer 61 of the 27B, tapped by the drafter)."""

    seen = 0
    while not hasattr(layer, "named_modules") and hasattr(layer, "_layer") and seen < 4:
        layer, seen = layer.__dict__.get("_layer", getattr(layer, "_layer")), seen + 1
    return layer


def _modules(root: Any):
    """(name, module) of ``root``, the decoder layers reached through any hook wrapping them."""

    layers = getattr(root, "layers", None)
    if isinstance(layers, (list, tuple)):
        for i, layer in enumerate(layers):
            layer = _unwrap(layer)
            if hasattr(layer, "named_modules"):
                for name, module in layer.named_modules():
                    yield (f"layers.{i}.{name}" if name else f"layers.{i}"), module
        return
    yield from root.named_modules()


def attach(root: Any, path: str | Path) -> dict[str, Any]:
    """Adapt ``root``'s modules from the adapter at ``path``; returns what was attached and what was not found."""

    pairs, scale = read(path)
    found, dtype, refused = 0, None, []
    for name, module in _modules(root):
        m = re.search(r"(layers\.\d+\..+)$", name)
        if m is None or m[1] not in pairs:
            continue
        if hasattr(module, "rotate"):
            # a projection that rotates its rows first (PLI_XF): its stacked lane matmul reads the inner module, which
            # does not hold the term; refused rather than served wrong
            refused.append(m[1])
            pairs.pop(m[1])
            continue
        a, b = pairs.pop(m[1])
        w = module.__dict__.get("weight")
        dtype = mx.bfloat16 if w is None or w.dtype not in (mx.float16, mx.bfloat16) else w.dtype
        module.__dict__[ATTR] = (a.astype(dtype), b.astype(dtype), scale)
        module.__class__ = _lora_class(type(module))
        found += 1
    mx.eval([t for _, mod in _modules(root) for t in mod.__dict__.get(ATTR, ())[:2]])
    return {"adapted": found, "missing": sorted(pairs), "refused": refused, "scale": scale}


def delta(module: Any, x: mx.array) -> mx.array | None:
    """The low-rank term of an adapted module for rows ``x``, or None (kernels that read the weights themselves)."""

    held = module.__dict__.get(ATTR)
    if held is None:
        return None
    a, b, s = held
    return s * ((x.astype(a.dtype) @ a) @ b)


def delta_stack(members: Any, x: mx.array, sizes: Any) -> mx.array | None:
    """The concatenated terms of a stack's members (zeros for members without an adapter), or None if none has one."""

    if not any(ATTR in m.__dict__ for m in members):
        return None
    parts = []
    for m, n in zip(members, sizes):
        d = delta(m, x)
        parts.append(d if d is not None else mx.zeros((*x.shape[:-1], int(n)), dtype=x.dtype))
    return mx.concatenate(parts, axis=-1)


def adapted(root: Any) -> list[str]:
    return [name for name, mod in _modules(root) if ATTR in mod.__dict__]


__all__ = ["ATTR", "adapted", "attach", "delta", "delta_stack", "folder", "read"]
