"""LFM3 (Liquid AI, model_type ``lfm3``): short convolutions, full and sliding-window attention with an output gate, on
the lane engine (PLI 7.6.6). The MLX model is ported from the checkpoint's ``modeling_lfm3.py`` (model.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("lfm3",)
TITLE = "LFM3"
LANES = True
MODELS: tuple[str, ...] = ("LiquidAI/LFM3-1.7B-MLX-4bit", "LiquidAI/LFM3-1.7B-MLX-8bit")
KERNEL_PACKAGE = "pli.kernels.lfm3.v1"
KERNEL_VERSION = "v1"
KERNEL_DEPENDENCIES = ("pli.families.mlx_lane", "pli.families.lfm3.model", "pli.families.lfm2_moe.cache")
LAYER_KINDS = ("conv", "full_attention", "sliding_attention")


def check(model_dir: str | Path) -> None:
    """Refuse, from config.json alone, a checkpoint this family does not run."""

    from pli.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    kinds = text.get("layer_types")
    if not isinstance(kinds, list) or not kinds:
        raise ValueError(f"{TITLE} needs `layer_types` in config.json. {OWN_MODEL_HELP}")
    odd = sorted({str(k) for k in kinds} - set(LAYER_KINDS))
    if odd:
        raise ValueError(f"{TITLE} runs conv, full_attention and sliding_attention layers; this checkpoint has "
                         f"{', '.join(odd)}. {OWN_MODEL_HELP}")
    rope = text.get("rope_parameters") or {}
    for kind in {k for k in kinds if k != "conv"}:
        if (rope.get(kind) or {}).get("rope_type", "default") != "default":
            raise ValueError(f"{TITLE}: only the default RoPE is ported ({kind}: {rope[kind].get('rope_type')}). "
                             f"{OWN_MODEL_HELP}")
        if kind not in rope:
            raise ValueError(f"{TITLE}: no rope_parameters for {kind}. {OWN_MODEL_HELP}")


def load(model_dir: Path, **kw: Any) -> tuple[Any, Any]:
    from pli.families.lfm3.model import load as load_model

    return load_model(Path(model_dir), check=bool(kw.get("check", True)))


def engine_settings(model: Any) -> dict[str, Any]:
    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}
