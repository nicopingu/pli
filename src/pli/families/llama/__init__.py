"""Llama (model_type ``llama``): attention-only decoders such as PleIAs' Baguettotron, on the lane engine with mlx_lm's own
modules (PLI 7.6.6, Nicolas 28/11: « intègre baguettotron »)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("llama",)
TITLE = "Llama"
LANES = True
MODELS: tuple[str, ...] = ("PleIAs/Baguettotron",)
KERNEL_PACKAGE = "pli.kernels.llama.v1"
KERNEL_VERSION = "v1"
KERNEL_DEPENDENCIES = ("pli.families.mlx_lane",)


def check(model_dir: str | Path) -> None:
    """Refuse, from config.json alone, a checkpoint this family does not run."""

    from pli.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    kinds = text.get("layer_types") or []
    if any(k != "full_attention" for k in kinds) or text.get("sliding_window"):
        raise ValueError(f"{TITLE}: full attention only (a sliding window's rotating cache can't roll back exactly). "
                         f"{OWN_MODEL_HELP}")
    if int(text.get("num_hidden_layers") or 0) <= 0:
        raise ValueError(f"{TITLE} needs num_hidden_layers in config.json. {OWN_MODEL_HELP}")


def load(model_dir: Path, **kw: Any) -> tuple[Any, Any]:
    """mlx_lm's weights and tokenizer (the chat template is the checkpoint's), wrapped for the lane engine."""

    from pli.families.llama.model import load as load_model

    return load_model(Path(model_dir), check=bool(kw.get("check", True)))


def engine_settings(model: Any) -> dict[str, Any]:
    """Rows a round verifies at most: the widest window checked exact at load."""

    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}
