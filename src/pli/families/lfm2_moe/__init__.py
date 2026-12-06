"""LFM2-MoE (model_type ``lfm2_moe``): Liquid AI's hybrid of short convolutions, attention and sparse experts, on the lane engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("lfm2_moe",)
TITLE = "LFM2-MoE"
LANES = True
# no tested checkpoint is named here until a published repository has been compared (see the recipe)
MODELS: tuple[str, ...] = ()
KERNEL_PACKAGE = "pli.kernels.lfm2.v1"
KERNEL_VERSION = "v1"
LAYER_KINDS = ("conv", "full_attention")


def check(model_dir: str | Path) -> None:
    """Refuse, from config.json alone, a checkpoint whose layers this family does not run."""

    from pli.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    kinds = text.get("layer_types")
    if not isinstance(kinds, list) or not kinds:
        raise ValueError(f"{TITLE} needs `layer_types` in config.json. {OWN_MODEL_HELP}")
    odd = sorted({str(k) for k in kinds} - set(LAYER_KINDS))
    if odd:
        raise ValueError(f"{TITLE} runs conv and full_attention layers; this checkpoint has {', '.join(odd)}. "
                         f"{OWN_MODEL_HELP}")
    if len(kinds) != int(text.get("num_hidden_layers") or len(kinds)):
        raise ValueError(f"{TITLE}: `layer_types` lists {len(kinds)} layers, num_hidden_layers is "
                         f"{text.get('num_hidden_layers')}. {OWN_MODEL_HELP}")
    if "full_attention" not in kinds:
        raise ValueError(f"{TITLE} needs at least one attention layer. {OWN_MODEL_HELP}")


def load(model_dir: Path, **_: Any) -> tuple[Any, Any]:
    """mlx_lm's weights and tokenizer (the chat template is the checkpoint's), wrapped for the lane engine."""

    from pli.families.lfm2_moe.model import load as load_model

    return load_model(Path(model_dir))


def engine_settings(model: Any) -> dict[str, Any]:
    """Rows a round verifies at most: the widest window checked exact at load."""

    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}


def setup(app: Any, model: Any, **_: Any) -> None:
    """PLI lfm-latence: a router calls this model with the same long instructions before each short phrase, in raw
    prompts (/v1/completions); the block they share is kept as a checkpoint so the next ones prefill only their phrase."""

    app.raw_prefix_reuse = True
