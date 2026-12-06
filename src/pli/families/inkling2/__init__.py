"""Inkling 2 (model_type ``inkling2`` and ``inkling2_loop``, Thinking Machines): looped core layers, sliding and full
attention without RoPE, short convolutions, attention residuals, 128 routed experts. MLX model from oMLX
(``omlx/``, Apache-2.0); on the lane engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("inkling2", "inkling2_loop")
TITLE = "Inkling 2"
LANES = True
MODELS: tuple[str, ...] = ()
KERNEL_PACKAGE = "pli.kernels.inkling2.v1"
KERNEL_VERSION = "v1"
# the vendored model and kernels key the prefix snapshots too: a newer oMLX commit changes them
KERNEL_DEPENDENCIES = ("pli.families.inkling2.lane", "pli.families.inkling2.draft", "pli.families.inkling2.omlx.model",
                       "pli.families.inkling2.omlx.kernels", "pli.families.inkling2.omlx.cache")
# the DFlash2 draft (incoai, Apache-2.0); ``pli pull incoai/Inkling-2-Mini-DFlash2`` once, or --drafter PATH
DRAFTER = "incoai/Inkling-2-Mini-DFlash2"


def check(model_dir: str | Path) -> None:
    """Refuse, from config.json alone, a checkpoint this family does not run."""

    from pli.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    text = config.get("text_config") or {}
    if config.get("model_type") not in MODEL_TYPES or not text:
        raise ValueError(f"{TITLE} needs model_type inkling2 or inkling2_loop with a text_config. {OWN_MODEL_HELP}")
    quant = config.get("quantization_config") or config.get("quantization") or {}
    if quant and quant.get("mode", "affine") != "affine":
        raise ValueError(f"{TITLE}: MLX affine quantization only (this checkpoint: {quant.get('mode')}). {OWN_MODEL_HELP}")


def load(model_dir: Path, **kw: Any) -> tuple[Any, Any]:
    from pli.families.inkling2.lane import load as load_model

    bits = kw.get("drafter_bits")
    return load_model(Path(model_dir), check=bool(kw.get("check", True)), drafter=str(kw.get("drafter") or ""),
                      drafter_bits=4 if bits is None else int(bits))


def engine_settings(model: Any) -> dict[str, Any]:
    """One row a round until verify windows are checked exact (``exact_width``)."""

    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}
