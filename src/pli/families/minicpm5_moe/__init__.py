"""MiniCPM5 MoE (openbmb, model_type ``minicpm5_moe``): attention with a per-head output gate, 160 experts (16 a token)
and one shared expert, on the lane engine (PLI 7.6.16, Nicolas 03/12: « ajoute minicpm dans pli »). The MLX model is
ported from mlx-lm pull request 2124 (cyxu0401/mlx-lm, commit a39ade6, MIT), adapted to mlx-lm 0.32 (model.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("minicpm5_moe",)
TITLE = "MiniCPM5 MoE"
LANES = True
MODELS: tuple[str, ...] = ("openbmb/MiniCPM5-15B-A2.5B-MLX",)
DRAFTER = "openbmb/MiniCPM5-15B-A2.5B-DSpark"
KERNEL_PACKAGE = "pli.kernels.minicpm5_moe.v1"
KERNEL_VERSION = "v1"
KERNEL_DEPENDENCIES = ("pli.families.mlx_lane", "pli.families.minicpm5_moe.model", "pli.families.minicpm5_moe.dspark",
                       "pli.kernels.nemotron.lightning.v1.rows")


def check(model_dir: str | Path) -> None:
    """Refuse, from config.json alone, a checkpoint this family does not run."""

    from pli.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    if text.get("hidden_act", "silu") != "silu":
        raise ValueError(f"{TITLE}: SwiGLU only ({text.get('hidden_act')}). {OWN_MODEL_HELP}")
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError(f"{TITLE}: full-head RoPE without scaling only. {OWN_MODEL_HELP}")
    for key in ("num_hidden_layers", "n_routed_experts", "num_experts_per_tok", "head_dim"):
        if int(text.get(key) or 0) <= 0:
            raise ValueError(f"{TITLE} needs {key} in config.json. {OWN_MODEL_HELP}")


def load(model_dir: Path, *, drafter: str = "", **kw: Any) -> tuple[Any, Any]:
    """The model on the lane engine; ``drafter``: a DSpark folder (its block drafts, verified row-exact)."""

    from pli.families.minicpm5_moe.model import load as load_model

    return load_model(Path(model_dir), check=bool(kw.get("check", True)), drafter=drafter)


def engine_settings(model: Any) -> dict[str, Any]:
    """Rows a round verifies at most: the widest window checked exact at load."""

    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}
