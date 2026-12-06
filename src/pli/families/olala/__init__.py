"""Olala (OVHcloud, model_type ``olala``): Mamba-3 layers, gated differential attention every fifth layer, 256 routed experts
(6 active), on the lane engine (PLI 7.6.6, Nicolas 28/11: « intègre olala »). The MLX model and its Metal kernels are
OVHcloud's mlx-engine fork (``ovh/``, MIT, commit 58083ca), which upstream mlx-lm does not read yet.

One row a round and one stream a forward: the Mamba state has no rollback here, so there is no draft window (yet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_TYPES = ("olala",)
TITLE = "Olala"
LANES = True
MODELS: tuple[str, ...] = ("OVHaiLLM/Olala-v1.0-mini-7A1B-MLX",)
KERNEL_PACKAGE = "pli.kernels.olala.v1"
KERNEL_VERSION = "v1"
KERNEL_DEPENDENCIES = ("pli.families.mlx_lane", "pli.families.olala.lane", "pli.families.olala.ovh.model",
                       "pli.families.olala.ovh.kernels", "pli.families.olala.ovh.metal")
VENDOR_COMMIT = "58083ca0ac4ca0654b508f74e1bdf7b6e0e173f4"


def check(model_dir: str | Path) -> None:
    from pli.families import OWN_MODEL_HELP, read_config

    config = read_config(model_dir)
    if config.get("model_type") != "olala" or not config.get("layers_config"):
        raise ValueError(f"{TITLE} needs model_type olala and layers_config in config.json. {OWN_MODEL_HELP}")
    odd = sorted(set(str(config["layers_config"])) - {"M", "V"})
    if odd:
        raise ValueError(f"{TITLE}: Mamba (M) and attention (V) layers only; this checkpoint has {', '.join(odd)}. "
                         f"{OWN_MODEL_HELP}")


def load(model_dir: Path, **kw: Any) -> tuple[Any, Any]:
    from pli.families.olala.lane import load as load_model

    return load_model(Path(model_dir), check=bool(kw.get("check", True)))


def engine_settings(model: Any) -> dict[str, Any]:
    return {"max_rows": 1, "max_draft": 0}
