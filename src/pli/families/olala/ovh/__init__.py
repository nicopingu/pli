"""OVHcloud's Olala model for MLX, from their mlx-engine fork (https://github.com/OVHai-LLM/mlx-engine, commit 58083ca,
MIT: LICENSE-mlx-engine), files model.py, kernels.py, metal.py and parser.py as they are there, but for one switch in metal.py (PLI, 29/11/2026):
``OLALA_M3_FUSE``, the one-row mixer projection fused into the Mamba-3 step or not (``OLALA_DETERMINISTIC=1``: not). ``register()`` makes
``mlx_lm.load`` read model_type ``olala`` with them (their vlm.py and convert.py are not taken)."""

import sys


def register() -> None:
    from . import model

    sys.modules.setdefault("mlx_lm.models.olala", model)
