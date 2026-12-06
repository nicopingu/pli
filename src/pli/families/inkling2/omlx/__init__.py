# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 for MLX, taken from oMLX 0.8.3 (jundot/omlx e72868d, ``omlx/patches/inkling2``, Apache License 2.0).

Files kept as oMLX wrote them (cache.py, kernels.py, loader.py, model.py, vision.py), except their two imports from
the rest of oMLX, which ``_compat.py`` replaces. PLI's family (``pli.families.inkling2``) wraps ``model.Model`` for the
lane engine. See THIRD_PARTY_NOTICES.md.
"""

MODULE = "mlx_lm.models.inkling2"
MODEL_TYPES = frozenset({"inkling2", "inkling2_loop"})


def register() -> None:
    """Make mlx_lm load ``inkling2`` and ``inkling2_loop`` checkpoints with this model (what oMLX\'s patch does)."""

    import importlib
    import sys

    from . import model

    sys.modules[MODULE] = model
    importlib.import_module("mlx_lm.models").inkling2 = model
    importlib.import_module("mlx_lm.utils").MODEL_REMAPPING["inkling2_loop"] = "inkling2"
