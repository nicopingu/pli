# SPDX-License-Identifier: Apache-2.0
"""The two helpers the oMLX files import from the rest of oMLX.

- ``is_nax_available``: oMLX asks whether the GPU has neural accelerators (Apple M5 and later), where its NAX matmul
  paths apply. PLI reads the same thing from ``mx.device_info()``; M1 to M4 have none.
- ``is_row_exact_armed``: oMLX arms it inside a verify forward whose rows must equal serial decode rows. PLI arms it
  with ``row_exact()`` around its own verify windows.
"""

from __future__ import annotations

import contextlib
import threading

_ARMED = threading.local()


def is_nax_available() -> bool:
    try:
        import mlx.core as mx

        info = mx.device_info()
    except Exception:  # noqa: BLE001 - no reading: the paths without accelerators
        return False
    name = str(info.get("device_name") or info.get("architecture") or "")
    for gen in ("M5", "M6", "M7"):
        if gen in name:
            return True
    return False


def is_row_exact_armed() -> bool:
    return bool(getattr(_ARMED, "row_exact", False))


@contextlib.contextmanager
def row_exact():
    previous = is_row_exact_armed()
    _ARMED.row_exact = True
    try:
        yield
    finally:
        _ARMED.row_exact = previous
