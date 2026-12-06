"""How MLX's one-row quantized matmul sums each lane's inputs, so PLI's row kernels keep its bits.

MLX's ``load_vector`` (quantized.h) sums a lane's inputs for the bias term (w = scale * q + bias gives
scale * dot(q, x) + bias * sum(x)). Up to MLX 0.32.3 each run of 4 (2, 4, 6 bits) or 8 (3, 5 bits) inputs was added in
the input type (``x[i] + x[i + 1] + ...`` on bfloat16_t) before the fp32 sum. From MLX 0.32.4 each input is converted
first (``U(x[i]) + U(x[i + 1]) + ...``, fp32 all along). 8 bits never changed (one input at a time).

PLI's kernels were written with the bf16 runs. ``adapt`` rewrites them into fp32 runs when the installed MLX sums in
fp32, so that every row of a window still gives MLX's one-row bits (and the bias term loses less precision).
PLI_MLX_FLOAT_XSUM=0 or 1 forces one rule (tests, or an MLX build whose version says nothing).
"""

from __future__ import annotations

import os
import re


def _installed() -> tuple[int, ...]:
    try:
        import mlx.core as mx
        return tuple(int(part) for part in re.findall(r"\d+", mx.__version__)[:3])
    except Exception:  # noqa: BLE001 - no MLX (CPU-only tests): the newer rule
        return (0, 32, 4)


_forced = os.environ.get("PLI_MLX_FLOAT_XSUM", "")
FLOAT_XSUM = (_forced == "1") if _forced in ("0", "1") else _installed() >= (0, 32, 4)

_ARG = r"([^()]*(?:\([^()]*\))?[^()]*)"
# float(bfloat(float(bfloat(float(bfloat(float(a) + float(b))) + float(c))) + float(d)))
_RUN4 = re.compile(r"float\(bfloat\(float\(bfloat\(float\(bfloat\(float\(" + _ARG + r"\) \+ float\(" + _ARG
                   + r"\)\)\) \+ float\(" + _ARG + r"\)\)\) \+ float\(" + _ARG + r"\)\)\)")
_RUN8_OLD = """  bfloat s = bfloat(float(x[0]) + float(x[1]));
  s = bfloat(float(s) + float(x[2])); s = bfloat(float(s) + float(x[3])); s = bfloat(float(s) + float(x[4]));
  s = bfloat(float(s) + float(x[5])); s = bfloat(float(s) + float(x[6])); s = bfloat(float(s) + float(x[7]));
  return float(s);"""
_RUN8_NEW = """  return float(x[0]) + float(x[1]) + float(x[2]) + float(x[3]) + float(x[4]) + float(x[5]) + float(x[6]) +
      float(x[7]);"""


def adapt(source: str) -> str:
    """``source`` with its bf16 runs of 4 and 8 inputs summed as the installed MLX sums them."""

    if not FLOAT_XSUM:
        return source
    out = _RUN4.sub(lambda m: "(float(" + ") + float(".join(m.groups()) + "))", source)
    return out.replace(_RUN8_OLD, _RUN8_NEW)


__all__ = ["FLOAT_XSUM", "adapt"]
