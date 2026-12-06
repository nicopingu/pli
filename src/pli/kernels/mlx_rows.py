"""MLX's quantized matmul over a few rows, each row with its one-row call's bits.

From MLX 0.32.5 (quantized.cpp, ``dispatch_qmm_t``) a product of 4 to 16 rows (3 on M1, M2 and M3 chips that are not
Ultras) through a large enough affine layer runs ``qmv_mma``: one tile for every row, other bits than the one-row
``qmv`` (same precision). Fewer rows still run ``qmv``, whose rows are each the one-row call. On gen 15 GPUs (M4) and
newer, and for the fp modes, 2 rows and more run ``qmv_wide``, another order again.

A verify window must give each row the bits of a one-row step, or the text depends on the drafts. ``matmul`` cuts such a
product into calls of ``chunk`` rows (each a ``qmv``), concatenated: the one-row bits whatever the window, at the cost of
reading the weights once per chunk. Before 0.32.5 (no ``qmv_mma``), or past 16 rows (``qmm``), nothing changes.

Unquantized layers: a product of several rows runs a GEMM tile, a one-row product a GEMV, and their bf16 results differ
now and then whatever the MLX version (seen on LFM2-MoE's dense MLP: one row in twelve, MLX 0.32.3 and 0.32.5 alike).
``dense`` computes such a product a row at a time up to 16 rows. Small layers only pay a few launches.
PLI_MLX_ROW_CHUNKS=0 turns both off.
"""

from __future__ import annotations

import os
import re
from typing import Any

import mlx.core as mx


def _version() -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", mx.__version__)[:3])


def _architecture() -> tuple[int, bool]:
    """(GPU generation, Ultra) from MLX's device architecture, e.g. applegpu_g13d -> (13, True)."""

    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        arch = str(info.get("architecture", ""))
    except Exception:  # noqa: BLE001 - no Metal: nothing to cut
        return 0, False
    match = re.search(r"g(\d+)([a-z]?)$", arch)
    if not match:
        return 0, False
    return int(match.group(1)), match.group(2) == "d"


_ON = os.environ.get("PLI_MLX_ROW_CHUNKS", "1") != "0"
ENABLED = _ON and _version() >= (0, 32, 5)      # quantized products: qmv_mma from 0.32.5
GEN, ULTRA = _architecture()
MAX_ROWS = 16          # dispatch_qmm_t considers qmv_mma up to 16 rows; past that, qmm for every engine path


def chunk(mode: str = "affine") -> int:
    """Rows a call may take and still give each row its one-row bits on this GPU."""

    if mode != "affine" or GEN >= 15:
        return 1                                    # qmv_wide from 2 rows
    return 3 if ULTRA else 2                        # qmv_mma from 4 rows on Ultras, from 3 on the others


def _may_tile(rows: int, n: int, k: int, bits: int, mode: str) -> bool:
    """Whether MLX might not give one-row bits for these rows (looser than its own rule: cutting more is still exact)."""

    if not ENABLED or GEN == 0 or rows <= chunk(mode) or rows > MAX_ROWS:
        return False
    if mode != "affine" or GEN >= 15:
        return True
    return k % 128 == 0 and n >= 512 and k >= 512 and n * k >= (1 << 20) and n % 16 == 0 and bits >= 2 and bits != 7


def matmul(x: mx.array, weight: mx.array, scales: mx.array, biases: Any, *, group_size: int, bits: int,
           mode: str = "affine") -> mx.array:
    """``mx.quantized_matmul(x, weight, ..., transpose=True)`` with every row's one-row bits."""

    k = int(x.shape[-1])
    n = int(scales.shape[0])
    lead = x.shape[:-1]
    rows = 1
    for size in lead:
        rows *= int(size)
    kwargs = dict(scales=scales, biases=biases, transpose=True, group_size=group_size, bits=bits, mode=mode)
    if not _may_tile(rows, n, k, bits, mode):
        return mx.quantized_matmul(x, weight, **kwargs)
    flat = x.reshape(rows, k)
    step = chunk(mode)
    parts = [mx.quantized_matmul(flat[i:i + step], weight, **kwargs) for i in range(0, rows, step)]
    return mx.concatenate(parts).reshape(*lead, n)


def dense(x: mx.array, weight: mx.array, bias: Any = None) -> mx.array:
    """``x @ weight.T`` (+ ``bias``, as ``nn.Linear``) with every row of 2 to 16 its one-row bits."""

    k = int(x.shape[-1])
    lead = x.shape[:-1]
    rows = 1
    for size in lead:
        rows *= int(size)

    def one(part: mx.array) -> mx.array:
        return mx.addmm(bias, part, weight.T) if bias is not None else part @ weight.T

    if not _ON or rows < 2 or rows > MAX_ROWS:
        return one(x)
    flat = x.reshape(rows, k)
    return mx.concatenate([one(flat[i:i + 1]) for i in range(rows)]).reshape(*lead, int(weight.shape[0]))


def _dense_call(self: Any, x: mx.array) -> mx.array:
    return dense(x, self["weight"], self["bias"] if "bias" in self else None)


def _linear_call(self: Any, x: mx.array) -> mx.array:
    out = matmul(x, self["weight"], self["scales"], self.get("biases"), group_size=self.group_size, bits=self.bits,
                 mode=getattr(self, "mode", "affine"))
    if "bias" in self:
        out = out + self["bias"]
    return out


def exact_rows(model: Any) -> int:
    """Every linear layer and tied quantized embedding of ``model`` through ``matmul`` or ``dense``; the count changed."""

    import mlx.nn as nn

    if not _ON:
        return 0
    changed = 0
    for _, module in model.named_modules():
        if type(module) is nn.Linear:
            module.__class__ = _RowsLinear
            changed += 1
        elif not ENABLED:
            continue
        elif type(module) is nn.QuantizedLinear:
            module.__class__ = _RowsQuantizedLinear
            changed += 1
        elif isinstance(module, nn.QuantizedEmbedding) and "as_linear" not in module.__dict__:
            def as_linear(x: mx.array, _m: Any = module) -> mx.array:
                return matmul(x, _m["weight"], _m["scales"], _m.get("biases"), group_size=_m.group_size,
                              bits=_m.bits, mode=getattr(_m, "mode", "affine"))
            object.__setattr__(module, "as_linear", as_linear)
            changed += 1
    return changed


def _rows_class() -> type:
    import mlx.nn as nn

    class RowsQuantizedLinear(nn.QuantizedLinear):
        """nn.QuantizedLinear whose few-row calls keep each row's one-row bits (``matmul``)."""

        __call__ = _linear_call

    class RowsLinear(nn.Linear):
        """nn.Linear whose 2- to 16-row calls give each row its one-row bits (``dense``)."""

        __call__ = _dense_call

    return RowsQuantizedLinear, RowsLinear


_RowsQuantizedLinear, _RowsLinear = _rows_class()

__all__ = ["ENABLED", "GEN", "MAX_ROWS", "ULTRA", "chunk", "dense", "exact_rows", "matmul"]
