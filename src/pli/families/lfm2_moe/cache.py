"""LFM2-MoE's per-stream state: a growing KV buffer for each attention layer, the last inputs of each short convolution."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import KVCache


class ConvStateCache:
    """A short-convolution layer's state: the last ``L_cache - 1`` convolution inputs [1, L_cache - 1, D].

    A forward over R rows leaves ``hist`` (the state before it followed by its R inputs, [1, L_cache - 1 + R, D]) so
    that keeping only the first ``keep`` rows is a slice: the state after ``keep`` rows is ``hist[:, keep:keep + L - 1]``.
    """

    # left out of prefix snapshots and rebuilt by the next window
    transient = ("hist",)
    conv: mx.array | None = None
    hist: mx.array | None = None
    offset = 0

    def __init__(self) -> None:
        self.conv = None
        self.hist = None
        self.offset = 0

    def advance(self, rows: int, conv: mx.array, hist: mx.array | None) -> None:
        self.conv, self.hist, self.offset = conv, hist, self.offset + int(rows)

    def rollback(self, rows: int, keep: int) -> None:
        """After a ``rows``-row forward, keep its first ``keep`` rows."""

        if keep >= rows:
            return
        if self.hist is None:
            raise RuntimeError("the convolution state of this window was not kept: it cannot be rolled back")
        width = int(self.conv.shape[1])
        self.conv = self.hist[:, keep:keep + width, :]
        self.offset -= rows - keep
        self.hist = None

    def drop_history(self) -> None:
        self.hist = None

    @property
    def state(self) -> tuple[mx.array, ...]:
        return () if self.conv is None else (self.conv,)

    @state.setter
    def state(self, value: tuple[mx.array, ...]) -> None:
        self.conv = value[0] if value else None
        self.hist = None

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.conv, self.hist) if a is not None)

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.conv is None

    def is_trimmable(self) -> bool:
        return False


def make_cache(model: Any) -> list[Any]:
    """One cache a layer: mlx_lm's KV buffer for each attention layer, a ``ConvStateCache`` for each convolution."""

    return [KVCache() if layer.is_attention_layer else ConvStateCache() for layer in model.layers]


def adopt(cache: list[Any]) -> list[Any]:
    """A stored or copied cache as this family reads it (the classes round-trip through snapshots unchanged)."""

    return cache


__all__ = ["ConvStateCache", "adopt", "make_cache"]
