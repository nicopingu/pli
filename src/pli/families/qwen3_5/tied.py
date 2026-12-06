"""PLI 7.6.3: the head of a small Qwen3.5, tied to its embedding."""

from __future__ import annotations

from typing import Any


def tied_head(embedding: Any) -> Any:
    """PLI 7.6.3 (the small Qwen3.5, 0.8B to 4B, tie their head to the embedding): the head as a QuantizedLinear that
    shares the embedding's packed weights, so the row-exact matmul reads it like any head (no copy)."""

    import mlx.nn as nn

    if not isinstance(embedding, nn.QuantizedEmbedding):
        return embedding.as_linear
    head = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(head)
    head.weight, head.scales = embedding.weight, embedding.scales
    if getattr(embedding, "biases", None) is not None:
        head.biases = embedding.biases
    head.group_size, head.bits = embedding.group_size, embedding.bits
    head.mode = getattr(embedding, "mode", "affine")
    head.freeze()
    return head
