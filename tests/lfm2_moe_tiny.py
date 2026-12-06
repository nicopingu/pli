"""A tiny random LFM2-MoE model in the checkpoint's layout (mlx_lm's ``lfm2_moe``), for tests that need no checkpoint."""

from __future__ import annotations

from typing import Any

import numpy as np

TINY = {
    "model_type": "lfm2_moe", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
    "moe_intermediate_size": 64, "num_hidden_layers": 6, "num_experts": 8, "num_experts_per_tok": 2,
    "norm_topk_prob": True, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 4096,
    "use_expert_bias": True, "num_dense_layers": 1, "norm_eps": 1e-5, "conv_bias": False, "conv_L_cache": 3,
    "rope_theta": 5000000.0, "routed_scaling_factor": 1.0,
    "layer_types": ["conv", "conv", "full_attention", "conv", "full_attention", "conv"],
}
VARIANTS = ("bf16", "q8")


def tiny_model(variant: str = "bf16", seed: int = 0) -> Any:
    """mlx_lm's lfm2_moe on random weights: bfloat16, or 8-bit affine in groups of 64 like the real checkpoint."""

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models import lfm2_moe

    mx.random.seed(seed)
    model = lfm2_moe.Model(lfm2_moe.ModelArgs.from_dict(TINY))
    for layer in model.model.layers:
        if hasattr(layer.feed_forward, "expert_bias"):
            layer.feed_forward.expert_bias = mx.random.normal((TINY["num_experts"],)) * 0.3     # routing is not uniform
    model.set_dtype(mx.bfloat16)
    for layer in model.model.layers:
        if hasattr(layer.feed_forward, "expert_bias"):
            layer.feed_forward.expert_bias = layer.feed_forward.expert_bias.astype(mx.float32)   # kept in float32
    if variant == "q8":
        nn.quantize(model, group_size=64, bits=8,
                    class_predicate=lambda path, m: hasattr(m, "to_quantized") and model.quant_predicate(path, m))
    mx.eval(model.parameters())
    return model


def tokens(n: int, seed: int = 3) -> list[int]:
    return [int(t) for t in np.random.default_rng(seed).integers(6, TINY["vocab_size"], size=n)]


class KnownReply:
    """Drafts a known reply, proposal i wrong from its ``good[i]``-th token on: windows kept whole, in part or not."""

    last_match = 1 << 30

    def __init__(self, expected: list[int], good: tuple[int, ...] = (6, 2, 0, 9, 3)) -> None:
        self.expected = list(expected)
        self.good = good
        self.calls = 0

    def propose(self, context: list[int], max_draft: int) -> list[int]:
        good = self.good[self.calls % len(self.good)]
        self.calls += 1
        out = list(self.expected[len(context):len(context) + max_draft])
        for j in range(good, len(out)):
            out[j] = (out[j] + 1 + j) % TINY["vocab_size"]
        return out
