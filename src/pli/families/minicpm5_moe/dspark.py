"""MiniCPM5's DSpark drafter (openbmb/MiniCPM5-15B-A2.5B-DSpark): five bf16 Qwen3-style layers draft a block of tokens
in one pass from the target's layer outputs (taps), then a low-rank Markov head adds each draft's bias from the token
before it. Ported from mlx-lm pull request 2124 (``mlx_lm/dspark.py``, cyxu0401/mlx-lm commit a39ade6, MIT).

Context: the taps of each committed position (layers ``target_layer_ids``, concatenated) go through ``fc`` and
``hidden_norm``; each draft layer keeps their keys (k_norm, RoPE at the position) and values. A block [last token,
mask x (size - 1)] at the next positions attends all that context and itself (no mask); row j's logits (target head)
predict the token j + 1 places after the last token."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

from pli.families.minicpm5_moe.model import MLP


class DraftAttention(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = (int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]),
                                                         int(cfg["head_dim"]))
        self.scale = self.head_dim ** -0.5
        dim, eps = int(cfg["hidden_size"]), float(cfg.get("rms_norm_eps", 1e-6))
        bias = bool(cfg.get("attention_bias", False))
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=bias)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=float(rope.get("rope_theta", cfg.get("rope_theta",
                                                                                                         10000.0))))

    def project_kv(self, x: mx.array, offset: int) -> tuple[mx.array, mx.array]:
        b, n, _ = x.shape
        shape = (b, n, self.n_kv_heads, self.head_dim)
        k = self.k_norm(self.k_proj(x).reshape(shape)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        return self.rope(k, offset=offset), v

    def __call__(self, x: mx.array, cache: KVCache) -> mx.array:
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, n, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=cache.offset)
        k, v = self.project_kv(x, cache.offset)
        if cache.offset:
            k = mx.concatenate([cache.keys[..., :cache.offset, :], k], axis=2)
            v = mx.concatenate([cache.values[..., :cache.offset, :], v], axis=2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, n, -1))


class DraftLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        dim, eps = int(cfg["hidden_size"]), float(cfg.get("rms_norm_eps", 1e-6))
        self.self_attn = DraftAttention(cfg)
        self.mlp = MLP(dim, int(cfg["intermediate_size"]))
        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)

    def __call__(self, x: mx.array, cache: KVCache) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MarkovHead(nn.Module):
    def __init__(self, vocab: int, rank: int) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab, rank)
        self.markov_w2 = nn.Linear(rank, vocab, bias=False)


class DSpark(nn.Module):
    """The drafter: ``absorb`` the taps of committed positions, ``logits`` of a block after a token, ``draw`` drafts."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        dim, eps = int(cfg["hidden_size"]), float(cfg.get("rms_norm_eps", 1e-6))
        self.taps = tuple(int(i) for i in cfg["target_layer_ids"])
        self.size = int(cfg["block_size"])
        self.mask = int(cfg["mask_token_id"])
        self.layers = [DraftLayer(cfg) for _ in range(int(cfg["num_hidden_layers"]))]
        self.fc = nn.Linear(len(self.taps) * dim, dim, bias=False)
        self.hidden_norm = nn.RMSNorm(dim, eps=eps)
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.markov_head = MarkovHead(int(cfg["vocab_size"]), int(cfg["markov_rank"]))

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.layers]

    def absorb(self, taps: mx.array, caches: list[KVCache]) -> None:
        """Taps [n, len(taps) * D] of n committed positions, at the caches' next positions."""

        if int(taps.shape[0]) == 0:
            return
        context = self.hidden_norm(self.fc(taps[None]))
        for layer, cache in zip(self.layers, caches):
            k, v = layer.self_attn.project_kv(context, cache.offset)
            cache.update_and_fetch(k, v)

    def logits(self, embed: Any, head: Any, token: mx.array, caches: list[KVCache]) -> mx.array:
        """Logits [size, V] of the block after ``token`` (row j: the token j + 1 places after it)."""

        ids = mx.concatenate([token.reshape(1).astype(mx.uint32), mx.full((self.size - 1,), self.mask, dtype=mx.uint32)])
        h = embed(ids[None])
        for layer, cache in zip(self.layers, caches):
            h = layer(h, cache)
        return head(self.norm(h))[0]

    def draw(self, logits: mx.array, token: mx.array, count: int, draw: Any) -> mx.array:
        """``count`` drafts one after another, each row's logits plus the Markov bias of the token before it."""

        drafts, prev = [], token.reshape(1).astype(mx.uint32)
        for j in range(count):
            bias = self.markov_head.markov_w2(self.markov_head.markov_w1(prev))
            prev = draw(logits[j:j + 1].astype(mx.float32) + bias.astype(mx.float32), j)
            drafts.append(prev.reshape(1).astype(mx.uint32))
        return mx.concatenate(drafts)


def load(path: Path, target_args: Any, bits: int = 8) -> DSpark:
    """The drafter from its folder; ``bits`` (8 by default, 0: bf16) quantizes its layers and Markov head."""

    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if ("Qwen3DSparkModel" not in cfg.get("architectures", []) or cfg.get("markov_head_type", "vanilla") != "vanilla"
            or int(cfg.get("markov_rank", 0)) <= 0 or int(cfg.get("block_size", 0)) <= 0
            or cfg.get("attention_mode", "gqa") != "gqa" or cfg.get("use_sliding_window")
            or set(cfg.get("layer_types", ["full_attention"])) != {"full_attention"}):
        raise ValueError(f"{path}: not a Qwen3 DSpark GQA drafter with a vanilla Markov head")
    taps = [int(i) for i in cfg.get("target_layer_ids") or []]
    if (int(cfg["hidden_size"]) != int(target_args.hidden_size) or int(cfg["vocab_size"]) != int(target_args.vocab_size)
            or int(cfg.get("num_target_layers", target_args.num_hidden_layers)) != int(target_args.num_hidden_layers)
            or not taps or any(not 0 <= i < int(target_args.num_hidden_layers) for i in taps)):
        raise ValueError(f"{path}: this DSpark drafter does not match the target")
    drafter = DSpark(cfg)
    weights = mx.load(str(path / "model.safetensors"))
    weights = {k: v for k, v in weights.items() if not k.startswith("confidence_head.")}
    drafter.load_weights(list(weights.items()))
    drafter.eval()
    if bits:
        # the draft pass reads the layers and the Markov head once per block: quantized, it costs half or less
        nn.quantize(drafter, group_size=64, bits=int(bits),
                    class_predicate=lambda p, m: isinstance(m, nn.Linear) and (p.startswith("layers.")
                                                                               or p == "markov_head.markov_w2"))
    mx.eval(drafter.parameters())
    return drafter
