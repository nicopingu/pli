"""LFM3 (Liquid AI, model_type ``lfm3``) in MLX, ported from the checkpoint's own ``modeling_lfm3.py`` (transformers 5.12),
and on the lane engine (PLI 7.6.6, Nicolas 28/11: « intègre lfm3 »).

LFM2's short convolutions and attention, plus: a third layer type, sliding-window attention (window ``sliding_window``);
a sigmoid output gate per head on attention; QK RMSNorm; RoPE per layer type in float32, the full-attention layers with
a partial rotation that keeps the full head's frequency progression and leaves a zero-frequency tail; and the
« sandwich » norms after the operator and after the feed-forward. ``register()`` makes ``mlx_lm.load`` read it too
(the reference side of the load checks and of the benches).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import KVCache

from pli.families.lfm2_moe.cache import ConvStateCache
from pli.families.mlx_lane import MlxLaneModel

ATTENTION = ("full_attention", "sliding_attention")


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "lfm3"
    hidden_size: int = 2048
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 7680
    vocab_size: int = 128000
    norm_eps: float = 1e-5
    conv_L_cache: int = 7
    conv_bias: bool = False
    sliding_window: int = 256
    use_sandwich_norm: bool = True
    tie_word_embeddings: bool = True
    layer_types: list = field(default_factory=list)
    rope_parameters: dict = field(default_factory=dict)


def inv_freq(args: ModelArgs, kind: str) -> mx.array:
    """The reference's inverse frequencies: ``partial_rotary_factor * head_dim // 2`` of the full head's progression,
    then zeros (those dimensions are not rotated)."""

    p = args.rope_parameters[kind]
    d = int(args.head_dim)
    n = int(float(p.get("partial_rotary_factor", 1.0)) * d) // 2
    base = float(p["rope_theta"])
    head = 1.0 / (base ** (mx.arange(0, 2 * n, 2, dtype=mx.float32) / d))
    return mx.concatenate([head, mx.zeros((d // 2 - n,), dtype=mx.float32)]) if d // 2 > n else head


def _rotate_half(x: mx.array) -> mx.array:
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, kind: str) -> None:
        super().__init__()
        d, hd = args.hidden_size, args.head_dim
        self.n_heads, self.n_kv, self.head_dim = args.num_attention_heads, args.num_key_value_heads, hd
        self.scale = hd ** -0.5
        self.q_proj = nn.Linear(d, self.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * hd, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * hd, bias=False)
        self.o_proj = nn.Linear(self.n_heads * hd, d, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=args.norm_eps)
        self.k_norm = nn.RMSNorm(hd, eps=args.norm_eps)
        self.gate_proj = nn.Linear(d, self.n_heads, bias=False)
        self.window = int(args.sliding_window) if kind == "sliding_attention" else None
        self._inv = inv_freq(args, kind)

    def _rope(self, x: mx.array, offset: int) -> mx.array:
        """``x`` [1, H, L, hd] rotated in float32 with cos and sin rounded to x's dtype first, as the reference does."""

        L = x.shape[2]
        pos = mx.arange(offset, offset + L, dtype=mx.float32)
        freqs = pos[:, None] * self._inv[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = mx.cos(emb).astype(x.dtype).astype(mx.float32)
        sin = mx.sin(emb).astype(x.dtype).astype(mx.float32)
        xf = x.astype(mx.float32)
        return (xf * cos + _rotate_half(xf) * sin).astype(x.dtype)

    def __call__(self, x: mx.array, cache: Any) -> mx.array:
        _, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(1, L, self.n_heads, -1)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(1, L, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(1, L, self.n_kv, -1).transpose(0, 2, 1, 3)
        offset = int(cache.offset)
        q, k = self._rope(q, offset), self._rope(k, offset)
        keys, values = cache.update_and_fetch(k, v)
        T = keys.shape[2]
        qpos = mx.arange(offset, offset + L)[:, None]
        kpos = mx.arange(T)[None, :]
        mask = kpos <= qpos
        if self.window is not None:
            mask = mask & ((qpos - kpos) < self.window)
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3)                                    # [1, L, H, hd]
        out = out * mx.sigmoid(self.gate_proj(x))[..., None]
        return self.o_proj(out.reshape(1, L, -1))


class ShortConv(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        d = args.hidden_size
        self.keep = int(args.conv_L_cache) - 1
        self.conv = nn.Conv1d(d, d, kernel_size=int(args.conv_L_cache), groups=d, bias=bool(args.conv_bias), padding=0)
        self.in_proj = nn.Linear(d, 3 * d, bias=bool(args.conv_bias))
        self.out_proj = nn.Linear(d, d, bias=bool(args.conv_bias))


class MLP(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.w1 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.w3 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.w2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.is_attention_layer = kind in ATTENTION
        if self.is_attention_layer:
            self.self_attn = Attention(args, kind)
        else:
            self.conv = ShortConv(args)
        self.feed_forward = MLP(args)
        self.operator_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
        self.ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
        self.sandwich = bool(args.use_sandwich_norm)
        if self.sandwich:
            self.post_operator_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
            self.post_ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)


class Lfm3Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, k) for k in args.layer_types]
        self.embedding_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)


def short_conv(conv: ShortConv, x: mx.array, parts: list[tuple[ConvStateCache, tuple[int, int]]], history: bool,
               held: Any = None) -> mx.array:
    """The gated short convolution over each stream's rows of ``x``, projections shared, each state its own."""

    B, C, xx = mx.split(conv.in_proj(x), 3, axis=-1)
    Bx = B * xx
    outs = []
    for state, (a, b) in parts:
        previous = state.conv
        if previous is None:
            previous = mx.zeros((1, conv.keep, Bx.shape[-1]), dtype=Bx.dtype)
        seq = mx.concatenate([previous, Bx[:, a:b]], axis=1)
        state.advance(b - a, seq[:, -conv.keep:, :], seq if history else None)
        if state.hist is not None and held is not None:
            held.add(state)
        outs.append(conv.conv(seq))
    out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
    return conv.out_proj(C * out)


def forward(backbone: Lfm3Model, tokens: mx.array, streams: list[tuple[list[Any], int]], history: bool,
            held: Any = None) -> mx.array:
    """``tokens`` [N] (the streams' rows in order) through every layer: hidden rows [1, N, D]."""

    bounds, at = [], 0
    for _, rows in streams:
        bounds.append((at, at + rows))
        at += rows
    h = backbone.embed_tokens(tokens[None])
    for index, layer in enumerate(backbone.layers):
        x = layer.operator_norm(h)
        if layer.is_attention_layer:
            outs = [layer.self_attn(x[:, a:b], cache[index]) for (cache, _), (a, b) in zip(streams, bounds)]
            r = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        else:
            r = short_conv(layer.conv, x, [(c[index], ab) for (c, _), ab in zip(streams, bounds)], history, held)
        if layer.sandwich:
            r = layer.post_operator_norm(r)
        h = h + r
        f = layer.feed_forward(layer.ffn_norm(h))
        if layer.sandwich:
            f = layer.post_ffn_norm(f)
        h = h + f
    return backbone.embedding_norm(h)


class Model(nn.Module):
    """mlx_lm's view (``register()``): ``model(inputs, cache)`` gives logits."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Lfm3Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Any = None, **_: Any) -> mx.array:
        if cache is None:
            cache = self.make_cache()
        h = forward(self.model, inputs.reshape(-1).astype(mx.uint32), [(cache, int(inputs.size))], history=False)
        return self.model.embed_tokens.as_linear(h) if self.args.tie_word_embeddings else self.lm_head(h)

    @property
    def layers(self) -> list[Any]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        return [KVCache() if layer.is_attention_layer else ConvStateCache() for layer in self.model.layers]

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out = {}
        for k, v in weights.items():
            if k.startswith("language_model."):
                k = k[len("language_model."):]
            if k.startswith(("vision_tower.", "multi_modal_projector.")):
                continue
            if k.endswith("conv.conv.weight") and v.ndim == 3 and v.shape[-1] != 1:
                v = v.transpose(0, 2, 1)                                   # torch [D, 1, K] -> MLX [D, K, 1]
            out[k] = v
        return out


class Lfm3(MlxLaneModel):
    """The lane engine's model: norms, projections and MLPs over every stream's rows, attention and convolution per stream."""

    NAME = "lfm3"

    def __init__(self, model: Model, **kw: Any) -> None:
        self.backbone = model.model
        super().__init__(model, **kw)

    def make_cache(self) -> list[Any]:
        return self.model.make_cache()

    def head(self, hidden: mx.array) -> mx.array:
        return self.backbone.embed_tokens.as_linear(hidden) if self.args.tie_word_embeddings else self.model.lm_head(hidden)

    def _forward(self, tokens: mx.array, streams: list[tuple[list[Any], int]], history: bool) -> mx.array:
        return forward(self.backbone, tokens, streams, history, self._held)


def register() -> None:
    """``mlx_lm.load`` reads model_type ``lfm3`` with this module."""

    sys.modules.setdefault("mlx_lm.models.lfm3", sys.modules[__name__])


def load(model_dir: Path, *, check: bool = True) -> tuple[Lfm3, Any]:
    register()
    from mlx_lm import load as mlx_load

    # the checkpoint ships modeling_lfm3.py for transformers: never run, and no question asked on the terminal
    model, tokenizer = mlx_load(str(model_dir), tokenizer_config={"trust_remote_code": False})
    return Lfm3(model, check=check, tokenizer=tokenizer), tokenizer
