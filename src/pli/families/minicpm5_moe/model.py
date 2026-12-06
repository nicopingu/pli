"""MiniCPM5 MoE in MLX and on the lane engine.

Ported from mlx-lm pull request 2124 (``mlx_lm/models/minicpm5_moe``, cyxu0401/mlx-lm commit a39ade6, MIT licence),
adapted to mlx-lm 0.32 (``models.base``, ``models.switch_layers``, ``models.activations``). Decoder: RMSNorm, attention
(grouped keys and values, full-head RoPE, a sigmoid output gate per head whose rows alternate with the query's in
``q_proj``), RMSNorm, then a SwiGLU MLP (the first ``first_k_dense_replace`` layers) or a MoE (sigmoid router with a
correction bias, top-k renormalised, ``routed_scaling_factor``, plus shared experts). The MLX checkpoint keeps its
affine offsets in float32: quantized projections cast their output back to the activation type. ``register()`` makes
``mlx_lm.load`` read model_type ``minicpm5_moe`` with this module (the reference side of the load checks and benches).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu

# 04/12/2026: plain rounds (depth 0) hold their rows back from the drafter until it drafts again
# (PLI_MINICPM5_LAZY_ABSORB=0: absorbed every round, as before)
LAZY_ABSORB = os.environ.get("PLI_MINICPM5_LAZY_ABSORB", "1") == "1"
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache
from mlx_lm.models.deepseek_v3 import group_expert_select
from mlx_lm.models.switch_layers import SwitchGLU

from pli.families.mlx_lane import MlxLaneModel


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "minicpm5_moe"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    moe_intermediate_size: int = 512
    vocab_size: int = 130560
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_parameters: dict | None = None
    rope_scaling: dict | None = None
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    use_gated_attention: bool = False
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"


class ActivationDtypeLinear(nn.QuantizedLinear):
    def __call__(self, x: mx.array) -> mx.array:
        return super().__call__(x).astype(x.dtype)          # float32 offsets in the checkpoint


class Linear(nn.Linear):
    def to_quantized(self, group_size: int | None = None, bits: int | None = None, mode: str = "affine"):
        return ActivationDtypeLinear.from_linear(self, group_size, bits, mode)


class MLP(nn.Module):
    def __init__(self, hidden: int, inner: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = Linear(hidden, inner, bias=bias)
        self.up_proj = Linear(hidden, inner, bias=bias)
        self.down_proj = Linear(inner, hidden, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Router(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,))

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        a = self.args
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        return group_expert_select(logits, self.e_score_correction_bias, a.num_experts_per_tok, a.n_group, a.topk_group,
                                   1.0, a.norm_topk_prob)


class MoE(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.gate = Router(args)
        self.switch_mlp = SwitchGLU(args.hidden_size, args.moe_intermediate_size, args.n_routed_experts,
                                    bias=args.mlp_bias)
        self.shared_experts = (MLP(args.hidden_size, args.moe_intermediate_size * args.n_shared_experts, args.mlp_bias)
                               if args.n_shared_experts else None)
        self.routed_scaling_factor = args.routed_scaling_factor

    def __call__(self, x: mx.array) -> mx.array:
        indices, scores = self.gate(x)
        experts = self.switch_mlp(x, indices)
        routed = ((experts * scores[..., None]).sum(-2) * self.routed_scaling_factor).astype(x.dtype)
        if self.shared_experts is not None:
            routed = routed + self.shared_experts(x)
        return routed


class Attention(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.gated = args.use_gated_attention
        self.scale = self.head_dim ** -0.5
        q_dim, kv_dim = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        self.q_proj = Linear(args.hidden_size, q_dim * (2 if self.gated else 1), bias=args.attention_bias)
        self.k_proj = Linear(args.hidden_size, kv_dim, bias=args.attention_bias)
        self.v_proj = Linear(args.hidden_size, kv_dim, bias=args.attention_bias)
        self.o_proj = Linear(q_dim, args.hidden_size, bias=args.attention_bias)
        rope = args.rope_parameters or args.rope_scaling or {}
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope.get("rope_theta", args.rope_theta))

    def __call__(self, x: mx.array, mask: Any, cache: Any) -> mx.array:
        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, self.n_heads, -1)
        if self.gated:
            q, gate = mx.split(q, 2, axis=-1)                  # rows alternate query and gate within each head
        k = self.k_proj(x).reshape(b, n, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b, n, self.n_kv_heads, self.head_dim)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q.transpose(0, 2, 1, 3), offset=offset)
        k = self.rope(k.transpose(0, 2, 1, 3), offset=offset)
        v = v.transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask).transpose(0, 2, 1, 3)
        if self.gated:
            out = out * mx.sigmoid(gate)
        return self.o_proj(out.reshape(b, n, -1))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, index: int) -> None:
        super().__init__()
        self.self_attn = Attention(args)
        self.mlp = (MLP(args.hidden_size, args.intermediate_size, args.mlp_bias) if index < args.first_k_dense_replace
                    else MoE(args))
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array, mask: Any, cache: Any) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniCPM5Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs: mx.array, cache: Any = None, input_embeddings: mx.array | None = None) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, entry in zip(self.layers, cache):
            h = layer(h, mask, entry)
        return self.norm(h)


class Model(nn.Module):
    """mlx_lm's view (``register()``): ``model(inputs, cache)`` gives logits."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        if args.model_type != "minicpm5_moe" or args.hidden_act != "silu":
            raise ValueError("Expected a MiniCPM5 MoE checkpoint with SwiGLU.")
        self.args = args
        self.model_type = args.model_type
        self.model = MiniCPM5Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self) -> list[Any]:
        return self.model.layers

    def project_logits(self, h: mx.array) -> mx.array:
        return self.model.embed_tokens.as_linear(h) if self.args.tie_word_embeddings else self.lm_head(h)

    def __call__(self, inputs: mx.array, cache: Any = None, input_embeddings: mx.array | None = None, **_: Any) -> mx.array:
        return self.project_logits(self.model(inputs, cache, input_embeddings)).astype(mx.float32)

    def make_cache(self) -> list[Any]:
        return [KVCache() for _ in self.model.layers]

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """The bf16 repository's experts one by one (mlp.experts.E.X) stacked as switch_mlp.X, as in the MLX one."""

        out = dict(weights)
        for layer in range(self.args.num_hidden_layers):
            p = f"model.layers.{layer}.mlp"
            for name in ("gate_proj", "up_proj", "down_proj"):
                if f"{p}.experts.0.{name}.weight" in out:
                    out[f"{p}.switch_mlp.{name}.weight"] = mx.stack(
                        [out.pop(f"{p}.experts.{e}.{name}.weight") for e in range(self.args.n_routed_experts)])
        return out


class MiniCPM5(MlxLaneModel):
    """The lane engine's model. Prompt chunks: mlx_lm's modules (norms, projections and experts over every stream's
    rows, attention per stream). Decode rows (``history``): ``pli.kernels.minicpm5_moe.v1.rows.RowDecode``, each row
    with a one-token step's bits, so windows of drafted tokens verify in one forward; the head is its row-exact bf16
    kernel (float32 logits). ``PLI_MINICPM5_ROWS=0`` keeps mlx_lm's modules for decoding too (one row a round).

    With a DSpark drafter (``dspark.py``) the engine drafts with it as with DeepSeek-V4's (``speculate`` / ``settle``
    after a round is read): every forward records its rows' taps (the drafter's target layers), the kept rows' taps go
    into the drafter's caches (after the target's, in the stream's cache list), one pass drafts a block."""

    NAME = "minicpm5_moe"

    def __init__(self, model: Model, *, drafter: Any = None, **kw: Any) -> None:
        import os

        self.backbone = model.model
        self.layer_count = len(self.backbone.layers)
        self.rows = None
        self.dspark = None
        self.taps: tuple[int, ...] = tuple(drafter.taps) if drafter is not None else ()
        self._rows: mx.array | None = None             # the last forward's taps [N, len(taps) * D]
        self._last: dict[int, tuple[int, mx.array]] = {}   # stream cache id -> (position, taps) of its last row
        # stream cache id -> (first position, [taps...]) kept back by plain rounds (depth 0): the drafter's caches take
        # them in one batch before the stream's next draft, so a run of plain rounds pays no draft work (04/12/2026)
        self._pending: dict[int, tuple[int, list[mx.array]]] = {}
        self._specs: dict[int, tuple[mx.array, int]] = {}
        if os.environ.get("PLI_MINICPM5_ROWS", "1") == "1":
            from pli.kernels.minicpm5_moe.v1.rows import RowDecode

            self.rows = RowDecode(model)
            self.rows.taps = self.taps
        super().__init__(model, **kw)
        if drafter is not None and self.multi_row_exact:
            self.dspark = drafter
            self.mtp = drafter                       # what the engine reads to draft with a head
            self.drafts = drafter.size
            self.speculate_early = False
            self.plain_guard = True                  # prose lands few drafts: the depth rule may pick plain rounds
            # the drafter's head: the target's, 4-bit (a draft pass reads it for the whole block)
            bits = int(os.environ.get("PLI_MINICPM5_DRAFT_HEAD_BITS", "4"))
            self._draft_head = (nn.QuantizedLinear.from_linear(model.lm_head, group_size=64, bits=bits) if bits
                                else model.lm_head)
            mx.eval(self._draft_head.parameters())
            self.mtp_step_ms = self._time_pass() / drafter.size

    # -- caches --------------------------------------------------------------------------------------------------------
    def make_cache(self) -> list[Any]:
        return self.model.make_cache() + (self.dspark.make_cache() if self.dspark is not None else [])

    def adopt_cache(self, cache: list[Any]) -> list[Any]:
        if self.dspark is not None and len(cache) == self.layer_count:
            cache.extend(self.dspark.make_cache())
        return cache

    def keep_rows(self, cache: list[Any], rows: int, keep: Any) -> None:
        super().keep_rows(cache[:self.layer_count], rows, keep)

    def head(self, hidden: mx.array) -> mx.array:
        if self.rows is None:
            return self.model.project_logits(hidden)
        shape = hidden.shape
        return self.rows.head(hidden.reshape(-1, shape[-1])).reshape(*shape[:-1], -1)

    # -- forward -------------------------------------------------------------------------------------------------------
    def _forward(self, tokens: mx.array, streams: list[tuple[list[Any], int]], history: bool) -> mx.array:
        streams = [(cache[:self.layer_count], rows) for cache, rows in streams]
        if history and self.rows is not None:
            self.rows.tapped = [None] * len(self.taps)
            out = self.rows(tokens, streams)
            tapped = self.rows.tapped
        else:
            bounds = self.bounds(streams)
            tapped = [None] * len(self.taps)
            h = self.backbone.embed_tokens(tokens[None])
            for index, layer in enumerate(self.backbone.layers):
                x = layer.input_layernorm(h)
                outs = []
                for (cache, _), (a, b) in zip(streams, bounds):
                    part = x[:, a:b]
                    outs.append(layer.self_attn(part, create_attention_mask(part, cache[index]), cache[index]))
                h = h + (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                if index in self.taps:
                    tapped[self.taps.index(index)] = h[0]
            out = self.backbone.norm(h)
        if self.taps:
            self._rows = mx.concatenate(tapped, axis=-1)
            for (cache, rows), (a, b) in zip(streams, self.bounds(streams)):
                # the stream's last row: the drafter takes it if the next round's rows start after it (a prompt's end)
                self._last[id(cache[0])] = (int(cache[0].offset) - 1, self._rows[b - 1:b])
        return out

    # -- drafting (DSpark) ---------------------------------------------------------------------------------------------
    PENDING_MAX = 256                                  # rows kept back at most: then absorbed (one batch)

    def _defer(self, cache: list[Any], taps: mx.array, first: int) -> None:
        """A plain round's kept rows (positions first ..), held back until the stream drafts again."""

        key = id(cache[0])
        held = self._fit(cache, first)
        if held is None:
            self._pending[key] = (first, [taps])
        else:
            held[1].append(taps)
        if sum(int(t.shape[0]) for t in self._pending[key][1]) >= self.PENDING_MAX:
            self._flush(cache)

    def _flush(self, cache: list[Any]) -> None:
        """The rows held back for this stream into its drafter caches, in one batch."""

        held = self._pending.pop(id(cache[0]), None)
        if held is not None:
            self._absorb_now(cache, held[1][0] if len(held[1]) == 1 else mx.concatenate(held[1], axis=0), held[0])

    def _absorb(self, cache: list[Any], taps: mx.array, first: int) -> None:
        """Taps of positions first .. into the drafter's caches, after any rows held back by plain rounds."""

        held = self._fit(cache, first)
        if held is not None:
            self._pending[id(cache[0])] = (held[0], held[1] + [taps])
            self._flush(cache)
            return
        self._absorb_now(cache, taps, first)

    def _fit(self, cache: list[Any], first: int) -> Any:
        """The rows held back for this stream, cut to end just before ``first`` (a rollback drops the rows past it);
        held rows that end before ``first`` (a gap) go in now. None when nothing is held any more."""

        key = id(cache[0])
        held = self._pending.get(key)
        if held is None:
            return None
        start, parts = held
        end = start + sum(int(t.shape[0]) for t in parts)
        if end == first:
            return held
        if end < first:                                 # a gap: what is held goes in, the gap rule handles the rest
            self._flush(cache)
            return None
        keep = first - start                            # a rollback: the rows at first and after are gone
        if keep <= 0:
            self._pending.pop(key, None)
            return None
        rows = (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0))[:keep]
        self._pending[key] = (start, [rows])
        return self._pending[key]

    def _absorb_now(self, cache: list[Any], taps: mx.array, first: int) -> None:
        """Taps of positions first .. into the drafter's caches, the stream's saved last row first if it is missing."""

        rings = cache[self.layer_count:]
        have = int(rings[0].offset)
        if have < first:
            saved = self._last.get(id(cache[0]))
            if saved is not None and saved[0] == have and have + 1 == first:
                self.dspark.absorb(saved[1], rings)
        self.dspark.absorb(taps, rings)

    def absorb_draft_context(self, hidden: Any, next_tokens: Any, cache: list[Any], start: int = 0) -> None:
        """A prompt chunk's rows ``start`` .. (as many as ``next_tokens``) into the drafter's caches."""

        count = int(next_tokens.size) if isinstance(next_tokens, mx.array) else len(list(next_tokens))
        total = int(self._rows.shape[0])
        first = int(cache[0].offset) - total + start
        self._absorb(cache, self._rows[start:start + count], first)

    def _drafts(self, rings: list[Any], token: mx.array, sampling: Any, key: int, count: int) -> mx.array:
        from pli.engine.gpu_sampling import sample as gpu_sample

        embed = self.backbone.embed_tokens
        logits = self.dspark.logits(embed, self._draft_head, token, rings)
        return self.dspark.draw(logits, token, count, lambda row, j: gpu_sample(row, sampling, [key + j]))

    def speculate(self, cache: list[Any], tokens: mx.array, position: int, sampling: Any, start: int = 0,
                  last_only: bool = False, rows: Any = None) -> mx.array:
        """Absorb rows ``start`` .. (or ``rows``) of the last forward, then draft a block after the last token."""

        tokens = tokens.reshape(-1).astype(mx.uint32)
        count = int(tokens.shape[0])
        index = mx.array([int(r) for r in rows], dtype=mx.int32) if rows is not None else None
        taps = mx.take(self._rows, index, axis=0) if index is not None else self._rows[start:start + count]
        self._absorb(cache, taps, position)
        rings = cache[self.layer_count:]
        drafts = self._drafts(rings, tokens[-1:], sampling, position + 1 + count, self.dspark.size)
        self._specs[id(rings[0])] = (drafts, count)
        return drafts[:1]

    def settle(self, cache: list[Any], keep: int, first: Any, position: int, sampling: Any, count: int) -> Any:
        rings = cache[self.layer_count:]
        drafts, absorbed = self._specs.pop(id(rings[0]))
        if absorbed > keep:
            for ring in rings:
                ring.trim(absorbed - keep)
        if count <= 0:
            return []
        out = drafts[:count]
        mx.async_eval(out)
        return out

    def unspeculate(self, cache: list[Any]) -> None:
        rings = cache[self.layer_count:]
        spec = self._specs.pop(id(rings[0]), None)
        if spec is not None:
            for ring in rings:
                ring.trim(spec[1])

    def draft_streams(self, caches: list[list[Any]], follows: list[list[int]], rows: list[list[int]],
                      positions: list[int], samplings: list[Any], depths: list[int]) -> list[Any]:
        """Each stream's drafter caches take its kept rows of the shared round, then its own pass drafts ``depths[i]``."""

        out: list[Any] = []
        for cache, follow, kept, key, sampling, depth in zip(caches, follows, rows, positions, samplings, depths):
            first = int(cache[0].offset) - len(kept)
            taps = mx.take(self._rows, mx.array([int(r) for r in kept], dtype=mx.int32), axis=0)
            if depth <= 0 and LAZY_ABSORB:
                self._defer(cache, taps, first)          # no draft this round: absorbed with the next drafting round
                out.append([])
                continue
            self._absorb(cache, taps, first)
            if depth <= 0:
                out.append([])
                continue
            token = mx.array([int(follow[-1])], dtype=mx.uint32)
            out.append(self._drafts(cache[self.layer_count:], token, sampling, key, min(int(depth), self.dspark.size)))
        mx.async_eval(*[d for d in out if isinstance(d, mx.array)])
        return out

    def _time_pass(self) -> float:
        """One draft pass after one absorbed row, in ms (fastest of 5): the depth rule's cost of a block."""

        import time

        rings = self.dspark.make_cache()
        taps = mx.zeros((1, len(self.taps) * int(self.args.hidden_size)), dtype=mx.bfloat16)
        best = float("inf")
        for i in range(6):
            started = time.perf_counter()
            self.dspark.absorb(taps, rings)
            mx.eval(self._drafts(rings, mx.array([3000 + i], dtype=mx.uint32), None, 100 + i, self.dspark.size))
            if i:
                best = min(best, (time.perf_counter() - started) * 1e3)
        return round(best, 3)


def register() -> None:
    """``mlx_lm.load`` reads model_type ``minicpm5_moe`` with this module."""

    sys.modules.setdefault("mlx_lm.models.minicpm5_moe", sys.modules[__name__])


def load(model_dir: Path, *, check: bool = True, drafter: str = "") -> tuple[MiniCPM5, Any]:
    """The lane model and tokenizer; ``drafter``: a DSpark folder (openbmb/MiniCPM5-15B-A2.5B-DSpark), its layers and
    Markov head in 8 bits (``PLI_MINICPM5_DRAFT_BITS``, 0: bf16), the target head it drafts with in 4 bits
    (``PLI_MINICPM5_DRAFT_HEAD_BITS``)."""

    import os

    register()
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(model_dir), tokenizer_config={"trust_remote_code": False})
    head = None
    if drafter:
        from pli.families.minicpm5_moe import dspark

        head = dspark.load(Path(drafter), model.args, bits=int(os.environ.get("PLI_MINICPM5_DRAFT_BITS", "8")))
    lane = MiniCPM5(model, check=check, tokenizer=tokenizer, drafter=head)
    if head is not None:
        state = f"DSpark drafts up to {lane.drafts}, pass {lane.mtp_step_ms * lane.drafts:.1f} ms" if lane.dspark is not None \
            else "DSpark off: windows are not row-exact here"
        print(f"[minicpm5_moe] {state}", flush=True)
    return lane, tokenizer
