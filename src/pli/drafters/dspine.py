"""PLI 7.6.9 (Nicolas 29/11 10 h 51 : Télégraphe pour Olala ; 11 h : « mesurer l'acceptation d'abord ») : DSpine in MLX.

DSpine (maurienne-ai, Apache-2.0; reference: github.com/nbald/vllm, branch opinel,
vllm/model_executor/models/qwen3_dspine.py and v1/worker/gpu/spec_decode/dflash2/speculator.py) is a DFlash drafter:
a few Qwen3 layers draft a whole block in one pass, from hidden states of the target. Beyond DFlash:
- after each layer, an adjacent causal injection writes into position t a message carried by position t - 1
  (position 1 receives the code of the anchor token, position 0 keeps its state);
- the candidates are the draft head's top k tokens at each position; their transitions (candidate of t - 1 to
  candidate of t) are scored by an exact float32 rewrite of the last write, on a learned codebook; the draft is the
  greedy path through these scores (DFlash2's walk at temperature 0).

The base (layers, K/V context taken from fc(target states), sliding window, cache) is z-lab's DFlash already in PLI
(drafters/vendor/z_lab_dflash/model_mlx.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from pli.drafters.vendor.z_lab_dflash.model_mlx import DFlashConfig, DFlashDraftModel

_TINY = 1.1754943508222875e-38           # torch.finfo(torch.float32).tiny


def _rms(x: mx.array) -> mx.array:
    return mx.sqrt(mx.maximum(mx.mean(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True), _TINY))


class Injection(nn.Module):
    """AdjacentCausalInjection (qwen3_dspine.py:35-160)."""

    def __init__(self, hidden: int, transfer: int, message: int, layers: int, block: int, eps: float):
        super().__init__()
        self.transfer_dim, self.block_size, self.eps = transfer, block, eps
        self.readouts = [nn.Linear(hidden, transfer, bias=False) for _ in range(layers)]
        self.writes = [nn.Linear(message, hidden, bias=False) for _ in range(layers)]
        self.message = nn.Linear(transfer, message, bias=False)
        self.receiver_gate = nn.Linear(transfer, message, bias=False)
        self.predecessor_gate = nn.Linear(transfer, message, bias=False)
        self.gate_bias = mx.zeros((message,))

    def project(self, i: int, h: mx.array) -> mx.array:
        normalized = h.astype(mx.float32) / (_rms(h) + self.eps)
        p = self.readouts[i](normalized.astype(h.dtype)).astype(mx.float32)
        f = math.sqrt(self.transfer_dim) * p / (mx.linalg.norm(p, axis=-1, keepdims=True) + self.eps)
        return f.astype(h.dtype)

    def token_features(self, codebook: mx.array, ids: mx.array) -> mx.array:
        return (codebook[ids].astype(mx.float32) * math.sqrt(self.transfer_dim)).astype(codebook.dtype)

    def write(self, i, receiver_states, receiver_features, predecessor_features, refine: bool = False):
        def lin(layer, f):
            if refine:
                return f @ layer.weight.astype(mx.float32).T
            return layer(f).astype(mx.float32)

        gate = mx.sigmoid(self.receiver_gate(receiver_features).astype(mx.float32)
                          + lin(self.predecessor_gate, predecessor_features) + self.gate_bias.astype(mx.float32))
        gated = gate * lin(self.message, predecessor_features)
        if not refine:
            gated = gated.astype(receiver_states.dtype)
        update = lin(self.writes[i], gated)
        out = receiver_states.astype(mx.float32) + _rms(receiver_states) * update
        return out if refine else out.astype(receiver_states.dtype)

    def __call__(self, i: int, pre: mx.array, anchor_features: mx.array) -> mx.array:
        """pre: [1, L, H] for one block (L <= block_size), anchor first."""
        L = pre.shape[1]
        f = self.project(i, pre)
        pos = mx.arange(L)[None, :, None]
        rolled = mx.concatenate([f[:, :1], f[:, :-1]], axis=1)
        pred = mx.where(pos == 1, anchor_features[:, None, :], rolled)
        written = self.write(i, pre, f, pred)
        return mx.where(pos == 0, pre, written)


class DSpine(DFlashDraftModel):
    def __init__(self, config: DFlashConfig, dcfg: dict, hidden: int):
        super().__init__(config)
        self.top_k = int(dcfg["transition_top_k"])
        self.injection = Injection(hidden, int(dcfg["transfer_dim"]), int(dcfg["message_dim"]), config.num_hidden_layers,
                                   config.block_size, float(dcfg.get("transfer_space_eps", 1e-6)))
        self.transfer_codebook = mx.zeros((config.vocab_size, int(dcfg["transfer_dim"])))
        self.head = nn.Linear(hidden, config.vocab_size, bias=False)
        self.mask_embedding: mx.array | None = None
        self.normalize_embeddings = False

    def embed(self, ids: mx.array) -> mx.array:
        e = self.embed_tokens(ids)
        if self.normalize_embeddings:            # Olala's table is used unit-norm by the target (nGPT)
            e = e.astype(mx.float32) / mx.maximum(mx.linalg.norm(e.astype(mx.float32), axis=-1, keepdims=True), 1e-12)
        e = e.astype(mx.bfloat16)
        if self.mask_embedding is not None:
            e = mx.where((ids == self.config.mask_token_id)[..., None], self.mask_embedding.astype(e.dtype), e)
        return e

    def block(self, anchor: int, target_hidden: mx.array, cache: list[Any], width: int) -> tuple[mx.array, mx.array]:
        """One draft forward: [anchor, mask * (width - 1)] over the new context rows ``target_hidden`` [1, S, n*H].
        Returns (final normed hidden, last layer's pre-injection states), rows 1..width-1."""
        ids = mx.array([[anchor] + [self.config.mask_token_id] * (width - 1)], dtype=mx.int32)
        h = self.embed(ids)
        h_ctx = self.hidden_norm(self.fc(target_hidden.astype(self.fc.weight.dtype)))
        anchor_f = self.injection.token_features(self.transfer_codebook, ids[:, 0])
        pre = h
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            pre = layer(h, h_ctx, self.rope, c)
            h = self.injection(i, pre, anchor_f)
        return self.norm(h)[:, 1:], pre[:, 1:]

    def transitions(self, hidden: mx.array, pre: mx.array, anchor: int) -> tuple[mx.array, mx.array]:
        """Candidates [K, k] and transition scores [K, k, k] (qwen3_dspine.py _score_transitions)."""
        logits = self.head(hidden[0]).astype(mx.float32)                     # [K, V]
        cand = mx.argpartition(-logits, self.top_k - 1, axis=-1)[:, : self.top_k]
        order = mx.argsort(-mx.take_along_axis(logits, cand, axis=-1), axis=-1)
        cand = mx.take_along_axis(cand, order, axis=-1)                       # [K, k], best first
        K = cand.shape[0]
        pred_ids = mx.concatenate([mx.full((1, self.top_k), anchor, dtype=cand.dtype), cand[:-1]], axis=0)
        last = len(self.layers) - 1
        p = pre[0]                                                            # [K, H]
        rf = self.injection.project(last, p)
        exact = self.transfer_codebook[pred_ids].astype(mx.float32) * math.sqrt(self.injection.transfer_dim)
        refined = self.injection.write(last, p[:, None, :], rf[:, None, :], exact, refine=True)  # [K, k, H]
        normed = refined * mx.rsqrt(mx.mean(mx.square(refined), axis=-1, keepdims=True) + self.norm.eps) \
            * self.norm.weight.astype(mx.float32)
        succ = self.head.weight[cand].astype(mx.float32)                     # [K, k, H]
        scores = mx.einsum("nkh,njh->nkj", normed, succ)
        return cand, scores

    def propose(self, anchor: int, target_hidden: mx.array, cache: list[Any], k: int) -> list[int]:
        hidden, pre = self.block(anchor, target_hidden, cache, k + 1)
        cand, scores = self.transitions(hidden, pre, anchor)
        mx.eval(cand, scores)
        prev, out = 0, []
        for s in range(k):
            j = int(mx.argmax(scores[s, prev]).item())
            out.append(int(cand[s, j].item()))
            prev = j
        return out


def load(path: str | Path, target_backbone: Any, normalize_embeddings: bool = False) -> DSpine:
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    d = cfg["dflash_config"]
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling")
    if rope and rope.get("rope_type") == "default":
        rope = None
    config = DFlashConfig(
        hidden_size=cfg["hidden_size"], num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"], num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"], intermediate_size=cfg["intermediate_size"], vocab_size=cfg["vocab_size"],
        rms_norm_eps=cfg["rms_norm_eps"], rope_theta=cfg.get("rope_theta", 1e6),
        max_position_embeddings=cfg["max_position_embeddings"], block_size=int(d["block_size"]),
        target_layer_ids=tuple(d["target_layer_ids"]), num_target_layers=cfg["num_target_layers"],
        mask_token_id=d["mask_token_id"], rope_scaling=rope, layer_types=tuple(cfg["layer_types"]),
        sliding_window=cfg.get("sliding_window"), is_causal=bool(d.get("causal", True)))
    m = DSpine(config, d, cfg["hidden_size"])
    w = {k: v for f in sorted(path.glob("model-*.safetensors")) for k, v in mx.load(str(f)).items()}
    w["head.weight"] = w.pop("lm_head.weight")
    m.load_weights(list(w.items()))
    me = path / "mask_embedding.safetensors"
    if me.exists():
        m.mask_embedding = mx.load(str(me))["mask_embedding"]
    m.embed_tokens = target_backbone.embedding
    m.normalize_embeddings = normalize_embeddings
    mx.eval(m.parameters())
    return m
