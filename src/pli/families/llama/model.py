"""Llama on the lane engine: mlx_lm's attention and MLP modules, each stream's attention on its own KV cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask

from pli.families.mlx_lane import MlxLaneModel


class Llama(MlxLaneModel):
    """mlx_lm's ``llama`` model. Norms, projections and MLPs see every stream's rows; attention runs per stream."""

    NAME = "llama"

    def __init__(self, model: Any, **kw: Any) -> None:
        self.backbone = model.model
        self.tied = bool(getattr(model.args, "tie_word_embeddings", True)) or not hasattr(model, "lm_head")
        super().__init__(model, **kw)

    def make_cache(self) -> list[Any]:
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(self.model)

    def head(self, hidden: mx.array) -> mx.array:
        return self.backbone.embed_tokens.as_linear(hidden) if self.tied else self.model.lm_head(hidden)

    def _forward(self, tokens: mx.array, streams: list[tuple[list[Any], int]], history: bool) -> mx.array:
        bounds = self.bounds(streams)
        h = self.backbone.embed_tokens(tokens[None])
        for index, layer in enumerate(self.backbone.layers):
            x = layer.input_layernorm(h)
            outs = []
            for (cache, _), (a, b) in zip(streams, bounds):
                part = x[:, a:b]
                outs.append(layer.self_attn(part, create_attention_mask(part, cache[index]), cache[index]))
            h = h + (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.backbone.norm(h)


def load(model_dir: Path, *, check: bool = True) -> tuple[Llama, Any]:
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(model_dir))
    return Llama(model, check=check, tokenizer=tokenizer), tokenizer
