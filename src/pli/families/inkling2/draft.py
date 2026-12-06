"""Inkling 2's DFlash2 draft (incoai/Inkling-2-Mini-DFlash2) on PLI's DFlash drafter.

The draft reads four features of each target row (``dflash_config.target_layer_ids`` 5, 23, 41, 48): the partial block
sums entering layer visits 5, 23 and 41 (loop passes counted as visits) and the final-norm output (48 = the number of
visits), what oMLX's ``capture`` gives. The target model has no ``embed_tokens``: the draft is bound to a stand-in that
embeds as the target does (``embed_norm(embed(ids))``, or the bare embedding with ``PLI_INKLING_DRAFT_EMBED=raw``) and
shares the target's ``lm_head``. Its candidates cover the real vocabulary only (``unpadded_vocab_size``).
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx


class _Embed:
    def __init__(self, backbone: Any, normalized: bool) -> None:
        self.backbone, self.normalized = backbone, normalized

    def __call__(self, ids: mx.array) -> mx.array:
        h = self.backbone.embed(ids)
        return self.backbone.embed_norm(h) if self.normalized else h


class TargetTaps:
    """What the draft binds to and reads: embeddings, the head, the last forward's four features."""

    def __init__(self, model: Any, count: int) -> None:
        normalized = os.environ.get("PLI_INKLING_DRAFT_EMBED", "norm") != "raw"
        self.embed_tokens = _Embed(model.model, normalized)
        self.lm_head = model.lm_head
        self._hidden_states: list[Any] = [None] * count     # set: the vendored _patch_model leaves the target alone


def load_drafter(model: Any, path: str, bits: int = 4) -> Any:
    """A ``DFlashDrafter`` over Inkling 2: same fields as PLI's, built without patching target layers."""

    import mlx.nn as nn

    from pli.drafters import dflash_drafter

    vendor = dflash_drafter._vendor()
    path = dflash_drafter.resolve_draft_path(path)
    vendor.snapshot_download = lambda repo_id, **_: path
    drafter = dflash_drafter.DFlashDrafter.__new__(dflash_drafter.DFlashDrafter)
    drafter.path = path
    drafter.model = vendor.load_draft(path)
    if bits:
        nn.quantize(drafter.model, group_size=64, bits=int(bits),
                    class_predicate=lambda _, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
        mx.eval(drafter.model.parameters())
    ids = [int(i) for i in drafter.model.config.target_layer_ids]
    visits = int(model.model.num_visits)
    if ids != sorted(set(ids)) or ids[-1] != visits:
        raise ValueError(f"Inkling 2 draft features must be sorted and end at the final norm ({visits}); got {ids}")
    taps = TargetTaps(model, len(ids))
    drafter.model.bind(taps)
    vendor._patch_model(taps, ids)                          # returns at once: taps has _hidden_states
    drafter.target = taps
    drafter.block_size = int(drafter.model.config.block_size)
    drafter.mask_id = int(drafter.model.config.mask_token_id)
    window = getattr(drafter.model.config, "sliding_window", None)
    drafter.window = int(window) - 1 if window else 0
    drafter._trim = vendor._trim_recent_cache
    # incoai trained the selector with the softcap after the pairwise correction (``selector_softcap_mode``
    # after_correction): softcap(unary + edges). tanh is increasing, so a greedy chain picks the same candidates from
    # unary + edges without any softcap; PLIs selector adds the edges to softcapped logits, so the drafts logits
    # go to it uncapped. Sampled drafts (temperature > 0) see uncapped scores: an approximation.
    import json
    from pathlib import Path

    mode = (json.loads((Path(path) / "config.json").read_text()).get("dflash_config") or {}).get("selector_softcap_mode")
    if mode == "after_correction" and os.environ.get("PLI_INKLING_DRAFT_CAP", "after") == "after":
        drafter.model.config.final_logit_softcapping = None
    vocab = int(model.args.text.unpadded_vocab_size or model.args.text.vocab_size)
    drafter.draft_vocab = ((0, vocab),)
    drafter.pli_bits = int(bits)
    drafter.feature_ids = ids
    print(f"[inkling2] drafter {path} block={drafter.block_size} bits={bits or 16} features={ids} "
          f"embed={'norm' if taps.embed_tokens.normalized else 'raw'} selector_softcap={mode or 'before'}", flush=True)
    return drafter
