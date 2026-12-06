"""Qwen4's DFlash2 draft (RadixArk/Qwen4-35B-A3B-Dflash2) on PLI's DFlash drafter, through Inkling's head protocol.

The draft reads five features of each target row (``dflash_config.target_layer_ids`` 19, 23, 27, 31, 35). Qwen4 carries
four residual streams (hyper-connections), so "the output of layer N" is not one vector: the feature the draft was
trained on is the next layer's attention input, the mix ``layers[N + 1].attn_hyper_connection`` makes of layer N's
streams (pli72, 04/12/2026, offline greedy acceptance on four prompts: 4.53 with that mix, 2.2 to 3.3 with the mean,
the sum, stream 0, the final mixer or index N - 1; RadixArk reports 4.66 greedy). The three forward paths (fused decode,
prompt chunks, plain MLX) write that mix into the taps when the layer carries a ``draft_tap``.
The draft has no ``embed_tokens``: it embeds with the target's table (no stream tiling) and shares its ``lm_head``.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from pli.families.qwen4_exp.runtime import FlashNext


class TargetTaps:
    """What the draft binds to and reads: the target's embeddings and head, the last forward's five features."""

    def __init__(self, model: Any, count: int) -> None:
        self.embed_tokens = model.model.embed_tokens
        self.lm_head = model.lm_head
        self._hidden_states: list[Any] = [None] * count     # set: the vendored _patch_model leaves the target alone


def load_drafter(model: Any, path: str, bits: int = 4) -> Any:
    """A ``DFlashDrafter`` over Qwen4 (``model``: the ``Qwen4Exp`` backbone), built without patching target layers."""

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
    layers = len(model.layers)
    if ids != sorted(set(ids)) or ids[-1] + 1 >= layers:
        raise ValueError(f"Qwen4 draft features must be sorted layers below {layers - 1}; got {ids}")
    taps = TargetTaps(model, len(ids))
    drafter.model.bind(taps)
    vendor._patch_model(taps, ids)                          # returns at once: taps has _hidden_states
    drafter.target = taps
    drafter.block_size = int(drafter.model.config.block_size)
    drafter.mask_id = int(drafter.model.config.mask_token_id)
    window = getattr(drafter.model.config, "sliding_window", None)
    drafter.window = int(window) - 1 if window else 0
    drafter._trim = vendor._trim_recent_cache
    # the class's reduced head (ids 0-98303 and 248032-248319, as for Qwen3.8): 98.9 % of the ids the MTP head drafts
    # (draft_vocab.txt), 40 % of the head's rows
    from pli.kernels.qwen.dense.v1 import row_matmul

    if row_matmul.route_drafter(drafter.model):             # the draft's blocks through a cheap multi-row matmul
        for rows in (2, row_matmul.WINDOW_ROWS):             # the draft-vocabulary head's shapes compiled now
            mx.eval(drafter.candidate_logits(mx.zeros((1, rows, int(drafter.model.config.hidden_size)),
                                                      dtype=mx.bfloat16))[0])
    drafter.pli_bits = int(bits)
    drafter.feature_ids = [i + 1 for i in ids]              # the layers whose attention input is read
    print(f"[flash-next] DFlash2 draft {path} block={drafter.block_size} bits={bits or 16} features={ids} "
          f"(attention inputs of layers {drafter.feature_ids})", flush=True)
    return drafter


class FlashNextDFlash(FlashNext):
    """Flash Next whose drafts come from a DFlash2 draft instead of the checkpoint's MTP layer."""

    speculate_early = False
    prepare_settle = None
    draft_reads_hidden = False      # the DFlash head drafts from the captured features, never the last hidden state
    draft_prior = (0.75,) * 7
    plain_guard = True              # drafts cost about 4 ms a round here: plain rounds compete where they land little

    def __init__(self, model: Any, drafter: Any) -> None:
        super().__init__(model, None, drafts=0)
        self.head_drafts = None
        self._last: dict[int, tuple[Any, int, int, int]] = {}
        if not self.multi_row_exact:
            print("[flash-next] no exact multi-row forward here: the DFlash2 draft is not used", flush=True)
            return
        import os

        from pli.families.qwen3_5 import dflash_head
        from pli.families.qwen3_5.dflash_head import DFlashHead

        if "PLI_GPU_CHAIN" not in os.environ:             # greedy chains drawn on the GPU (no CPU round trip):
            dflash_head._GPU_CHAIN = True                   # 89.6 -> 101 j/s on code (c3po, 04/12/2026)

        self.head_drafts = DFlashHead(drafter, int(drafter.block_size) - 1, {}, chains=True)
        self.mtp = drafter
        # each verified row costs about 40 % of a one-row step on this MoE (c3po, 04/12/2026: 12.2 ms a step, +4.8 ms a
        # row): PLI_FLASH_DFLASH_DRAFTS caps the chain, 4 by default (code at T 0.7: 94 j/s with 4, 88 with 3; greedy code with 7: 87)
        cap = int(os.environ.get("PLI_FLASH_DFLASH_DRAFTS", "0") or 0) or 4
        self.drafts = max(0, min(cap, int(drafter.block_size) - 1, int(self.exact_width) - 1))
        # no node calibration for this draft yet: chains sized from per-depth acceptance and measured round times
        self.draft_probabilities = None
        states = drafter.target._hidden_states
        for slot, index in enumerate(drafter.feature_ids):
            model.layers[index].__dict__["draft_tap"] = (states, slot)

    def make_cache(self) -> list[Any]:
        cache = self.model.make_cache()
        return cache + [self.head_drafts.slot()] if self.head_drafts is not None else cache

    def adopt_cache(self, cache: list[Any]) -> list[Any]:
        """A stored or copied cache gets a new draft slot (slots are left out of snapshots)."""

        if self.head_drafts is not None and len(cache) == self.layer_count:
            cache.append(self.head_drafts.slot())
        return cache

    def _position(self, cache: list[Any]) -> int:
        for c in cache[: self.layer_count]:
            if type(c).__name__ == "AttentionCache":
                return int(c.offset)
        return 0

    def _note(self, out: mx.array, cache: list[Any], position: int) -> mx.array:
        self._last[id(cache)] = (None, int(out.shape[1]), position, 0)
        return out

    def hidden(self, inputs: Any, cache: list[Any]) -> mx.array:
        position = self._position(cache)
        return self._note(super().hidden(inputs, cache), cache, position)

    def hidden_pass(self, inputs: Any, cache: list[Any], sizes: Any) -> mx.array:
        position = self._position(cache)
        return self._note(super().hidden_pass(inputs, cache, sizes), cache, position)

    # -- the draft head (DFlash2), as Inkling 2 drives it ----------------------------------------------------------
    def absorb_draft_context(self, hidden: Any, next_tokens: Any, cache: list[Any], start: int = 0) -> None:
        if self.head_drafts is None:
            return
        _, _, position, first = self._last[id(cache)]
        self.head_drafts.absorb(cache, position + start, int(hidden.shape[1]), first + start)

    def speculate(self, cache: list[Any], tokens: Any, position: int, sampling: Any, start: int = 0,
                  last_only: bool = False, rows: Any = None) -> Any:
        follow = [int(t) for t in (tokens.reshape(-1).tolist() if isinstance(tokens, mx.array) else tokens)]
        kept = list(rows) if rows is not None else list(range(start, start + len(follow)))
        self.head_drafts.read(cache, kept, follow, sampling)
        return mx.array([0], dtype=mx.uint32)

    def settle(self, cache: list[Any], keep: int, first: Any, position: int, sampling: Any, count: int) -> Any:
        return self.head_drafts.tree(cache, position, sampling, count) if count > 0 else []

    def unspeculate(self, cache: list[Any]) -> None:
        pass

    def draft_streams(self, caches: Any, follows: Any, rows: Any, positions: Any, samplings: Any, depths: Any
                      ) -> list[Any]:
        return self.head_drafts.draft_streams(caches, follows, rows, positions, samplings, depths)
