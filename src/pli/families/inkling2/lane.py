"""Inkling 2 on the lane engine: oMLX's model (``omlx/model.py``), its caches and its logit tail, one stream a forward.

The model's own forward (``Inkling2TextModel``) runs every layer visit, the loop passes included, over the rows of one
stream; ``head`` is its logit tail (lm_head, final softcap, padded-vocabulary bias).

Verify windows (PLI 7.3): a window of 2 to 16 rows runs with oMLX's row-exact paths armed, and its layer visits keep
their padded conv inputs; ``keep_rows`` drops the rejected rows with oMLX's own rollback (``mtp_partial_rollback``: the
key windows trimmed, the conv states re-cut). The widest window whose rows reproduce one-row steps bit for bit is
measured at load (``exact_width``); until a draft head is attached, streams draft copies of their own context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from pli.families.inkling2.omlx._compat import row_exact

# the text the load-time checks decode (same as LFM2-MoE's: code, then prose)
_CHECK_TEXT = ("def merge(intervals):\n    \"\"\"Merge overlapping intervals and return them sorted.\"\"\"\n"
               "    intervals = sorted(intervals)\n    out = [intervals[0]]\n    for start, end in intervals[1:]:\n"
               "        if start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n"
               "            out.append([start, end])\n    return out\n\nThe river ran high that spring, and the ferry "
               "stopped for the first time anyone could remember.")


class Inkling2:
    lane_family = True
    gpu_tokens = True
    mtp = None
    drafts = 0
    speculate_early = False
    fused_rows = 16                          # oMLX's compiled verify width (_COMPILED_MAX_TOKENS)
    batch_rows = 1
    max_streams = 1
    exact_width = 1
    multi_row_exact = False
    streams_exact = False
    window_costs: dict[int, float] = {}
    shared_costs: dict[int, float] = {}

    draft_reads_hidden = False      # the DFlash head drafts from the captured features, never the last hidden state
    draft_prior = (0.75,) * 7

    def __init__(self, model: Any, *, check: bool = True, tokenizer: Any = None, drafter: Any = None) -> None:
        realize(model)                       # the engine thread can't load lazy arrays
        self.model = model
        self.backbone = model.model
        self.args = model.args
        self._held: list[Any] = []            # caches whose last window keeps its padded conv inputs
        self.head_drafts = None
        self.mtp = drafter
        self.drafts = 0
        self.mtp_step_ms = 0.0
        self._last: dict[int, tuple[Any, int, int, int]] = {}
        self._capture: dict[int, Any] | None = None
        if drafter is not None:
            from pli.families.qwen3_5.dflash_head import DFlashHead

            self.head_drafts = DFlashHead(drafter, int(drafter.block_size) - 1, {}, chains=True)
            self.drafts = int(drafter.block_size) - 1
            self._capture = {i: None for i in drafter.feature_ids}
            # no node calibration for this draft yet: the engine sizes its chains from per-depth acceptance and the
            # measured round times (as for DFlash v1), not from per-node chances
            self.draft_probabilities = None
        self.exact_width, self.window_costs = 1, {}
        if check and getattr(model, "_omlx_mtp_row_exact_verify", False):
            self.exact_width, self.window_costs = self.check_windows(tokenizer)
            timing = ", ".join(f"{w}: {ms:.1f}" for w, ms in sorted(self.window_costs.items()))
            print(f"[inkling2] windows of up to {self.exact_width} rows reproduce one-row steps here (ms by rows "
                  f"{timing})", flush=True)
        elif check:
            print("[inkling2] some projections are not quantized: one row a round", flush=True)
        self.multi_row_exact = self.exact_width >= 2

    @property
    def layers(self) -> list[Any]:
        return self.backbone.layers

    def make_cache(self) -> list[Any]:
        cache = self.model.make_cache()
        return cache + [self.head_drafts.slot()] if self.head_drafts is not None else cache

    def _own(self, cache: list[Any]) -> list[Any]:
        """The model's entries: the draft slot, when there is one, is the last."""

        return cache[:-1] if self.head_drafts is not None else cache

    def adopt_cache(self, cache: list[Any]) -> list[Any]:
        own = self.model.restore_cache(self._own(cache))
        return own + [cache[-1]] if self.head_drafts is not None else own

    def _position(self, cache: list[Any]) -> int:
        for kv, _ in self.backbone.visit_caches(self._own(cache)):
            if kv is not None:
                return int(kv.offset)
        return 0

    def _run(self, tokens: mx.array, cache: list[Any]) -> mx.array:
        """The forward over one stream's rows; with a draft, the four features it reads, for ``taps``."""

        if self._capture is None:
            # oMLX 158bfe29: Inkling2TextModel(inputs, cache, input_embeddings, capture), no defaults any more
            return self.backbone(tokens[None], self._own(cache), None, {})
        position = self._position(cache)
        capture = dict.fromkeys(self._capture)
        out = self.backbone(tokens[None], self._own(cache), None, capture)
        states = self.mtp.target._hidden_states
        for i, fid in enumerate(self.mtp.feature_ids):
            states[i] = capture[fid]
        self._last = {id(cache): (None, int(tokens.shape[0]), position, 0)}
        return out

    def prefill(self, inputs: Any, cache: list[Any]) -> mx.array:
        return self._run(self._tokens(inputs), cache)

    def hidden(self, inputs: Any, cache: list[Any], parents: Any = None) -> mx.array:
        if parents is not None and list(parents) != list(range(-1, len(list(parents)) - 1)):
            raise NotImplementedError("Inkling 2 verifies draft chains, not trees")
        tokens = self._tokens(inputs)
        if int(tokens.shape[0]) == 1:
            return self._run(tokens, cache)
        with row_exact():
            out = self._run(tokens, cache)
        self._held.append(cache)
        return out

    def hidden_rows(self, windows: list[Any], caches_: list[list[Any]], parents: Any = None) -> mx.array:
        if len(windows) != 1:
            raise NotImplementedError("Inkling 2 runs one stream a forward here")
        return self.hidden(windows[0], caches_[0])

    def head(self, hidden: mx.array) -> mx.array:
        return self.model.logits_from_hidden(hidden)

    def __call__(self, inputs: Any, cache: list[Any]) -> mx.array:
        return self.head(self.hidden(inputs, cache))

    def keep_rows(self, cache: list[Any], rows: int, keep: Any) -> None:
        """After an R-row call: the caches keep its first ``keep`` rows (at least one)."""

        if not isinstance(keep, int):
            path = [int(r) for r in keep]
            if path != list(range(len(path))):
                raise NotImplementedError("Inkling 2 keeps a prefix of a window's rows")
            keep = len(path)
        rows, keep = int(rows), int(keep)
        if keep >= rows:
            return
        if keep < 1 or rows > self.fused_rows:
            raise NotImplementedError("Inkling 2 rolls a window of at most 16 rows back to at least one row")
        if not self.model.mtp_partial_rollback(self._own(cache), keep - 1, rows - 1):
            raise RuntimeError("Inkling 2: the window's conv inputs are gone, no rollback")

    def keep_rows_streams(self, caches_: list[list[Any]], lengths: Any, keeps: Any) -> None:
        for cache, rows, keep in zip(caches_, lengths, keeps):
            self.keep_rows(cache, rows, keep)

    def release_rounds(self) -> None:
        """Drop the padded conv inputs of the last windows: no live stream will roll them back."""

        for cache in self._held:
            try:
                for _, conv in self.backbone.visit_caches(self._own(cache)):
                    conv._omlx_verify_xp = None
            except ValueError:
                pass
        self._held.clear()

    # -- the draft head (DFlash2), as Qwen3.8's family drives it ----------------------------------------------------
    def absorb_draft_context(self, hidden: Any, next_tokens: Any, cache: list[Any], start: int = 0) -> None:
        _, _, position, first = self._last[id(cache)]
        self.head_drafts.absorb(cache, position + start, int(hidden.shape[1]), first + start)

    def speculate(self, cache: list[Any], tokens: Any, position: int, sampling: Any, start: int = 0,
                  last_only: bool = False, rows: Any = None) -> Any:
        follow = self._tokens(tokens).tolist()
        kept = list(rows) if rows is not None else list(range(start, start + len(follow)))
        self.head_drafts.read(cache, kept, [int(t) for t in follow], sampling)
        return mx.array([0], dtype=mx.uint32)

    def settle(self, cache: list[Any], keep: int, first: Any, position: int, sampling: Any, count: int) -> Any:
        return self.head_drafts.tree(cache, position, sampling, count) if count > 0 else []

    def unspeculate(self, cache: list[Any]) -> None:
        pass

    def draft_streams(self, caches: Any, follows: Any, rows: Any, positions: Any, samplings: Any, depths: Any) -> list[Any]:
        return self.head_drafts.draft_streams(caches, follows, rows, positions, samplings, depths)

    def draft_probabilities(self, cache: list[Any]) -> list[float] | None:
        return self.head_drafts.probabilities(cache) if self.head_drafts is not None else None

    # -- load-time check ---------------------------------------------------------------------------------------------
    def _check_tokens(self, tokenizer: Any, count: int) -> list[int]:
        ids: list[int] = []
        if tokenizer is not None:
            try:
                ids = [int(t) for t in tokenizer.encode(_CHECK_TEXT)]
            except Exception:  # noqa: BLE001 - fall back to fixed ids
                ids = []
        if len(ids) < count:
            vocab = int(self.args.text.unpadded_vocab_size or self.args.text.vocab_size)
            ids = [((37 * i + 11) % 50_000 + 1000) % vocab for i in range(count)]
        return ids[:count]

    def check_windows(self, tokenizer: Any = None) -> tuple[int, dict[int, float]]:
        """The widest window whose rows all get one-row steps' logits bit for bit, a rollback included, and each
        width's forward ms."""

        import time

        from pli.engine.family_common import cache_arrays
        from pli.engine.lane_engine import LaneEngine

        copy = LaneEngine.copy_single_cache
        widest = self.fused_rows
        ids = self._check_tokens(tokenizer, 48 + widest + 1)
        prompt, window = ids[:48], ids[48:48 + widest]
        base = self.make_cache()
        mx.eval(self.prefill(mx.array([prompt], dtype=mx.uint32), base), *cache_arrays(self._own(base)))
        one = copy(base)
        serial = []
        for token in window:
            logits = self.head(self.hidden(mx.array([[token]], dtype=mx.uint32), one))
            mx.eval(logits)
            serial.append(logits[0, -1])
        exact = 1
        for width in range(2, widest + 1):
            logits = self.head(self.hidden(mx.array([window[:width]], dtype=mx.uint32), copy(base)))
            mx.eval(logits)
            if not all(bool(mx.array_equal(logits[0, i], serial[i]).item()) for i in range(width)):
                break
            exact = width
        if exact >= 2:                         # a rollback: keep 1 row of a window, then the second token alone
            cache = copy(base)
            mx.eval(self.hidden(mx.array([window[:exact]], dtype=mx.uint32), cache))
            self.keep_rows(cache, exact, 1)
            logits = self.head(self.hidden(mx.array([[window[1]]], dtype=mx.uint32), cache))
            mx.eval(logits)
            if not bool(mx.array_equal(logits[0, -1], serial[1]).item()):
                print("[inkling2] a rolled-back window does not reproduce the next one-row step: one row a round",
                      flush=True)
                exact = 1
        self.release_rounds()
        costs: dict[int, float] = {}
        for width in range(1, exact + 1):
            best = float("inf")
            for _ in range(3):
                cache = copy(base)
                mx.eval(*cache_arrays(self._own(cache)))
                started = time.perf_counter()
                mx.eval(self.head(self.hidden(mx.array([window[:width]], dtype=mx.uint32), cache)))
                best = min(best, (time.perf_counter() - started) * 1e3)
            costs[width] = round(best, 3)
        self.release_rounds()
        return exact, costs

    @staticmethod
    def _tokens(inputs: Any) -> mx.array:
        if isinstance(inputs, mx.array):
            return inputs.reshape(-1).astype(mx.uint32)
        return mx.array([int(t) for t in inputs], dtype=mx.uint32).reshape(-1)


def realize(model: Any) -> None:
    """Evaluate on the loading thread every array the model holds: its parameters and the private ones mlx's
    ``parameters()`` leaves out (oMLX's ``_vocab_bias``, built lazily in ``__init__``). An array still lazy when the
    engine thread reads it asks for the loading thread's GPU stream, which that thread does not have."""

    arrays = [model.parameters()]
    for module in model.modules():
        for value in vars(module).values():
            if isinstance(value, mx.array):
                arrays.append(value)
    mx.eval(arrays)


def load(model_dir: Path, *, check: bool = True, drafter: str = "", drafter_bits: int = 4) -> tuple[Inkling2, Any]:
    from mlx_lm import load as mlx_load

    from pli.families.inkling2.omlx import register

    register()
    model, tokenizer = mlx_load(str(model_dir))
    import os
    if os.environ.get("PLI_EXPERT_STATS"):                # PLI 7.6: which experts the traffic uses (experts_stats.py)
        from pli.families.inkling2 import experts_stats
        experts_stats.installer(model, os.environ["PLI_EXPERT_STATS"])
    loaded = None
    if drafter:
        from pli.families.inkling2.draft import load_drafter

        loaded = load_drafter(model, drafter, drafter_bits)
    return Inkling2(model, check=check, tokenizer=tokenizer, drafter=loaded), tokenizer
