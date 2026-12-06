"""LFM2-MoE on the lane engine: mlx_lm's own modules, run over each stream's rows with a rollback-able convolution state."""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask

from pli.families.lfm2_moe import cache as caches

# the text the load-time checks decode (real tokens route to experts as decoding does, so the costs are realistic)
_CHECK_TEXT = ("def merge(intervals):\n    \"\"\"Merge overlapping intervals and return them sorted.\"\"\"\n"
               "    intervals = sorted(intervals)\n    out = [intervals[0]]\n    for start, end in intervals[1:]:\n"
               "        if start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n"
               "            out.append([start, end])\n    return out\n\nThe river ran high that spring, and the ferry "
               "stopped for the first time anyone could remember.")


class Lfm2Moe:
    """mlx_lm's ``lfm2_moe`` model with the backbone and the tied head apart.

    Attention, MLP and MoE blocks are mlx_lm's modules, called on the same shapes as its own forward, so a prompt chunk
    gives mlx_lm's bits. The short-convolution layers run here (same operations as ``ShortConv``) to keep the inputs of
    a window and roll back to any of its rows. Several streams share one forward: every projection, norm and expert
    call sees all their rows, attention and convolution run on each stream's own state.
    """

    lane_family = True
    # ``hidden`` takes an unread GPU token: one-token rounds run one step ahead
    gpu_tokens = True
    # no draft head: streams draft copies of their own context only
    mtp = None
    drafts = 0
    speculate_early = False
    # the widest verify window checked at load
    fused_rows = 16
    # a shared forward's rows and streams (``hidden_rows``)
    batch_rows = 64
    max_streams = 16

    def __init__(self, model: Any, *, check: bool = True, tokenizer: Any = None) -> None:
        realize(model)
        # MLX 0.32.5 tiles 4 to 16 rows (qmv_mma): each window row keeps its one-row bits only through mlx_rows
        from pli.kernels import mlx_rows

        mlx_rows.exact_rows(model)
        self.model = model
        self.backbone = model.model
        self.args = model.args
        self.conv_keep = int(model.args.conv_L_cache) - 1
        self._held: weakref.WeakSet = weakref.WeakSet()      # convolution states holding a window's rollback rows
        self.exact_width, self.window_costs = (1, {})
        self.shared_costs: dict[int, float] = {}
        self.streams_exact = True
        if check:
            self.exact_width, self.window_costs = self.check_windows(tokenizer)
        self.multi_row_exact = self.exact_width >= 2
        if check and self.multi_row_exact and not self.check_streams(tokenizer):
            self.max_streams = 1
            self.streams_exact = False
            print("[lfm2_moe] a forward over several streams' rows does not reproduce each stream's own call here: "
                  "one stream a forward", flush=True)
        if check and self.multi_row_exact and self.max_streams > 1:
            self.shared_costs = self.time_shared_rows(tokenizer)
        if check:
            timing = ", ".join(f"{w}: {ms:.1f}" for w, ms in sorted(self.window_costs.items()))
            shared = ", ".join(f"{w}: {ms:.1f}" for w, ms in sorted(self.shared_costs.items()))
            print(f"[lfm2_moe] windows of up to {self.exact_width} rows reproduce one-row steps here (ms by rows "
                  f"{timing}; shared forwards {shared or 'none'})", flush=True)

    # -- the engine's model interface --------------------------------------------------------------------------------
    @property
    def layers(self) -> list[Any]:
        return self.backbone.layers

    def make_cache(self) -> list[Any]:
        return caches.make_cache(self.backbone)

    def adopt_cache(self, cache: list[Any]) -> list[Any]:
        return caches.adopt(cache)

    def prefill(self, inputs: Any, cache: list[Any]) -> mx.array:
        """A prompt chunk [1, L] into the caches; no rollback rows are kept."""

        tokens = self._tokens(inputs)
        return self._forward(tokens, [(cache, int(tokens.shape[0]))], history=False)

    def hidden(self, inputs: Any, cache: list[Any], parents: Any = None) -> mx.array:
        """Hidden rows [1, R, D] of R consecutive tokens (an array, or an unread GPU token), advancing the caches."""

        self._chain_only(parents)
        tokens = self._tokens(inputs)
        rows = int(tokens.shape[0])
        return self._forward(tokens, [(cache, rows)], history=True)     # a one-row window may roll back to 0 rows

    def hidden_rows(self, windows: list[Any], caches_: list[list[Any]], parents: Any = None) -> mx.array:
        """Every stream's window in one forward [1, N, D], stream i's rows advancing only ``caches_[i]``."""

        for rows in parents or ():
            self._chain_only(rows)
        parts = [self._tokens(w) for w in windows]
        tokens = mx.concatenate(parts) if len(parts) > 1 else parts[0]
        streams = [(c, int(p.shape[0])) for c, p in zip(caches_, parts)]
        return self._forward(tokens, streams, history=True)

    def head(self, hidden: mx.array) -> mx.array:
        return self.backbone.embed_tokens.as_linear(hidden)

    def __call__(self, inputs: Any, cache: list[Any]) -> mx.array:
        return self.head(self.hidden(inputs, cache))

    def keep_rows(self, cache: list[Any], rows: int, keep: Any) -> None:
        """After an R-row call: the caches keep its first ``keep`` rows (a count, or a chain's path)."""

        rows, keep = int(rows), self._kept(keep)
        if keep >= rows:
            return
        for item in cache:
            if isinstance(item, caches.ConvStateCache):
                item.rollback(rows, keep)
            else:
                item.trim(rows - keep)

    def keep_rows_streams(self, caches_: list[list[Any]], lengths: Any, keeps: Any) -> None:
        for cache, rows, keep in zip(caches_, lengths, keeps):
            self.keep_rows(cache, rows, keep)

    def release_rounds(self) -> None:
        """Drop the rollback rows of the last windows: no live stream will roll them back."""

        for item in list(self._held):
            item.drop_history()
        self._held.clear()

    # -- the forward ---------------------------------------------------------------------------------------------------
    def _forward(self, tokens: mx.array, streams: list[tuple[list[Any], int]], history: bool) -> mx.array:
        """``tokens`` [N] (the streams' windows in order) through every layer: hidden rows [1, N, D]."""

        bounds, at = [], 0
        for _, rows in streams:
            bounds.append((at, at + rows))
            at += rows
        h = self.backbone.embed_tokens(tokens[None])
        for index, layer in enumerate(self.backbone.layers):
            x = layer.operator_norm(h)
            if layer.is_attention_layer:
                outs = []
                for (cache, _), (a, b) in zip(streams, bounds):
                    part = x[:, a:b]
                    outs.append(layer.self_attn(part, mask=create_attention_mask(part, cache[index]), cache=cache[index]))
                r = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
            else:
                r = self._short_conv(layer.conv, x, [(c[index], ab) for (c, _), ab in zip(streams, bounds)], history)
            h = h + r
            h = h + layer.feed_forward(layer.ffn_norm(h))
        return self.backbone.embedding_norm(h)

    def _short_conv(self, conv: Any, x: mx.array, parts: list[tuple[Any, tuple[int, int]]], history: bool) -> mx.array:
        """mlx_lm's ``ShortConv`` over each stream's rows of ``x``, the projections shared, the state each stream's own."""

        B, C, z = mx.split(conv.in_proj(x), 3, axis=-1)
        Bx = B * z
        outs = []
        for state, (a, b) in parts:
            previous = state.conv
            if previous is None:
                previous = mx.zeros((1, self.conv_keep, Bx.shape[-1]), dtype=Bx.dtype)
            seq = mx.concatenate([previous, Bx[:, a:b]], axis=1)
            keep = seq[:, -self.conv_keep:, :]
            state.advance(b - a, keep, seq if history else None)
            if state.hist is not None:
                self._held.add(state)
            outs.append(conv.conv(seq))
        conv_out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        return conv.out_proj(C * conv_out)

    @staticmethod
    def _tokens(inputs: Any) -> mx.array:
        if isinstance(inputs, mx.array):
            return inputs.reshape(-1).astype(mx.uint32)
        return mx.array([int(t) for t in inputs], dtype=mx.uint32).reshape(-1)

    @staticmethod
    def _chain_only(parents: Any) -> None:
        """Copied spans are chains: a window whose rows are not one is a caller's error."""

        if parents is not None and list(parents) != list(range(-1, len(parents) - 1)):
            raise NotImplementedError("LFM2-MoE verifies draft chains, not trees")

    @staticmethod
    def _kept(keep: Any) -> int:
        """A kept-row count from a count or a path from the root (a chain's path is a prefix)."""

        if isinstance(keep, int):
            return keep
        path = [int(r) for r in keep]
        if path != list(range(len(path))):
            raise NotImplementedError("LFM2-MoE keeps a prefix of a window's rows")
        return len(path)

    # -- load-time checks ----------------------------------------------------------------------------------------------
    def _check_tokens(self, tokenizer: Any, count: int) -> list[int]:
        ids: list[int] = []
        if tokenizer is not None:
            try:
                ids = [int(t) for t in tokenizer.encode(_CHECK_TEXT)]
            except Exception:  # noqa: BLE001 - fall back to fixed ids
                ids = []
        if len(ids) < count:
            vocab = int(self.args.vocab_size)
            ids = [((37 * i + 11) % 50_000 + 1000) % vocab for i in range(count)]
        return ids[:count]

    def _base(self, prompt: list[int]) -> list[Any]:
        from pli.engine.family_common import cache_arrays

        base = self.make_cache()
        mx.eval(self.prefill(mx.array([prompt], dtype=mx.uint32), base), *cache_arrays(base))
        return base

    def check_windows(self, tokenizer: Any = None, *, widest: int | None = None) -> tuple[int, dict[int, float]]:
        """The widest window whose rows all get one-row steps' logits bit for bit, and each width's forward ms."""

        import time

        from pli.engine.family_common import cache_arrays
        from pli.engine.lane_engine import LaneEngine

        copy = LaneEngine.copy_single_cache
        widest = int(widest or self.fused_rows)
        ids = self._check_tokens(tokenizer, 48 + widest)
        prompt, window = ids[:48], ids[48:48 + widest]
        base = self._base(prompt)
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
        costs: dict[int, float] = {}
        for width in range(1, exact + 1):
            best = float("inf")
            for _ in range(3):
                cache = copy(base)
                mx.eval(*cache_arrays(cache))
                started = time.perf_counter()
                mx.eval(self.head(self.hidden(mx.array([window[:width]], dtype=mx.uint32), cache)))
                best = min(best, (time.perf_counter() - started) * 1e3)
            costs[width] = round(best, 3)
        return exact, costs

    def check_streams(self, tokenizer: Any = None) -> bool:
        """Streams of different lengths in one forward against each alone, bit for bit, before and after a rollback."""

        from pli.engine.lane_engine import LaneEngine

        copy = LaneEngine.copy_single_cache
        lengths, keeps = ([3, 1, 4], [2, 1, 1]) if self.exact_width >= 4 else ([2, 1], [1, 1])
        ids = self._check_tokens(tokenizer, 64)
        base = self._base(ids[:48])

        def streams() -> list[list[Any]]:
            out = []
            for b in range(len(lengths)):
                cache = copy(base)
                for extra in range(b):                       # different lengths: b more tokens each
                    mx.eval(self.hidden(mx.array([[ids[48 + extra]]], dtype=mx.uint32), cache))
                out.append(cache)
            return out

        windows = [ids[52 + 2 * b:52 + 2 * b + n] for b, n in enumerate(lengths)]
        follows = [[ids[60 + b]] for b in range(len(lengths))]
        alone, together = streams(), streams()
        for step, wins in enumerate((windows, follows)):
            single = []
            for b, cache in enumerate(alone):
                logits = self.head(self.hidden(mx.array([wins[b]], dtype=mx.uint32), cache))
                mx.eval(logits)
                single.append(logits[0])
                if step == 0:
                    self.keep_rows(cache, len(wins[b]), keeps[b])
            joint = self.head(self.hidden_rows([list(w) for w in wins], together))[0]
            mx.eval(joint)
            at = 0
            for b, w in enumerate(wins):
                if not bool(mx.array_equal(joint[at:at + len(w)], single[b]).item()):
                    return False
                at += len(w)
            if step == 0:
                self.keep_rows_streams(together, [len(w) for w in wins], keeps)
        return True

    def time_shared_rows(self, tokenizer: Any = None, totals: tuple[int, ...] = (17, 24, 32, 48, 64)
                         ) -> dict[int, float]:
        """A shared forward's ms (fastest of 3) at each total of rows past the exact width, streams of about 2 rows."""

        import time

        from pli.engine.family_common import cache_arrays
        from pli.engine.lane_engine import LaneEngine

        copy = LaneEngine.copy_single_cache
        ids = self._check_tokens(tokenizer, 48 + self.batch_rows)
        base = self._base(ids[:48])
        costs: dict[int, float] = {}
        for total in (t for t in totals if self.exact_width < t <= self.batch_rows):
            count = min(self.max_streams, -(-total // 2))
            windows = [ids[48:48 + total // count + (1 if i < total % count else 0)] for i in range(count)]
            best = float("inf")
            for _ in range(3):
                group = [copy(base) for _ in windows]
                mx.eval(*[a for c in group for a in cache_arrays(c)])
                started = time.perf_counter()
                mx.eval(self.head(self.hidden_rows(windows, group)))
                best = min(best, (time.perf_counter() - started) * 1e3)
            costs[total] = round(best, 3)
        return costs


def realize(model: Any) -> None:
    """Evaluate the parameters on the loading thread: the engine thread can't load lazy arrays."""

    mx.eval(model.parameters())


def load(model_dir: Path, *, check: bool = True) -> tuple[Lfm2Moe, Any]:
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(model_dir))
    return Lfm2Moe(model, check=check, tokenizer=tokenizer), tokenizer
