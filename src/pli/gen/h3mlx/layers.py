"""PLI 7.6.7 (Nicolas 29/11 2 h 33 : « le reste » ; h3.c's ``--layers`` and ``--core-reuse``): fewer DiT blocks, and the
block stack (the core) run every N steps only.

``--layers N`` (h3.c h3_dit.c configure_gate_ranked_blocks, h3_dit_schedule.c h3_dit_schedule_gate_score): the blocks
whose AdaLN gates are the smallest over the whole run are skipped. A block's score is the mean absolute value of its two
gates (``gate_msa``, ``gate_mlp``: slots 2 and 5 of the modulation table) over every timestep row and modality of the
run's table. Blocks 0 and 1 and the last block are always kept (h3.c: "Block 1 has a small gate but proved
structurally essential"). ``H3_DIT_LAYER_POLICY=uniform`` takes h3.c's evenly spread choice instead
(configure_active_blocks).

``--core-reuse N`` (h3_dit.c core_reuse_interval): the block stack runs at the first DiT call, every N calls and at the
last step; its effect (hidden state after the blocks minus before, in the stack's dtype) is kept, and the other calls add
it to their own projected input instead of running the blocks. The patch projections, the token refiner and the output
heads still run at every step. h3.c allows 1 to 6 and refuses it together with ``--reuse``.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx

GATE_MSA, GATE_MLP = 2, 5
CORE_REUSE_MAX = 6


def scores(cache: Any) -> list[float]:
    """Mean |gate| of each block over the run's modulation table (ModulationCache)."""
    output = []
    for table in cache.tables:
        a, b = table[GATE_MSA].astype(mx.float32), table[GATE_MLP].astype(mx.float32)
        output.append(float((mx.sum(mx.abs(a)) + mx.sum(mx.abs(b))) / (a.size + b.size)))
    return output


def uniformes(n_blocks: int, running: int) -> set[int]:
    """h3.c configure_active_blocks: the skipped blocks spread evenly, never the first or the last."""
    sautes = n_blocks - running
    guard = set(range(n_blocks))
    for i in range(sautes):
        b = ((2 * i + 1) * n_blocks) // (2 * sautes)
        b = min(max(b, 1), n_blocks - 2)
        guard.discard(b)
    return guard


def by_gates(cache: Any, running: int) -> set[int]:
    """h3.c configure_gate_ranked_blocks: blocks 2 to n-2 ranked by gate score, the smallest skipped."""
    s = scores(cache)
    n = len(s)
    candidates = sorted(range(2, n - 1), key=lambda b: (s[b], b))
    return set(range(n)) - set(candidates[: n - running])


def choose(cache: Any, running: int) -> set[int] | None:
    """The blocks to run for ``actifs`` of them, or None for all."""
    n = len(cache.tables)
    if running >= n:
        return None
    if running < 3:
        raise ValueError(f"--layers {running}: at least 3 blocks (the first two and the last are always run)")
    if os.environ.get("H3_DIT_LAYER_POLICY") == "uniform":
        return uniformes(n, running)
    return by_gates(cache, running)


def alleger(dit: Any, running: set[int]) -> int:
    """Drops the weights of the skipped blocks of a resident DiT (h3.c does not load them); returns the bytes freed."""
    from mlx.utils import tree_flatten, tree_unflatten

    freed = 0
    for i, b in enumerate(dit.blocks):
        if i in running or getattr(b, "pos", None) is not None:   # a streamed block (flux_ssd.BlocSSD) is never read
            continue
        p = tree_flatten(b.parameters())
        freed += sum(a.nbytes for _, a in p)
        b.update(tree_unflatten([(k, mx.zeros((1,), dtype=a.dtype)) for k, a in p]))
    return freed
