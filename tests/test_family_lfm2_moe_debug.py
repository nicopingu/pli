"""Debug probes for the lfm2_moe family on tiny random checkpoints (reviewer, 2026-11-17)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.lfm2_moe")

from lfm2_moe_tiny import tiny_model, tokens  # noqa: E402
from pli.engine.lane_engine import LaneEngine  # noqa: E402
from pli.families.lfm2_moe.model import Lfm2Moe  # noqa: E402

copy = LaneEngine.copy_single_cache
TOLERANCE = 0.05


@pytest.fixture(scope="module")
def reference():
    return tiny_model("bf16")


@pytest.fixture(scope="module")
def family(reference):
    model = Lfm2Moe(reference, check=False)
    model.exact_width, model.window_costs = model.check_windows(widest=16)
    return model


def logits_of(model, cache, ids):
    out = model.head(model.hidden(mx.array([ids], dtype=mx.uint32), cache))
    mx.eval(out)
    return out[0]


def gap(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def test_chunked_prefill_matches_mlx_lm_full_prompt(reference, family):
    ids = tokens(300, seed=5)
    ref = reference(mx.array([ids], dtype=mx.uint32), cache=reference.make_cache())
    mx.eval(ref)
    cache = family.make_cache()
    last = None
    for start in range(0, len(ids), 64):
        last = family.prefill(mx.array([ids[start:start + 64]], dtype=mx.uint32), cache)
    logits = family.head(last)
    mx.eval(logits)
    g = gap(logits[0, -1], ref[0, -1])
    print("chunked prefill gap", g)
    assert g < TOLERANCE
    assert int(mx.argmax(logits[0, -1]).item()) == int(mx.argmax(ref[0, -1]).item())


def test_single_row_rollback_to_zero_rows(family):
    cache = family.make_cache()
    mx.eval(family.prefill(mx.array([tokens(20)], dtype=mx.uint32), cache))
    before = [c.conv for c in cache if hasattr(c, "hist")]
    logits_of(family, cache, [7])
    family.keep_rows(cache, 1, 0)
    after = [c.conv for c in cache if hasattr(c, "hist")]
    assert all(bool(mx.array_equal(a, b).item()) for a, b in zip(before, after))


def test_mixed_shared_forward_rollback_keep_one_row_stream(family):
    base = family.make_cache()
    mx.eval(family.prefill(mx.array([tokens(20)], dtype=mx.uint32), base))
    group = [copy(base), copy(base)]
    mx.eval(family.head(family.hidden_rows([[7], [9, 11, 13]], group)))
    family.keep_rows_streams(group, (1, 3), (1, 1))
    follow = family.head(family.hidden_rows([[21], [23]], group))[0]
    mx.eval(follow)
    solo_a, solo_b = copy(base), copy(base)
    mx.eval(family.hidden(mx.array([[7]], dtype=mx.uint32), solo_a))
    mx.eval(family.hidden(mx.array([[9, 11, 13]], dtype=mx.uint32), solo_b))
    family.keep_rows(solo_b, 3, 1)
    ref_a = logits_of(family, solo_a, [21])
    ref_b = logits_of(family, solo_b, [23])
    assert gap(follow[0], ref_a[0]) < 1e-3
    assert gap(follow[1], ref_b[0]) < 1e-3


def test_shared_all_one_row_streams_rolled_back_to_zero(family):
    base = family.make_cache()
    mx.eval(family.prefill(mx.array([tokens(20)], dtype=mx.uint32), base))
    group = [copy(base), copy(base)]
    mx.eval(family.hidden_rows([[7], [9]], group))
    family.keep_rows_streams(group, (1, 1), (0, 1))


def test_copy_keeps_offset_and_history_independent(family):
    base = family.make_cache()
    mx.eval(family.prefill(mx.array([tokens(20)], dtype=mx.uint32), base))
    cache = copy(base)
    mx.eval(family.hidden(mx.array([[7, 8, 9]], dtype=mx.uint32), cache))
    other = copy(cache)
    family.keep_rows(other, 3, 1)
    for c_orig, c_other in zip(cache, other):
        if hasattr(c_orig, "hist"):
            assert c_orig.hist is not None
            assert c_orig.offset == c_other.offset + 2
