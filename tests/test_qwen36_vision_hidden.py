"""An image prompt's prefill keeps the final normed rows the MTP head reads at the first step (18/11/2026: HTTP 500)."""

from pli.families.qwen3_5.family import Qwen35Family
from pli.families.qwen3_5_moe import family as moe


class _Rows:
    """A stand-in for the hidden states [1, N, D]: remembers the slice taken."""

    def __getitem__(self, key):
        return ("slice", key)


def _family(monkeypatch, hidden):
    seen = {}

    def fake(self, inputs, cache, encoded, begin, end):
        seen["call"] = (inputs, cache, encoded, begin, end)
        return hidden

    monkeypatch.setattr(Qwen35Family, "prefill_vision", fake)
    family = moe.Qwen36Family.__new__(moe.Qwen36Family)
    family._last_hidden = None
    return family, seen


def test_prefill_vision_keeps_the_rows_for_the_head(monkeypatch):
    hidden = _Rows()
    family, seen = _family(monkeypatch, hidden)
    assert family.prefill_vision("in", ["c"], "enc", 0, 5) is hidden
    assert seen["call"] == ("in", ["c"], "enc", 0, 5)
    assert family._last_hidden is hidden
    # what absorb_kept / speculate take at the first step: no TypeError on None any more
    assert moe._kept_hidden(family._last_hidden, 4, 1, None) == ("slice", (slice(None), slice(4, 5)))


def test_a_released_round_state_is_refilled_by_the_next_image_chunk(monkeypatch):
    family, _ = _family(monkeypatch, _Rows())
    family.release_rounds()
    assert family._last_hidden is None
    family.prefill_vision("in", [], "enc", 0, 3)
    assert family._last_hidden is not None
