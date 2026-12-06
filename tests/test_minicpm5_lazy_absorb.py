"""04/12/2026: rows held back by plain rounds reach the drafter's caches in order, once, at the right positions."""
import mlx.core as mx

from pli.families.minicpm5_moe import model as M


class Ring:
    def __init__(self):
        self.offset = 0


class Spark:
    def __init__(self):
        self.rows = []

    def absorb(self, taps, rings):
        for r in range(int(taps.shape[0])):
            self.rows.append(float(taps[r, 0].item()))
        for ring in rings:
            ring.offset += int(taps.shape[0])


class Fake:
    layer_count = 1
    PENDING_MAX = M.MiniCPM5.PENDING_MAX
    _defer = M.MiniCPM5._defer
    _flush = M.MiniCPM5._flush
    _absorb = M.MiniCPM5._absorb
    _fit = M.MiniCPM5._fit
    _absorb_now = M.MiniCPM5._absorb_now

    def __init__(self):
        self._pending, self._last, self.dspark = {}, {}, Spark()


def rows(a, b):
    return mx.array([[float(i)] for i in range(a, b)])


def test_plain_rounds_then_draft():
    f, cache = Fake(), [object(), Ring()]
    f._absorb(cache, rows(0, 3), 0)            # prompt
    f._defer(cache, rows(3, 4), 3)             # plain rounds
    f._defer(cache, rows(4, 6), 4)
    assert f.dspark.rows == [0, 1, 2] and cache[1].offset == 3
    f._absorb(cache, rows(6, 8), 6)            # drafting round: held rows first, in one batch
    assert f.dspark.rows == list(range(8)) and cache[1].offset == 8 and not f._pending


def test_rollback_drops_rows_past_it():
    f, cache = Fake(), [object(), Ring()]
    f._absorb(cache, rows(0, 2), 0)
    f._defer(cache, rows(2, 6), 2)
    f._absorb(cache, rows(4, 5), 4)            # back to position 4: rows 4 and 5 held are gone
    assert f.dspark.rows == [0, 1, 2, 3, 4] and cache[1].offset == 5


def test_cap_flushes():
    f, cache = Fake(), [object(), Ring()]
    f._defer(cache, rows(0, f.PENDING_MAX), 0)
    assert cache[1].offset == f.PENDING_MAX and not f._pending
