"""PLI 6.1.1: a background prompt that keeps yielding keeps its place for a slice (Nicolas, 25/11/2026 0 h 51)."""

from types import SimpleNamespace

from pli.server.fairness import Fairness
from pli.server import scheduler


def test_background_job_yields_at_once_then_keeps_its_place_for_slices():
    e = Fairness(points=2, slice_s=30)
    job = SimpleNamespace(background=True, aged=False, fairness=e)
    for _ in range(2):                                    # two preemptions: points
        assert not scheduler._keeps_place(job)
        scheduler._yielded(job)
    assert e.points == 2
    t = [100.0]
    real = scheduler.time.monotonic
    scheduler.time.monotonic = lambda: t[0]
    try:
        assert scheduler._keeps_place(job)                # slice starts
        t[0] = 129.0
        assert scheduler._keeps_place(job)
        t[0] = 131.0
        assert not scheduler._keeps_place(job)            # slice used up: it yields
        scheduler._yielded(job)
        assert e.slice_s == 60 and e.start is None      # the rerun gets twice as long
        t[0] = 200.0
        assert scheduler._keeps_place(job)
        t[0] = 259.0
        assert scheduler._keeps_place(job)
    finally:
        scheduler.time.monotonic = real


def test_job_without_fairness_yields_as_before():
    assert not scheduler._keeps_place(SimpleNamespace(background=True, fairness=None))
