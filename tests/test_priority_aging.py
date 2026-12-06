"""PLI (24/11/2026): PLI_PRIORITY_AGING_S, a level-3 request that waited long enough is served as level 2.

Taken from Rapid-MLX 1.1.0 (#5901, 30 s) and Splash 1.7.2 (10 s). Off by default: the queue orders exactly as before.
"""

from __future__ import annotations

import time

from pli.server import scheduler as S
from pli.server.scheduler import ChatJob, _JobQueue, rank


def job(name, *, priority=2, background=False, waited=0.0):
    j = ChatJob(name, [1], 10, 0.0, priority=priority, background=background)
    j.submitted_at = time.perf_counter() - waited
    return j


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait().job_id)
    return out


def test_off_by_default_the_order_is_the_one_before(monkeypatch):
    monkeypatch.delenv("PLI_PRIORITY_AGING_S", raising=False)
    q = _JobQueue()
    assert q.aging_s == 0
    q.put(job("old-background", background=True, waited=3600))
    q.put(job("person-1"))
    q.put(job("voice", priority=1))
    q.put(job("person-2"))
    assert q.top_rank() == 1
    assert drain(q) == ["voice", "person-1", "person-2", "old-background"]
    assert q.aged == 0


def test_a_background_job_that_waited_goes_with_level_2_in_arrival_order():
    q = _JobQueue(aging_s=30)
    first = job("old-background", background=True, waited=31)
    q.put(first)
    q.put(job("young-background", background=True, waited=1))
    q.put(job("person"))
    q.put(job("voice", priority=1))
    assert drain(q) == ["voice", "old-background", "person", "young-background"]
    assert first.aged and rank(first) == 2 and q.aged == 1


def test_priority_3_from_the_header_ages_too_and_level_1_never_moves():
    q = _JobQueue(aging_s=5)
    q.put(job("level-3", priority=3, waited=6))
    q.put(job("level-1", priority=1, waited=0))
    assert q.top_rank() == 1
    assert drain(q) == ["level-1", "level-3"]


def test_aging_happens_while_the_job_waits_not_only_at_put():
    q = _JobQueue(aging_s=0.05)
    q.put(job("background", background=True))
    q.put(job("person"))
    assert q.peek_foreground().job_id == "person"
    time.sleep(0.08)
    q.put(job("person-late"))
    assert q.peek_foreground().job_id == "background"           # submitted before "person": first of level 2 now
    assert q.top_rank() == 2


def test_an_aged_job_put_back_keeps_its_level():
    q = _JobQueue(aging_s=1)
    held = job("background", background=True, waited=2)
    q.put(held)
    assert q.get_nowait() is held and held.aged
    q.put(job("person"))
    q.put(held)                                                  # the scheduler puts a held job back (_admit)
    assert drain(q) == ["person", "background"]                  # level 2, behind the one already waiting


def test_an_aged_background_job_is_no_longer_released_for_level_2():
    assert S._yields(job("b", background=True))
    aged = job("b", background=True)
    aged.aged = True
    assert not S._yields(aged)
    assert not S._yields(job("p"))


def test_the_setting_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("PLI_PRIORITY_AGING_S", "30")
    assert _JobQueue().aging_s == 30
    monkeypatch.setenv("PLI_PRIORITY_AGING_S", "abc")
    assert _JobQueue().aging_s == 0
    monkeypatch.setenv("PLI_PRIORITY_AGING_S", "-4")
    assert _JobQueue().aging_s == 0
