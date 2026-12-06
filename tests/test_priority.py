"""PLI 5.7: priority levels (server/priority.py, Scheduler): level 1 first, alone, at most two at a time."""

import threading
import time
from types import SimpleNamespace

import pytest

from pli.engine.lane_engine import LaneEngine, LaneStream
from pli.server import priority
from pli.server.scheduler import ChatJob, Scheduler, rank

from tests.test_lane_server import SlowFakeEngine, expected_reply, make_app


class Headers(dict):
    def get(self, k, d=None):
        return super().get(k, d)


def test_level():
    priority.from_headers(Headers())
    assert priority.level({}, False) == 2 and priority.level({}, True) == 3
    assert priority.level({"priority": 1}, False) == 1 and priority.level({"priority": "background"}, False) == 3
    assert priority.level({"priority": "urgent"}, False) == 2
    priority.from_headers(Headers({"X-Shyrka": "1"}))
    assert priority.level({}, False) == 1
    priority.from_headers(Headers({"X-PLI-Source": "Shyrka M10"}))
    assert priority.level({}, False) == 1
    priority.from_headers(Headers({"X-PLI-Priorite": "3"}))
    assert priority.level({}, False) == 3 and priority.level({"priority": 2}, False) == 2
    priority.from_headers(Headers())


def _scheduler(lanes, jobs):
    engine = LaneEngine(SimpleNamespace(lane_family=True))
    scheduler = Scheduler(engine, lanes=lanes, eos_ids=frozenset())
    for i, level in enumerate(jobs):
        job = ChatJob(str(i), [1], 10, 0.0, priority=level, background=level == 3)
        job.stream = LaneStream(job.job_id, [1], 10)
        scheduler._jobs[job.job_id] = job
        engine.streams.append(job.stream)
        engine._live.append((job.stream, []))
    return scheduler


def test_queue_per_level():
    s = Scheduler(LaneEngine(SimpleNamespace(lane_family=True)), lanes=2, eos_ids=frozenset())
    for name, level in (("a", 3), ("b", 2), ("c", 1), ("d", 2), ("e", 1)):
        s.submit(ChatJob(name, [1], 10, 0.0, priority=level, background=level == 3))
    assert [s._queue.get_nowait().job_id for _ in range(5)] == ["c", "e", "b", "d", "a"]
    assert rank(ChatJob("x", [1], 1, 0.0, background=True)) == 3


def test_level_1_pauses_the_others_even_with_free_room():
    s = _scheduler(4, [2, 3])
    s.submit(ChatJob("shyrka", [2], 10, 0.0, priority=1))
    s._preempt_background()
    assert s._jobs["0"].preempted and s._jobs["1"].preempted and s.preemptions == 2
    assert s._jobs["0"].stream.finish_reason == "preempted"


def test_without_level_1_nothing_changes():
    s = _scheduler(2, [2])
    s.submit(ChatJob("b", [2], 10, 0.0, priority=2))
    s._preempt_background()
    assert s.preemptions == 0


def test_level_1_alone_and_two_at_most():
    s = _scheduler(4, [1, 1])
    s.submit(ChatJob("troisieme", [2], 10, 0.0, priority=1))
    s._admit()
    assert s._held is not None and s._held.job_id == "troisieme"      # a third level 1 waits
    s2 = _scheduler(4, [1])
    s2.submit(ChatJob("deux", [2], 10, 0.0, priority=2))
    s2._admit()
    assert s2._held is not None and s2._held.job_id == "deux"         # nothing beside level 1
    s2.submit(ChatJob("un", [3], 10, 0.0, priority=1))
    s2._admit()            # the level 1 goes ahead of the held level 2 (its fake start fails), which waits again
    assert s2._held is not None and s2._held.job_id == "deux" and s2.starts >= 1


def test_end_to_end_shyrka_goes_first():
    app = make_app(lanes=2, engine_factory=SlowFakeEngine)
    try:
        long = [{"role": "user", "content": "une longue réponse pour Nicolas"}]
        court = [{"role": "user", "content": "Shyrka : quelle heure est-il"}]
        fins, deltas, res = {}, [], {}

        def nicolas():
            res["n"] = app.chat(long, max_tokens=80, on_delta=deltas.append)
            fins["n"] = time.perf_counter()

        t = threading.Thread(target=nicolas)
        t.start()
        deadline = time.perf_counter() + 5
        while len(deltas) < 3 and time.perf_counter() < deadline:
            time.sleep(0.002)
        res["s"] = app.chat(court, max_tokens=8, sampling={"priority": 1})
        fins["s"] = time.perf_counter()
        t.join(timeout=30)
        assert not t.is_alive()
        assert fins["s"] < fins["n"]
        assert res["n"]["content"] == expected_reply(app, long, 80)[1]      # rerun: nothing lost
        assert res["s"]["content"] == expected_reply(app, court, 8)[1]
        assert app.scheduler.preemptions >= 1
    finally:
        app.close()


class Memory:
    def __init__(self, fits_without, fits_with):
        self.fits_without, self.fits_with = fits_without, fits_with

    def would_fit(self, prompt, reply, extra=0):
        return self.fits_with if extra else self.fits_without


@pytest.mark.parametrize("without,avec,held,attend", [
    (False, True, 5, True),       # fits once the child gives back: waits
    (True, True, 5, False),       # fits now
    (False, False, 5, False),     # never fits: refused at once, as before
    (False, True, 0, False),      # nothing withheld
])
def test_waiting_for_generation(without, avec, held, attend):
    s = Scheduler(LaneEngine(SimpleNamespace(lane_family=True)), lanes=2, eos_ids=frozenset())
    s.prompt_memory = Memory(without, avec)
    s.withheld = lambda: held
    job = ChatJob("h", [1] * 100, 10, 0.0)
    assert s._fits(job) is (not attend)
    if attend:
        s.hold_max_s = 0.0
        assert s._fits(job) is True          # held long enough: let through (refused later if still short)
