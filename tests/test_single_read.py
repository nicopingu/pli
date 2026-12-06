"""PLI 7.2 (R2, R1): one reading per prompt, the free-memory floor, the slowed reading, the reading after a summary."""

from types import SimpleNamespace

from pli.server import single_read as read_from


def job(jid, tokens, background=False):
    return SimpleNamespace(job_id=jid, prompt_ids=list(tokens), background=background)


def fill(j, left):
    return SimpleNamespace(job=j, left=left)


def test_common_prefix():
    assert read_from.common_prefix([1, 2, 3, 4], [1, 2, 3, 4]) == 4
    assert read_from.common_prefix([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert read_from.common_prefix([], [1]) == 0
    a = list(range(100_000))
    b = a[:73_211] + [-1] + a[73_212:]
    assert read_from.common_prefix(a, b) == 73_211
    assert read_from.common_prefix(a[:500], a) == 500


def test_same_prompt_waits_for_ongoing_prefill():
    p = list(range(86_592))
    first = job("req-a", p)
    double = job("req-b", p)
    free = lambda: {"free_gb": 30.0, "swap_gb": 0.0}
    reason = read_from.wait(double, [fill(first, 60_000)], mem=free)
    assert reason is not None and "req-a" in reason
    suite = job("req-c", p + list(range(5_000)))                   # the same conversation, one turn later
    assert read_from.wait(suite, [fill(first, 60_000)], mem=free) is not None
    other = job("req-d", list(range(1_000_000, 1_090_000)))       # another conversation of the same size
    assert read_from.wait(other, [fill(first, 60_000)], mem=free) is None
    assert read_from.wait(double, [fill(first, 0)], mem=free) is None          # its reading is over: no wait
    court = job("req-e", p[:2_000])                                 # a short prompt never waits
    assert read_from.wait(court, [fill(first, 60_000)], mem=free) is None


def test_memory_floor_one_long_prefill_at_a_time(monkeypatch):
    monkeypatch.setattr(read_from, "FLOOR_GB", 4.0)
    longue = job("req-a", range(50_000))
    other = job("req-b", range(100_000, 140_000))
    assert read_from.wait(other, [fill(longue, 30_000)], mem=lambda: {"free_gb": 1.5, "swap_gb": 12.0}) is not None
    assert read_from.wait(other, [fill(longue, 30_000)], mem=lambda: {"free_gb": 20.0, "swap_gb": 0.0}) is None
    assert read_from.wait(other, [fill(longue, 30_000)], mem=lambda: None) is None     # no reading: no floor
    assert read_from.wait(other, [fill(longue, 500)], mem=lambda: {"free_gb": 0.5, "swap_gb": 0.0}) is None
    petite = job("req-c", range(300))
    assert read_from.wait(petite, [fill(longue, 30_000)], mem=lambda: {"free_gb": 0.5, "swap_gb": 0.0}) is None


def test_a_throttled_prefill_goes_before_new_long_ones():
    f = fill(job("req-a", range(50_000)), 30_000)
    f._pli_braked = True
    other = job("req-b", range(100_000, 140_000))
    assert "slowed down" in read_from.wait(other, [f], mem=lambda: {"free_gb": 30.0, "swap_gb": 0.0})


def test_progress_guard():
    h = {"t": 0.0}
    tracking = read_from.ReadTracker(clock=lambda: h["t"])
    f = fill(job("req-a", range(80_000)), 70_000)
    assert tracking.observe(f, 2048, 11.0, depth=40_000) is None       # first chunk at this depth: the reference
    h["t"] = 11.0
    assert tracking.observe(f, 2048, 30.0, depth=42_048) is None       # slow (68 tok/s < half of 186): starts counting
    h["t"] = 41.0
    ev = tracking.observe(f, 2048, 30.0, depth=44_096)                  # slow for 30 s: slowed, once
    assert ev is not None and ev["expected"] == round(2048 / 11.0, 1) and f._pli_braked is True
    h["t"] = 71.0
    assert tracking.observe(f, 2048, 30.0, depth=46_144) is None       # already reported
    h["t"] = 82.0
    assert tracking.observe(f, 2048, 11.0, depth=48_192) is None and f._pli_braked is False   # back to its speed
    assert tracking.observe(f, 100, 0.1, depth=0) is None              # small chunks are not judged


def test_chunk_order_short_then_after_resume_then_long():
    short = fill(job("c", range(10)), 900)
    longue = fill(job("l", range(10)), 30_000)
    resume = fill(job("r", range(10)), 35_000)
    resume.job._pli_after_resume = True
    fond = fill(job("f", range(10), background=True), 100)
    order = sorted([longue, fond, resume, short], key=read_from.read_rank)
    assert [f.job.job_id for f in order] == ["c", "r", "l", "f"]


def test_detection_after_resume():
    system = list(range(20_000))
    conversation = system + list(range(500_000, 541_000))           # known: 61,000 tokens
    resume = system + list(range(900_000, 930_000))                 # rewritten right after the system block
    entries = [SimpleNamespace(tokens=system, pinned=True), SimpleNamespace(tokens=conversation, pinned=False)]
    assert read_from.after_summary(resume, 20_000, entries) == 61_000
    suite = conversation + list(range(5_000))                        # the same conversation, a turn later
    assert read_from.after_summary(suite, 20_000, entries) is None
    assert read_from.after_summary(resume[:22_000], 20_000, entries) is None   # under LONG left to read
    assert read_from.after_summary(resume, 0, entries) is None


def test_a_request_absent_from_engine_leaves_the_view():
    from pli.webui import inference
    v = {"requests": [{"id": "r1", "kind": "text", "stage": "read", "start": 0.0, "last": 10.0},
                      {"id": "r2", "kind": "text", "stage": "write", "start": 0.0, "last": 10.0},
                      {"id": "r3", "kind": "text", "stage": "read", "start": 0.0, "last": 95.0},
                      {"id": "g1", "kind": "image", "stage": "compute", "start": 0.0, "last": 10.0}],
         "running": 4}
    inference.without_missing(v, {"r2"}, 100.0)
    states = {d["id"]: (d["stage"], d.get("outcome")) for d in v["requests"]}
    assert states == {"r1": ("done", "lost"), "r2": ("write", None), "r3": ("read", None), "g1": ("compute", None)}
    assert v["running"] == 3
