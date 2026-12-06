"""PLI 7.2 (R3): the reading of a prompt and the Neural Engine's load, published for /health, /metrics and the page."""

import sys
import types
from types import SimpleNamespace

from pli.server import live


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_prefill_speed_stays_displayed_while_prompt_is_read():
    h = Clock(100.0)
    r = live.ChunkRate(clock=h)
    r.add(2048, 11.0)                              # one chunk of 2,048 rows in 11 s
    h.t = 105.0                                    # 5 s later, the next chunk is not done yet
    assert r.rate() == 0.0                         # the old 2 s window: 0 between two chunks
    assert round(r.rate(active=True), 1) == round(2048 / 11.0, 1)
    h.t = 100.0 + live.ChunkRate.HOLD + 1
    assert r.rate(active=True) == 0.0              # nothing read for longer than HOLD: 0 again


def _sched(fills, rate_tok_s=186.2):
    pref = SimpleNamespace(rate=lambda active=False: rate_tok_s if active else 0.0)
    dec = SimpleNamespace(rate=lambda: 41.0)
    return SimpleNamespace(waiting=0, active=0, filling=fills, _fills=fills, prefilled=pref, decoded=dec)


def test_snapshot_publishes_tokens_read_total_and_speed():
    f1 = SimpleNamespace(job=SimpleNamespace(prompt_ids=[1] * 50_000), left=20_000)
    f2 = SimpleNamespace(job=SimpleNamespace(prompt_ids=[1] * 1_000), left=1_000)
    s = live.snapshot(_sched([f1, f2]))
    assert s["prefill_tokens"] == 30_000 and s["prefill_total"] == 51_000
    assert s["prefill_tokens_per_second"] == 186.2
    s0 = live.snapshot(_sched([]))
    assert s0["prefill_tokens"] == 0 and s0["prefill_total"] == 0 and s0["prefill_tokens_per_second"] == 0.0


def test_a_request_in_prefill_carries_its_speed_others_do_not():
    j = SimpleNamespace(job_id="req-1", prompt_ids=[1] * 40_000, max_tokens=512, submitted_at=0.0, started_at=1.0,
                        cached_tokens=0, stream=None, background=False, label_ids=(), _pli_read_rate=183.456)
    seen = live.requests(SimpleNamespace(_fills=[SimpleNamespace(job=j, left=10_000)]), clock=lambda: 5.0)
    assert seen[0]["state"] == "prefilling" and seen[0]["prefill_tokens_per_second"] == 183.5
    d = SimpleNamespace(job_id="req-2", prompt_ids=[1] * 10, max_tokens=8, submitted_at=0.0, started_at=1.0,
                        cached_tokens=0, stream=SimpleNamespace(cached_tokens=0, emitted=[]), background=False,
                        label_ids=())
    seen = live.requests(SimpleNamespace(_jobs={"s": d}), clock=lambda: 5.0)
    assert "prefill_tokens_per_second" not in seen[0]


def test_neural_engine_load(monkeypatch):
    name = "pli.additions.ane.ffn"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(live, "_ANE", {"t": None, "ms": 0.0, "pct": 0.0})
    assert live.ane_load() is None                 # no ANE path loaded: nothing published (never a fake 0 %)
    fake = types.ModuleType(name)
    fake.count = {"ane": 10, "ane_ms": 1000.0, "tripped": ""}
    monkeypatch.setitem(sys.modules, name, fake)
    h = Clock(10.0)
    assert live.ane_load(clock=h)["pct"] == 0.0     # first reading: the reference
    h.t = 11.0
    fake.count.update(ane=20, ane_ms=1400.0)        # 400 ms of calls in 1 s
    a = live.ane_load(clock=h)
    assert a == {"pct": 40.0, "calls": 20, "ms_total": 1400.0, "tripped": ""}
    h.t = 11.2                                       # closer than 0.5 s: the previous share is kept
    fake.count.update(ane_ms=1600.0)
    assert live.ane_load(clock=h)["pct"] == 40.0
    h.t = 12.0
    fake.count.update(ane_ms=99_999.0, tripped="RuntimeError: x")
    a = live.ane_load(clock=h)
    assert a["pct"] == 100.0 and a["tripped"] == "RuntimeError: x"   # bounded to 100 %


def test_metrics_read_prefill_and_neural_engine(monkeypatch):
    from pli.server import metrics
    monkeypatch.setattr(live, "snapshot", lambda s: {"prefill_tokens_per_second": 185.0, "prefill_tokens": 1000,
                                                     "prefill_total": 4000,
                                                     "ane": {"pct": 12.5, "calls": 7, "ms_total": 1.0, "tripped": ""}})
    reading = metrics._reading(SimpleNamespace(scheduler=object()))
    assert reading["prefill_total"] == 4000 and reading["ane"]["pct"] == 12.5
    assert metrics._reading(SimpleNamespace()) is None          # no scheduler: the families are left out


def test_inference_view_follows_prefill_chunk_by_chunk():
    from pli.webui import inference
    evs = [{"t": 10.0, "a": "arrival", "m": "qwen3.8-27b", "req": "r1", "prompt": 50_000},
           {"t": 10.1, "a": "prefill_start", "m": "qwen3.8-27b", "req": "r1", "prompt": 50_000},
           {"t": 21.0, "a": "lecture", "m": "qwen3.8-27b", "req": "r1", "tokens_read": 22_048, "total": 50_000, "speed": 186.3}]
    r = inference.view(evs, 22.0)["requests"][0]
    assert r["stage"] == "read" and r["step"] == {"name": "lecture", "done": 22_048, "total": 50_000}
    assert r["read_tok_s"] == 186.3
    evs.append({"t": 160.0, "a": "prefill_end", "m": "qwen3.8-27b", "req": "r1", "prompt": 50_000, "cache": 20_000,
                "duration": 150.0})
    r = inference.view(evs, 161.0)["requests"][0]
    assert r["stage"] == "write" and "step" not in r
