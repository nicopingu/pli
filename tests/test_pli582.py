"""PLI 5.8.2 (11/18/2026): proportional cap, idle children unloaded when the 27B holds a request, signs of life on streams."""

import http.client
import json
import threading
import time
from types import SimpleNamespace

import pytest

from pli.engine.lane_engine import LaneEngine
from pli.gen.general_memory import GeneralMemory
from pli.gen.supervisor import GB, Family, Supervisor
from pli.server import live
from pli.server.errors import CapacityError, RequestError
from pli.server.scheduler import ChatJob, Scheduler

from tests.test_gen_general_memory import FauxMLX, FauxStore, JSON, SRC, U, call, conversation, image, memory, everyone, free_port
from tests.test_server_openai_compat import FakeApp, serve_fake


# --- A: the cap takes what the child needs, not all the free budget

def test_proportional_cap_leaves_general_what_child_does_not_take():
    mlx, store = everyone(2)
    budget = SimpleNamespace(budget=40 * GB)
    m = memory(mlx, store, prompt_memory=budget, margin_bytes=2 * GB)
    used = 15 * GB + 2 * U
    # 30 GB free, the child needs 10: the general model keeps 20 of growth, not the margin only
    assert m.cap_for_gen(10 * GB, 30 * GB, "audio") is True
    assert mlx.limit == used + 20 * GB + 2 * GB
    assert budget.budget == min(40 * GB, mlx.limit)
    assert "audio" in m.hold_reason()
    m.give_back_after_gen()
    assert (mlx.limit, budget.budget) == (100 * GB, 40 * GB) and "generation" in m.hold_reason()


def test_proportional_cap_does_not_gb_below_margin():
    mlx, store = everyone(2)
    m = memory(mlx, store, prompt_memory=SimpleNamespace(budget=40 * GB), margin_bytes=2 * GB)
    assert m.cap_for_gen(30 * GB, 31 * GB) is True       # 1 GB left: the margin stays
    assert mlx.limit == 15 * GB + 2 * U + 2 * GB + 2 * GB


# --- B: the hold is visible and signalled; a refusal at opening waits

class Memory:
    def __init__(self, fits_without, fits_with):
        self.fits_without, self.fits_with = fits_without, fits_with

    def would_fit(self, prompt, reply, extra=0):
        return self.fits_with if extra else self.fits_without


def scheduler(fits_without=False, fits_with=True, held=5 * GB):
    s = Scheduler(LaneEngine(SimpleNamespace(lane_family=True)), lanes=2, eos_ids=frozenset())
    s.prompt_memory = Memory(fits_without, fits_with)
    s.withheld = lambda: held
    s.withheld_reason = lambda: "memory taken by the \"audio\" generation"
    return s


def test_hold_is_flagged_and_explained():
    s = scheduler()
    job = ChatJob("h", [1] * 100, 10, 0.0)
    assert s.held_generation() == 0 and live.waiting(job) is None
    assert s._fits(job) is False
    assert s.held_generation() == 1
    a = live.waiting(job)
    assert "audio" in a["reason"] and a["since"] > 0
    assert "waiting" in live.job_status(s, job) and "audio" in live.job_status(s, job)
    s.held_gen_at = time.monotonic() - 10
    assert s.held_generation() == 0


def test_hold_max_s_reexamines_the_request():
    s = scheduler()
    job = ChatJob("h", [1] * 100, 10, 0.0)
    assert s._fits(job) is False
    s.hold_max_s = 0.0
    assert s._fits(job) is True                   # time is up: let through


def test_a_refusal_on_open_during_a_generation_puts_request_back_on_hold():
    s = scheduler(fits_without=True)             # admission says it fits, opening refused it
    job = ChatJob("h", [1] * 100, 10, 0.0)
    assert s._retry_after_generation(job, RequestError("This request needs about 26.8 GiB")) is True
    assert s._queue.get_nowait() is job
    assert s._fits(job) is False                  # held although admission alone would let it in
    s.withheld = lambda: 0                        # the memory is back
    assert s._fits(job) is True


def test_a_real_refusal_stays_a_refusal():
    s = scheduler(fits_without=False, fits_with=False)       # would not fit even with the child's memory
    job = ChatJob("h", [1] * 100, 10, 0.0)
    assert s._retry_after_generation(job, RequestError("too long")) is False
    s = scheduler(fits_without=True)
    s.withheld = lambda: 0                                     # no generation holds memory
    assert s._retry_after_generation(job, RequestError("x")) is False


def test_after_hold_max_s_error_does_not_say_prompt_too_long():
    s = scheduler(fits_without=True)
    job = ChatJob("h", [1] * 100, 10, 0.0)
    assert s._retry_after_generation(job, RequestError("Shorten the prompt")) is True
    s.hold_max_s = 0.0
    assert s._retry_after_generation(job, RequestError("Shorten the prompt")) is False
    err = job._pli_refusal_override
    assert isinstance(err, CapacityError) and "Shorten" not in str(err) and "not too long" in str(err)


def test_supervisor_unloads_idle_child_when_27b_holds_a_request(factory_582):
    rendus, kept = [], [0]
    fam = Family(name="image", argv=[__import__("sys").executable, "-m", "pli.gen.child_sim", "--port", "{port}"],
                  port=free_port(), health_delay_s=20, memory_bytes=10 * GB, unload_delay_s=600)
    sup = factory_582(fam, available_memory=lambda: 64 * GB, give_back=lambda: rendus.append(1),
                       cap=lambda *a: True, interval_s=0.05)
    sup.generation_hold = lambda: kept[0]
    assert call(sup)[0] == 200
    proc = sup._states["image"].gen_child.proc
    time.sleep(0.5)
    assert proc.poll() is None and rendus == []   # idle, nothing waits: it stays loaded
    kept[0] = 1
    deadline = time.monotonic() + 10
    while not rendus and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None and rendus == [1]


def test_supervisor_does_not_unload_a_computing_child(factory_582):
    fam = Family(name="image", argv=[__import__("sys").executable, "-m", "pli.gen.child_sim", "--port", "{port}"],
                  port=free_port(), health_delay_s=20, memory_bytes=10 * GB, unload_delay_s=600)
    sup = factory_582(fam, available_memory=lambda: 64 * GB, cap=lambda *a: True, interval_s=0.05)
    sup.generation_hold = lambda: 1
    assert call(sup)[0] == 200
    state = sup._states["image"]
    proc = state.gen_child.proc
    state.running = 1                               # a request is running in the child
    sup._give_back_if_unused()
    assert proc.poll() is None
    state.running = 0


@pytest.fixture
def factory_582():
    done_items = []

    def make(fam, **kw):
        kw.setdefault("swap_bytes", lambda: 0)
        kw.setdefault("reserve_bytes", 6 * GB)
        kw.setdefault("delay_kill_s", 3.0)
        kw.setdefault("delay_remeasure_s", 0.0)
        kw.setdefault("env", {"PYTHONPATH": SRC})
        sup = Supervisor({fam.name: fam}, **kw)
        done_items.append(sup)
        return sup

    yield make
    for sup in done_items:
        sup.stop()


# --- C: signs of life

def test_read_status():
    s = scheduler()
    job = ChatJob("h", [1] * 78583, 10, 0.0)
    assert live.job_status(s, None) == "preparing the request"
    s._fills = [SimpleNamespace(job=job, left=78583 - 35000)]
    assert live.prompt_progress(s, job)["processed"] == 35000
    assert live.job_status(s, job) == "reading the prompt 45 % (35 000 / 78 583 tokens)"
    job.stream = SimpleNamespace(cached_tokens=0, emitted=[])      # the stream exists from the first chunk of the prefill
    assert live.job_status(s, job) == "reading the prompt 45 % (35 000 / 78 583 tokens)"
    s._fills = []
    assert live.job_status(s, job) == "writing the reply"


class AppLente(FakeApp):
    def chat(self, messages, **kw):
        time.sleep(2.5)
        return super().chat(messages, **kw)


def _flux(path, payload, interval, app):
    import os
    os.environ["PLI_STREAM_KEEPALIVE_S"] = interval
    server = serve_fake(app)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        conn.request("POST", path, body=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        recus = []
        t0 = time.monotonic()
        while True:
            line = r.readline()
            if not line:
                break
            if line.startswith(b"data: "):
                recus.append((time.monotonic() - t0, line[6:].strip().decode()))
        return recus
    finally:
        os.environ.pop("PLI_STREAM_KEEPALIVE_S", None)
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("chat", [True, False])
def test_stream_sends_keepalive_chunks_while_waiting(chat):
    loaded = ({"model": "fake-model", "messages": [{"role": "user", "content": "Hi"}]} if chat
              else {"model": "fake-model", "prompt": "Hi"})
    recus = _flux("/v1/chat/completions" if chat else "/v1/completions", {**loaded, "stream": True, "max_tokens": 8},
                  "1", AppLente())
    vies = [(t, json.loads(d)) for t, d in recus if d != "[DONE]" and "prompt_progress" in json.loads(d)
            and json.loads(d)["choices"][0].get("delta", {}).get("role") is None]   # 5.8.4: the role chunk has it too
    assert len(vies) >= 2 and 0.8 < vies[0][0] < 1.6
    c = vies[0][1]
    assert c["choices"][0]["finish_reason"] is None and set(c["prompt_progress"]) == {"total", "processed", "cache", "time_ms"}
    assert isinstance(c["pli_status"], str) and c["pli_status"]
    assert c["choices"][0].get("delta", {}) == {} if chat else c["choices"][0]["text"] == ""
    texts = "".join(json.loads(d)["choices"][0].get("delta", {}).get("content", "") if chat else
                     json.loads(d)["choices"][0].get("text", "")
                     for _, d in recus if d != "[DONE]" and json.loads(d).get("choices"))
    assert texts == "Hello"                       # the status never enters the content
    assert recus[-1][1] == "[DONE]"


def test_stream_without_keepalive_when_cut():
    recus = _flux("/v1/chat/completions", {"model": "fake-model", "messages": [{"role": "user", "content": "Hi"}],
                                           "stream": True, "max_tokens": 8}, "0", AppLente())
    assert not any("prompt_progress" in d and '"role"' not in d for _, d in recus if d != "[DONE]")   # 5.8.4: only the role chunk


def test_role_sent_on_acceptance_with_tools():
    recus = _flux("/v1/chat/completions", {"model": "fake-model", "messages": [{"role": "user", "content": "Hi"}],
                                           "stream": True, "max_tokens": 8,
                                           "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]},
                  "15", AppLente())
    assert recus[0][0] < 1.0 and '"role": "assistant"' in recus[0][1]
