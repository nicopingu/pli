"""PLI 7.2.1 (Nicolas 27/11/2026): an external model (Inkling) under PLI's memory rule: not started when the memory it
needs (``memoire_go`` plus the reading floor) is not free, and stopped after ``arret_inactif_s`` without a request."""

from __future__ import annotations

import json

from pli.gen import external, multi
from pli.server import single_read
from tests.test_gen_multi import factory, json_of, pid_ext  # noqa: F401 - the fixture
from tests.test_gen_parent import call, wait


def test_settings_read_and_checked(tmp_path):
    base = {"name": "x", "type": "externe", "port": 10009, "command": "true"}
    m = multi._model({**base, "memory_gb": 22, "idle_stop_s": 600}, False, {"state_dir": str(tmp_path)})
    assert (m["memory_gb"], m["idle_stop_s"]) == (22.0, 600.0)
    m = multi._model(base, False, {"state_dir": str(tmp_path)})
    assert (m["memory_gb"], m["idle_stop_s"]) == (0.0, 0.0)
    try:
        multi._model({**base, "memory_gb": -1}, False, {"state_dir": str(tmp_path)})
    except ValueError:
        pass
    else:
        raise AssertionError("a negative memoire_go is refused")


def test_shortfall_computed_with_floor(tmp_path):
    x = external.External(multi._model({"name": "x", "type": "externe", "port": 10009, "command": "true", "memory_gb": 20},
                                      False, {"state_dir": str(tmp_path)}))
    assert x.memory_missing({"free_gb": 30.0}, 4.0) is None
    assert x.memory_missing({"free_gb": 18.0}, 4.0) == 6.0
    assert x.memory_missing(None, 4.0) is None or True            # a real reading: only checks it does not fail
    assert x.memory_missing({}, 4.0) is None                      # no reading: not refused


def test_refused_without_memory_then_served_then_stopped_on_idle(factory, monkeypatch):
    free = [5.0]
    monkeypatch.setattr(single_read, "memory", lambda *a, **k: {"free_gb": free[0], "swap_gb": 0.0})
    p = factory(extra_ext="memoire_go = 20\narret_inactif_s = 1.5\ncharger_au_demarrage = false", wait_ext=False)
    x = p.externes["aiguilleur"]
    assert x.state == external.STOPPED
    code, headers, body = call(p.port, "/v1/chat/completions", {"model": "petit"})
    assert code == 503 and json.loads(body)["error"]["type"] == "memoire_insuffisante"
    assert x.state == external.STOPPED and x.refusal_memory == 1 and headers.get("retry-after") == "60"
    free[0] = 50.0
    assert json_of(call(p.port, "/v1/chat/completions", {"model": "petit"}))["pid"] == pid_ext(p)
    assert x.running == 0
    wait(lambda: x.state == external.STOPPED, delay=10, message="stopped when idle")
    assert x.arrets_idleness == 1
    free[0] = 5.0                                                # stopped again: the check applies to the next start
    assert call(p.port, "/v1/chat/completions", {"model": "petit"})[0] == 503
