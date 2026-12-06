"""PLI 6: the main model unloaded after inactivity, woken by a call of the router model or a light route; priority
aging from the page's runtime table."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from pli.gen import multi, gate
from pli.webui.server import WebUI
from tests.test_gen_multi import factory, toml_text  # noqa: F401 - the fixture
from tests.test_gen_parent import call, wait


def chat(p, model="qwen", **plus):
    return call(p.port, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "x"}], **plus})


def idle(p, delay=0.3, wake=()):
    r = p.router
    r.m["inactivity_s"] = delay
    r.m["wake_by"] = list(wake)
    r.last_call = time.monotonic() - delay - 1
    return r


def test_unload_after_idle_then_request_served(factory):
    p = factory()
    r = idle(p)
    assert r.check_inactivity() == "decharge"
    assert r.unload_manuel and p.gate.state == gate.DE_COTE and r.dechargements_idleness == 1
    assert any(e["event"] == "decharge_inactivite" for e in p.watcher.log.derniers())
    code, _, _ = chat(p)                                   # waits in the gate while it loads, never an error
    assert code == 200 and p.gate.state == gate.LOADED and not r.unload_manuel


def test_off_by_default_and_not_during_a_request(factory):
    p = factory()
    r = p.router
    assert r.m["inactivity_s"] == 0
    r.last_call = time.monotonic() - 10_000
    assert r.check_inactivity() is None                 # 0: never
    idle(p)
    worker = threading.Thread(target=chat, args=(p,), kwargs={"lent": 1.5}, daemon=True)
    worker.start()
    wait(lambda: p.gate.snapshot()["running"] == 1, message="request running")
    assert r.check_inactivity() is None and p.gate.state == gate.LOADED
    worker.join(10)


def test_router_call_wakes_main(factory):
    p = factory()
    r = idle(p, wake=["aiguilleur"])
    assert r.check_inactivity() == "decharge"
    code, _, _ = chat(p, "petit")                          # the router model's alias: it answers at once
    assert code == 200
    wait(lambda: p.gate.state == gate.LOADED and not r.unload_manuel, message="27B back")
    assert r.reveils == 1 and any(e["event"] == "reveil" for e in p.watcher.log.derniers())


def test_without_router_wake_does_not_wake(factory):
    p = factory()
    r = idle(p)
    assert r.check_inactivity() == "decharge"
    assert chat(p, "petit")[0] == 200
    time.sleep(0.5)
    assert r.unload_manuel and p.gate.state == gate.DE_COTE


def test_route_wake(factory):
    p = factory(key="cle-de-test-pli6")
    r = idle(p)
    assert r.check_inactivity() == "decharge"
    assert call(p.port, "/v1/pli/reveil", method="GET")[0] == 401          # the API key, as every route
    code, _, body = call(p.port, "/v1/pli/reveil", {}, headers={"Authorization": "Bearer cle-de-test-pli6"})
    assert code == 202 and json.loads(body)["reveil"] is True
    wait(lambda: p.gate.state == gate.LOADED, message="27B back")
    code, _, body = call(p.port, "/v1/pli/reveil", method="GET", headers={"Authorization": "Bearer cle-de-test-pli6"})
    assert code == 200 and json.loads(body)["reveil"] is False                 # already loaded: nothing to do


def test_a_request_arriving_during_unload_brings_it_back(factory):
    p = factory()
    r = p.router
    assert r._unload_main()                        # unloaded on request, as /unload does
    p.gate._file.append((2, 0, SimpleNamespace(cancelled=False, level=2, seq=0, t=time.monotonic(), info={})))
    try:
        assert r.check_inactivity() == "reveil"
    finally:
        p.gate._file.clear()
    wait(lambda: p.gate.state == gate.LOADED, message="27B back")


def test_configuration_verifiee(tmp_path):
    base = toml_text(tmp_path, tmp_path / "j", 1234)
    for extra, message in (('inactivite_s = -1', "inactivite_s"), ('reveil_par = ["inconnu"]', "unknown model")):
        f = tmp_path / "m.toml"
        f.write_text(base.replace("[multi]\n", f"[multi]\n{extra}\n", 1))
        with pytest.raises(ValueError, match=message):
            multi.load_config(str(f))
    f.write_text(base.replace("[multi]\n", '[multi]\ninactivite_s = 1800\nreveil_par = ["petit"]\n', 1))
    m = multi.load_config(str(f))["multi"]
    assert m["inactivity_s"] == 1800 and m["wake_by"] == ["aiguilleur"]         # an alias gives the model's name


def test_aging_by_runtime_table(tmp_path):
    from pli.webui import file

    f = tmp_path / "pli.toml"
    file.write(f, file.empty(), "test")
    file_ = SimpleNamespace(aging_s=0.0)
    app = SimpleNamespace(default_sampling=None, default_max_tokens=None, auth=None, gen=None,
                          scheduler=SimpleNamespace(level1_max=2, _queue=file_))
    ui = WebUI(app, SimpleNamespace(settings_file=str(f), line_dests=set()), {}, with_page=False)
    ui.apply_priorities({"aging_s": 30})
    assert file_.aging_s == 30.0 and ui._effective()["aging_s"] == 30.0
    ui.apply_priorities({"aging_s": -5})
    assert file_.aging_s == 30.0                           # refused: kept
    with pytest.raises(ValueError):
        ui._write_priority({"aging_s": 99999})
    r = ui._write_priority({"aging_s": 30})
    assert file.load(f)["runtime"]["priority"]["aging_s"] == 30 and r
