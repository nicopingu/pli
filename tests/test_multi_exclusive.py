"""PLI 7.6 (Nicolas 28/11/2026, "c'est inkling OU qwen pas les 2"): an exclusive model and the 27B never run
together. A call for it sets the 27B aside; a call for the 27B stops it; its idle stop brings the 27B back."""

from __future__ import annotations

import pytest

from pli.gen import external, multi, gate
from tests.test_gen_multi import factory  # noqa: F401 - the fixture
from tests.test_gen_parent import call, wait

EXCLUSIVE = "exclusive = true\ncharger_au_demarrage = false\n"


def chat(p, model="qwen"):
    return call(p.port, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "x"}]})


def test_27b_yields_then_comes_back(factory):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = p.router
    x = p.externes["aiguilleur"]
    assert r.exclusifs == ["aiguilleur"] and x.state == external.STOPPED
    assert chat(p)[0] == 200 and p.gate.state == gate.LOADED
    assert chat(p, "petit")[0] == 200                     # the 27B made way, then the exclusive model answered
    assert r.par_exclusive and r.unload_manuel and p.gate.state == gate.DE_COTE and x.state == external.READY
    assert r.bascules_exclusive == 1 and any(e["event"] == "exclusif" for e in p.watcher.log.derniers())
    assert chat(p)[0] == 200                              # the 27B: the exclusive model stops first
    assert x.state == external.STOPPED and p.gate.state == gate.LOADED and not r.par_exclusive


def test_exclusive_model_stop_brings_back_27b(factory):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = p.router
    x = p.externes["aiguilleur"]
    assert chat(p, "petit")[0] == 200 and p.gate.state == gate.DE_COTE
    assert r.check_inactivity() is None                # it runs: the 27B stays aside
    x.stop()                                           # its idle stop, for instance
    assert r.check_inactivity() == "reveil"
    wait(lambda: p.gate.state == gate.LOADED and not r.unload_manuel, message="27B back")


def test_an_exclusive_model_does_not_leave_with_the_27b(tmp_path):
    f = tmp_path / "multi.toml"
    f.write_text("""
[multi]
dossier_etat = "%s"
[principal]
nom = "qwen"
[[modele]]
nom = "inkling"
port = 10002
commande = ["x", "{port}"]
exclusive = true
""" % (tmp_path / "etat"))
    with pytest.raises(ValueError, match="exclusive"):
        multi.load_config(str(f))


def test_router_does_not_wake_27b_during_exclusive_model(factory):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = p.router
    r.m["wake_by"] = ["aiguilleur"]
    assert chat(p, "petit")[0] == 200 and r.par_exclusive
    assert r.reveils == 0 and p.gate.state == gate.DE_COTE


# PLI 7.6 (Nicolas 28/11 « le dernier servi reste »): keep_last_served


def _keep(p, tmp):
    r = p.router
    r.keep_last = True
    r._file_last = str(tmp / "last_served")
    for n in r.exclusifs:
        p.externes[n].idle_s = 0.0
    return r


def test_last_served_stays_and_is_noted(factory, tmp_path):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = _keep(p, tmp_path)
    assert chat(p, "petit")[0] == 200 and p.gate.state == gate.DE_COTE
    assert (tmp_path / "last_served").read_text().strip() == "aiguilleur" and r.last_served() == "aiguilleur"
    assert r.check_inactivity() is None and p.externes["aiguilleur"].state == external.READY
    assert chat(p)[0] == 200 and p.gate.state == gate.LOADED    # the 27B asked for: it comes back
    assert (tmp_path / "last_served").read_text().strip() == r.main_name


def test_at_startup_last_served_exclusive_is_loaded(factory, tmp_path):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False, start=False)
    r = _keep(p, tmp_path)
    (tmp_path / "last_served").write_text("aiguilleur\n")
    p.start()
    x = p.externes["aiguilleur"]
    wait(lambda: x.state == external.READY and p.gate.state == gate.DE_COTE, message="exclusive model at start")
    assert r.par_exclusive and r.unload_manuel
    assert r.check_inactivity() is None                       # it stays: no return to the 27B
    assert chat(p, "petit")[0] == 200


def test_without_file_the_27b(factory, tmp_path):
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False, start=False)
    r = _keep(p, tmp_path)
    assert r.last_served() == r.main_name
    (tmp_path / "last_served").write_text("inconnu\n")
    assert r.last_served() == r.main_name


def test_a_request_at_the_door_does_not_hold_the_27b_return(factory, monkeypatch):
    """05/12/2026: a second request for the exclusive model, counted (take) but still at the door, held the 27B's return
    for WAIT_RETURN_S, and every request with it (the return held the lock that request waited for)."""

    import threading
    import time

    monkeypatch.setattr(multi, "WAIT_RETURN_S", 5.0)
    p = factory(extra_ext=EXCLUSIVE, wait_ext=False)
    r = p.router
    x = p.externes["aiguilleur"]
    assert chat(p, "petit")[0] == 200 and r.par_exclusive and x.inside == 0
    x.take()                                              # a request for it, before the door
    t0 = time.monotonic()
    r._give_back_room()
    assert time.monotonic() - t0 < 2 and x.state == external.STOPPED
    done = []
    with r._lock_exclusive:                               # a return in progress: the door answers at once
        r.return_en_cours = True
        th = threading.Thread(target=lambda: done.append(r.yield_main(x)), daemon=True)
        th.start()
        th.join(2)
        r.return_en_cours = False
    assert done == [False]
    x.give_back()
