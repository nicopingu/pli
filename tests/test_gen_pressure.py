"""PLI 6.1.2: the general model set aside under memory pressure instead of stopping the generation child."""

from __future__ import annotations

import json
import threading
import time

from test_gen_supervisor import GB, MB, call, wait, factory, family  # noqa: F401 - fixture


def _sup(factory, steps=60, **kw):
    kw.setdefault("keep_general", "selon_memoire")   # PLI 7.2 (R4): the 27B is kept by default; these tests are about the set-aside
    swap, available, appels = [0], [30 * GB], []
    general = {"charge": True}

    def set_aside(nbytes):
        appels.append(("cote", nbytes))
        general["charge"] = False
        available[0] = 30 * GB
        return 18 * GB

    def give_back():
        appels.append(("rendu",))
        general["charge"] = True

    sup = factory([family("video", "--etapes", steps, "--duree-etape", 0.05, unload_delay_s=0.5)], swap_bytes=lambda: swap[0],
                   available_memory=lambda: available[0], interval_s=0.05, swap_threshold_bytes=100 * MB,
                   swap_available_min_bytes=4 * GB, set_aside=set_aside, give_back=give_back, **kw)
    sup.general_loaded = lambda: general["charge"]
    return sup, swap, available, appels, general


def _launch(sup):
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("r", call(sup, "video", "/v1/images/generations")))
    t.start()
    assert wait(lambda: sup._states["video"].running == 1)
    return t, res


def test_under_pressure_general_leaves_and_child_stays(factory):
    sup, swap, available, appels, _ = _sup(factory, pressure=True)
    sup.pending_text = lambda: 0
    sup.priority_text = lambda: False
    t, res = _launch(sup)
    swap[0], available[0] = 5 * GB, 2 * GB
    t.join(20)
    assert res["r"][0] == 200
    assert appels and appels[0][0] == "cote" and sup.mises_de_cote_pression == 1
    assert wait(lambda: ("rendu",) in appels)              # back once the child is gone


def test_swap_alone_suffices_even_with_available_memory(factory):
    """PLI 6.1.3: macOS swaps early and keeps memory available; the swap growth alone sets the general model aside."""

    sup, swap, available, appels, _ = _sup(factory, pressure=True, swap_pressure_bytes=1 * GB)
    sup.pending_text = lambda: 0
    sup.priority_text = lambda: False
    t, res = _launch(sup)
    swap[0], available[0] = 3 * GB, 9 * GB                       # +3 GB of swap, 9 GB still available (essai of 25/11)
    t.join(20)
    assert res["r"][0] == 200 and sup.mises_de_cote_pression == 1


def test_a_job_without_open_request_is_watched(factory):
    """PLI 6.1.3: a video job runs after its POST was answered (no request open): its swap growth sets the general
    model aside too, as long as the child says it is busy."""

    busy = [False]
    swap, available, appels = [0], [30 * GB], []

    def set_aside(nbytes):
        appels.append(("cote", nbytes)); return 18 * GB

    fam = family("video", "--etapes", 1, "--duree-etape", 0.01, unload_delay_s=60)
    fam.busy = lambda f: busy[0]
    sup = factory([fam], swap_bytes=lambda: swap[0], available_memory=lambda: available[0], interval_s=0.05,
                   swap_threshold_bytes=100 * MB, swap_available_min_bytes=4 * GB, set_aside=set_aside,
                   give_back=lambda: appels.append(("rendu",)), pressure=True, swap_pressure_bytes=1 * GB,
                   keep_general="selon_memoire")
    sup.general_loaded = lambda: True
    sup.pending_text = lambda: 0
    sup.priority_text = lambda: False
    assert call(sup, "video", "/v1/images/generations")[0] == 200      # the POST is over, the child stays
    assert sup._states["video"].running == 0
    swap[0] = 3 * GB
    time.sleep(0.5)
    assert not appels                                                  # not busy: nothing moves
    busy[0] = True
    assert wait(lambda: sup.mises_de_cote_pression == 1, 5)


def test_below_pressure_threshold_nothing_moves(factory):
    sup, swap, available, appels, _ = _sup(factory, pressure=True, swap_pressure_bytes=4 * GB)
    sup.pending_text = lambda: 0
    sup.priority_text = lambda: False
    t, res = _launch(sup)
    swap[0], available[0] = 2 * GB, 9 * GB
    t.join(20)
    assert res["r"][0] == 200 and not appels


def test_without_the_option_child_is_stopped_as_before(factory):
    sup, swap, available, appels, _ = _sup(factory, steps=100)
    t, res = _launch(sup)
    swap[0], available[0] = 5 * GB, 2 * GB
    t.join(20)
    assert res["r"][0] == 502 and json.loads(res["r"][2])["error"]["type"] == "echange"
    assert not appels


def test_a_present_level_1_keeps_the_old_rule(factory):
    sup, swap, available, appels, _ = _sup(factory, steps=100, pressure=True)
    sup.pending_text = lambda: 0
    sup.priority_text = lambda: True
    t, res = _launch(sup)
    swap[0], available[0] = 5 * GB, 2 * GB
    t.join(20)
    assert res["r"][0] == 502 and not appels


def test_waiting_text_gets_general_back_after_the_slice(factory):
    sup, swap, available, appels, _ = _sup(factory, steps=100, pressure=True, pression_slice_s=1.0,
                                           pression_slice_max_s=4.0)
    attend = [0]
    sup.pending_text = lambda: attend[0]
    sup.priority_text = lambda: False
    t, res = _launch(sup)
    swap[0], available[0] = 5 * GB, 2 * GB
    assert wait(lambda: sup.mises_de_cote_pression == 1)
    attend[0] = 1
    start = time.monotonic()
    assert wait(lambda: ("rendu",) in appels, 5)
    assert time.monotonic() - start >= 0.5                     # waited for the slice, not at once
    assert sup.child_state("video")["alive"]                    # the generation goes on
    assert sup.pressure_view()["slice_s"] == 2.0              # doubled for the next time
    t.join(20)
    assert res["r"][0] == 200


def test_a_level_1_takes_general_back_right_away(factory):
    sup, swap, available, appels, _ = _sup(factory, steps=100, pressure=True, pression_slice_s=60.0)
    prio = [False]
    sup.pending_text = lambda: 1 if prio[0] else 0
    sup.priority_text = lambda: prio[0]
    t, res = _launch(sup)
    swap[0], available[0] = 5 * GB, 2 * GB
    assert wait(lambda: sup.mises_de_cote_pression == 1)
    prio[0] = True
    assert wait(lambda: ("rendu",) in appels, 3)
    assert sup.pressure_view()["slice_s"] == 60.0             # a level 1 return does not double the slice
    t.join(20)
    assert res["r"][0] == 200


def test_pressure_configuration(tmp_path, monkeypatch):
    from pli.gen.config import supervisor_from_env

    f = tmp_path / "gen.json"
    f.write_text(json.dumps({"families": {"image": {"argv": ["x"], "port": 1, "memory_gb": 1}}, "set_aside_pressure": True, "pression_tranche_s": 90,
                             "pression_tranche_max_s": 300}))
    monkeypatch.setenv("PLI_GEN_CONFIG", str(f))
    sup = supervisor_from_env()
    try:
        assert sup.pressure and sup.pression_slice_s == 90 and sup.pression_slice_max_s == 300
    finally:
        sup.stop()
