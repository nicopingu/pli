"""PLI 6 lot 2: movements and activity of the models, light machine measure (gen/movements.py, webui/measure.py)."""

from __future__ import annotations

import json
import os
import stat
import sys
import time

from pli.gen import movements as mv
from pli.gen import gate
from pli.webui import measure
from tests.test_gen_multi import factory  # noqa: F401 - the fixture
from tests.test_gen_parent import call, wait
from tests.test_web_ui_parent import page


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_tracking_loading_set_aside_resume_unloading():
    h = Clock()
    j = mv.MovementLog(clock=h)
    s = mv.Tracker(j, clock=h)
    s.observer("qwen", mv.STOPPED, "texte")                      # first reading: a state, no movement
    s.observer("gen:image", mv.READY, "image")
    assert j.derniers() == []
    s.observer("qwen", mv.LOADING, "texte")
    h.t += 42
    s.observer("qwen", mv.READY, "texte")
    h.t += 100
    s.observer("qwen", mv.DE_COTE, "texte")
    h.t += 30
    s.observer("qwen", mv.RESUME, "texte")
    h.t += 12
    s.observer("qwen", mv.READY, "texte")
    s.observer("qwen", mv.READY, "texte")                        # no change: nothing
    h.t += 5
    s.observer("gen:image", mv.STOPPED, "image")
    ev = [(e["model"], e["event"], e.get("duration_s"), e.get("absent_s")) for e in j.derniers()]
    assert ev == [("qwen", "chargement", None, None), ("qwen", "charge", 42.0, None),
                  ("qwen", "mise_de_cote", None, None), ("qwen", "reprise", None, None),
                  ("qwen", "repris", 12.0, 42.0), ("gen:image", "decharge", None, None)]
    assert j.derniers()[2]["after_s"] == 100.0 and j.derniers()[-1]["after_s"] == 189.0


def test_bounded_log_and_event_log(monkeypatch, tmp_path):
    vus = []
    from pli.additions import events
    monkeypatch.setattr(events, "active", lambda: True)
    monkeypatch.setattr(events, "ev", lambda action, **f: vus.append((action, f)))
    j = mv.MovementLog(kept=3)
    for i in range(5):
        j.noter("m", "charge", duration_s=i)
    assert [e["duration_s"] for e in j.derniers()] == [2, 3, 4]
    assert vus[-1] == ("model_move", {"model": "m", "event": "charge", "duration_s": 4})


def test_activity_per_model():
    health = {"model": "qwen", "requests": [{"state": "prefilling"}, {"state": "decoding"}, {"state": "waiting"}],
             "general_state": {"state": "charge", "pending": 2},
             "gen": {"audio": {"state": "calcule", "task": "synthese", "voice": "shyrka-mini"},
                     "image": {"state": "chargement", "real_model": "krea2"}, "video": {"state": "arrete"}}}
    lines = mv.activity(health, [{"model": "aiguilleur", "state": "ready"}], environ={"PLI_ANE_FFN": "1"})
    by = {l.get("family") or l["model"]: l for l in lines}
    assert by["qwen"] == {"model": "qwen", "genre": "texte", "done": "ecriture", "resource": "GPU+ANE",
                           "reading": 1, "write": 1, "waiting": 3}
    assert by["aiguilleur"]["done"] == "pret" and by["aiguilleur"]["resource"] == "GPU"
    assert by["audio"]["genre"] == "voix" and by["audio"]["resource"] == "CPU" and by["audio"]["done"] == "calcul"
    assert by["image"]["model"] == "krea2" and by["image"]["done"] == "chargement" and by["image"]["resource"] == "GPU"
    assert by["video"]["done"] == "arrete"
    health["gen"] = {"audio": {"state": "calcule", "task": "transcription"}}
    health["general_state"] = {"state": "de_cote"}
    lines = mv.activity(health, [], environ={})
    assert lines[0]["done"] == "de_cote" and lines[0]["resource"] == "GPU"
    assert lines[1]["genre"] == "transcription" and lines[1]["resource"] == "GPU"


def test_parent_notes_movements_and_shows_them_in_health_and_page(factory):
    p = factory()
    page(p)
    p.watcher.read()
    assert p.child.set_aside()
    wait(lambda: p.gate.state == gate.DE_COTE, message="set aside")
    p.watcher.read()
    p.child.resume()
    wait(lambda: p.gate.state == gate.LOADED, message="back")
    p.watcher.read()
    evs = [e["event"] for e in p.watcher.log.derniers() if e["model"] == "qwen"]
    assert "mise_de_cote" in evs and "repris" in evs
    code, _, body = call(p.port, "/upstream/qwen/health", method="GET")
    d = json.loads(body)
    assert code == 200 and any(e["event"] == "repris" for e in d["movements"])
    assert {a["model"] for a in d["activity"]} >= {"faux", "aiguilleur"}
    code, _, body = call(p.port, "/ui/api/state", method="GET", headers={"Host": "127.0.0.1"})
    s = json.loads(body)
    assert s["movements"][0]["event"] == "repris" and s["activity"] and "machine_live" in s


def fake_macmon(tmp_path):
    f = tmp_path / "macmon"
    sample = {"cpu_usage_pct": 0.25, "pcpu_active_ratio": 0.2, "ecpu_active_ratio": 0.3, "gpu_active_ratio": 1.0,
                   "gpu_power": 73.2, "cpu_power": 1.5, "ane_power": 0.4, "all_power": 75.1, "sys_power": 120,
                   "memory": {"ram_total": 68719476736, "ram_usage": 37249105920, "swap_usage": 0},
                   "temp": {"cpu_temp_avg": 44.9, "gpu_temp_avg": 48.4}, "timestamp": "t"}
    f.write_text(f"#!{sys.executable}\nimport json, sys, time\n"
                 f"open({str(tmp_path / 'argv')!r}, 'w').write(' '.join(sys.argv[1:]))\n"
                 f"while True:\n    print(json.dumps({sample!r}), flush=True)\n    time.sleep(0.05)\n")
    f.chmod(f.stat().st_mode | stat.S_IXUSR)
    return f


def test_measurement_runs_only_during_prefill(tmp_path):
    f = fake_macmon(tmp_path)
    m = measure.Sampler(str(f), stop_s=0.6)
    try:
        r = m.read()
        assert r["available"] and m.runs()
        wait(lambda: m.read()["sample"] is not None, message="sample")
        x = m.read()["sample"]
        assert x["gpu_pct"] == 100.0 and x["ane_w"] == 0.4 and x["ane_active"] and x["cpu_pct"] == 25.0
        assert (tmp_path / "argv").read_text() == "pipe -i 1000"
        wait(lambda: not m.runs(), delay=5, message="stopped once nobody reads")
        m.read()
        assert m.runs()                                        # a new reading starts it again
    finally:
        m.stop()


def test_measurement_without_macmon(monkeypatch):
    monkeypatch.setattr(measure, "find", lambda: None)
    r = measure.Sampler().read()
    assert r == {"available": False, "how": "brew install macmon (MIT, no sudo)"}
