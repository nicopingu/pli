"""Room for the voice assistant during a video (14/11/2026): general model's parallelism reduced, voice memory reserved, voice never blocked.

Simulated child processes, no models: (a) video_parallele_general key, (b) video_reserve_voix, (c) video_pause_voix.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import pli
from pli.gen import config as gen_config
from pli.gen.child_video import GB, Engine
from pli.gen.general_memory import GeneralMemory
from pli.gen.supervisor import Family, Supervisor

SRC = str(Path(pli.__file__).resolve().parent.parent)
JSON = {"content-type": "application/json"}
VARIABLES = ("PLI_GEN_DRAPEAU", "PLI_GEN_DRAPEAU_AUTRES", "PLI_GEN_DRAPEAU_VOIX", "PLI_GEN_DRAPEAU_VIDEO",
             "PLI_GEN_DRAPEAU_AUDIO", "PLI_GEN_BESOIN", "PLI_GEN_VOIX_OCTETS", "PLI_GEN_VOIX_RESERVE_OCTETS",
             "PLI_GEN_ATTENTE_MEMOIRE_S", "FAUX_H3_PAS_S", "FAUX_H3_ECHEC")


def wait(condition, delay=20.0):
    end = time.monotonic() + delay
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def process_state(pid: int) -> str:
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture
def engines():
    done_items: list[Engine] = []

    def make(env, **kw):
        m = Engine("", "", str(env / "s"), simuler=True, **kw)
        done_items.append(m)
        return m
    yield make
    for m in done_items:
        m.stop()


@pytest.fixture
def sup_gen(env, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    monkeypatch.setenv("PLI_GEN_PIDS", str(env / "pids"))
    done_items: list[Supervisor] = []

    def make(audio=None, memory=lambda: 1 << 40, unload=0.0, **kw):
        families = {"video": Family(name="video", port=free_port(), health_delay_s=20, unload_delay_s=unload, argv=[
            sys.executable, "-m", "pli.gen.child_video", "--port", "{port}", "--simuler",
            "--sorties", str(env / "sorties")], memory_bytes=12 * GB)}
        if audio is not None:
            families["audio"] = Family(name="audio", port=free_port(), health_delay_s=20, argv=[
                sys.executable, "-m", "pli.gen.child_sim", "--port", "{port}", *audio],
                memory_bytes=16 * GB)
        kw.setdefault("reserve_bytes", 6 * GB)
        s = Supervisor(families, available_memory=memory, swap_bytes=lambda: 0,
                        flag=str(env / "general.drapeau"), interval_s=0.05, **kw)
        done_items.append(s)
        return s
    yield make
    for s in done_items:
        s.stop()


def video(sup, body=b'{"prompt":"x"}'):
    code, _, raw = sup.relay("video", "POST", "/v1/videos", JSON, body)
    assert code == 202, raw
    return json.loads(raw)["id"]


def video_state(sup, id_):
    return json.loads(sup.relay("video", "GET", f"/v1/videos/{id_}", {}, b"")[2])


# (a) general model parallelism during a video

def test_limit_parallel_on_scheduler_then_back():
    sched = SimpleNamespace(lanes=4)
    m = GeneralMemory(store=None, runtime=None, on_engine=None, scheduler=sched)
    m.limit_parallel(1)
    assert sched.lanes == 1
    m.limit_parallel(8)                     # never more than the original count
    assert sched.lanes == 4
    m.limit_parallel(None)
    assert sched.lanes == 4
    GeneralMemory(store=None, runtime=None, on_engine=None).limit_parallel(1)     # without scheduler: nothing


def test_parallel_reduced_hot_requests_wait_without_refusal():
    from tests.test_lane_server import SlowFakeEngine, make_app

    app = make_app(lanes=2, engine_factory=SlowFakeEngine)
    m = GeneralMemory(store=None, runtime=None, on_engine=None, scheduler=app.scheduler)
    peak = [0]
    end = threading.Event()

    def measure():
        while not end.is_set():
            peak[0] = max(peak[0], app.scheduler.engine.active_count + len(app.scheduler._fills))
            time.sleep(0.0005)

    def batch(n, results):
        gen_child = [threading.Thread(target=lambda i=i: results.append(
            app.chat([{"role": "user", "content": f"question {i}"}], max_tokens=40))) for i in range(n)]
        for f in gen_child:
            f.start()
        for f in gen_child:
            f.join(60)

    try:
        standby = threading.Thread(target=measure, daemon=True)
        standby.start()
        m.limit_parallel(1)
        reduits: list = []
        batch(3, reduits)
        peak_reduced = peak[0]
        m.limit_parallel(None)
        peak[0] = 0
        normal: list = []
        batch(3, normal)
        end.set()
        standby.join(5)
        assert len(reduits) == 3 and all(r.get("content") for r in reduits)      # none refused
        assert peak_reduced == 1                                                   # only one at a time
        assert len(normal) == 3 and app.scheduler.lanes == 2 and peak[0] == 2
    finally:
        end.set()
        app.close()


def test_supervisor_shrinks_general_while_video_runs(sup_gen, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.15")
    appels: list = []
    sup = sup_gen(parallel=appels.append, video_parallel=1)
    id_ = video(sup)
    wait(lambda: appels == [1])
    assert video_state(sup, id_)["status"] == "in_progress"
    wait(lambda: video_state(sup, id_)["status"] == "completed")
    wait(lambda: appels == [1, None])


def test_without_key_nothing_changes(sup_gen, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.05")
    appels: list = []
    sup = sup_gen(audio=[], parallel=appels.append)
    assert sup._env_video() == {}
    id_ = video(sup)
    wait(lambda: video_state(sup, id_)["status"] == "completed")
    time.sleep(0.3)
    assert appels == [] and not os.path.exists(sup.flag_voice) and not os.path.exists(sup.flag_audio)


def test_video_keys_configuration(tmp_path, monkeypatch):
    families = {"audio": {"argv": ["x"], "port": 1, "memory_gb": 16, "reserve_gb": 6},
                "video": {"argv": ["x"], "port": 2, "memory_gb": 12}}
    path = tmp_path / "gen.json"
    monkeypatch.setenv("PLI_GEN_PIDS", str(tmp_path / "pids"))
    monkeypatch.delenv("PLI_GEN_RESERVE_GO", raising=False)
    path.write_text(json.dumps({"families": families}))
    monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
    sup = gen_config.supervisor_from_env()
    try:
        assert (sup.video_parallel, sup.voice_reserve, sup.pause_voice) == (None, False, False)
    finally:
        sup.stop()
    path.write_text(json.dumps({"families": families, "video_parallel_general": 1, "video_reserve_voix": True,
                                  "video_pause_voix": True, "video_memory_wait_s": 900}))
    sup = gen_config.supervisor_from_env()
    try:
        assert (sup.video_parallel, sup.voice_reserve, sup.pause_voice, sup.memory_wait_s) == (1, True, True, 900)
        plus = sup._env_video()
        assert plus["PLI_GEN_VOIX_OCTETS"] == str(22 * GB) and plus["PLI_GEN_VOIX_RESERVE_OCTETS"] == str(6 * GB)
        assert plus["PLI_GEN_DRAPEAU_VIDEO"] == sup.flag_video and plus["PLI_GEN_DRAPEAU_VOIX"] == sup.flag_voice
    finally:
        sup.stop()
    path.write_text(json.dumps({"families": families, "video_parallel_general": 0}))
    with pytest.raises(ValueError):
        gen_config.supervisor_from_env()
    path.write_text(json.dumps({"families": families, "video_reserve_voix": "oui"}))
    with pytest.raises(ValueError):
        gen_config.supervisor_from_env()


# (b) voice reserve

def reserve(env, monkeypatch, wait_s=None):
    audio = env / "general.drapeau.audio"
    need = env / "general.drapeau.besoin"
    monkeypatch.setenv("PLI_GEN_VOIX_OCTETS", str(22 * GB))
    monkeypatch.setenv("PLI_GEN_VOIX_RESERVE_OCTETS", str(6 * GB))
    monkeypatch.setenv("PLI_GEN_DRAPEAU_AUDIO", str(audio))
    monkeypatch.setenv("PLI_GEN_BESOIN", str(need))
    if wait_s is not None:
        monkeypatch.setenv("PLI_GEN_ATTENTE_MEMOIRE_S", str(wait_s))
    return audio, need


def test_video_waits_for_voice_memory_then_starts(env, engines, monkeypatch):
    _, need = reserve(env, monkeypatch)
    free = [30 * GB]
    m = engines(env, available_memory=lambda: free[0])
    t = m.create({"prompt": "x"})                        # 30 GB cover the video alone: accepted
    wait(lambda: t.waiting == "memoire_voix")
    wait(need.exists)
    assert json.loads(need.read_text())["nbytes"] == 4 * GB     # 12 + 16 + 6 - 30
    time.sleep(0.6)
    assert t.status == "queued" and m.view(t)["waiting"] == "memoire_voix"
    free[0] = 34 * GB
    wait(lambda: t.status == "completed")
    assert not need.exists() and t.waiting is None


def test_voice_already_loaded_only_reserve_counts(env, engines, monkeypatch):
    audio, need = reserve(env, monkeypatch)
    audio.write_text("")
    m = engines(env, available_memory=lambda: 18 * GB)        # 12 + 6
    t = m.create({"prompt": "x"})
    wait(lambda: t.status == "completed")
    assert not need.exists()


def test_memory_does_not_come_job_fails_on_memory(env, engines, monkeypatch):
    reserve(env, monkeypatch, wait_s=0.6)
    m = engines(env, available_memory=lambda: 30 * GB)
    t = m.create({"prompt": "x"})
    wait(lambda: t.status == "failed", 10)
    assert t.error_type == "memoire" and "il manque 4.0 Go" in t.error


def test_without_reserve_video_starts_as_before(env, engines):
    m = engines(env, available_memory=lambda: 13 * GB)
    t = m.create({"prompt": "x"})
    wait(lambda: t.status == "completed")


def test_supervisor_makes_general_give_back_for_voice(sup_gen):
    rendus: list = []
    sup = sup_gen(audio=[], voice_reserve=True, release=lambda n: rendus.append(n) or n, give_back=lambda: rendus.append("rendu"),
                  delay_need_s=0.5, unload=300)
    assert sup.relay("video", "GET", "/v1/videos/video_0000000000000000", {}, b"")[0] == 404    # child process started
    with open(sup.need_file, "w") as f:
        json.dump({"nbytes": 4 * GB, "id": "x"}, f)
    wait(lambda: rendus[:1] == [4 * GB])
    wait(lambda: "video" in sup._liberees)
    os.unlink(sup.need_file)
    n = len(rendus)
    time.sleep(0.8)
    assert len(rendus) == n                             # no more need: no more release


def test_loaded_voice_flag_follows_audio_child(sup_gen):
    sup = sup_gen(audio=[], voice_reserve=True, unload=300)
    assert sup.relay("video", "GET", "/v1/videos/video_0000000000000000", {}, b"")[0] == 404
    time.sleep(0.3)
    assert not os.path.exists(sup.flag_audio)
    assert sup.relay("audio", "POST", "/v1/audio/speech", JSON, b"{}")[0] == 200
    wait(lambda: os.path.exists(sup.flag_audio))


def test_reserve_end_to_end_video_child_waits_and_general_gives_back(sup_gen, env, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.05")
    rendus: list = []
    sup = sup_gen(audio=[], voice_reserve=True, release=lambda n: rendus.append(n) or 0, delay_need_s=0.3)
    # the video child process measures 30 GB (--memoire-disponible-go): 4 GB missing for video + voice + reserve
    sup.families["video"].argv += ["--memoire-disponible-go", "30"]
    id_ = video(sup)
    wait(lambda: video_state(sup, id_)["waiting"] == "memoire_voix")
    wait(lambda: rendus and rendus[0] == 4 * GB)
    sup.relay("video", "DELETE", f"/v1/videos/{id_}", {}, b"")
    wait(lambda: video_state(sup, id_)["status"] == "cancelled")


# (c) the voice passes during the video pause

def test_h3_paused_during_voice_flag(env, engines, monkeypatch):
    voice = env / "general.drapeau.voix"
    monkeypatch.setenv("PLI_GEN_DRAPEAU_VOIX", str(voice))
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.1")
    m = engines(env)
    t = m.create({"prompt": "x"})
    wait(lambda: t.phase is not None)
    voice.write_text("")
    wait(lambda: t.paused)
    pid = m.proc.pid
    wait(lambda: process_state(pid).startswith("T"), 5)
    voice.unlink()
    wait(lambda: t.status == "completed")
    assert t.pauses == 1 and not t.paused


def test_a_voice_during_a_video_goes_through_and_pauses_h3(sup_gen, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.2")
    sup = sup_gen(audio=["--etapes", "4", "--duree-etape", "0.25"], pause_voice=True)
    id_ = video(sup)
    wait(lambda: video_state(sup, id_)["status"] == "in_progress" and video_state(sup, id_).get("phase"))
    response: list = []
    worker = threading.Thread(target=lambda: response.append(sup.relay("audio", "POST", "/v1/audio/speech", JSON, b"{}")))
    worker.start()
    wait(lambda: os.path.exists(sup.flag_voice))
    wait(lambda: video_state(sup, id_)["en_pause"], 5)
    worker.join(20)
    assert response and response[0][0] == 200 and not os.path.exists(sup.flag_voice)
    v = wait(lambda: (lambda e: e if e["status"] == "completed" else None)(video_state(sup, id_)))
    assert v["pauses"] >= 1


def test_without_voice_pause_voice_runs_next_to_h3(sup_gen, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.2")
    sup = sup_gen(audio=["--etapes", "2", "--duree-etape", "0.25"])
    id_ = video(sup)
    wait(lambda: video_state(sup, id_)["status"] == "in_progress")
    assert sup.relay("audio", "POST", "/v1/audio/speech", JSON, b"{}")[0] == 200
    v = wait(lambda: (lambda e: e if e["status"] == "completed" else None)(video_state(sup, id_)))
    assert v["pauses"] == 0


def test_with_voice_reserve_video_child_launch_does_not_count_reserve(sup_gen):
    no_model = sup_gen(audio=[], memory=lambda: 13 * GB)
    code, _, body = no_model.relay("video", "GET", "/v1/videos/video_0000000000000000", {}, b"")
    assert code == 503 and json.loads(body)["error"]["type"] == "memoire"            # 12 + 6 > 13: as before
    with_ = sup_gen(audio=[], memory=lambda: 13 * GB, voice_reserve=True)
    assert with_.relay("video", "GET", "/v1/videos/video_0000000000000000", {}, b"")[0] == 404   # started; the job will wait
