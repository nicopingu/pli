"""PLI Video 5 next to the 27B: SSD streaming, queue, SIGSTOP pause on the flag, cancellation, merged LoRAs (simulated)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pli.gen import child_video
from pli.gen.child_video import GB, RequestError, Engine, validate_catalog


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


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("PLI_GEN_DRAPEAU", "PLI_GEN_DRAPEAU_AUTRES", "FAUX_H3_PAS_S", "FAUX_H3_ECHEC", "FAUSSE_FUSION_PAS_S",
                "FAUSSE_FUSION_OCTETS", "FAUSSE_FUSION_ECHEC"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture
def engines():
    done_items: list[Engine] = []

    def make(env, cat=None, **kw):
        m = Engine("", "", str(env / "s"), simuler=True, catalog=cat, **kw)
        done_items.append(m)
        return m
    yield make
    for m in done_items:
        m.stop()


def catalog(env, **plus):
    base = env / "MiniMax-H3"
    base.mkdir(exist_ok=True)
    loras = {}
    for name in ("a", "b", "c", "garde"):
        f = env / "lora" / f"{name}.safetensors"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b"lora")
        loras[name] = {"path": str(f), "force": 1.0, "mode": "sauvegardee" if name == "garde" else "a_la_demande",
                      "size_gb": 100_000 / GB}
    c = {"default": "h3", "models": {"h3": {"path": str(base)}}, "lora": loras,
         "merges_dir": str(env / "sauvegardes"), "cache_merges": str(env / "cache"), "cache_go": 250_000 / GB,
         "fusion": {"margin_gb": 0}}
    c.update(plus)
    return validate_catalog(c)


def argv_h3(m: Engine, t) -> str:
    return open(m._path(t.id, ".mp4"), encoding="utf-8").read()


# streaming and memory

def test_default_streaming_and_memory_need_per_model(env, engines):
    m = engines(env, available_memory=lambda: 13 * GB)
    t = m.create({"prompt": "x"}, general_loaded=True)          # next to the general model: accepted in streaming
    wait(lambda: t.status == "completed")
    assert "--ssd-streaming" in argv_h3(m, t) and t.params["ssd_streaming"] is True
    m2 = engines(env, available_memory=lambda: 11 * GB)
    with pytest.raises(RequestError) as e:
        m2.create({"prompt": "x"})
    assert e.value.code == 503 and e.value.type == "memoire" and "12.0 GB required" in e.value.message


def test_without_streaming_refusal_if_general_loaded_and_resident_need(env, engines):
    m = engines(env, ssd_streaming=False, available_memory=lambda: 50 * GB)
    with pytest.raises(RequestError) as e:
        m.create({"prompt": "x"}, general_loaded=True)
    assert e.value.code == 503 and e.value.type == "general_charge"
    t = m.create({"prompt": "x"})
    wait(lambda: t.status == "completed")
    assert "--ssd-streaming" not in argv_h3(m, t)
    m2 = engines(env, ssd_streaming=False, available_memory=lambda: 30 * GB)
    with pytest.raises(RequestError) as e:
        m2.create({"prompt": "x"})
    assert e.value.type == "memoire" and "43.0 GB required" in e.value.message


# file

def test_queue_of_two_videos_one_at_a_time(env, engines, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.08")
    m = engines(env)
    a, b = m.create({"prompt": "a"}), m.create({"prompt": "b"})
    wait(lambda: a.status == "in_progress")
    view = m.view(b)
    assert view["status"] == "queued" and view["position"] == 1 and view["waiting"] == "file"
    while a.status == "in_progress":
        assert b.status == "queued"
        time.sleep(0.02)
    wait(lambda: b.status == "completed")
    assert a.status == "completed" and a.completed_at <= b.completed_at


def test_an_image_or_voice_in_progress_holds_the_start(env, engines, monkeypatch):
    others = env / "general.drapeau.autres"
    others.write_text("")
    monkeypatch.setenv("PLI_GEN_DRAPEAU_AUTRES", str(others))
    m = engines(env)
    t = m.create({"prompt": "x"})
    wait(lambda: t.waiting == "image_ou_voix")
    time.sleep(0.3)
    assert t.status == "queued"
    others.unlink()
    wait(lambda: t.status == "completed")


# preemption

def test_sigstop_pause_during_flag_then_resume(env, engines, monkeypatch):
    flag = env / "general.drapeau"
    monkeypatch.setenv("PLI_GEN_DRAPEAU", str(flag))
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.1")
    m = engines(env)
    t = m.create({"prompt": "x"})
    wait(lambda: t.phase is not None)
    flag.write_text("")
    wait(lambda: t.paused)
    pid = m.proc.pid
    wait(lambda: process_state(pid).startswith("T"), 5)
    time.sleep(0.1)
    phase = dict(t.phase)
    time.sleep(0.5)
    assert t.phase == phase and t.status == "in_progress"      # nothing progresses during the pause
    flag.unlink()
    wait(lambda: t.status == "completed")
    assert t.pauses == 1 and t.pause_seconds >= 0.4 and not t.paused
    assert m.view(t)["pauses"] == 1


def test_cancel_during_pause(env, engines, monkeypatch):
    flag = env / "general.drapeau"
    monkeypatch.setenv("PLI_GEN_DRAPEAU", str(flag))
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.2")
    m = engines(env)
    t = m.create({"prompt": "x"})
    wait(lambda: t.phase is not None)
    flag.write_text("")
    wait(lambda: t.paused)
    proc = m.proc
    start = time.monotonic()
    assert m.cancel(t.id) is True
    wait(lambda: t.status == "cancelled", 5)
    assert proc.poll() is not None and proc.returncode == -15    # SIGTERM received: the process has been resumed
    assert time.monotonic() - start < 5 and t.error_type == "annulee"
    file_next = m.create({"prompt": "y"})                   # the queue continues (flag still there: waiting)
    time.sleep(0.2)
    assert file_next.status == "queued" and file_next.waiting == "general"
    assert m.cancel(file_next.id) is True and file_next.status == "cancelled"


def test_clean_stop_during_pause(env, engines, monkeypatch):
    flag = env / "general.drapeau"
    monkeypatch.setenv("PLI_GEN_DRAPEAU", str(flag))
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.2")
    m = engines(env)
    t = m.create({"prompt": "x"})
    wait(lambda: t.phase is not None)
    flag.write_text("")
    wait(lambda: t.paused)
    proc = m.proc
    start = time.monotonic()
    m.stop()
    assert proc.poll() is not None and proc.returncode == -15 and time.monotonic() - start < 5
    assert t.status == "failed" and "interrupted" in t.error


# LoRA and fusions

def test_merge_on_demand_then_cache_reuse(env, engines, monkeypatch):
    monkeypatch.setenv("FAUSSE_FUSION_PAS_S", "0.1")
    m = engines(env, catalog(env))
    t = m.create({"prompt": "x", "lora": [{"name": "a"}]})
    wait(lambda: t.step == "fusion" and m.view(t)["phase"]["name"] == "fusion")
    wait(lambda: t.status == "completed")
    assert t.merge["source"] == "nouvelle" and t.merge["mode"] == "a_la_demande"
    assert os.path.dirname(t.merge["path"]) == str(env / "cache") and t.merge_seconds >= 0.3
    assert f"-d {t.merge['path']} " in argv_h3(m, t)
    u = m.create({"prompt": "y", "lora": [{"name": "a", "force": 1.0}]})
    wait(lambda: u.status == "completed")
    assert u.merge == {"path": t.merge["path"], "source": "cache", "mode": "a_la_demande"}
    assert u.merge_seconds < 0.3
    v = m.create({"prompt": "z", "lora": [{"name": "a", "force": 0.5}]})   # autre force : autre fusion
    wait(lambda: v.status == "completed")
    assert v.merge["source"] == "nouvelle" and v.merge["path"] != t.merge["path"]


def test_least_recently_used_eviction(env, engines, monkeypatch):
    monkeypatch.setenv("FAUSSE_FUSION_OCTETS", "100000")          # two fusions fit in 250,000 bytes
    m = engines(env, catalog(env))

    def give_back(name):
        t = m.create({"prompt": name, "lora": [{"name": name}]})
        wait(lambda: t.status in child_video.FINIS)
        assert t.status == "completed", t.error
        time.sleep(0.05)
        return t
    a, b = give_back("a"), give_back("b")
    assert give_back("a").merge["source"] == "cache"               # a becomes the most recent
    c = give_back("c")
    assert os.path.isdir(a.merge["path"]) and os.path.isdir(c.merge["path"])
    assert not os.path.exists(b.merge["path"])                 # b, the least recently used, is evicted


def test_saved_merge_reused_and_never_evicted(env, engines, monkeypatch):
    monkeypatch.setenv("FAUSSE_FUSION_OCTETS", "100000")
    cat = catalog(env)
    existing = env / "modeles" / "MiniMax-H3-style"         # fusion done manually, declared in "fusions"
    existing.mkdir(parents=True)
    (existing / child_video.META_MERGE).write_text(json.dumps(
        {"model": cat["models"]["h3"]["path"], "loras": [{"file": cat["lora"]["b"]["path"], "force": 1.0}]}))
    cat["fusions"] = [str(env / "modeles")]
    m = engines(env, cat)
    t = m.create({"prompt": "x", "lora": [{"name": "b"}]})
    wait(lambda: t.status == "completed")
    assert t.merge["source"] == "sauvegardee" and t.merge["path"] == str(existing)
    assert not os.path.exists(env / "cache")                       # aucune fusion faite
    g = m.create({"prompt": "x", "lora": [{"name": "garde"}]})       # save mode: out of cache, kept
    wait(lambda: g.status == "completed")
    assert g.merge["source"] == "nouvelle" and os.path.dirname(g.merge["path"]) == str(env / "sauvegardes")
    for name in ("a", "c", "b"):
        u = m.create({"prompt": name, "lora": [{"name": name}]})
        wait(lambda: u.status == "completed")
    assert os.path.isdir(g.merge["path"]) and os.path.isdir(existing)
    h = m.create({"prompt": "x", "lora": [{"name": "garde"}]})
    wait(lambda: h.status == "completed")
    assert h.merge == {"path": g.merge["path"], "source": "sauvegardee", "mode": "sauvegardee"}


def test_insufficient_disk_room(env, engines, monkeypatch):
    flag = env / "general.drapeau"
    monkeypatch.setenv("PLI_GEN_DRAPEAU", str(flag))
    place = {"free": 50_000}
    m = engines(env, catalog(env), place_free=lambda d: place["free"])
    with pytest.raises(RequestError) as e:
        m.create({"prompt": "x", "lora": [{"name": "garde"}]})
    assert e.value.code == 507 and e.value.type == "disque" and "insufficient disk space" in e.value.message
    place["free"] = 10**9
    flag.write_text("")                                         # the job waits in the queue
    t = m.create({"prompt": "x", "lora": [{"name": "a"}], "seed": 1})
    place["free"] = 0                                             # space was missing between creation and fusion
    flag.unlink()
    wait(lambda: t.status in child_video.FINIS)
    assert t.status == "failed" and t.error_type == "disque"
    too = catalog(env, cache_go=50_000 / GB)
    m2 = engines(env, too)
    with pytest.raises(RequestError) as e:
        m2.create({"prompt": "x", "lora": [{"name": "a"}]})
    assert e.value.code == 507 and "cache_go" in e.value.message


def test_malformed_lora_requests(env, engines):
    m = engines(env, catalog(env))
    for lora in ([{"name": "a"}, {"name": "b"}], [{"name": "inconnu"}], {"name": "a"}, [{"name": "a", "force": "fort"}]):
        with pytest.raises(RequestError) as e:
            m.create({"prompt": "x", "lora": lora})
        assert e.value.code == 400, lora


def test_cancel_during_merge_erases_partial(env, engines, monkeypatch):
    monkeypatch.setenv("FAUSSE_FUSION_PAS_S", "0.3")
    m = engines(env, catalog(env))
    t = m.create({"prompt": "x", "lora": [{"name": "a"}]})
    wait(lambda: t.step == "fusion" and m.proc is not None)
    assert m.cancel() is True
    wait(lambda: t.status == "cancelled", 5)
    assert not [n for n in os.listdir(env / "cache") if n.endswith(".partiel")]
    assert m.cache_merges() == []


# supervisor and server

def free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def sup_video(env, monkeypatch):
    import pli
    from pli.gen.supervisor import Family, Supervisor
    src = str(Path(pli.__file__).resolve().parent.parent)
    monkeypatch.setenv("PYTHONPATH", src)
    monkeypatch.setenv("PLI_GEN_PIDS", str(env / "pids"))
    done_items = []

    def make(memory=lambda: 1 << 40, image=None):
        families = {"video": Family(name="video", port=free_port(), health_delay_s=20, argv=[
            sys.executable, "-m", "pli.gen.child_video", "--port", "{port}", "--simuler",
            "--sorties", str(env / "sorties")])}
        if image is not None:
            families["image"] = Family(name="image", port=free_port(), health_delay_s=20, argv=[
                sys.executable, "-m", "pli.gen.child_sim", "--port", "{port}", *image], memory_bytes=20 * GB)
        s = Supervisor(families, reserve_bytes=0, available_memory=memory, swap_bytes=lambda: 0,
                        flag=str(env / "general.drapeau"))
        done_items.append(s)
        return s
    yield make
    for s in done_items:
        s.stop()


JSON = {"content-type": "application/json"}


def test_an_image_in_progress_sets_the_flag_of_other_families(sup_video, env):
    sup = sup_video(image=["--etapes", "4", "--duree-etape", "0.25"])
    others = Path(sup.flag_others)
    worker = threading.Thread(target=sup.relay, args=("image", "POST", "/v1/images/generations", JSON, b"{}"))
    worker.start()
    wait(others.exists)
    code, _, body = sup.relay("video", "POST", "/v1/videos", JSON, b'{"prompt":"x"}')
    id_ = json.loads(body)["id"]
    time.sleep(0.3)
    state = json.loads(sup.relay("video", "GET", f"/v1/videos/{id_}", {}, b"")[2])
    assert code == 202 and state["status"] == "queued" and state["waiting"] == "image_ou_voix"
    worker.join(20)
    assert not others.exists()
    wait(lambda: json.loads(sup.relay("video", "GET", f"/v1/videos/{id_}", {}, b"")[2])["status"] == "completed")


def test_delete_cancels_then_removes_job(sup_video, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.5")
    sup = sup_video()
    id_ = json.loads(sup.relay("video", "POST", "/v1/videos", JSON, b'{"prompt":"x"}')[2])["id"]
    wait(lambda: json.loads(sup.relay("video", "GET", f"/v1/videos/{id_}", {}, b"")[2])["status"] == "in_progress")
    code, _, body = sup.relay("video", "DELETE", f"/v1/videos/{id_}", {}, b"")
    assert code == 200 and json.loads(body)["status"] == "cancelled"
    code, _, body = sup.relay("video", "DELETE", f"/v1/videos/{id_}", {}, b"")
    assert code == 200 and json.loads(body) == {"id": id_, "object": "video.deleted", "deleted": True}
    assert sup.relay("video", "GET", f"/v1/videos/{id_}", {}, b"")[0] == 404


def test_a_video_in_progress_is_not_stopped_to_make_room(sup_video, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.3")
    sup = sup_video(memory=lambda: 10 * GB, image=[])
    assert sup.relay("video", "POST", "/v1/videos", JSON, b'{"prompt":"x"}')[0] == 202
    code, _, body = sup.relay("image", "POST", "/v1/images/generations", JSON, b"{}")
    assert code == 503 and json.loads(body)["error"]["type"] == "memoire"
    assert sup.child_state("video")["alive"] is True


def test_a_model_runs_its_own_program_with_its_arguments(env, engines):
    """PLI 7: « h3 » and « h3_args » of a model entry: the MLX engine behind h3.c's command line."""
    base = env / "MiniMax-H3"
    base.mkdir(exist_ok=True)
    c = validate_catalog({"default": "h3", "h3": "/opt/h3.c/h3", "models": {
        "h3": {"path": str(base)},
        "h3mlx": {"path": str(base), "h3": ["{python}", "-m", "pli.gen.h3mlx_cli"],
                  "h3_args": ["--transformer", "~/dit-4bit", "--te-bits", 4]}}})
    m = Engine("/opt/h3.c/h3", "", str(env / "s"), simuler=False, catalog=c)
    try:
        assert m._program("h3") == ["/opt/h3.c/h3"]
        assert m._program("h3mlx") == [sys.executable, "-m", "pli.gen.h3mlx_cli"]
        t = child_video.Travail("v1", {"model": "h3mlx", "prompt": "un chat", "size": "512x512", "frames": 22, "steps": 8})
        argv = m._command(t, str(base))
        assert argv[:3] == [sys.executable, "-m", "pli.gen.h3mlx_cli"] and "-d" in argv and "--frames" in argv
        assert argv[-4:] == ["--transformer", os.path.expanduser("~/dit-4bit"), "--te-bits", "4"]
        t2 = child_video.Travail("v2", {"model": "h3", "prompt": "un chat"})
        assert m._command(t2, str(base))[0] == "/opt/h3.c/h3" and "--transformer" not in m._command(t2, str(base))
    finally:
        m.stop()
    for fake in ({"h3": 3}, {"h3": []}, {"h3_args": "x"}, {"h3_args": [True]}):
        with pytest.raises(ValueError):
            validate_catalog({"default": "x", "models": {"x": {"path": str(base), **fake}}})
