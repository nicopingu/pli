"""Génération vidéo (PLI 5) : fils vidéo simulé, général chargé (streaming ou refus), drapeau, arrêt, orphelins, /health."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import pli
from pli.gen import child_video
from pli.gen.supervisor import Family, Supervisor
from pli.server.http import Server, make_handler

SRC = str(Path(pli.__file__).resolve().parent.parent)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        c.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    finally:
        c.close()


def wait(condition, delay=20.0):
    end = time.monotonic() + delay
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def video_family(tmp_path, **plus):
    return Family(
        name="video", port=free_port(), memory_bytes=0, health_delay_s=20, unload_delay_s=plus.pop("delai", 300),
        argv=[sys.executable, "-m", "pli.gen.child_video", "--port", "{port}", "--simuler",
              "--sorties", str(tmp_path / "sorties")], **plus)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    monkeypatch.setenv("PLI_GEN_PIDS", str(tmp_path / "pids"))
    monkeypatch.delenv("PLI_GEN_VIDEO_AVEC_GENERAL", raising=False)
    monkeypatch.delenv("PLI_GEN_DRAPEAU", raising=False)
    return tmp_path


@pytest.fixture
def supervisor(env):
    sups = []

    def make(**plus):
        s = Supervisor({"video": video_family(env, **plus.pop("family", {}))}, reserve_bytes=0,
                        available_memory=lambda: 1 << 40, swap_bytes=lambda: 0, **plus)
        sups.append(s)
        return s
    yield make
    for s in sups:
        s.stop()


@contextmanager
def server(app):
    srv = Server(("127.0.0.1", 0), make_handler(app))
    worker = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    worker.start()
    try:
        yield srv.server_port
    finally:
        srv.shutdown()
        srv.server_close()
        worker.join(2)
        gen = getattr(app, "gen", None)
        if gen is not None:
            gen.stop()


@pytest.fixture
def config(env, monkeypatch):
    path = env / "gen.json"
    path.write_text(json.dumps({"reserve_gb": 0, "families": {"video": {
        "argv": ["{python}", "-m", "pli.gen.child_video", "--port", "{port}", "--simuler",
                 "--sorties", str(env / "sorties")],
        "port": free_port(), "memory_gb": 0, "sante_delai_s": 20, "unload_delay_s": 300}}}))
    monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
    monkeypatch.setenv("PLI_GEN_RESERVE_GO", "0")
    monkeypatch.setenv("PLI_GEN", "1")


def make_app(**plus):
    return SimpleNamespace(served="f", served_name="f", model_ids=["f"], max_batch_size=1, auth=None, **plus)


def wait_status(port, id_, wanted, delay=20.0):
    def read():
        state = json.loads(call(port, "GET", f"/v1/videos/{id_}")[2])
        return state if state["status"] in wanted else None
    return wait(read, delay)


# end-to-end by the HTTP server

def test_simulated_job_end_to_end(config):
    with server(make_app()) as port:
        code, _, body = call(port, "POST", "/v1/videos", {"prompt": "a hummingbird", "seconds": 2, "size": "512x512",
                                                              "steps": 5, "seed": 7, "reuse": 2, "layers": 45})
        cree = json.loads(body)
        assert code == 202 and cree["status"] == "queued" and cree["id"].startswith("video_")
        finished = wait_status(port, cree["id"], {"completed", "failed"})
        assert finished["status"] == "completed" and finished["progress"] == 1.0 and finished["error"] is None
        code, type_, content = call(port, "GET", f"/v1/videos/{cree['id']}/content")
        assert code == 200 and type_ == "video/mp4"
        line = content.decode()
        assert line.startswith("MP4-SIMULE") and "--seconds 2" in line and "--width 512 --height 512" in line
        assert "--steps 5" in line and "--seed 7" in line and "--reuse 2" in line and "--layers 45" in line
        assert call(port, "GET", "/v1/videos/video_0000000000000000")[0] == 404
        assert call(port, "GET", "/v1/videos/inconnu")[0] == 404


def test_malformed_requests_refused_with_400(config):
    with server(make_app()) as port:
        for body in ({}, {"prompt": "x", "seconds": 1, "frames": 5}, {"prompt": "x", "size": "grand"},
                      {"prompt": "x", "steps": "a lot"}, {"prompt": "x", "first_frame": "!!not-base64"}):
            assert call(port, "POST", "/v1/videos", body)[0] == 400, body


def test_start_and_end_images_forwarded(config, env):
    import base64
    img = base64.b64encode(b"png").decode()
    with server(make_app()) as port:
        cree = json.loads(call(port, "POST", "/v1/videos", {"prompt": "x", "frames": 22, "first_frame": img,
                                                             "last_frame": "data:image/png;base64," + img})[2])
        wait_status(port, cree["id"], {"completed"})
        line = call(port, "GET", f"/v1/videos/{cree['id']}/content")[2].decode()
        assert "--frames 22" in line and ".first_frame" in line and ".last_frame" in line


def test_accepted_next_to_general_in_streaming(config):
    with server(make_app(scheduler=object())) as port:
        code, _, body = call(port, "POST", "/v1/videos", {"prompt": "x"})
        assert code == 202, body
        id_ = json.loads(body)["id"]
        wait_status(port, id_, {"completed"})
        assert "--ssd-streaming" in call(port, "GET", f"/v1/videos/{id_}/content")[2].decode()


def test_refusal_503_when_general_is_loaded_without_streaming(config, env, monkeypatch):
    path = env / "gen.json"
    data = json.loads(path.read_text())
    data["families"]["video"]["argv"] += ["--ssd-streaming", "non"]
    path.write_text(json.dumps(data))
    with server(make_app(scheduler=object())) as port:
        code, _, body = call(port, "POST", "/v1/videos", {"prompt": "x"})
        assert code == 503 and json.loads(body)["error"]["type"] == "general_charge"
        monkeypatch.setenv("PLI_GEN_VIDEO_AVEC_GENERAL", "1")
        code, _, body = call(port, "POST", "/v1/videos", {"prompt": "x"})
        assert code == 202
        id_ = json.loads(body)["id"]
        wait_status(port, id_, {"completed"})
        assert "--ssd-streaming" not in call(port, "GET", f"/v1/videos/{id_}/content")[2].decode()
    with server(make_app()) as port:                       # general model unloaded: accepted without streaming
        assert call(port, "POST", "/v1/videos", {"prompt": "x"})[0] == 202


def test_delete_by_server_cancels_job(config, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.5")
    with server(make_app()) as port:
        id_ = json.loads(call(port, "POST", "/v1/videos", {"prompt": "x"})[2])["id"]
        wait_status(port, id_, {"in_progress"})
        code, _, body = call(port, "DELETE", f"/v1/videos/{id_}")
        assert code == 200 and json.loads(body)["status"] == "cancelled"
        assert call(port, "GET", f"/v1/videos/{id_}")[0] == 200


def test_without_pli_gen_video_routes_are_unknown(config, monkeypatch):
    monkeypatch.delenv("PLI_GEN")
    with server(make_app()) as port:
        assert call(port, "GET", "/v1/videos/video_0123456789abcdef")[0] == 404
        assert call(port, "POST", "/v1/videos", {"prompt": "x"})[0] == 404


def test_health_with_and_without_pli_gen(config, monkeypatch):
    with server(make_app()) as port:
        before = json.loads(call(port, "GET", "/health")[2])["gen"]["video"]
        assert before["state"] == "arrete" and before["pid"] is None and before["memory_bytes"] == 0
        cree = json.loads(call(port, "POST", "/v1/videos", {"prompt": "x"})[2])
        wait_status(port, cree["id"], {"completed"})
        after = json.loads(call(port, "GET", "/health")[2])["gen"]["video"]
        assert after["state"] == "pret" and isinstance(after["pid"], int) and after["last_used"] > 0
    monkeypatch.delenv("PLI_GEN")
    with server(make_app()) as port:
        assert "gen" not in json.loads(call(port, "GET", "/health")[2])


# video child process only

def engine(env, **plus):
    return child_video.Engine("", "", str(env / "s"), simuler=True, **plus)


def test_flag_delays_start_of_next_job(env, monkeypatch):
    flag = env / "general.drapeau"
    flag.write_text("")
    monkeypatch.setenv("PLI_GEN_DRAPEAU", str(flag))
    m = engine(env)
    try:
        t = m.create({"prompt": "x"})
        time.sleep(0.6)
        assert t.status == "queued"
        flag.unlink()
        wait(lambda: t.status == "completed")
    finally:
        m.stop()


def test_flag_raised_during_a_job_pauses_it_and_holds_the_next(env, monkeypatch):
    flag = env / "general.drapeau"
    monkeypatch.setenv("PLI_GEN_DRAPEAU", str(flag))
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.1")
    m = engine(env)
    try:
        a = m.create({"prompt": "a"})
        wait(lambda: a.status == "in_progress")
        flag.write_text("")
        b = m.create({"prompt": "b"})
        wait(lambda: a.paused)
        time.sleep(0.4)
        assert a.status == "in_progress" and b.status == "queued"
        flag.unlink()
        wait(lambda: b.status == "completed")
        assert a.status == "completed" and a.pauses == 1
    finally:
        m.stop()


def test_progress_read_from_h3_output_and_failure_reported(env, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.15")
    m = engine(env)
    try:
        t = m.create({"prompt": "x"})
        wait(lambda: t.phase and t.phase["name"] == "denoise" and 0 < t.progress < 1)
        wait(lambda: t.status == "completed")
        assert t.progress == 1.0
        monkeypatch.setenv("FAUX_H3_ECHEC", "1")
        monkeypatch.setenv("FAUX_H3_PAS_S", "0")
        u = m.create({"prompt": "y"})
        wait(lambda: u.status == "failed")
        assert "code 2" in u.error and "echec simule" in u.error
    finally:
        m.stop()


def test_an_interrupted_job_is_reread_as_failure(env):
    m = engine(env)
    t = m.create({"prompt": "x"})
    wait(lambda: t.status == "completed")
    m.stop()
    old = json.loads((env / "s" / f"{t.id}.json").read_text())
    old["status"] = "in_progress"
    (env / "s" / f"{t.id}.json").write_text(json.dumps(old))
    m2 = engine(env)
    try:
        assert m2.jobs[t.id].status == "failed" and "interrupted" in m2.jobs[t.id].error
    finally:
        m2.stop()


# superviseur

def h3_vivants(env):
    return subprocess.run(["pgrep", "-f", str(env / "sorties")], capture_output=True, text=True).stdout.split()


def test_clean_stop_kills_child_and_its_h3(supervisor, env, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "2")
    sup = supervisor()
    code, _, body = sup.relay("video", "POST", "/v1/videos", {"content-type": "application/json"}, b'{"prompt":"x"}')
    assert code == 202
    wait(lambda: len(h3_vivants(env)) >= 2)            # the child and its fake h3
    sup.stop()
    wait(lambda: not h3_vivants(env), 15)
    assert sup.child_state("video")["alive"] is False


def test_zero_delay_stops_child_after_work_not_during(supervisor, env, monkeypatch):
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.25")
    sup = supervisor(family={"delai": 0}, interval_s=0.1)
    code, _, body = sup.relay("video", "POST", "/v1/videos", {"content-type": "application/json"}, b'{"prompt":"x"}')
    id_ = json.loads(body)["id"]
    time.sleep(1.0)                                     # sweeps pass during the job
    assert sup.child_state("video")["alive"] is True
    wait(lambda: sup.child_state("video")["alive"] is False)
    assert (env / "sorties" / f"{id_}.mp4").exists()


def test_cleanup_of_orphans_from_a_previous_launch(env):
    fam = video_family(env)
    argv = [sys.executable, "-c", "import time; time.sleep(60)", str(env), "{port}"]
    fam.argv = argv
    orphan = subprocess.Popen([a.replace("{port}", str(fam.port)) for a in argv], start_new_session=True)
    # Just after Popen, ps may still show the parent command (before exec): wait for the real command.
    wait(lambda: "time.sleep(60)" in subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(orphan.pid)],
                                                         capture_output=True, text=True).stdout, 5)
    os.makedirs(env / "pids")
    (env / "pids" / f"video-{fam.port}.pid").write_text(
        json.dumps({"pid": orphan.pid, "argv": [a.replace("{port}", str(fam.port)) for a in argv]}))
    sup = Supervisor({"video": fam}, reserve_bytes=0)
    try:
        assert sup.orphelins_tues == ["video"]
        assert orphan.wait(timeout=10) is not None
        assert not (env / "pids" / f"video-{fam.port}.pid").exists()
    finally:
        sup.stop()
        if orphan.poll() is None:
            orphan.kill()


def test_a_pid_reused_by_another_program_is_left_alone(env):
    fam = video_family(env)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    os.makedirs(env / "pids")
    (env / "pids" / f"video-{fam.port}.pid").write_text(json.dumps({"pid": other.pid, "argv": fam.argv}))
    sup = Supervisor({"video": fam}, reserve_bytes=0)
    try:
        assert sup.orphelins_tues == []
        assert other.poll() is None
    finally:
        sup.stop()
        other.kill()
        other.wait()


def test_loaded_general_decided_on_app():
    from pli.gen import routes
    assert routes.general_loaded(SimpleNamespace(scheduler=object())) is True
    assert routes.general_loaded(SimpleNamespace()) is False
    assert routes.general_loaded(SimpleNamespace(scheduler=object(), general_loaded=lambda: False)) is False
