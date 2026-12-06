"""PLI 5.8.2 (not numbered yet): what /health and the event log say of voice, image and video generations.

Simulated children only (gen/child_sim.py, child_audio.py / child_image.py / child_video.py --simuler): no MLX, no model.
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import pli
from pli.gen import activity as model_activity
from pli.gen import child_audio, child_image
from pli.gen.activity import Activity
from pli.gen.supervisor import GB, Family, Supervisor, task_of

SRC = str(Path(pli.__file__).resolve().parent.parent)
JSON = {"Content-Type": "application/json"}
SECRET = "texte-secret-de-la-demande-4242"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def wait(condition, delay=15.0):
    end = time.monotonic() + delay
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


# ---------------------------------------------------------------- Activity

class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def test_activity_one_line_per_step_without_text(tmp_path):
    path, h = tmp_path / "ev.jsonl", Clock()
    a = Activity("image", str(path), h)
    with a.follow("gen-abc", "image", real_model="qwen21", model_path="Qwen-Image-2.1", lora=["lightning-v1"]) as act:
        a.state("chargement", {"name": "poids", "done": 0, "total": None})
        h.advance(2.0)
        a.state("fusion_lora", {"name": "lora", "done": 0, "total": 1})
        h.advance(1.0)
        a.state("chargement", {"name": "poids", "done": 0, "total": None})
        h.advance(0.5)
        a.state("calcule")
        for i in range(10):                     # 10 steps in 0.5 s: one line at most
            h.advance(0.05)
            a.step("diffusion", i + 1, 10)
        h.advance(1.5)
        a.step("diffusion", 10, 10)
        act.end("ok", nbytes=1234)
    actions = [e["a"] for e in lines(path)]
    assert actions == ["gen_load_start", "gen_load_end", "gen_lora_start", "gen_lora_end", "gen_load_start",
                       "gen_load_end", "gen_start", "gen_step", "gen_step", "gen_done"]
    for e in lines(path):
        assert e["req"] == "gen-abc" and e["family"] == "image" and e["task"] == "image"
        assert e["real_model"] == "qwen21" and e["m"] == "qwen21" and e["lora"] == ["lightning-v1"]
    end = lines(path)[-1]
    assert end["nbytes"] == 1234 and end["duration"] == 5.5
    assert lines(path)[3]["duration"] == 1.0 and lines(path)[1]["duration"] == 2.0          # LoRA stage, first load
    pas = [e for e in lines(path) if e["a"] == "gen_step"]
    assert pas[0]["step"] == {"name": "diffusion", "done": 1, "total": 10} and pas[1]["t"] - pas[0]["t"] >= 1.0
    v = a.view()
    assert v["state"] == "pret" and v["step"] is None and v["task"] == "image" and v["req"] is None


def test_activity_end_depends_on_exception(tmp_path):
    path = tmp_path / "ev.jsonl"
    a = Activity("audio", str(path), Clock())

    class Cancelled(Exception):
        pass

    class InsufficientMemory(Exception):
        pass

    for exc in (Cancelled("x"), InsufficientMemory("y"), RuntimeError("z")):
        with pytest.raises(type(exc)):
            with a.follow(None, "synthese", real_model="drama3"):
                a.state("chargement")
                raise exc
    fins = [e for e in lines(path) if e["a"] in ("gen_cancelled", "gen_refused", "gen_failed")]
    assert [e["a"] for e in fins] == ["gen_cancelled", "gen_refused", "gen_failed"]
    assert fins[1]["type"] == "memoire" and fins[2]["type"] == "RuntimeError"
    assert sum(e["a"] == "gen_load_end" and e.get("interrompu") for e in lines(path)) == 3
    assert all(e["req"].startswith("gen-") for e in lines(path))      # own identifier without the supervisor's


def test_activity_without_file_does_nothing():
    a = Activity("audio", "", Clock())
    with a.follow(None, "synthese") as act:
        act.state("calcule")
    assert a.view()["state"] == "pret"


def test_the_three_class_texts_are_identical():
    def block(path):
        text = Path(path).read_text(encoding="utf-8")
        m = re.search(r"# --- Activity \(verbatim.*?# --- end of Activity ---", text, re.S)
        assert m, path
        return m.group(0)

    ref = block(model_activity.__file__)
    assert block(child_audio.__file__) == ref and block(child_image.__file__) == ref


def test_tasks():
    assert task_of("audio", "POST", "/v1/audio/speech") == "synthese"
    assert task_of("audio", "POST", "/v1/audio/transcriptions?x=1") == "transcription"
    assert task_of("image", "POST", "/v1/images/generations") == "image"
    assert task_of("image", "POST", "/v1/images/edits") == "retouche"
    assert task_of("video", "POST", "/v1/videos") == "video"
    assert task_of("video", "GET", "/v1/videos/video_x") is None and task_of("audio", "POST", "/annuler") is None


# ---------------------------------------------------------------- supervisor with the simulated child

def family(name, *options, **kw) -> Family:
    argv = [sys.executable, "-m", "pli.gen.child_sim", "--port", "{port}", *map(str, options)]
    return Family(name=name, argv=argv, port=free_port(), health_delay_s=20, **kw)


@pytest.fixture
def factory(tmp_path):
    done_items: list[Supervisor] = []

    def make(families, **kw):
        kw.setdefault("available_memory", lambda: 64 * GB)
        kw.setdefault("swap_bytes", lambda: 0)
        kw.setdefault("reserve_bytes", 0)
        kw.setdefault("delay_kill_s", 3.0)
        kw.setdefault("env", {"PYTHONPATH": SRC, "PLI_EVENTS": str(tmp_path / "ev.jsonl")})
        kw.setdefault("events", str(tmp_path / "ev.jsonl"))
        sup = Supervisor({f.name: f for f in families}, **kw)
        done_items.append(sup)
        return sup

    yield make
    for sup in done_items:
        sup.stop()


def put(sup, name, path, body=None):
    return sup.relay(name, "POST", path, JSON, json.dumps(body or {"model": "qwen21", "prompt": SECRET}).encode())


def test_old_fields_remain_and_new_ones_are_there(factory):
    sup = factory([family("image")])
    g = sup.general_state()["image"]
    assert g["state"] == "arrete" and g["pid"] is None and g["task"] is None and g["real_model"] is None
    assert g["lora"] == [] and g["step"] is None
    assert put(sup, "image", "/v1/images/generations")[0] == 200
    g = sup.general_state()["image"]
    for key in ("state", "pid", "last_used", "memory_bytes", "model", "running"):
        assert key in g
    assert g["state"] == "pret" and g["model"] == "qwen21" and g["task"] == "image"
    assert g["real_model"] == "simule-image" and g["since"] is not None and g["step"] is None


def test_health_answers_during_loading_and_shows_states(factory):
    sup = factory([family("image", "--chargement", 1.5, "--etapes", 8, "--duree-etape", 0.12)])
    vus: list[str] = []
    lenteurs: list[float] = []
    steps: list[dict] = []
    finished = threading.Event()
    response = []

    def request():
        response.append(put(sup, "image", "/v1/images/generations"))
        finished.set()

    threading.Thread(target=request, daemon=True).start()
    while not finished.is_set():
        t0 = time.monotonic()
        g = sup.general_state()["image"]
        lenteurs.append(time.monotonic() - t0)
        if not vus or vus[-1] != g["state"]:
            vus.append(g["state"])
        if g["step"]:
            steps.append(g["step"])
        time.sleep(0.05)
    assert response[0][0] == 200
    last = sup.general_state()["image"]["state"]
    if vus[-1] != last:                                        # under load the poll may already have seen « pret »
        vus.append(last)
    order = [e for e in vus if e != "arrete"]                  # the poll may start before the request
    assert order == ["demarrage", "chargement", "calcule", "pret"], vus
    assert max(lenteurs) < 1.0                              # /health never waits for the load or the launch lock
    assert {"name": "diffusion", "done": 8, "total": 8} in steps or any(e["name"] == "diffusion" for e in steps)


def test_a_child_without_activity_route_stays_as_before(factory):
    sup = factory([family("audio", "--sans-activite")])
    assert put(sup, "audio", "/v1/audio/speech", {"model": "kokoro", "input": SECRET})[0] == 200
    g = sup.general_state()["audio"]
    assert g["state"] == "pret" and g["model"] == "kokoro" and g["task"] == "synthese" and g["real_model"] is None


def test_events_of_a_request(factory, tmp_path):
    sup = factory([family("image", "--chargement", 0.2, "--etapes", 3)])
    assert put(sup, "image", "/v1/images/generations")[0] == 200
    ev = lines(tmp_path / "ev.jsonl")
    assert [e["a"] for e in ev] == ["gen_arrival", "gen_load_start", "gen_load_end", "gen_start", "gen_step", "gen_done"] \
        or [e["a"] for e in ev][:5] == ["gen_arrival", "gen_load_start", "gen_load_end", "gen_start", "gen_step"]
    assert len({e["req"] for e in ev}) == 1 and ev[0]["req"].startswith("gen-")
    assert ev[0]["family"] == "image" and ev[0]["task"] == "image" and ev[0]["requested_model"] == "qwen21"
    assert ev[-1]["a"] == "gen_done" and ev[-1]["nbytes"] == len(b"image-simulee") and "duration" in ev[-1]
    assert SECRET not in (tmp_path / "ev.jsonl").read_text()
    assert put(sup, "image", "/v1/images/generations")[0] == 200                # model already loaded: no load line
    suite = lines(tmp_path / "ev.jsonl")[len(ev):]
    assert [e["a"] for e in suite][0] == "gen_arrival" and "gen_load_start" not in [e["a"] for e in suite]
    assert suite[0]["req"] != ev[0]["req"]


def test_a_memory_refusal_leaves_its_line(factory, tmp_path):
    sup = factory([family("audio", memory_bytes=100 * GB)], available_memory=lambda: 1 * GB)
    rep = put(sup, "audio", "/v1/audio/speech", {"model": "drama3", "input": SECRET})
    assert rep[0] == 503
    ev = lines(tmp_path / "ev.jsonl")
    assert [e["a"] for e in ev] == ["gen_arrival", "gen_refused"]
    assert ev[1]["type"] == "memoire" and ev[1]["req"] == ev[0]["req"] and ev[1]["task"] == "synthese"
    assert SECRET not in (tmp_path / "ev.jsonl").read_text()


def test_a_read_makes_no_event(factory, tmp_path):
    sup = factory([family("video")])
    sup.relay("video", "GET", "/v1/videos/video_0123456789abcdef", {}, b"")
    assert lines(tmp_path / "ev.jsonl") == []


# ---------------------------------------------------------------- real simulated children

def launch(args, port, env=None):
    proc = subprocess.Popen([sys.executable, *args, "--port", str(port)], env=env)
    end = time.monotonic() + 20
    while time.monotonic() < end:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/sante")
            if c.getresponse().status == 200:
                return proc
        except OSError:
            time.sleep(0.05)
    proc.kill()
    raise AssertionError("child not ready")


def call(port, method, path, body=None, en_tetes=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.request(method, path, body=body, headers=en_tetes or {})
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def test_simulated_audio_child(tmp_path):
    import os
    port, ev = free_port(), tmp_path / "ev.jsonl"
    proc = launch([child_audio.__file__, "--simuler"], port, {**os.environ, "PLI_EVENTS": str(ev)})
    try:
        assert json.loads(call(port, "GET", "/activite")[1])["state"] == "pret"
        body = json.dumps({"input": SECRET, "model": "kokoro"})
        code, _ = call(port, "POST", "/v1/audio/speech", body, {**JSON, "X-PLI-Req": "gen-test1"})
        assert code == 200
        v = json.loads(call(port, "GET", "/activite")[1])
        assert v["state"] == "pret" and v["task"] == "synthese" and v["real_model"] == "kokoro" and v["voice"] == "kokoro-siwis"
        read_from = lines(ev)
        assert [e["a"] for e in read_from][:3] == ["gen_load_start", "gen_load_end", "gen_start"] and read_from[-1]["a"] == "gen_done"
        assert {e["req"] for e in read_from} == {"gen-test1"} and read_from[-1]["nbytes"] > 44
        assert SECRET not in ev.read_text()
        code, _ = call(port, "POST", "/v1/audio/transcriptions", *_multipart())
        assert code == 200
        v = json.loads(call(port, "GET", "/activite")[1])
        assert v["task"] == "transcription" and v["real_model"] == "qwen3-asr-0.6b"
        assert v["model_path"] == "mlx-community/Qwen3-ASR-0.6B-8bit"
    finally:
        proc.kill()


def _multipart():
    f = "XfX"
    body = (f"--{f}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
             f"Content-Type: audio/wav\r\n\r\n").encode() + b"RIFF0000" + f"\r\n--{f}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={f}"}


def test_simulated_image_child_with_lora(tmp_path):
    import os
    cat = {"default": "qwen21",
           "models": {"qwen21": {"class": "qwen21", "path": "/x/Qwen-Image-2.1-mflux-8bit", "steps": 5,
                                  "size": "256x256"}},
           "lora": {"lightning": {"path": "/x/l.safetensors", "base": ["qwen21"], "scheduler": "lightning1",
                                  "steps": 4, "guidance": 1.0}}}
    (tmp_path / "cat.json").write_text(json.dumps(cat))
    port, ev = free_port(), tmp_path / "ev.jsonl"
    proc = launch([child_image.__file__, "--simuler", "--catalogue", str(tmp_path / "cat.json"), "--duree-chargement", "0.3"],
                  port, {**os.environ, "PLI_EVENTS": str(ev)})
    try:
        body = json.dumps({"prompt": SECRET, "lora": [{"name": "lightning"}]})
        code, rep = call(port, "POST", "/v1/images/generations", body, {**JSON, "X-PLI-Req": "gen-img1"})
        assert code == 200, rep
        read_from = lines(ev)
        assert read_from[0]["a"] == "gen_load_start" and read_from[-1]["a"] == "gen_done" and read_from[-1]["nbytes"] > 0
        assert all(e["req"] == "gen-img1" and e["lora"] == ["lightning"] and e["real_model"] == "qwen21" for e in read_from)
        assert read_from[-1]["width"] == 256 and read_from[-1]["steps"] == 4
        assert SECRET not in ev.read_text()
        v = json.loads(call(port, "GET", "/activite")[1])
        assert v["state"] == "pret" and v["task"] == "image" and v["req"] is None
    finally:
        proc.kill()


def test_simulated_video_child(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    monkeypatch.setenv("PLI_GEN_PIDS", str(tmp_path / "pids"))
    ev = tmp_path / "ev.jsonl"
    fam = Family(name="video", port=free_port(), health_delay_s=20, unload_delay_s=300,
                  argv=[sys.executable, "-m", "pli.gen.child_video", "--port", "{port}", "--simuler",
                        "--sorties", str(tmp_path / "sorties")])
    sup = Supervisor({"video": fam}, reserve_bytes=0, available_memory=lambda: 1 << 40, swap_bytes=lambda: 0,
                      env={"PYTHONPATH": SRC, "PLI_EVENTS": str(ev)}, events=str(ev))
    try:
        code, _, data = sup.relay("video", "POST", "/v1/videos", JSON, json.dumps({"prompt": SECRET}).encode())
        assert code == 202
        id_ = json.loads(data)["id"]
        wait(lambda: any(e["a"] == "gen_done" for e in lines(ev)))
        read_from = lines(ev)
        assert read_from[0]["a"] == "gen_arrival" and read_from[0]["task"] == "video"
        assert len({e["req"] for e in read_from}) == 1 and read_from[0]["req"].startswith("gen-")
        assert read_from[-1]["a"] == "gen_done" and read_from[-1]["family"] == "video" and read_from[-1]["real_model"] == "minimax-h3"
        assert "gen_start" in [e["a"] for e in read_from] and SECRET not in ev.read_text()
        g = sup.general_state()["video"]
        assert g["state"] == "pret" and g["task"] == "video" and g["real_model"] is None and id_
    finally:
        sup.stop()
