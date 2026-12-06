"""PLI 5.4.1 (11/15/2026): placement computed on the requested model, inactive families stopped before launch (including audio,
sauf réserve vidéo-voix active), nouvel essai après un 503 « memoire » du fils ; attente bornée du 27B au démarrage."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

import pli
from pli.gen.supervisor import GB, Family, Supervisor

SRC = str(Path(pli.__file__).resolve().parent.parent)
JSON = {"Content-Type": "application/json"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(condition, delay=10.0):
    end = time.monotonic() + delay
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def catalogs(tmp_path):
    image = tmp_path / "catalogue-image.json"
    image.write_text(json.dumps({"default": "qwen21", "models": {"qwen21": {"class": "qwen21", "memory_gb": 26},
                                                                  "krea2": {"class": "krea2", "memory_gb": 29},
                                                                  "flux": {"class": "flux3klein"}}}))
    voice = tmp_path / "voix.json"
    voice.write_text(json.dumps({"voice": {"frederique": {"model": "drama3", "memory_gb": 24, "alias": ["drama-d2"]},
                                         "drama-d1": {"model": "drama3"},
                                         "kokoro-siwis": {"model": "kokoro", "memory_gb": 3}},
                                "default": {"*": "kokoro-siwis"}}))
    return image, voice


def family(name, *options, **kw) -> Family:
    port = free_port()
    argv = [sys.executable, "-m", "pli.gen.child_sim", "--port", "{port}", *map(str, options)]
    return Family(name=name, argv=argv, port=port, health_delay_s=20, **kw)


@pytest.fixture
def factory(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_GEN_PIDS", str(tmp_path / "pids"))
    done_items: list[Supervisor] = []

    def make(families, **kw):
        kw.setdefault("swap_bytes", lambda: 0)
        kw.setdefault("reserve_bytes", 0)
        kw.setdefault("delay_kill_s", 3.0)
        kw.setdefault("env", {"PYTHONPATH": SRC})
        kw.setdefault("flag", str(tmp_path / "general.drapeau"))
        sup = Supervisor({f.name: f for f in families}, **kw)
        done_items.append(sup)
        return sup

    yield make
    for sup in done_items:
        sup.stop()


def body(**d) -> bytes:
    return json.dumps(d).encode()


def test_requested_model_need_read_from_catalog(factory, catalogs):
    image, voice = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB)
    aud = family("audio", "--voix", voice, memory_bytes=16 * GB)
    sup = factory([img, aud], available_memory=lambda: 64 * GB)
    b = lambda fam, path, c: sup.request_need(fam, "POST", path, c)      # noqa: E731
    assert b(img, "/v1/images/generations", body(prompt="x", model="krea2")) == 29 * GB
    assert b(img, "/v1/images/generations", body(prompt="x")) == 26 * GB               # catalog default
    assert b(img, "/v1/images/generations", body(prompt="x", model="inconnu")) == 0
    assert b(img, "/v1/images/generations", body(prompt="x", model="flux")) == 0       # without memory_go: the family
    assert b(aud, "/v1/audio/speech", body(input="x", voice="frederique")) == 24 * GB
    assert b(aud, "/v1/audio/speech", body(input="x", voice="drama-d2")) == 24 * GB    # alias
    assert b(aud, "/v1/audio/speech", body(input="x", voice="drama-d1")) == 24 * GB    # drama3 model default
    assert b(aud, "/v1/audio/speech", body(input="x")) == 3 * GB                       # "*" default: Kokoro
    assert b(aud, "/v1/audio/transcriptions", b"--multipart--") == 0
    assert sup.request_need(img, "GET", "/v1/images/generations", b"") == 0


def _available_per(sup, name, with_, no_model):
    def read():
        state = sup._states[name]
        alive = state.gen_child is not None and state.gen_child.proc.poll() is None
        return with_ if alive else no_model
    return read


def test_requested_model_stops_idle_audio_before_launch(factory, catalogs):
    image, voice = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB, reserve_bytes=4 * GB)
    aud = family("audio", "--voix", voice, memory_bytes=16 * GB)
    sup = factory([img, aud])
    sup.available_memory = _available_per(sup, "audio", 30 * GB, 50 * GB)
    assert sup.relay("audio", "POST", "/v1/audio/speech", JSON, body(input="x"))[0] == 200
    # qwen21: 26 + 4 = 30 GB, enough next to the voice: audio remains (as before)
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="qwen21"))[0] == 200
    assert sup.child_state("audio")["alive"] is True
    sup._stop_child(sup._states["image"])
    # Krea 2: 29 + 4 = 33 GB: the inactive voice is stopped BEFORE launch (before: 26 + 4 counted, launched without stop)
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))[0] == 200
    assert sup.child_state("audio")["alive"] is False and sup.child_state("image")["alive"] is True


def test_clean_refusal_if_requested_model_does_not_fit(factory, catalogs):
    image, _ = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB, reserve_bytes=4 * GB)
    sup = factory([img], available_memory=lambda: 31 * GB)
    code, _, raw = sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))
    error = json.loads(raw)["error"]
    assert code == 503 and error["type"] == "memoire" and error["required_bytes"] == 33 * GB
    assert sup.child_state("image")["alive"] is False


def test_a_memory_503_from_child_stops_idle_ones_then_retries(factory, catalogs):
    image, voice = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB, reserve_bytes=4 * GB)
    aud = family("audio", "--voix", voice, memory_bytes=16 * GB)
    sup = factory([img, aud], available_memory=lambda: 64 * GB)
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x"))[0] == 200
    assert sup.relay("audio", "POST", "/v1/audio/speech", JSON, body(input="x"))[0] == 200
    sup.available_memory = _available_per(sup, "audio", 20 * GB, 50 * GB)
    true, appels = sup._http, []

    def http(fam, method, path, en_tetes, c):
        appels.append(fam.name)
        if fam.name == "image" and appels.count("image") == 1:
            return 503, JSON, json.dumps({"error": {"type": "memoire", "message": "29 Go requis"}}).encode()
        return true(fam, method, path, en_tetes, c)

    sup._http = http
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))[0] == 200
    assert appels == ["image", "image"] and sup.child_state("audio")["alive"] is False


def test_a_503_with_nothing_to_stop_is_returned_as_is(factory, catalogs):
    image, _ = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB)
    sup = factory([img], available_memory=lambda: 64 * GB)
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x"))[0] == 200
    sup.available_memory = lambda: 20 * GB
    appels = []
    sup._http = lambda *a: appels.append(1) or (503, JSON, b'{"error": {"type": "memoire", "message": "m"}}')
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))[0] == 503
    assert appels == [1]


def test_video_reserve_voice_active_audio_is_not_stopped(factory, catalogs, tmp_path):
    image, voice = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB, reserve_bytes=4 * GB)
    aud = family("audio", "--voix", voice, memory_bytes=16 * GB)
    vid = Family(name="video", port=free_port(), health_delay_s=20, unload_delay_s=300, argv=[
        sys.executable, "-m", "pli.gen.child_video", "--port", "{port}", "--simuler", "--sorties", str(tmp_path / "v")])
    sup = factory([img, aud, vid], available_memory=lambda: 64 * GB, voice_reserve=True)
    assert sup.relay("video", "GET", "/v1/videos/video_0000000000000000", {}, b"")[0] == 404     # fils vidéo vivant
    assert sup.relay("audio", "POST", "/v1/audio/speech", JSON, body(input="x"))[0] == 200
    sup.available_memory = _available_per(sup, "audio", 30 * GB, 50 * GB)
    open(sup.flag_video, "w").close()                       # a video is running
    code, _, raw = sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))
    assert code == 503 and json.loads(raw)["error"]["type"] == "memoire"
    assert sup.child_state("audio")["alive"] is True
    os.unlink(sup.flag_video)                               # video finished: audio can leave
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))[0] == 200
    assert sup.child_state("audio")["alive"] is False


# bounded wait for the 27B at startup (app.py)

def test_window_that_does_not_fit_waits_then_retries(monkeypatch):
    from pli.server import prompt_memory
    from tests.test_memory_window import app

    true, tries = prompt_memory.PromptMemory.fit_window, []

    def fit(self, window, fit_):
        tries.append(window)
        if len(tries) == 1:
            raise ValueError("a 8,192-token context window does not fit this server's memory budget")
        return true(self, window, fit_)

    monkeypatch.setattr(prompt_memory.PromptMemory, "fit_window", fit)
    sizes = []
    true_sized = prompt_memory.PromptMemory.sized
    monkeypatch.setattr(prompt_memory.PromptMemory, "sized", lambda self, *a, **k: sizes.append(1) or true_sized(self, *a, **k))
    start = time.monotonic()
    served = app(int(1.5 * 2**30), context_window=8192, fit_context=True, fit_wait_s=5, fit_step_s=0.2)
    try:
        assert served.context_window == 8192 and len(tries) == 2 and len(sizes) == 2
        assert time.monotonic() - start >= 0.2
    finally:
        served.close()


def test_refusal_comes_after_bounded_wait():
    from tests.test_memory_window import app

    start = time.monotonic()
    with pytest.raises(ValueError, match="262,144-token context window"):
        app(int(1.5 * 2**30), context_window=262144, fit_wait_s=0.9, fit_step_s=0.3)
    assert 0.6 <= time.monotonic() - start < 10


def test_without_wait_refusal_is_immediate_as_before():
    from tests.test_memory_window import app

    start = time.monotonic()
    with pytest.raises(ValueError):
        app(int(1.5 * 2**30), context_window=262144)
    assert time.monotonic() - start < 5


def test_a_503_from_child_asks_for_release_then_retries(factory, catalogs):
    """PLI 7.6.13 : l'enfant image vivant refuse un modèle plus gros que sa famille ; rien à arrêter : liberer (annexes
    puis caches du 27B) est appelé pour le manque, la mémoire remesurée, et la demande réessayée une fois."""
    image, _ = catalogs
    img = family("image", "--catalogue", image, memory_bytes=26 * GB)
    rendus, available = [], {"v": 64 * GB}
    sup = factory([img], available_memory=lambda: available["v"])
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x"))[0] == 200
    available["v"] = 20 * GB

    def release(nbytes):
        rendus.append(nbytes)
        available["v"] = 40 * GB
        return 6 * GB
    sup.release = release
    true, appels = sup._http, []

    def http(fam, method, path, en_tetes, c):
        appels.append(1)
        if len(appels) == 1:
            return 503, JSON, b'{"error": {"type": "memoire", "message": "29 Go requis"}}'
        return true(fam, method, path, en_tetes, c)
    sup._http = http
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, body(prompt="x", model="krea2"))[0] == 200
    assert len(appels) == 2 and rendus == [29 * GB - 20 * GB] and "image" in sup._liberees
