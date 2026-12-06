"""PLI 5 audio child process (child_audio.py) in --simuler mode: no model, no mlx_audio import."""

from __future__ import annotations

import http.client
import io
import json
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path

import pytest

import pli
from pli.gen import child_audio
from pli.gen.supervisor import GB, Family, Supervisor

SRC = str(Path(pli.__file__).resolve().parent.parent)
FILS = str(Path(child_audio.__file__).resolve())
JSON = {"Content-Type": "application/json"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, method, path, body=None, en_tetes=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, body=body, headers=en_tetes or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Content-Type"), data


def multipart(champs, files, boundary="XfrontiereX"):
    body = b""
    for name, val in champs.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n").encode()
    for name, (file, data) in files.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\n"
                  f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}


@pytest.fixture
def gen_child():
    port = free_port()
    proc = subprocess.Popen([sys.executable, FILS, "--port", str(port), "--simuler"])
    end = time.monotonic() + 20
    while time.monotonic() < end:
        try:
            if request(port, "GET", "/sante")[0] == 200:
                break
        except OSError:
            time.sleep(0.05)
    else:
        proc.kill()
        pytest.fail("the audio child process is not responding")
    yield port
    proc.terminate()
    proc.wait(10)


def test_health_and_no_mlx_audio_import(gen_child):
    code, _, body = request(gen_child, "GET", "/sante")
    health = json.loads(body)
    assert code == 200 and health["ok"] and health["simulated"]
    assert health["mlx_audio_imported"] is False
    assert health["voice"] == ["kokoro-en", "kokoro-en-m", "kokoro-siwis"]   # public code: Kokoro only
    assert health["default"] == {"*": "kokoro-siwis", "kokoro": "kokoro-siwis"}


def test_speech_returns_a_valid_wav(gen_child):
    code, type_, body = request(gen_child, "POST", "/v1/audio/speech", json.dumps({"input": "Bonjour tout le monde"}), JSON)
    assert code == 200 and type_ == "audio/wav" and body[:4] == b"RIFF"
    with wave.open(io.BytesIO(body)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        assert w.getnframes() / w.getframerate() > 0
    # light voice and speed
    d = {"input": "Salut", "model": "kokoro", "voice": "kokoro-siwis", "speed": 1.2}
    assert request(gen_child, "POST", "/v1/audio/speech", json.dumps(d), JSON)[0] == 200
    pcm = request(gen_child, "POST", "/v1/audio/speech", json.dumps({"input": "Salut", "response_format": "pcm"}), JSON)
    assert pcm[0] == 200 and pcm[1] == "audio/pcm" and len(pcm[2]) > 0


def test_speech_invalid_requests(gen_child):
    def post(d):
        return request(gen_child, "POST", "/v1/audio/speech", json.dumps(d), JSON)
    code, _, body = post({"input": "x", "voice": "inconnue"})
    assert code == 400 and "inconnue" in json.loads(body)["error"]["message"]
    assert post({})[0] == 400
    assert post({"input": "x", "response_format": "mp3"})[0] == 400
    code, _, body = post({"input": "x", "model": "drama3"})          # no Drama 3 voice by default in the code
    assert code == 400 and "default" in json.loads(body)["error"]["message"]
    assert request(gen_child, "POST", "/v1/audio/speech", b"pas du json", JSON)[0] == 400


def test_transcriptions_multipart_binary(gen_child):
    binary = bytes(range(256)) * 40 + b"\r\n--XfrontiereX-presque\r\n\x00\xff"
    body, en_tetes = multipart({"model": "qwen3-asr", "language": "fr"}, {"file": ("a.wav", binary)})
    code, type_, data = request(gen_child, "POST", "/v1/audio/transcriptions", body, en_tetes)
    assert code == 200 and json.loads(data) == {"text": "simulated text"}
    code, _, _ = request(gen_child, "POST", "/v1/audio/transcriptions", *multipart({"model": "m"}, {}))
    assert code == 400


def test_transcriptions_prompt_sentence_or_word_list(gen_child):
    """The OpenAI "prompt" field: a sentence goes to the system prompt, a short list of names to the hotwords."""
    files = {"file": ("a.wav", b"RIFF")}
    def text(prompt):
        champs = {"model": "qwen3-asr", "language": "fr"}
        if prompt is not None:
            champs["prompt"] = prompt
        code, _, data = request(gen_child, "POST", "/v1/audio/transcriptions", *multipart(champs, files))
        assert code == 200
        return json.loads(data)["text"]
    assert text(None) == "simulated text" and text("   ") == "simulated text"
    assert text("PLI, Shyrka, c3po, r2d2") == "simulated text [hotwords: PLI | Shyrka | c3po | r2d2]"
    assert text("PLI\nShyrka") == "simulated text [hotwords: PLI | Shyrka]"
    assert text("Shyrka") == "simulated text [prompt: Shyrka]"                       # a single name: system prompt
    assert text("Les noms propres : PLI, Shyrka.") == "simulated text [prompt: Les noms propres : PLI, Shyrka.]"
    assert text("x" * 3000) == "simulated text [prompt: " + "x" * 2000 + "]"           # at most 2000 characters


def test_word_list():
    f = child_audio.word_list
    assert f("PLI, Shyrka, FéNiX") == ["PLI", "Shyrka", "FéNiX"]
    assert f("Billiotte&Co, Hermes Agent") == ["Billiotte&Co", "Hermes Agent"]
    assert f("a, b. c") is None and f("Shyrka") is None and f("") is None and f("a, b?") is None
    assert f("un deux trois quatre, cinq") is None                                      # a word with more than 3 words: a sentence
    assert f(", ".join(str(i) for i in range(41))) is None


def test_multipart_parser_bytes_intact():
    binary = bytes(range(256)) * 3 + b"\r\n"
    body, en_tetes = multipart({"language": "fr"}, {"file": ("x.mp3", binary)})
    parts = child_audio.analyser_multipart(en_tetes["Content-Type"], body)
    assert [p["name"] for p in parts] == ["language", "file"]
    assert parts[0]["data"] == b"fr" and parts[0]["file"] is None
    assert parts[1]["data"] == binary and parts[1]["file"] == "x.mp3"
    guillemets = 'multipart/form-data; boundary="XfrontiereX"'
    assert len(child_audio.analyser_multipart(guillemets, body)) == 2
    with pytest.raises(child_audio.ClientError):
        child_audio.analyser_multipart("application/json", body)


def test_catalog_invalid(tmp_path):
    f = tmp_path / "v.json"
    f.write_text(json.dumps({"voice": {"x": {"model": "inconnu"}}}))
    with pytest.raises(ValueError):
        child_audio.load_catalog(str(f))
    f.write_text(json.dumps({"voice": {"x": {"model": "kokoro", "voice": "ff_siwis"}}}))
    assert list(child_audio.load_catalog(str(f))) == ["x"]


def test_catalog_default_and_alias(tmp_path):
    f = tmp_path / "voix.json"
    voice = {"maria": {"model": "drama3", "references": [["a.wav", "a.txt"]], "alias": ["ancien-nom"]},
            "kokoro-siwis": {"model": "kokoro", "voice": "ff_siwis", "lang_code": "f"}}
    f.write_text(json.dumps({"voice": voice, "default": {"drama3": "maria", "*": "maria"}}))
    cat = child_audio.load_catalog(str(f))
    assert cat.names() == ["kokoro-siwis", "maria"]
    assert cat["ancien-nom"] is cat["maria"] and cat["ancien-nom"]["_nom"] == "maria"
    assert cat.default_voice(None) == "maria" and cat.default_voice("tts-1") == "maria"
    assert cat.default_voice("drama3") == "maria" and cat.default_voice("kokoro") == "kokoro-siwis"
    f.write_text(json.dumps({"voice": voice}))                         # without « defaut »: Kokoro, nothing for Drama 3
    cat = child_audio.load_catalog(str(f))
    assert cat.default_voice(None) == "kokoro-siwis" and cat.default_voice("drama3") is None
    for mauvais in ({"drama3": "kokoro-siwis"}, {"drama3": "absente"}, {"inconnu": "maria"}, ["maria"]):
        f.write_text(json.dumps({"voice": voice, "default": mauvais}))
        with pytest.raises(ValueError):
            child_audio.load_catalog(str(f))
    f.write_text(json.dumps({"voice": {**voice, "other": {"model": "kokoro", "voice": "x", "alias": ["maria"]}}}))
    with pytest.raises(ValueError):                                  # an alias does not take the name of a voice
        child_audio.load_catalog(str(f))


def test_default_and_alias_served_by_child(tmp_path):
    cat = tmp_path / "voix.json"
    cat.write_text(json.dumps({"voice": {"maria": {"model": "drama3", "references": [["a.wav", "a.txt"]],
                                                  "alias": ["ancien-nom"]}},
                               "default": {"drama3": "maria", "*": "maria"}}))
    port, proc = launch_child(tmp_path, "--voix", cat)
    try:
        health = json.loads(request(port, "GET", "/sante")[2])
        assert health["voice"] == ["maria"] and health["default"]["*"] == "maria"
        assert list(health["memory_gb"]) == ["maria"]
        assert parole(port, voice="ancien-nom")[0] == 200            # the old name is still served
        code, _, body = request(port, "POST", "/v1/audio/speech", json.dumps({"input": "Bonjour"}), JSON)
        assert code == 200 and body[:4] == b"RIFF"                  # without « voice »: the catalog default
    finally:
        proc.terminate()
        proc.wait(10)


def test_named_voice_without_default_drama3(tmp_path):
    """Shape of a production catalog: a named Drama 3 voice (with its old name), Kokoro by default."""

    cat = tmp_path / "voix.json"
    cat.write_text(json.dumps({"voice": {"voix-a": {"model": "drama3", "references": [["a.wav", "a.txt"]],
                                                   "alias": ["ancien-a"]},
                                        "kokoro-siwis": {"model": "kokoro", "voice": "ff_siwis", "lang_code": "f"}},
                               "default": {"*": "kokoro-siwis"}}))
    port, proc = launch_child(tmp_path, "--voix", cat)
    try:
        health = json.loads(request(port, "GET", "/sante")[2])
        assert health["default"] == {"*": "kokoro-siwis", "kokoro": "kokoro-siwis"}
        assert parole(port, voice="ancien-a")[0] == 200                # request naming the old name: served
        code, _, body = request(port, "POST", "/v1/audio/speech", json.dumps({"input": "Bonjour"}), JSON)
        assert code == 200 and body[:4] == b"RIFF"                    # without voice: Kokoro
        code, _, body = request(port, "POST", "/v1/audio/speech", json.dumps({"input": "x", "model": "drama3"}), JSON)
        assert code == 400                                             # Drama 3 without voice or default: clear refusal
    finally:
        proc.terminate()
        proc.wait(10)


def test_end_to_end_supervisor_to_audio_child():
    port = free_port()
    fam = Family(name="audio", argv=[sys.executable, FILS, "--port", "{port}", "--simuler"], port=port,
                  memory_bytes=12 * GB, health_delay_s=20)
    sup = Supervisor({"audio": fam}, available_memory=lambda: 64 * GB, swap_bytes=lambda: 0,
                      reserve_bytes=0, delay_kill_s=3.0, env={"PYTHONPATH": SRC})
    try:
        body = json.dumps({"input": "Bonjour", "voice": "kokoro-siwis"}).encode()
        code, en_tetes, wav = sup.relay("audio", "POST", "/v1/audio/speech", JSON, body)
        assert code == 200 and en_tetes["Content-Type"] == "audio/wav" and wav[:4] == b"RIFF"
        mp, mp_tetes = multipart({"language": "fr"}, {"file": ("a.wav", wav)})
        code, _, data = sup.relay("audio", "POST", "/v1/audio/transcriptions", mp_tetes, mp)
        assert code == 200 and json.loads(data) == {"text": "simulated text"}
        code, _, data = sup.relay("audio", "POST", "/v1/audio/speech", JSON, b'{"input":"x","voice":"zz"}')
        assert code == 400
    finally:
        sup.stop()


# ---------------------------------------------------------------- preemption and memory

def launch_child(tmp_path, *options, flag=None):
    import os
    port = free_port()
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    if flag is not None:
        env["PLI_GEN_DRAPEAU"] = str(flag)
    proc = subprocess.Popen([sys.executable, "-I", FILS, "--port", str(port), "--simuler", *map(str, options)],
                            env=env, stdin=subprocess.DEVNULL)
    end = time.monotonic() + 20
    while time.monotonic() < end:
        try:
            if request(port, "GET", "/sante")[0] == 200:
                return port, proc
        except OSError:
            time.sleep(0.05)
    proc.kill()
    raise AssertionError("audio child process not ready")


def parole(port, text="Un texte assez long pour produire plusieurs morceaux de parole simulés.", voice="kokoro-siwis"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/v1/audio/speech", body=json.dumps({"input": text, "voice": voice}), headers=JSON)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, r.getheader("X-PLI-Attentes"), body


def test_preemption_waits_for_flag_between_two_chunks(tmp_path):
    import threading
    flag = tmp_path / "general.drapeau"
    port, proc = launch_child(tmp_path, "--duree-morceau", 0.01, flag=flag)
    try:
        flag.write_text("")
        output = {}
        worker = threading.Thread(target=lambda: output.update(r=parole(port)))
        worker.start()
        time.sleep(0.5)
        assert worker.is_alive() and "r" not in output                  # flag set: no response
        flag.unlink()
        worker.join(15)
        code, waits, body = output["r"]
        assert code == 200 and int(waits) > 0 and body[:4] == b"RIFF"
        code, waits, _ = parole(port)
        assert code == 200 and waits == "0"                       # chemin libre : aucune attente
    finally:
        proc.terminate()
        proc.wait(10)


def test_refusal_503_memory_and_model_already_loaded(tmp_path):
    # 5 GB available: Kokoro (3 GB) passes, Drama 3 (24 GB) is refused without loading
    cat = tmp_path / "voix.json"
    cat.write_text(json.dumps({"voice": {"drama-essai": {"model": "drama3", "references": [["a.wav", "a.txt"]]},
                                        "kokoro-siwis": {"model": "kokoro", "voice": "ff_siwis", "lang_code": "f"}}}))
    port, proc = launch_child(tmp_path, "--voix", cat, "--memoire-disponible-go", 5)
    try:
        assert parole(port)[0] == 200
        code, _, body = parole(port, voice="drama-essai")
        error = json.loads(body)["error"]
        assert code == 503 and error["type"] == "memoire" and "24.0 GB required" in error["message"]
        assert parole(port)[0] == 200                                # Kokoro remains served
    finally:
        proc.terminate()
        proc.wait(10)


def test_voice_memory_gb_replaces_default(tmp_path):
    cat = tmp_path / "voix.json"
    cat.write_text(json.dumps({"voice": {"petite": {"model": "drama3", "memory_gb": 4,
                                                   "references": [["a.wav", "a.txt"]]}}}))
    port, proc = launch_child(tmp_path, "--voix", cat, "--memoire-disponible-go", 5)
    try:
        health = json.loads(request(port, "GET", "/sante")[2])
        assert health["memory_gb"] == {"petite": 4.0}
        assert parole(port, voice="petite")[0] == 200
    finally:
        proc.terminate()
        proc.wait(10)
    cat.write_text(json.dumps({"voice": {"x": {"model": "kokoro", "memory_gb": 0}}}))
    with pytest.raises(ValueError):
        child_audio.load_catalog(str(cat))


def test_audio_child_vm_stat_parser():
    text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:   4494.\nPages inactive:  10.\n"
             "Pages speculative: 1.\nPages purgeable: 5.\nPages active: 99999.\n")
    assert child_audio.analyser_vm_stat(text) == (4494 + 10 + 1 + 5) * 16384


def test_drama3_preemption_hooked_up_to_frames(tmp_path):
    """MoteurMlx._brancher_preemption wraps modele._frames: a wait every FRAMES_ENTRE_ATTENTES frames."""

    class Fake:
        def _frames(self, n):
            yield from range(n)

    engine = child_audio.MlxEngine("x", flag=str(tmp_path / "absent"))
    appels = []
    engine.wait = lambda: appels.append(1)
    fake = Fake()
    engine._plug_preemption(fake)
    assert list(fake._frames(20)) == list(range(20))
    assert len(appels) == 3                                          # frames 0, 8 and 16


def test_chunked_loading_evaluates_everything_in_batches(tmp_path):
    """load_model(lazy=True) puis evaluer_par_morceaux : tous les poids lus, par lots, attente du drapeau entre deux lots."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    import numpy as np
    path = str(tmp_path / "poids.safetensors")
    source = {f"c{i}.weight": np.random.default_rng(i).standard_normal((512, 512)).astype(np.float32) for i in range(4)}
    mx.save_safetensors(path, {k: mx.array(v) for k, v in source.items()})       # 4 tenseurs de 1 Mio

    class Small(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(4):
                setattr(self, f"c{i}", nn.Linear(512, 512, bias=False))

    model = Small()
    model.load_weights(list(mx.load(path).items()))                             # paresseux, rien de lu
    appels = []
    n = child_audio.evaluate_by_chunks(mx, model, 2 * 1024**2, entre=lambda: appels.append(1))
    assert n == 2 and len(appels) == 2
    for k, v in source.items():
        assert np.array_equal(np.array(getattr(model, k.split(".")[0]).weight), v)
    assert child_audio.evaluate_by_chunks(mx, model, 10 * 1024**2) == 1             # un seul lot si le morceau couvre tout


# ---------------------------------------------------------------- un seul fil MLX et annulation (moteur simulé, en processus)

@pytest.fixture
def sim_server():
    import threading
    lances = []

    def launch(**kw):
        engine = child_audio.SimEngine(**kw)
        port = free_port()
        server = child_audio.make_server(port, child_audio.load_catalog(None), engine)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        lances.append(server)
        return port, engine

    yield launch
    for s in lances:
        s.shutdown()
        s.server_close()


def test_tts_and_asr_concurrent_on_the_same_mlx_thread(sim_server):
    import threading
    port, engine = sim_server(chunk_duration=0.05)
    replies = []

    def tts():
        replies.append(request(port, "POST", "/v1/audio/speech", json.dumps({"input": "x" * 100}), JSON)[0])

    def asr():
        body, en_tetes = multipart({"language": "fr"}, {"file": ("a.wav", b"RIFFxxxx")})
        replies.append(request(port, "POST", "/v1/audio/transcriptions", body, en_tetes)[0])

    fils_http = [threading.Thread(target=f) for f in (tts, asr, tts, asr)]
    [t.start() for t in fils_http]
    [t.join(30) for t in fils_http]
    assert replies == [200] * 4
    assert len(engine.fils_utilises) == 4
    assert len(set(engine.fils_utilises)) == 1                      # all MLX on the same thread identifier
    assert engine.fils_utilises[0] != threading.get_ident()         # and not that of an HTTP thread
    assert engine.max_en_cours == 1                                 # never two jobs at the same time


def test_cancel_mid_synthesis_then_child_serves_again(sim_server):
    import threading
    port, engine = sim_server(chunk_duration=0.1)
    res = {}

    def longue():
        res["r"] = request(port, "POST", "/v1/audio/speech", json.dumps({"input": "x" * 400}), JSON)   # 20 morceaux, 2 s

    t = threading.Thread(target=longue)
    t0 = time.monotonic()
    t.start()
    time.sleep(0.4)
    code, _, body = request(port, "POST", "/annuler")
    assert code == 200 and json.loads(body) == {"annulee": True}
    t.join(10)
    code, _, body = res["r"]
    assert code == 499 and json.loads(body)["error"]["type"] == "annulee"
    assert time.monotonic() - t0 < 1.5                              # stopped well before 2 s
    assert request(port, "POST", "/v1/audio/speech", json.dumps({"input": "bonjour"}), JSON)[0] == 200
    assert json.loads(request(port, "POST", "/annuler")[2]) == {"annulee": False}      # rien en cours


def test_cancel_while_waiting_for_flag(tmp_path, sim_server):
    import threading
    flag = tmp_path / "general.drapeau"
    flag.write_text("")
    port, engine = sim_server(flag=str(flag))
    res = {}
    t = threading.Thread(target=lambda: res.update(r=request(port, "POST", "/v1/audio/speech", json.dumps({"input": "x"}), JSON)))
    t0 = time.monotonic()
    t.start()
    time.sleep(0.3)
    request(port, "POST", "/annuler")
    t.join(10)
    assert res["r"][0] == 499 and time.monotonic() - t0 < 5          # without cancellation: up to 600 s of waiting
    flag.unlink()
    assert request(port, "POST", "/v1/audio/speech", json.dumps({"input": "x"}), JSON)[0] == 200


def test_tiny_voca_voice_catalog_and_child_process(tmp_path):
    """Model « tiny-voca » : accepted by the catalog (default need 1 GB), child process protocol with a stand-in program."""
    cat = tmp_path / "voix.json"
    cat.write_text(json.dumps({"voice": {"mini": {"model": "tiny-voca", "directory": str(tmp_path)}}}))
    c = child_audio.load_catalog(str(cat))
    assert c["mini"]["model"] == "tiny-voca" and child_audio.DEFAULT_MEMORY_GB["tiny-voca"] == 1.0
    fake = tmp_path / "faux-python"
    fake.write_text("#!/bin/bash\necho '{\"pret\": true, \"rate\": 24000}'\n"
                    "while read l; do echo '{\"n\": 3, \"rate\": 24000}'; printf '\\000\\000\\000\\000\\000\\000\\200\\077\\000\\000\\000\\100'; done\n")
    fake.chmod(0o755)
    t = child_audio.TinyVoca({**c["mini"], "python": str(fake)})
    try:
        for _ in range(2):
            audio, rate = t.synthesis("Bonjour.", 1.0)
            assert rate == 24000 and audio.tolist() == [0.0, 1.0, 2.0]
    finally:
        t.close()
    assert not t.alive()
    with pytest.raises(child_audio.ClientError):
        child_audio.TinyVoca({"_nom": "x", "model": "tiny-voca"})


def test_keep_resident_wires_a_marked_voice_and_unwires_otherwise():
    """PLI 6.2: catalogue « residente » wires the voice weights right after loading (within the system ceiling)."""
    from pli.gen import child_audio as fa

    class Mx:
        def __init__(self):
            self.limits = []

        def device_info(self):
            return {"max_recommended_working_set_size": 10 * 2**30}

        def synchronize(self):
            pass

        def get_active_memory(self):
            return 3 * 2**30

        def set_wired_limit(self, n):
            self.limits.append(n)
            return 0

    mx = Mx()
    assert fa.keep_resident(mx, True) == 3 * 2**30 and mx.limits == [3 * 2**30]
    assert fa.keep_resident(mx, False) == 0 and mx.limits[-1] == 0
    mx.get_active_memory = lambda: 50 * 2**30                     # never above the ceiling
    assert fa.keep_resident(mx, True) <= 10 * 2**30

    class Refusal(Mx):
        def set_wired_limit(self, n):
            raise ValueError("too large")
    assert fa.keep_resident(Refusal(), True) == 0
    assert fa.keep_resident(object(), True) == 0              # an mlx without the call
