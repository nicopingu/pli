"""Image generation child process (PLI 5) in --simuler mode: OpenAI API, catalog, preemption, reloading, supervisor."""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import pli
from pli.gen import child_image
from pli.gen.supervisor import GB, Family, Supervisor

SCRIPT = Path(pli.__file__).resolve().parent / "gen" / "child_image.py"
EXAMPLE = Path(pli.__file__).resolve().parent.parent.parent / "docs" / "gen" / "catalogue-image.exemple.json"
JSON = {"Content-Type": "application/json"}

CATALOG = {
    "default": "qwen21",
    "models": {
        "qwen21": {"class": "qwen21", "path": "/x/qwen21", "steps": 6, "guidance": 4.0, "size": "256x256"},
        "qwen2512": {"class": "qwen2512", "path": "/x/qwen2512", "steps": 5, "guidance": 4.0},
        "flux3klein": {"class": "flux3klein", "path": "/x/flux3", "steps": 4},
    },
    "lora": {
        "lightning": {"path": "/x/l.safetensors", "base": ["qwen21"], "scheduler": "lightning1", "steps": 4, "guidance": 1.0},
        "omni": {"path": "/x/o.safetensors", "base": ["qwen21"], "force": 0.8},
        "q4p": {"path": "/x/q.safetensors", "base": ["qwen2512"],
                "targets": [{"source": "img_mod.1", "model": "img_mod_linear"}]},
    },
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.request(method, path, body=None if body is None else json.dumps(body), headers=JSON)
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"null")
    finally:
        c.close()


def gen(port, **kw):
    return call(port, "POST", "/v1/images/generations", {"prompt": "a cat", **kw})


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalogue.json"
    path.write_text(json.dumps(CATALOG))
    return path


@pytest.fixture
def gen_child(tmp_path, catalog):
    """Launches child_image.py --simuler with the current Python; returns (port, flag file)."""

    lances = []

    def launch(*options):
        port = free_port()
        flag = tmp_path / "general.drapeau"
        env = {**os.environ, "PLI_GEN_DRAPEAU": str(flag)}
        env.pop("PYTHONPATH", None)          # standalone: must not require pli
        proc = subprocess.Popen([sys.executable, "-I", str(SCRIPT), "--port", str(port), "--catalogue", str(catalog),
                                 "--simuler", *map(str, options)], env=env, stdin=subprocess.DEVNULL)
        lances.append(proc)
        end = time.monotonic() + 20
        while time.monotonic() < end:
            try:
                if call(port, "GET", "/sante")[0] == 200:
                    return port, flag
            except OSError:
                time.sleep(0.05)
        raise AssertionError("child not ready")

    yield launch
    for p in lances:
        p.terminate()
        p.wait(5)


def test_openai_json_generation_and_valid_png(gen_child):
    port, _ = gen_child()
    code, rep = gen(port, size="512x256", seed=3)
    assert code == 200 and isinstance(rep["created"], int)
    png = base64.b64decode(rep["data"][0]["b64_json"], validate=True)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, hauteur = struct.unpack(">II", png[16:24])
    assert (width, hauteur) == (64, 64)         # the simulation caps at 64 pixels per side
    assert rep["pli"]["steps"] == 6 and rep["pli"]["loads"] == 1


def test_refusal_400_and_501(gen_child):
    port, _ = gen_child()
    refusal = [
        {"lora": [{"name": "inconnu"}]},                                  # hors catalogue
        {"lora": [{"name": "q4p"}]},                                      # base qwen2512 on qwen21
        {"lora": ["omni", "omni"]},                                      # doublon
        {"lora": [{"name": "lightning"}], "steps": 8},                    # schedule at 4 steps
        {"lora": [{"name": "lightning"}], "guidance": 4},                 # schedule without guidance
        {"model": "nul"}, {"n": 2}, {"response_format": "url"}, {"size": "100x100"},
        {"model": "flux3klein", "negative_prompt": "flou"}, {"model": "flux3klein", "guidance": 3},
        {"prompt": ""},
    ]
    for body in refusal:
        code, rep = gen(port, **body)
        assert code == 400, (body, rep)
        assert rep["error"]["message"]
    code, rep = call(port, "POST", "/v1/images/edits", {"prompt": "x"})          # PLI 5.8.8: edit without image
    assert code == 400 and "reference image" in rep["error"]["message"]
    assert call(port, "POST", "/v1/images/inconnu", {})[0] == 404
    code, rep = gen(port, model="qwen2512", lora=[{"name": "q4p", "force": 0.5}])
    assert code == 200 and rep["pli"]["steps"] == 5
    code, rep = gen(port, lora=[{"name": "lightning"}])             # enforced schedule: 4 steps
    assert code == 200 and rep["pli"]["steps"] == 4 and rep["pli"]["scheduler"] == "lightning1"


def test_preemption_waits_for_flag(gen_child):
    port, flag = gen_child("--duree-etape", 0.01)
    flag.write_text("")
    output = {}
    worker = threading.Thread(target=lambda: output.update(r=gen(port)))
    worker.start()
    time.sleep(0.5)
    assert worker.is_alive() and "r" not in output                      # flag set: no response
    flag.unlink()
    worker.join(15)
    code, rep = output["r"]
    assert code == 200 and rep["pli"]["waits"] > 0                # flag removed: response
    code, rep = gen(port)
    assert rep["pli"]["waits"] == 0                               # chemin libre : aucune attente


def test_lora_changed_reloads(gen_child):
    port, _ = gen_child()
    loads = lambda r: r[1]["pli"]["loads"]               # noqa: E731
    assert loads(gen(port)) == 1
    assert loads(gen(port, seed=9, steps=3)) == 1              # same key: no reloading
    assert loads(gen(port, lora=["omni"])) == 2                # LoRA added
    assert loads(gen(port, lora=[{"name": "omni", "force": 0.8}])) == 2   # default force identical
    assert loads(gen(port, lora=[{"name": "omni", "force": 0.5}])) == 3   # force changed
    assert loads(gen(port)) == 4                               # LoRA removed
    assert loads(gen(port, model="qwen2512")) == 5             # other model
    state = call(port, "GET", "/etat")[1]
    assert state["loads"] == 5 and state["key"][0] == "qwen2512"


def test_example_catalog_valid():
    cat = child_image.load_catalog(str(EXAMPLE), environ={})      # the example alone: no library
    assert set(cat["models"]) == {"qwen21", "qwen2512", "flux3klein", "krea2", "h3image"}
    assert cat["models"]["h3image"]["paquet"].startswith("/chemin/pli/")
    assert cat["models"]["krea2"]["quantize"] == 8
    assert {n for n, lo in cat["lora"].items() if lo["base"] == ["krea2"]} == {"style-krea2"}
    assert cat["lora"]["lightning-v1"]["scheduler"] == "lightning1"
    assert cat["lora"]["style-qwen2512"]["base"] == ["qwen2512"]
    for entry in (cat["models"], cat["lora"]):
        assert all(v["path"].startswith("/chemin/pli/") for v in entry.values())   # aucun chemin de machine


def test_catalog_invalid():
    mauvais = json.loads(json.dumps(CATALOG))
    mauvais["lora"]["omni"]["base"] = ["absent"]
    with pytest.raises(ValueError):
        child_image.validate_catalog(mauvais)
    mauvais = json.loads(json.dumps(CATALOG))
    mauvais["models"]["qwen21"]["class"] = "sdxl"
    with pytest.raises(ValueError):
        child_image.validate_catalog(mauvais)


def test_end_to_end_supervisor_to_image_child(tmp_path, catalog):
    port = free_port()
    argv = [sys.executable, "-I", str(SCRIPT), "--port", "{port}", "--catalogue", str(catalog), "--simuler",
            "--duree-etape", "0.01"]
    fam = Family(name="image", argv=argv, port=port, health_delay_s=20)
    sup = Supervisor({"image": fam}, available_memory=lambda: 64 * GB, swap_bytes=lambda: 0,
                      reserve_bytes=0, delay_kill_s=3.0)
    try:
        body = json.dumps({"prompt": "a cat", "model": "qwen2512"}).encode()
        code, _, data = sup.relay("image", "POST", "/v1/images/generations", JSON, body)
        rep = json.loads(data)
        assert code == 200 and base64.b64decode(rep["data"][0]["b64_json"])[:4] == b"\x89PNG"
        mauvais = json.dumps({"prompt": "x", "lora": ["nul"]}).encode()
        assert sup.relay("image", "POST", "/v1/images/generations", JSON, mauvais)[0] == 400
        # preemption by the supervisor: the general model is working, the child waits between two steps
        sup.general_start()
        output = {}
        worker = threading.Thread(target=lambda: output.update(
            r=sup.relay("image", "POST", "/v1/images/generations", JSON, body)))
        worker.start()
        time.sleep(0.5)
        assert worker.is_alive()
        sup.general_end()
        worker.join(15)
        code, _, data = output["r"]
        assert code == 200 and json.loads(data)["pli"]["waits"] > 0
    finally:
        sup.stop()


def test_outputs_kept_on_disk(gen_child, tmp_path):
    """Each produced image is kept with its request."""
    sorties = tmp_path / "sorties"
    port, _ = gen_child("--sorties", sorties)
    code, rep = gen(port, seed=7)
    assert code == 200
    path = rep["pli"]["file"]
    assert path.startswith(str(sorties)) and path.endswith(".png")
    with open(path, "rb") as f:
        assert f.read() == base64.b64decode(rep["data"][0]["b64_json"])
    with open(path[:-4] + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["request"]["prompt"] == "a cat" and meta["request"]["seed"] == 7
    code, rep2 = gen(port, seed=7)                 # same second possible: no overwriting
    assert code == 200 and rep2["pli"]["file"] != path


def test_without_outputs_no_copy(gen_child):
    port, _ = gen_child()
    code, rep = gen(port)
    assert code == 200 and "file" not in rep["pli"]


def test_refusal_503_memory_per_model(gen_child):
    # the test catalog has no memoire_go: defaults by class (qwen21 26 GB, flux3klein 16 GB)
    port, _ = gen_child("--memoire-disponible-go", 20)
    code, rep = gen(port)
    assert code == 503 and rep["error"]["type"] == "memoire" and "26.0 GB required" in rep["error"]["message"]
    code, rep = gen(port, model="flux3klein")
    assert code == 200                                                # 16 GB required, 20 disponibles


def test_catalog_memory_gb_replaces_default(tmp_path):
    cat = child_image.validate_catalog({"models": {"a": {"class": "qwen21", "path": "x", "memory_gb": 7}}})
    assert child_image.need_gb(cat, "a") == 7.0
    with pytest.raises(ValueError):
        child_image.validate_catalog({"models": {"a": {"class": "qwen21", "path": "x", "memory_gb": 0}}})


KREA = {"default": "krea2",
        "models": {"krea2": {"class": "krea2", "path": "/x/krea2", "quantize": 8, "scheduler": "er_sde",
                              "steps": 8, "guidance": 1.0}},
        "lora": {"style-krea2": {"path": "/x/k.safetensors", "base": ["krea2"]}}}


def test_catalog_krea2():
    cat = child_image.validate_catalog(json.loads(json.dumps(KREA)))
    assert child_image.need_gb(cat, "krea2") == 29.0
    for key, value in (("scheduler", "lightning1"), ("quantize", 7), ("targets", [{"source": "a", "model": "a"}])):
        mauvais = json.loads(json.dumps(KREA))
        mauvais["models"]["krea2"][key] = value
        with pytest.raises(ValueError):
            child_image.validate_catalog(mauvais)
    mauvais = json.loads(json.dumps(KREA))
    mauvais["lora"]["style-krea2"]["targets"] = [{"source": "a", "model": "a"}]
    with pytest.raises(ValueError):
        child_image.validate_catalog(mauvais)


def test_krea2_requests():
    cat = child_image.validate_catalog(json.loads(json.dumps(KREA)))
    p = child_image.resolve({"prompt": "a cat", "lora": [{"name": "style-krea2", "force": 0.7}]}, cat)
    assert (p.model, p.scheduler, p.steps, p.guidance, p.loras) == ("krea2", "er_sde", 8, 1.0, [("style-krea2", 0.7)])
    assert child_image.resolve({"prompt": "a cat", "guidance": 3.0, "negative_prompt": "blurry"}, cat).negative == "blurry"
    with pytest.raises(child_image.RequestError) as e:       # negative ignored by Krea 2 at guidance 1.0: hard refusal
        child_image.resolve({"prompt": "a cat", "negative_prompt": "blurry"}, cat)
    assert e.value.code == 400


ZIMAGE = {"default": "zimage",
          "models": {"zimage": {"class": "zimage", "path": "/x/Z-Image-Turbo", "quantize": 8, "steps": 9,
                                 "size": "1024x1024"}}}


def test_catalog_and_zimage_requests():
    """PLI 7.6.10: Z-Image Turbo, distilled (no guidance, no negative), 9 steps, scheduler linear."""

    cat = child_image.validate_catalog(json.loads(json.dumps(ZIMAGE)))
    assert child_image.need_gb(cat, "zimage") == 24.0
    p = child_image.resolve({"prompt": "a lighthouse at dusk"}, cat)
    assert (p.model, p.scheduler, p.steps, p.negative) == ("zimage", "linear", 9, None)    # guidance unused
    for request in ({"prompt": "a cat", "guidance": 3.0}, {"prompt": "a cat", "negative_prompt": "blurry"}):
        with pytest.raises(child_image.RequestError) as e:
            child_image.resolve(request, cat)
        assert e.value.code == 400
    for key, value in (("scheduler", "er_sde"), ("targets", [{"source": "a", "model": "a"}]), ("stream_disk", True)):
        mauvais = json.loads(json.dumps(ZIMAGE))
        mauvais["models"]["zimage"][key] = value
        with pytest.raises(ValueError):
            child_image.validate_catalog(mauvais)
    for value in ("bfloat16", 16):
        mauvais = json.loads(json.dumps(ZIMAGE))
        mauvais["models"]["zimage"]["precision"] = value
        with pytest.raises(ValueError):
            child_image.validate_catalog(mauvais)
    with pytest.raises(ValueError):
        child_image.validate_catalog({"models": {"k": {"class": "krea2", "path": "x", "precision": "float16"}}})
    with pytest.raises(child_image.RequestError):            # no edits with Z-Image Turbo
        child_image.resolve({"prompt": "a cat"}, cat, edit=True)


def test_cancel_mid_generation_then_child_serves_again(gen_child):
    port, _ = gen_child("--duree-etape", 0.1)
    res = {}
    t = threading.Thread(target=lambda: res.update(r=gen(port, steps=40)))        # 40 steps of 0.1 s
    t0 = time.monotonic()
    t.start()
    time.sleep(0.5)
    assert call(port, "POST", "/annuler") == (200, {"annulee": True})
    t.join(10)
    code, body = res["r"]
    assert code == 499 and body["error"]["type"] == "annulee"
    assert time.monotonic() - t0 < 3                                               # well before 4 s
    code, body = gen(port, steps=2)
    assert code == 200 and body["data"][0]["b64_json"]
    assert call(port, "POST", "/annuler") == (200, {"annulee": False})           # plus rien en cours


def test_evaluate_embeddings_before_the_saver():
    """The callback evaluates all prompt cache tables (positive and negative), not the rest."""

    class Tab:
        shape, dtype = (1, 2), "bf16"

    class Fake:
        def __init__(self):
            self.evalues = []

        def eval(self, *a):
            self.evalues.extend(a)

    a, b, c = Tab(), Tab(), Tab()
    model = type("M", (), {"prompt_cache": {"chat": (a, b), "flou": (c, None), "x": "texte"}})()
    mx = Fake()
    child_image._EvaluateEmbeddings(mx, model).call_before_loop(1, "chat", None, None)
    assert mx.evalues == [a, b, c]
    child_image._EvaluateEmbeddings(mx, type("M", (), {})()).call_before_loop(1, "chat", None, None)   # no cache: nothing
    assert mx.evalues == [a, b, c]


# ---------------------------------------------------------------- h3image (PLI 5.8.7, MiniMax-H3-Image)

H3 = {"default": "h3image",
      "models": {"h3image": {"class": "h3image", "path": "/x/h3-image-mlx-4bit", "paquet": "/x/minimax_h3_mlx",
                              "size": "1024x1024"}},
      "lora": {}}


def test_catalog_h3image():
    cat = child_image.validate_catalog(json.loads(json.dumps(H3)))
    assert child_image.need_gb(cat, "h3image") == 17.0
    for key, value in (("paquet", ""), ("quantize", 4), ("low_ram", True), ("steps", 8), ("scheduler", "linear"),
                        ("surface_min", 10), ("targets", [{"source": "a", "model": "a"}])):
        mauvais = json.loads(json.dumps(H3))
        mauvais["models"]["h3image"][key] = value
        with pytest.raises(ValueError):
            child_image.validate_catalog(mauvais)
    mauvais = json.loads(json.dumps(H3))
    mauvais["lora"]["style"] = {"path": "/x/s.safetensors", "base": ["h3image"]}
    assert "h3image" in child_image.validate_catalog(mauvais)["lora"]["style"]["base"]   # PLI 7.6: LoRA for h3image


def test_h3image_requests():
    cat = child_image.validate_catalog(json.loads(json.dumps(H3)))
    p = child_image.resolve({"prompt": "a lighthouse at sunset"}, cat)
    assert (p.model, p.scheduler, p.steps, p.width, p.hauteur, p.stream) == ("h3image", "pdd", 6, 1024, 1024, False)
    assert child_image.resolve({"prompt": "a lighthouse", "steps": 6}, cat).steps == 6
    for champs in ({"steps": 8}, {"guidance": 3.0}, {"negative_prompt": "blurry"}, {"lora": [{"name": "x"}]}):
        with pytest.raises(child_image.RequestError) as e:
            child_image.resolve({"prompt": "a lighthouse", **champs}, cat)
        assert e.value.code == 400
    # PLI 7.6 (lot 6): h3image reads its DiT from the disk on request (by stages), also for an edit
    assert child_image.resolve({"prompt": "a lighthouse", "disk_read": True}, cat).stream is True
    assert child_image.need_gb(cat, "h3image", stream=True) == 8.0
    c2 = json.loads(json.dumps(H3))
    c2["models"]["h3image"].update(stream_disk=True, stages=20)
    cat2 = child_image.validate_catalog(c2)
    assert child_image.resolve({"prompt": "a lighthouse"}, cat2).stream is True
    assert child_image.need_gb(cat2, "h3image", stream=True) == 12.4
    c3 = json.loads(json.dumps(H3))
    c3["models"]["h3image"]["stages"] = 51
    with pytest.raises(ValueError, match="etages"):
        child_image.validate_catalog(c3)


FAKE_H3 = {
    "__init__.py": "",
    "layout.py": """
import math
DEFAULT_MIN_AREA = 4_194_304
def canvas_size(height, width, min_generation_area=DEFAULT_MIN_AREA):
    scale = max(1.0, math.sqrt(min_generation_area / (width * height)))
    return (round(height * scale / 32) * 32, round(width * scale / 32) * 32)
""",
    "weights.py": """
from pathlib import Path
REQUIRED = ("config.json",)
def is_tier_dir(path):
    return all((Path(path) / f).exists() for f in REQUIRED)
""",
    "pipeline.py": """
import numpy as np
JOURNAL = []
class Pipeline:
    def __init__(self, weights, dtype=None, stream=None, cache_limit_gb=None):
        JOURNAL.append(("init", str(weights), stream, cache_limit_gb))
    def encode_prompt(self, prompt):
        JOURNAL.append(("encode", prompt))
        return [1, 2, 3], "h"
    def denoise(self, prompt_embeds, n_text, canvas, seed, noise=None, on_step=None):
        JOURNAL.append(("denoise", n_text, tuple(canvas), seed))
        for i in range(6):
            on_step(i, None)
        return "rows", canvas
    def decode(self, rows, lay):
        JOURNAL.append(("decode", tuple(lay)))
        return np.full((lay[0], lay[1], 3), 128, np.uint8)
    def edit(self, prompt, images, height=2048, width=2048, seed=0, min_generation_area=4_194_304, on_step=None):
        from PIL import Image
        from types import SimpleNamespace
        JOURNAL.append(("edit", prompt, [im.size for im in images], (height, width), seed, min_generation_area))
        for i in range(6):
            on_step(i, None)
        JOURNAL.append(("decode-edit",))
        return SimpleNamespace(image=Image.new("RGB", (width, height)), canvas=(height * 2, width * 2),
                               timings={"text_encoder_s": 1.0, "denoise_s": 2.0, "vae_s": 0.5})
""",
}


class _FauxMx:
    bfloat16 = "bf16"

    def reset_peak_memory(self):
        pass

    def get_peak_memory(self):
        return 3 * 2**30

    def clear_cache(self):
        pass


@pytest.fixture
def fake_h3(tmp_path):
    pytest.importorskip("PIL")
    paquet = tmp_path / "minimax_h3_mlx"
    paquet.mkdir()
    for name, text in FAKE_H3.items():
        (paquet / name).write_text(text)
    poids = tmp_path / "tier"
    poids.mkdir()
    (poids / "config.json").write_text("{}")
    for name in [n for n in sys.modules if n == "minimax_h3_mlx" or n.startswith("minimax_h3_mlx.")]:
        del sys.modules[name]
    cat = json.loads(json.dumps(H3))
    cat["models"]["h3image"].update(path=str(poids), paquet=str(paquet), surface_min=512 * 512)
    cat = child_image.validate_catalog(cat)
    flag = tmp_path / "drapeau"
    engine = child_image.MfluxEngine.__new__(child_image.MfluxEngine)        # without mflux: only the h3image path is used
    child_image.Engine.__init__(engine, cat, str(flag), lambda: 1 << 40)
    engine.mx, engine.model, engine.stream, engine.disposable = _FauxMx(), None, None, False
    yield engine, cat, flag
    for name in [n for n in sys.modules if n == "minimax_h3_mlx" or n.startswith("minimax_h3_mlx.")]:
        del sys.modules[name]


def test_h3image_steps_wait_and_resize(fake_h3):
    import io

    from PIL import Image
    engine, cat, flag = fake_h3
    plan = child_image.resolve({"prompt": "a lighthouse at sunset", "size": "256x256", "seed": 7}, cat)
    flag.write_text("")
    threading.Timer(0.3, flag.unlink).start()                  # the general model works: the child waits
    png, infos = engine.generate(plan)
    log = sys.modules["minimax_h3_mlx.pipeline"].JOURNAL
    assert [e[0] for e in log] == ["init", "encode", "denoise", "decode"]
    assert log[2] == ("denoise", 3, (512, 512), 7)               # canvas of surface_min, same aspect
    assert Image.open(io.BytesIO(png)).size == (256, 256)
    assert infos["canvas"] == "512x512" and infos["steps"] == 6 and infos["scheduler"] == "pdd" and infos["pic_gio"] == 3.0
    assert infos["waits"] > 0
    assert engine.key is None                                         # jetable: everything is reloaded next time


def test_h3image_cancel_between_two_steps(fake_h3):
    engine, cat, flag = fake_h3
    plan = child_image.resolve({"prompt": "a lighthouse", "size": "256x256"}, cat)
    pipeline = child_image.h3image_paquet(cat["models"]["h3image"]["paquet"])[0]
    origin = pipeline.Pipeline.denoise

    def denoise(self, *a, on_step=None, **k):
        engine.cancel()
        return origin(self, *a, on_step=on_step, **k)

    pipeline.Pipeline.denoise = denoise
    with pytest.raises(child_image.Cancelled):
        engine.generate(plan)
    assert engine.key is None
    assert "decode" not in [e[0] for e in pipeline.JOURNAL]


def test_h3image_weights_missing(fake_h3, tmp_path):
    engine, cat, _ = fake_h3
    cat["models"]["h3image"]["path"] = str(tmp_path / "rien")
    plan = child_image.resolve({"prompt": "a lighthouse", "size": "256x256"}, cat)
    with pytest.raises(RuntimeError, match="not a MiniMax-H3-Image MLX tier"):
        engine.generate(plan)


# ---------------------------------------------------------------- editing (PLI 5.8.8, POST /v1/images/edits)

def b64_png(width=32, hauteur=32, rvb=(10, 20, 30)) -> str:
    return base64.b64encode(child_image.png_uni(width, hauteur, rvb)).decode()


EDIT = {
    "default": "qwen21",
    "models": {
        "qwen21": {"class": "qwen21", "path": "/x/qwen21", "steps": 40, "edit_steps": 20, "guidance": 4.0,
                   "memory_gb": 23, "edit_memory_gb": 27},
        "qwen2512": {"class": "qwen2512", "path": "/x/qwen2512"},
        "flux3klein": {"class": "flux3klein", "path": "/x/flux3", "steps": 16, "stream_disk": True},
        "h3image": {"class": "h3image", "path": "/x/h3", "paquet": "/x/minimax_h3_mlx"},
    },
    "lora": {
        "lightning": {"path": "/x/l.safetensors", "base": ["qwen21"], "scheduler": "lightning1", "steps": 4,
                      "guidance": 1.0},
        "outpaint": {"path": "/x/o.safetensors", "base": ["flux3klein"], "force": 1.5, "edit_only": True},
    },
}


def edit_cat():
    return child_image.validate_catalog(json.loads(json.dumps(EDIT)))


def test_catalog_edit():
    cat = edit_cat()
    assert child_image.need_gb(cat, "qwen21") == 23 and child_image.need_gb(cat, "qwen21", edit=True) == 27
    assert child_image.need_gb(cat, "flux3klein", edit=True) == 16.0      # class default without the key
    for path, value in ((("models", "qwen21", "edit_steps"), 0), (("models", "qwen2512", "edit_steps"), 8),
                           (("models", "qwen21", "edit_guidance"), 0.5), (("models", "flux3klein", "edit_guidance"), 2),
                           (("models", "qwen21", "edit_memory_gb"), -1), (("lora", "outpaint", "edit_only"), "oui")):
        mauvais = json.loads(json.dumps(EDIT))
        mauvais[path[0]][path[1]][path[2]] = value
        with pytest.raises(ValueError):
            child_image.validate_catalog(mauvais)
    mauvais = json.loads(json.dumps(EDIT))
    mauvais["lora"]["q"] = {"path": "/x/q.safetensors", "base": ["qwen2512"], "edit_only": True}
    with pytest.raises(ValueError):                                   # editing-only LoRA on a base that does not edit
        child_image.validate_catalog(mauvais)


def test_edit_requests():
    cat = edit_cat()
    r = lambda **d: child_image.resolve({"prompt": "make it night", "image": b64_png(), **d}, cat, edit=True)  # noqa: E731
    p = r()
    assert (p.model, p.edit, p.steps, p.width, p.hauteur, p.guidance, len(p.references)) == \
        ("qwen21", True, 20, 0, 0, 4.0, 1)                          # etapes_retouche, size of the reference
    assert p.references[0][:8] == b"\x89PNG\r\n\x1a\n" and p.key != child_image.resolve({"prompt": "x"}, cat).key
    assert r(size="512x768").width == 512
    assert r(image="data:image/png;base64," + b64_png()).references
    assert len(r(image=[b64_png(), b64_png()]).references) == 2
    assert len(r(image=None, images=[{"image_url": "data:image/png;base64," + b64_png()}, b64_png()]).references) == 2
    m = r(mask=b64_png(), strength=0.6)
    assert m.masque is not None and m.force_edit == 0.6
    f = r(model="flux3klein", lora=[{"name": "outpaint"}])
    assert (f.steps, f.loras, f.stream) == (16, [("outpaint", 1.5)], False)      # an edit never reads from the disk
    assert r(model="h3image").steps == 6 and len(r(model="h3image", image=[b64_png()] * 16).references) == 16
    assert r(negative_prompt="blurry").negative == "blurry"                       # guidance 4: negative branch
    cat["models"]["qwen21"]["edit_guidance"] = 1.0
    assert r().guidance == 1.0 and child_image.resolve({"prompt": "x"}, cat).guidance == 4.0
    p = r(negative_prompt="blurry")                                   # PLI 5.8.9: guidance 1 -> 4 (catalogue) with a negative
    assert (p.guidance, p.guidance_auto) == (4.0, "negative_prompt")
    with pytest.raises(child_image.RequestError):
        r(negative_prompt="blurry", guidance=1.0)                     # guidance 1 asked: the negative would be ignored, 400
    assert r(guidance=3.0, negative_prompt="blurry").guidance == 3.0 and r(guidance=3.0).guidance_auto is None
    del cat["models"]["qwen21"]["edit_guidance"]
    refusal = [
        {"model": "qwen2512"},                                        # no editing variant
        {"image": None}, {"image": []}, {"image": "pas du base64 !"}, {"image": base64.b64encode(b"GIF89a....").decode()},
        {"image": "https://exemple.org/a.png"}, {"images": [b64_png()]},             # image and images together
        {"image": [b64_png()] * 11}, {"model": "h3image", "image": [b64_png()] * 17},
        {"model": "flux3klein", "mask": b64_png()}, {"model": "h3image", "strength": 0.5},
        {"strength": 0}, {"strength": 1.5}, {"mask": "xx"},
        {"lora": [{"name": "lightning"}]},                             # Lightning schedule: generations only
        {"size": "528x528"},                                          # qwen21 edit: multiples of 32
        {"steps": 1}, {"guidance": 0.5}, {"disk_read": True, "model": "flux3klein"},
        {"model": "h3image", "steps": 8}, {"model": "h3image", "guidance": 2.0},
    ]
    for champs in refusal:
        with pytest.raises(child_image.RequestError) as e:
            r(**champs)
        assert e.value.code == 400, champs
    with pytest.raises(child_image.RequestError) as e:
        child_image.resolve({"prompt": "x", "model": "flux3klein", "lora": ["outpaint"]}, cat)
    assert e.value.code == 400 and "edit" in e.value.message          # editing-only LoRA refused by generations


def test_simulated_http_edit(tmp_path):
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(EDIT))
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    sorties = tmp_path / "sorties"
    proc = subprocess.Popen([sys.executable, "-I", str(SCRIPT), "--port", str(port), "--catalogue", str(path),
                             "--simuler", "--sorties", str(sorties)], env=env, stdin=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 20
        while time.monotonic() < end:
            try:
                if call(port, "GET", "/sante")[0] == 200:
                    break
            except OSError:
                time.sleep(0.05)
        code, rep = call(port, "POST", "/v1/images/edits", {"prompt": "make it night", "image": b64_png(), "seed": 4})
        assert code == 200, rep
        assert rep["pli"]["edit"] is True and rep["pli"]["references"] == 1 and rep["pli"]["steps"] == 20
        assert base64.b64decode(rep["data"][0]["b64_json"])[:8] == b"\x89PNG\r\n\x1a\n"
        assert rep["pli"]["file"].endswith("-defaut-retouche-4.png")
        meta = json.loads(Path(rep["pli"]["file"][:-4] + ".json").read_text())
        assert "image" not in meta["request"] and meta["request"]["prompt"] == "make it night"
        code, rep = call(port, "POST", "/v1/images/edits", {"prompt": "x", "model": "qwen2512", "image": b64_png()})
        assert code == 400 and rep["error"]["type"] == "retouche_impossible" and "qwen21" in rep["error"]["message"]
        code, rep = call(port, "POST", "/v1/images/generations", {"prompt": "x", "model": "flux3klein", "lora": ["outpaint"]})
        assert code == 400
        code, _ = call(port, "POST", "/v1/images/edits", {"prompt": "x", "model": "flux3klein", "lora": ["outpaint"],
                                                           "image": b64_png()})
        assert code == 200
    finally:
        proc.terminate()
        proc.wait(5)


def test_openai_mask_to_mflux():
    Image = pytest.importorskip("PIL.Image")
    rgba = Image.new("RGBA", (4, 2), (0, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))                               # transparent: repainted
    m = child_image.masque_mflux(rgba)
    assert m.mode == "L" and m.getpixel((0, 0)) == 255 and m.getpixel((1, 0)) == 0
    assert child_image.masque_mflux(Image.new("L", (2, 2), 255)).getpixel((0, 0)) == 255   # without alpha: as is


def test_size_same_aspect():
    assert child_image.same_aspect_size((1000, 1000), 1024 * 1024) == (1024, 1024)
    assert child_image.same_aspect_size((2000, 1000), 1024 * 1024) == (1456, 720)
    assert child_image.same_aspect_size((100, 4000), 1024 * 1024) == (256, 2048)          # within the route's limits


def test_h3image_edit(fake_h3):
    import io

    from PIL import Image
    engine, cat, flag = fake_h3
    src = io.BytesIO()
    Image.new("RGB", (600, 300), (200, 10, 10)).save(src, format="PNG")
    image = base64.b64encode(src.getvalue()).decode()
    plan = child_image.resolve({"prompt": "<Picture 1> at night, a long description", "image": [image, image],
                                "seed": 5}, cat, edit=True)
    flag.write_text("")
    threading.Timer(0.3, flag.unlink).start()
    png, infos = engine.generate(plan)
    log = sys.modules["minimax_h3_mlx.pipeline"].JOURNAL
    edit = [e for e in log if e[0] == "edit"][0]
    assert edit[2] == [(600, 300), (600, 300)] and edit[4] == 5 and edit[5] == 512 * 512
    assert edit[3] == (720, 1456)                                    # catalogue area (1024x1024), aspect of image 1
    assert Image.open(io.BytesIO(png)).size == (1456, 720)
    assert infos["edit"] and infos["references"] == 2 and infos["waits"] > 0 and infos["canvas"] == "2912x1440"
    assert engine.key is None
    unreadable = child_image.resolve({"prompt": "x", "image": base64.b64encode(b"\x89PNG\r\n\x1a\nabc").decode()}, cat,
                                    edit=True)
    with pytest.raises(child_image.RequestError) as e:                # unreadable image: 400 before any loading
        engine.generate(unreadable)
    assert e.value.code == 400


def test_h3image_edit_cancelled_between_two_steps(fake_h3):
    engine, cat, _ = fake_h3
    plan = child_image.resolve({"prompt": "x", "image": b64_png(64, 64)}, cat, edit=True)
    pipeline = child_image.h3image_paquet(cat["models"]["h3image"]["paquet"])[0]
    origin = pipeline.Pipeline.edit

    def edit(self, *a, on_step=None, **k):
        def pas(i, rows):
            if i == 2:
                engine.cancel()
            on_step(i, rows)
        return origin(self, *a, on_step=pas, **k)

    pipeline.Pipeline.edit = edit
    with pytest.raises(child_image.Cancelled):
        engine.generate(plan)
    assert "decode-edit" not in [e[0] for e in pipeline.JOURNAL] and engine.key is None


def test_automatic_guidance_with_a_negative_prompt_qwen21():
    """PLI 5.8.9: qwen21 runs its negative branch only with guidance > 1; a default guidance of 1 is raised."""
    cat = edit_cat()
    cat["models"]["qwen21"]["guidance"] = 1.0
    p = child_image.resolve({"prompt": "x", "negative_prompt": "blurry"}, cat)
    assert (p.guidance, p.guidance_auto) == (child_image.GUIDANCE_NEGATIVE, "negative_prompt")
    assert child_image.resolve({"prompt": "x"}, cat).guidance == 1.0                       # without negative: unchanged
    for champs in ({"guidance": 1.0}, {"lora": ["lightning"]}):       # asked, or imposed by the Lightning schedule: 400
        with pytest.raises(child_image.RequestError) as e:
            child_image.resolve({"prompt": "x", "negative_prompt": "blurry", **champs}, cat)
        assert e.value.code == 400 and "negative_prompt" in e.value.message
    cat["models"]["qwen21"]["guidance"] = 4.0                        # the catalogue guidance (> 1) already runs it
    p = child_image.resolve({"prompt": "x", "negative_prompt": "blurry"}, cat)
    assert (p.guidance, p.guidance_auto) == (4.0, None)


def test_automatic_guidance_in_response(tmp_path):
    cat = json.loads(json.dumps(EDIT))
    cat["models"]["qwen21"]["edit_guidance"] = 1.0
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(cat))
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.Popen([sys.executable, "-I", str(SCRIPT), "--port", str(port), "--catalogue", str(path), "--simuler"],
                            env=env, stdin=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 20
        while time.monotonic() < end:
            try:
                if call(port, "GET", "/sante")[0] == 200:
                    break
            except OSError:
                time.sleep(0.05)
        code, rep = call(port, "POST", "/v1/images/edits", {"prompt": "x", "image": b64_png(), "negative_prompt": "flou"})
        assert code == 200 and rep["pli"]["guidance"] == 4.0 and rep["pli"]["guidance_auto"] == "negative_prompt"
        code, rep = call(port, "POST", "/v1/images/edits", {"prompt": "x", "image": b64_png()})
        assert code == 200 and rep["pli"]["guidance"] == 1.0 and "guidance_auto" not in rep["pli"]
    finally:
        proc.terminate()
        proc.wait(5)


def test_lora_fits_every_model_of_its_class():
    """PLI 6.2 (25/11/2026): a LoRA declared for krea2 also fits krea2q48 (same class); "lora": false opts out."""
    cat = child_image.validate_catalog({
        "models": {"krea2": {"class": "krea2", "path": "x", "memory_gb": 29},
                    "krea2q48": {"class": "krea2", "path": "y", "memory_gb": 24},
                    "krea2fige": {"class": "krea2", "path": "z", "memory_gb": 24, "lora": False},
                    "qwen21": {"class": "qwen21", "path": "q", "memory_gb": 20}},
        "lora": {"style": {"path": "s.safetensors", "base": ["krea2"]}}})
    assert cat["lora"]["style"]["base"] == ["krea2", "krea2q48"]


def test_canvas_option_of_the_request():
    """PLI 6.2: « canvas » chosen by the request, the same for every engine; the catalogue only gives the default."""
    import pytest
    from types import SimpleNamespace
    from pli.gen.child_image import RequestError, read_canvas, surface_h3image, drawing_canvas
    assert read_canvas(None) is None and read_canvas("native") == 0 and read_canvas("natif") == 0
    assert read_canvas("forcerendersize") == 0 and read_canvas("ForceRenderSize") == 0 and read_canvas("force-render-size") == 0
    assert read_canvas("2048x2048") == 4_194_304 and read_canvas(4_194_304) == 4_194_304 and read_canvas("1048576") == 1_048_576
    for fake in ("grand", True, 10, "99999x99999", 3.5):
        with pytest.raises(RequestError):
            read_canvas(fake)
    plan = lambda canvas, w=1024, h=1024: SimpleNamespace(canvas=canvas, width=w, hauteur=h)
    assert drawing_canvas(plan(None)) is None and drawing_canvas(plan(0)) is None
    assert drawing_canvas(plan(1024 * 1024)) is None                     # not larger than the size asked
    assert drawing_canvas(plan(4_194_304)) == (2048, 2048)
    w, h = drawing_canvas(plan(4_194_304, 1024, 768))
    assert w * h >= 4_194_304 and w % 16 == 0 and h % 16 == 0 and abs(w / h - 4 / 3) < 0.02
    layout = SimpleNamespace(DEFAULT_MIN_AREA=4_194_304)
    assert surface_h3image(plan(None), {}, layout) == 4_194_304               # the model's rule
    assert surface_h3image(plan(None), {"surface_min": 1024}, layout) == 1024   # the catalogue's default
    assert surface_h3image(plan(0), {}, layout) == 1024                       # native: the size asked
    assert surface_h3image(plan(2_000_000), {"surface_min": 1024}, layout) == 2_000_000


def test_resolve_reads_the_canvas():
    from pli.gen.child_image import RequestError, resolve
    import pytest
    cat = {"default": "k", "models": {"k": {"class": "flux3klein", "path": "/x", "steps": 4, "size": "1024x1024"}},
           "lora": {}}
    assert resolve({"prompt": "un chat"}, cat).canvas is None
    assert resolve({"prompt": "un chat", "canvas": "native"}, cat).canvas == 0
    assert resolve({"prompt": "un chat", "canvas": "2048x2048"}, cat).canvas == 4_194_304
    with pytest.raises(RequestError):
        resolve({"prompt": "un chat", "canvas": "énorme"}, cat)
