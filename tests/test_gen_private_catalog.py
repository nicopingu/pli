"""Private LoRA catalogues (PLI_GEN_CATALOGUE_PRIVE, TOML files): reading, merging, applied defaults (without model)."""

from __future__ import annotations

import json
import os
import time

import pytest

from pli.gen import private_catalog, child_image, child_video
from pli.gen.config import check_private_catalogs
from pli.gen.supervisor import Family

TOML = """
[image.prive-krea]
fichier = "/x/prive-krea.safetensors"
base = "krea2"
force = 0.9
defauts = {passes = 6, taille = "768x768"}

[image.prive-qwen]
fichier = "/x/prive-qwen.safetensors"
base = ["qwen2512"]
cibles = [{source = "img_mod.1", modele = "img_mod_linear"}]
defauts = {passes = 20, guidance = 3.5}

[video.prive-video]
fichier = "/x/prive-video.safetensors"
mode = "sauvegardee"
taille_go = 33
defauts = {passes = 8, taille = "640x384", secondes = 3}
"""


def write(tmp_path, text, name="prive.toml"):
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    return str(f)


def private_env(*paths):
    return {private_catalog.ENV: os.pathsep.join(paths)}


def image_catalog(tmp_path):
    c = {"default": "qwen21",
         "models": {"qwen21": {"class": "qwen21", "path": "/m/q21", "steps": 40, "guidance": 4.0},
                     "qwen2512": {"class": "qwen2512", "path": "/m/q2512", "steps": 30, "guidance": 4.0},
                     "krea2": {"class": "krea2", "path": "/m/k", "scheduler": "er_sde", "steps": 8, "guidance": 1.0}},
         "lora": {"public": {"path": "/x/public.safetensors", "base": ["krea2"]}}}
    f = tmp_path / "catalogue-image.json"
    f.write_text(json.dumps(c))
    return str(f)


def test_absent_changes_nothing(tmp_path):
    assert private_catalog.paths({}) == [] and private_catalog.paths({private_catalog.ENV: " "}) == []
    cat = child_image.load_catalog(image_catalog(tmp_path), environ={})
    assert set(cat["lora"]) == {"public"}


def test_read_and_conversion(tmp_path):
    e = private_catalog.read([write(tmp_path, TOML)])
    assert set(e["image"]) == {"prive-krea", "prive-qwen"} and set(e["video"]) == {"prive-video"}
    k = e["image"]["prive-krea"]
    assert k == {"path": "/x/prive-krea.safetensors", "base": ["krea2"], "force": 0.9, "private": True,
                 "defaults": {"passes": 6, "size": "768x768"}}
    assert e["image"]["prive-qwen"]["targets"] == [{"source": "img_mod.1", "model": "img_mod_linear"}]
    v = e["video"]["prive-video"]
    assert v["base"] == ["h3"] and v["mode"] == "sauvegardee" and v["size_gb"] == 33.0
    assert v["defaults"] == {"passes": 8, "size": "640x384", "seconds": 3.0}


@pytest.mark.parametrize("text, pattern", [
    ('[image.a]\nfichier = "/x"\nbase = "krea2"\npasses = 8\n', "unknown key(s) passes"),
    ('[image.a]\nbase = "krea2"\n', "fichier"),
    ('[image.a]\nfichier = "/x"\n', "base"),
    ('[image.a]\nfichier = "/x"\nbase = "krea2"\ndefauts = {passes = 0}\n', "passes"),
    ('[image.a]\nfichier = "/x"\nbase = "krea2"\ndefauts = {taille = "grand"}\n', "taille"),
    ('[image.a]\nfichier = "/x"\nbase = "krea2"\ndefauts = {secondes = 2}\n', "unknown key(s)"),
    ('[video.a]\nfichier = "/x"\nmode = "toujours"\n', "mode"),
    ('[audio.a]\nfichier = "/x"\n', "unknown section(s)"),
    ('[image.a\n', "invalid TOML"),
])
def test_clear_errors(tmp_path, text, pattern):
    with pytest.raises(ValueError) as e:
        private_catalog.read([write(tmp_path, text)])
    assert pattern in str(e.value)


def test_public_or_duplicate_name_refused(tmp_path):
    double = write(tmp_path, '[image.public]\nfichier = "/x/p"\nbase = "krea2"\n', "double.toml")
    with pytest.raises(ValueError) as e:
        child_image.load_catalog(image_catalog(tmp_path), environ=private_env(double))
    assert "already in the public catalog" in str(e.value)
    a = write(tmp_path, '[image.x]\nfichier = "/a"\nbase = "krea2"\n', "a.toml")
    b = write(tmp_path, '[image.x]\nfichier = "/b"\nbase = "krea2"\n', "b.toml")
    with pytest.raises(ValueError) as e:
        private_catalog.read([a, b])
    assert "defined twice" in str(e.value)


def test_image_defaults_applied_without_forcing_them(tmp_path):
    cat = child_image.load_catalog(image_catalog(tmp_path), environ=private_env(write(tmp_path, TOML)))
    assert {"public", "prive-krea", "prive-qwen"} <= set(cat["lora"])
    p = child_image.resolve({"prompt": "x", "model": "krea2", "lora": [{"name": "prive-krea"}]}, cat)
    assert p.steps == 6 and p.loras == [("prive-krea", 0.9)] and (p.width, p.hauteur) == (768, 768)
    p2 = child_image.resolve({"prompt": "x", "model": "krea2", "steps": 4, "size": "512x512",
                              "lora": [{"name": "prive-krea", "force": 1.2}]}, cat)
    assert p2.steps == 4 and p2.loras == [("prive-krea", 1.2)] and p2.width == 512     # the request takes precedence
    q = child_image.resolve({"prompt": "x", "model": "qwen2512", "lora": ["prive-qwen"]}, cat)
    assert q.steps == 20 and q.guidance == 3.5
    no_model = child_image.resolve({"prompt": "x", "model": "krea2"}, cat)
    assert no_model.steps == 8 and no_model.width == 1024                          # without LoRA: the model


def test_video_defaults_appliques(tmp_path, monkeypatch):
    for name in ("PLI_GEN_DRAPEAU", "PLI_GEN_DRAPEAU_AUTRES"):
        monkeypatch.delenv(name, raising=False)
    base = tmp_path / "MiniMax-H3"
    base.mkdir()
    lora = tmp_path / "prive-video.safetensors"
    lora.write_bytes(b"lora")
    toml = write(tmp_path, TOML.replace("/x/prive-video.safetensors", str(lora)))
    c = {"default": "h3", "models": {"h3": {"path": str(base)}}, "lora": {},
         "merges_dir": str(tmp_path / "fusions"), "cache_merges": str(tmp_path / "cache"), "fusion": {"margin_gb": 0}}
    f = tmp_path / "catalogue-video.json"
    f.write_text(json.dumps(c))
    monkeypatch.setenv(private_catalog.ENV, toml)
    cat = child_video.load_catalog(str(f))
    assert cat["lora"]["prive-video"]["private"] is True
    m = child_video.Engine("", "", str(tmp_path / "s"), simuler=True, catalog=cat)
    m.place_free = lambda path: 1 << 40          # the defaults are checked here, not this machine's free disk space
    try:
        t = m.create({"prompt": "x", "lora": [{"name": "prive-video"}]})
        assert t.params["steps"] == 8 and t.params["size"] == "640x384" and t.params["seconds"] == 3.0
        t2 = m.create({"prompt": "x", "lora": [{"name": "prive-video"}], "steps": 4, "size": "512x512", "frames": 9})
        assert t2.params["steps"] == 4 and t2.params["size"] == "512x512" and "seconds" not in t2.params
    finally:
        m.stop()


def test_startup_check(tmp_path):
    cat = image_catalog(tmp_path)
    fam = {"image": Family(name="image", argv=["py", "child_image.py", "--catalogue", cat], port=1)}
    assert check_private_catalogs(fam, environ={}) == {}
    names = check_private_catalogs(fam, environ=private_env(write(tmp_path, TOML)))
    assert names == {"image": ["prive-krea", "prive-qwen"], "video": ["prive-video"]}
    double = write(tmp_path, '[image.public]\nfichier = "/x/p"\nbase = "krea2"\n', "double.toml")
    with pytest.raises(ValueError):
        check_private_catalogs(fam, environ=private_env(double))


def test_catalog_key_removed_from_config_passed_to_children_only(tmp_path, monkeypatch):
    """« catalogue_prive » of PLI_GEN_CONFIG: in the child processes' environment, not the server's (checkpoints key)."""

    from pli.gen import config
    toml = write(tmp_path, TOML)
    cat = image_catalog(tmp_path)
    cfg = tmp_path / "pli-gen.json"
    cfg.write_text(json.dumps({"private_catalog": [toml], "families": {
        "image": {"argv": ["{python}", "child_image.py", "--catalogue", cat], "port": 18999, "memory_gb": 1}}}))
    monkeypatch.setenv("PLI_GEN_CONFIG", str(cfg))
    monkeypatch.delenv(private_catalog.ENV, raising=False)
    sup = config.supervisor_from_env()
    try:
        assert sup.env == {private_catalog.ENV: toml}
        assert private_catalog.ENV not in os.environ
    finally:
        sup.stop()
    monkeypatch.setenv(private_catalog.ENV, toml)                      # both at the same time: refused
    with pytest.raises(ValueError):
        config.supervisor_from_env()
    monkeypatch.delenv(private_catalog.ENV)
    double = write(tmp_path, '[image.public]\nfichier = "/x/p"\nbase = "krea2"\n', "double.toml")
    cfg.write_text(json.dumps({"private_catalog": double, "families": {
        "image": {"argv": ["{python}", "child_image.py", "--catalogue", cat], "port": 18999, "memory_gb": 1}}}))
    with pytest.raises(ValueError):                                     # name already public: startup fails
        config.supervisor_from_env()
