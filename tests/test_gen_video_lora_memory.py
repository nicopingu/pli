"""PLI 5.6.5: video LoRA applied in memory by h3 (--lora), several at once (simulated h3 and conversion)."""
from __future__ import annotations

import os

import pytest

from pli.gen.child_video import GB, LORA_MAX, RequestError, Engine, validate_catalog

from test_gen_video_file import argv_h3, wait, env, engines  # noqa: F401  (fixtures)


def catalog(env, **plus):
    base = env / "MiniMax-H3"
    base.mkdir(exist_ok=True)
    loras = {}
    for name, mode in (("turbo", "en_memoire"), ("style", "en_memoire"), ("motion", "en_memoire"), ("vieux", "sauvegardee"),
                      ("e", "en_memoire"), ("f", "en_memoire")):
        f = env / "lora" / f"{name}.safetensors"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b"lora" * 100)
        loras[name] = {"path": str(f), "force": 1.0, "mode": mode, "size_gb": 100_000 / GB}
    loras["turbo"]["steps"] = 8
    loras["turbo"]["defaults"] = {"size": "512x512", "seconds": 2}
    loras["style"]["defaults"] = {"size": "864x480", "seconds": 5}
    c = {"default": "h3", "models": {"h3": {"path": str(base)}}, "lora": loras,
         "merges_dir": str(env / "sauvegardes"), "cache_merges": str(env / "cache"), "cache_go": 250_000 / GB,
         "fusion": {"margin_gb": 0}, "lora_native": {"directory": str(env / "natif")}}
    c.update(plus)
    return validate_catalog(c)


def test_two_lora_in_memory_passed_to_h3_without_merge(env, engines):
    m = engines(env, catalog(env))
    t = m.create({"prompt": "x", "lora": [{"name": "turbo"}, {"name": "style", "force": 0.7}]})
    wait(lambda: t.status == "completed")
    argv = argv_h3(m, t)
    native = sorted(os.listdir(env / "natif"))
    assert len(native) == 2 and all(n.endswith(".safetensors") for n in native)
    assert all(f"--lora {f}@" in argv for f in t.merge["files"])
    assert argv.count("--lora ") == 2 and "@0.7" in argv
    assert f"-d {env / 'MiniMax-H3'} " in argv                  # base model, no merged copy
    assert not (env / "cache").exists() and not (env / "sauvegardes").exists()
    assert t.merge["mode"] == "en_memoire" and len(t.merge["files"]) == 2
    v = m.view(t)
    assert v["lora"] == [{"name": "turbo", "force": 1.0}, {"name": "style", "force": 0.7}]
    # defaults: those of the first LoRA that has them (turbo: 8 steps, 512x512, 2 s)
    assert "--steps 8" in argv and "--width 512 --height 512" in argv and "--seconds 2" in argv


def test_conversion_done_once(env, engines):
    m = engines(env, catalog(env))
    t = m.create({"prompt": "x", "lora": [{"name": "motion"}]})
    wait(lambda: t.status == "completed")
    file = t.merge["files"][0]
    before = os.stat(file).st_mtime_ns
    u = m.create({"prompt": "y", "lora": [{"name": "motion", "force": 0.5}]})
    wait(lambda: u.status == "completed")
    assert u.merge["files"] == [file] and os.stat(file).st_mtime_ns == before
    assert "@0.5" in argv_h3(m, u)


def test_combination_refused_with_merged_lora(env, engines):
    m = engines(env, catalog(env))
    for lora in ([{"name": "turbo"}, {"name": "vieux"}], [{"name": "vieux"}, {"name": "turbo"}],
                 [{"name": "turbo"}, {"name": "turbo"}],
                 [{"name": n} for n in ("turbo", "style", "motion", "e", "f")][:LORA_MAX + 1]):
        with pytest.raises(RequestError) as e:
            m.create({"prompt": "x", "lora": lora})
        assert e.value.code == 400, lora


def test_a_merged_lora_alone_keeps_the_merge(env, engines, monkeypatch):
    m = engines(env, catalog(env))
    t = m.create({"prompt": "x", "lora": [{"name": "vieux"}]})
    wait(lambda: t.status == "completed")
    assert t.merge["source"] == "nouvelle" and "--lora" not in argv_h3(m, t)


def test_conversion_failure_reported(env, engines, monkeypatch):
    monkeypatch.setenv("FAUX_NATIF_ECHEC", "1")
    m = engines(env, catalog(env))
    t = m.create({"prompt": "x", "lora": [{"name": "turbo"}]})
    wait(lambda: t.status == "failed")
    assert t.error_type == "lora" and "conversion" in t.error
    assert not os.listdir(env / "natif")


def test_without_native_folder_503(env, engines):
    m = engines(env, catalog(env, lora_native={}))
    with pytest.raises(RequestError) as e:
        m.create({"prompt": "x", "lora": [{"name": "turbo"}]})
    assert e.value.code == 503 and e.value.type == "lora"


def test_memory_need_counts_lora(env, engines):
    m = engines(env, catalog(env), available_memory=lambda: int(12.3 * GB))
    m.create({"prompt": "x"})                                          # 12 GB: accepted
    m2 = engines(env, catalog(env), available_memory=lambda: int(12.3 * GB))
    with pytest.raises(RequestError) as e:                           # + 0.6 GB delta buffer: refused
        m2.create({"prompt": "x", "lora": [{"name": "turbo"}]})
    assert e.value.code == 503 and e.value.type == "memoire"
