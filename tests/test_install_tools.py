"""PLI 6.2, lots 3b and 5: pli tiers (third-party programs) and pli connect (tool configuration)."""

import json
from types import SimpleNamespace

from pli.install import tools


def test_programs_found_in_the_generation_environments(tmp_path):
    voice = tmp_path / "voix.json"
    voice.write_text(json.dumps({"voice": {"a": {"model": "kokoro"}, "b": {"model": "tiny-voca", "python": "/v/tiny/python"}}}))
    video = tmp_path / "video.json"
    video.write_text(json.dumps({"h3": "/opt/h3.c/h3", "models": {}}))
    cfg = tmp_path / "gen.json"
    cfg.write_text(json.dumps({"families": {
        "audio": {"argv": ["/v/audio/python", "-I", "child_audio.py", "--voix", str(voice)]},
        "image": {"argv": ["/v/mflux/python", "-I", "child_image.py"]},
        "video": {"argv": ["{python}", "-m", "pli.gen.child_video", "--catalogue", str(video)]}}}))
    fam = tools.gen_families({"PLI_GEN_CONFIG": str(cfg)})
    assert tools.python_of(fam["image"]) == "/v/mflux/python" and tools.python_of(fam["video"]) is None
    assert tools.h3_of(fam["video"]) == "/opt/h3.c/h3" and tools.h3_of(fam["image"]) is None
    assert tools.tiny_voca_of(fam["audio"]) == "/v/tiny/python"
    assert tools.gen_families({}) == {} and tools.gen_families({"PLI_GEN_CONFIG": str(tmp_path / "absent")}) == {}
    names = [t.name for t in tools.catalog({"PLI_GEN_CONFIG": str(cfg)})]
    assert {"mlx", "mlx-lm", "mflux", "mlx-audio", "h3.c", "ffmpeg", "macmon", "onnxruntime"} <= set(names)
    ok, detail = tools._module("module_qui_n_existe_pas")
    assert not ok and "not importable" in detail
    ok, detail = tools._module("json", str(tmp_path / "pas-de-python"))
    assert not ok and "missing" in detail


def test_connect_prints_every_tool_without_the_key(capsys):
    a = SimpleNamespace(tool=None, base="http://c3po:8080/v1", port=8080, model="expert", key_env="PLI_API_KEY")
    assert tools.connect(a) == 0
    text = capsys.readouterr().out
    for title in ("Claude Code", "Hermes", "Qwen Code", "dsh", "OpenAI client"):
        assert title in text
    assert "http://c3po:8080/v1/v1" not in text and "<KEY>" in text
    a.tool = "qwen-code"
    assert tools.connect(a) == 0
    block = capsys.readouterr().out
    settings = json.loads(block[block.index("{"):block.rindex("}") + 1])
    entry = settings["modelProviders"]["openai"][0]
    assert entry["baseUrl"] == "http://c3po:8080/v1" and entry["envKey"] == "PLI_API_KEY" and entry["id"] == "expert"
    a.tool = "inconnu"
    assert tools.connect(a) == 2


def test_heretic_is_found_in_its_own_venv_and_run_as_a_program(tmp_path, monkeypatch, capsys):
    from pli.install import heretic
    bin_ = tmp_path / "v" / "bin"
    bin_.mkdir(parents=True)
    b = bin_ / "heretic-mlx"
    b.write_text("#!/bin/sh\necho args:$@\n")
    b.chmod(0o755)
    monkeypatch.setitem(heretic.PROGRAMMES, "mlx", {**heretic.PROGRAMMES["mlx"], "venvs": (str(tmp_path / "v"),)})
    assert heretic.find("mlx") == str(b)
    assert heretic.command(SimpleNamespace(engine="mlx", installer=False, check=True, args=[])) == 0
    assert heretic.command(SimpleNamespace(engine="mlx", installer=False, check=False, args=["--", "m", "--n-trials", "2"])) == 0
    assert heretic.command(SimpleNamespace(engine="mlx", installer=False, check=False, args=[])) == 2
    monkeypatch.setitem(heretic.PROGRAMMES, "mlx", {**heretic.PROGRAMMES["mlx"], "venvs": (str(tmp_path / "rien"),),
                                                   "binary": "heretic-mlx-absent"})
    assert heretic.command(SimpleNamespace(engine="mlx", installer=False, check=False, args=["--", "m"])) == 1


def test_models_add_checks_before_any_download(tmp_path):
    from pli.install import add_models as M
    sib = lambda n, t: SimpleNamespace(rfilename=n, size=t)
    api = SimpleNamespace(model_info=lambda repo, files_metadata: SimpleNamespace(
        siblings=[sib("config.json", 10), sib("model.safetensors", 3 * M.GB), sib("README.md", 5)],
        tags=["mlx", "license:apache-2.0"], card_data={"license": "apache-2.0"}, gated=False))
    e = M.examiner("o/r", api=api, read_config=lambda repo: {"model_type": "qwen3_5", "quantization": {"bits": 4}})
    assert e["size_bytes"] == 3 * M.GB and e["format"] == "mlx" and e["licence"] == "apache-2.0" and e["model_type"] == "qwen3_5"
    lines = {c: (ok, d) for c, ok, d in M.verdict(e, directory=tmp_path, free_gpu=2 * M.GB)}
    assert lines["format"][0] and lines["licence"][0] and not lines["memory"][0]       # 3 GB do not fit in 2
    gguf = M.examiner("o/g", api=SimpleNamespace(model_info=lambda repo, files_metadata: SimpleNamespace(
        siblings=[sib("m-Q4.gguf", M.GB)], tags=[], card_data=None, gated=True)))
    assert gguf["format"] == "gguf" and gguf["licence"] is None
    lines = {c: ok for c, ok, _ in M.verdict(gguf, directory=tmp_path, free_gpu=None)}
    assert lines["format"] is False and lines["access"] is False and "memory" not in lines
    assert M.connections({}) == 2 and M.connections({"PLI_DOWNLOAD_CONNECTIONS": "40"}) == 16
