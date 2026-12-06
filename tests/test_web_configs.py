"""PLI 7.8.0: the web page lists, saves and brings back named configurations."""

from types import SimpleNamespace

from pli.webui.server import WebUI


def test_web_configs(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_CONFIGS_DIR", str(tmp_path / "configs"))
    cfg = tmp_path / "pli.toml"
    cfg.write_text("[server]\nparallel = 2\n")
    ui = WebUI.__new__(WebUI)
    ui.file = cfg
    assert ui._configs()["configs"] == []
    r = ui._config_save({"name": "laptop"})
    assert [c["name"] for c in r["configs"]] == ["laptop"]
    cfg.write_text("[server]\nparallel = 4\n")
    r = ui._config_use({"name": "laptop"})
    assert r["kept"].startswith("before-laptop-") and "parallel = 2" in cfg.read_text()
