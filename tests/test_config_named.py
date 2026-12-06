"""PLI 7.8.0: named configurations, saved and brought back (pli config:save / config:saved / config:use)."""

import argparse

import pytest

from pli.config import commands as C


def ns(**kw):
    return argparse.Namespace(**{"file": None, "replace": False, **kw})


def test_save_list_and_use(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PLI_CONFIGS_DIR", str(tmp_path / "configs"))
    cfg = tmp_path / "pli.toml"
    cfg.write_text('[server]\nparallel = 2\n')
    assert C.cmd_save(ns(name="laptop", file=str(cfg))) == 0
    with pytest.raises(ValueError):
        C.cmd_save(ns(name="laptop", file=str(cfg)))                 # no overwrite without --replace
    with pytest.raises(ValueError):
        C.cmd_save(ns(name="../evil", file=str(cfg)))
    cfg.write_text('[server]\nparallel = 4\n')
    assert C.cmd_use(ns(name="laptop", file=str(cfg))) == 0
    assert "parallel = 2" in cfg.read_text()
    kept = list((tmp_path / "configs").glob("before-laptop-*.toml"))
    assert len(kept) == 1 and "parallel = 4" in kept[0].read_text()
    C.cmd_saved(ns())
    assert "laptop" in capsys.readouterr().out
    with pytest.raises(ValueError):
        C.cmd_use(ns(name="nothing", file=str(cfg)))
