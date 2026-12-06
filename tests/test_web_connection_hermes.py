"""PLI 0.7.88: the Hermes block of the Connection tab, alone or with several models (main, fallback, side tasks, subagents)."""

from __future__ import annotations

import pytest

yaml = pytest.importorskip("yaml")

from pli.webui import connection as C  # noqa: E402


def _hermes(**kw):
    return next(s for s in C.snippets("http://c3po:8080", "qwen4-35b-a3b", **kw) if s["id"] == "hermes")


def test_one_model_keeps_the_short_block():
    text = _hermes()["text"]
    assert "auxiliary" not in text and "delegation" not in text and C.PLACEHOLDER in text
    assert yaml.safe_load(text)["model"]["default"] == "qwen4-35b-a3b"


def test_several_models_give_main_fallback_side_tasks_and_subagents():
    text = _hermes(light="lfm2.5-8b", auto="pli-auto", lanes=4)["text"]
    assert C.PLACEHOLDER in text
    cfg = yaml.safe_load(text)
    assert cfg["model"]["default"] == "pli-auto" and cfg["model"]["base_url"] == "http://c3po:8080/v1"
    assert cfg["providers"]["pli"]["key_env"] == "PLI_API_KEY"
    assert cfg["fallback_providers"] == [{"provider": "pli", "model": "lfm2.5-8b"}]
    assert {cfg["auxiliary"][t]["model"] for t in C.HERMES_LIGHT_TASKS} == {"lfm2.5-8b"}
    assert {cfg["auxiliary"][t]["model"] for t in C.HERMES_MAIN_TASKS} == {"qwen4-35b-a3b"}
    assert all(v["model"] != "pli-auto" for v in cfg["auxiliary"].values())          # never the virtual model
    assert cfg["delegation"] == {"provider": "pli", "model": "qwen4-35b-a3b", "max_concurrent_children": 3}
    assert yaml.safe_load(_hermes(light="l", auto="pli-auto")["text"])["delegation"]["max_concurrent_children"] == 3
    assert yaml.safe_load(_hermes(light="l", auto="pli-auto", lanes=1)["text"])["delegation"]["max_concurrent_children"] == 1
