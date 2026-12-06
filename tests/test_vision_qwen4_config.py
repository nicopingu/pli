"""PLI 7.8.0: `pli serve --vision` accepts Qwen4 (qwen4 / qwen4_moe, the Qwen3.5 tower) and still refuses Flash Next."""

import argparse
from types import SimpleNamespace

import pytest

from pli.serve_options import check
from pli.vision.config import validate_vision_config

QWEN4 = {"model_type": "qwen4_moe", "vision_config": {"model_type": "qwen4_moe_vision", "out_hidden_size": 2048},
         "text_config": {"hidden_size": 2048}}


def test_qwen4_moe_vision_accepted():
    assert validate_vision_config(QWEN4, "qwen4_moe")["model_type"] == "qwen4_moe_vision"
    assert validate_vision_config({**QWEN4, "model_type": "qwen4"}, "qwen4")


def test_serve_check_qwen4(tmp_path, monkeypatch):
    import pli.families as F
    monkeypatch.setattr(F, "read_config", lambda d: QWEN4)
    check(argparse.Namespace(vision=True), SimpleNamespace(model_type="qwen4_moe"), "mlx", tmp_path)
    with pytest.raises(ValueError, match="Flash Next"):
        check(argparse.Namespace(vision=True), SimpleNamespace(model_type="qwen4_exp"), "mlx", tmp_path)


def test_width_mismatch_still_refused():
    bad = {**QWEN4, "vision_config": {"out_hidden_size": 1024}}
    with pytest.raises(ValueError):
        validate_vision_config(bad, "qwen4_moe")
