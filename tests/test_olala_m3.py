"""PLI 7.6.9: with deterministic sums Olala's one-row Mamba-3 step leaves the mixer projection to a separate GEMV
(no float atomics, 16 % faster on c3po); without, the fork's fused step stays."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("mlx.core")


def _fuse(env: dict[str, str]) -> str:
    code = "from pli.families.olala.ovh import metal; print(metal._M3_FUSE)"
    e = {k: v for k, v in os.environ.items() if not k.startswith("OLALA_")}
    e.update(env)
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, check=True).stdout.strip()


def test_deterministic_sums_leave_the_projection_unfused():
    assert _fuse({"OLALA_DETERMINISTIC": "1"}) == "0"


def test_the_fork_default_stays_fused():
    assert _fuse({}) == "1"


def test_the_switch_wins():
    assert _fuse({"OLALA_DETERMINISTIC": "1", "OLALA_M3_FUSE": "1"}) == "1"
