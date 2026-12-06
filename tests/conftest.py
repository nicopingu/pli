"""Tests of the lane kernels need Metal 4 tensor units (M5-generation GPUs); elsewhere they are skipped."""

from __future__ import annotations

import os

import pytest

# fp32 matmuls in fp32 on M5-generation GPUs, as GLM-5.3-Flash serves (its MLX_ENV); MLX reads this once a process
os.environ.setdefault("MLX_ENABLE_TF32", "0")
# no release checks or first-run notes from tests; tests/test_update.py turns them on where it tests them
os.environ.setdefault("PLI_NO_UPDATE_CHECK", "1")

TENSOR_UNIT_TESTS = {
    "test_lane_qmm.py", "test_lane_attention.py", "test_lane_tree.py", "test_lane_fuse.py", "test_lane_glue_norm.py",
    "test_dflash_draft_vocab.py",
}


def _tensor_units() -> bool:
    try:
        from pli.families.qwen3_5 import tensor_units

        return tensor_units()
    except Exception:  # noqa: BLE001 - no MLX or no Metal: no tensor units
        return False


def pytest_configure(config: pytest.Config) -> None:
    pass


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _tensor_units():
        return
    skip = pytest.mark.skip(reason="needs Metal 4 tensor units (an M5-generation GPU)")
    for item in items:
        if item.path.name in TENSOR_UNIT_TESTS:
            item.add_marker(skip)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """A Metal kernel that needs more threads per threadgroup than this GPU allows (1024 on GLM-5.3-Flash's kernels,
    832 or fewer on an M1) cannot run here: skipped with the reason, not failed."""

    try:
        return (yield)
    except ValueError as exc:
        if "maximum allowed threads per threadgroup" in str(exc):
            pytest.skip(f"this GPU's threadgroup limit: {exc}")
        raise


@pytest.fixture(autouse=True)
def _snapshot_classes_from_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """PLI 5.6.3: checkpoints name their cache classes and only known packages are imported back; caches defined in a
    test module (tests.*) are allowed in tests (test_prefix_snapshots checks the refusal with the production list)."""

    try:
        from pli.engine import prefix_snapshots
    except Exception:  # noqa: BLE001 - no MLX: nothing to load
        return
    monkeypatch.setattr(prefix_snapshots, "SNAPSHOT_CLASS_PACKAGES", prefix_snapshots.SNAPSHOT_CLASS_PACKAGES + ("tests.",))


@pytest.fixture(autouse=True)
def _read_floor_without_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """PLI 7.2: the free-memory floor of the long readings reads the machine; the tests never depend on it (the tests
    of the floor give their own memory reading and their own floor)."""

    from pli.server import single_read
    monkeypatch.setattr(single_read, "FLOOR_GB", 0.0)
