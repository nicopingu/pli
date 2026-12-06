"""PLI 7: storage of models and snapshots (install/storage.py), startup cache keyed without the release number."""

import os
import time
from pathlib import Path

from pli.install import storage


def test_folders_from_the_environment(tmp_path):
    assert storage.models_dir({}) is None
    assert storage.models_dir({"PLI_MODELS_DIR": str(tmp_path)}) == tmp_path
    assert storage.snapshots_dir(Path("/d"), {}) == Path("/d")
    assert storage.snapshots_dir(Path("/d"), {"PLI_SNAPSHOTS_DIR": "~/x"}) == Path.home() / "x"
    assert storage.budget_bytes({}) == 0 and storage.budget_bytes({"PLI_SNAPSHOTS_BUDGET_GB": "2"}) == 2 * storage.GB
    assert storage.margin_bytes({}) == 4 * storage.GB and storage.margin_bytes({"PLI_FREE_MARGIN_GB": "abc"}) == 4 * storage.GB


def test_room_for_keeps_the_margin(tmp_path):
    import shutil
    free = shutil.disk_usage(tmp_path).free
    assert storage.room_for(tmp_path, 0, margin=0)
    assert not storage.room_for(tmp_path, free + 1, margin=0)
    assert storage.room_for(tmp_path / "pas" / "encore", 0, margin=0)     # a folder still to create: its parent's disk


def test_prune_removes_the_least_recently_used_first(tmp_path):
    old, moyen, nine = (tmp_path / n for n in ("a.safetensors", "b.safetensors", "c.safetensors"))
    for i, f in enumerate((old, moyen, nine)):
        f.write_bytes(b"x" * 1000)
        t = time.time() - 1000 + i * 100
        os.utime(f, (t, t))
    guard = {old}
    retires = storage.prune(tmp_path, 1500, keep=guard)
    assert retires == [moyen] and old.exists() and nine.exists()
    assert storage.prune(tmp_path, 0) == []


def test_measure_and_propose(tmp_path):
    d = storage.measure(str(tmp_path), size_mb=8)
    assert d.free > 0 and (d.read_mb_s is None or d.read_mb_s > 0)
    assert not list(tmp_path.glob(".pli-disque-*"))                  # the test file is gone
    fast = storage.Disk("/r", 100 * storage.GB, 200 * storage.GB, 1000, 3000)
    lent = storage.Disk("/l", 500 * storage.GB, 900 * storage.GB, 100, 300)
    assert storage.proposer([fast, lent], 10 * storage.GB).point == "/r"
    assert storage.proposer([fast, lent], 200 * storage.GB).point == "/l"
    assert storage.proposer([fast, lent], 2000 * storage.GB) is None


def test_startup_cache_key_no_longer_names_the_release():
    from pli.server import startup_cache
    text = Path(startup_cache.__file__).read_text()
    assert '"pli": __version__' not in text and '"sources": _sources()' in text
    a, b = startup_cache._sources(), startup_cache._sources()
    assert a == b and len(a) == 16
