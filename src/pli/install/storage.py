"""PLI 7 (Nicolas, 25/11/2026 14:21): where models and snapshots live, and how much room the snapshots may take.

- ``PLI_MODELS_DIR``: the folder models are downloaded to (``pli pull``, ``pli models add``), instead of the Hugging
  Face cache. Empty: the Hugging Face cache, as before.
- ``PLI_SNAPSHOTS_DIR``: the folder of the start snapshots and conversation snapshots (``--snapshot-dir`` default).
  Empty: ``~/.cache/pli/prefix-snapshots``.
- ``PLI_SNAPSHOTS_BUDGET_GB``: the most the snapshot folder may hold; above it the oldest and least used files go first
  (0: no budget, the default).
- ``PLI_FREE_MARGIN_GB``: free space a write must leave on its disk (4 by default): a snapshot that would go below it is
  not written (the request goes on, only the snapshot is skipped).

``pli disques`` measures each disk (free space, sequential write and read speed of a test file, which is removed) and
proposes the fastest one that holds a given need. It writes nothing else; choosing a folder is the person's decision
(``pli config:set`` or the environment).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GB = 1024**3


def models_dir(env: dict[str, str] | None = None) -> Path | None:
    v = (os.environ if env is None else env).get("PLI_MODELS_DIR", "").strip()
    return Path(v).expanduser() if v else None


def snapshots_dir(default: Path, env: dict[str, str] | None = None) -> Path:
    v = (os.environ if env is None else env).get("PLI_SNAPSHOTS_DIR", "").strip()
    return Path(v).expanduser() if v else default


def _float(name: str, default: float, env: dict[str, str] | None = None) -> float:
    try:
        return float((os.environ if env is None else env).get(name, "") or default)
    except ValueError:
        return default


def margin_bytes(env: dict[str, str] | None = None) -> int:
    return int(max(0.0, _float("PLI_FREE_MARGIN_GB", 4.0, env)) * GB)


def budget_bytes(env: dict[str, str] | None = None) -> int:
    return int(max(0.0, _float("PLI_SNAPSHOTS_BUDGET_GB", 0.0, env)) * GB)


def room_for(directory: Path, nbytes: int, margin: int | None = None) -> bool:
    """True if writing ``octets`` in ``dossier`` leaves at least the margin free on its disk."""

    p = Path(directory)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        free = shutil.disk_usage(p).free
    except OSError:
        return True                                 # unreadable: the write itself will tell
    return free - int(nbytes) >= (margin_bytes() if margin is None else margin)


def prune(directory: Path, budget: int, *, motifs: tuple[str, ...] = ("*.safetensors", "*.json"),
            keep: set[Path] | None = None) -> list[Path]:
    """Removes files of ``dossier`` (its tree) above ``budget`` bytes: the least recently used first (access time,
    else modification time), files named in ``garder`` excepted. Returns the files removed."""

    if budget <= 0 or not Path(directory).is_dir():
        return []
    files = []
    for pattern in motifs:
        for f in Path(directory).rglob(pattern):
            if f.is_file() and not f.name.startswith(".tmp") and (keep is None or f not in keep):
                try:
                    st = f.stat()
                except OSError:
                    continue
                files.append((max(st.st_atime, st.st_mtime), st.st_size, f))
    total = sum(t for _, t, _ in files)
    retires = []
    for _, size, f in sorted(files):
        if total <= budget:
            break
        try:
            f.unlink()
        except OSError:
            continue
        total -= size
        retires.append(f)
    return retires


@dataclass
class Disk:
    point: str
    free: int
    total: int
    write_mb_s: float | None = None
    read_mb_s: float | None = None


def volumes() -> list[str]:
    """Mount points worth proposing: the home folder's disk and the external volumes (/Volumes/*)."""

    points = [str(Path.home())]
    root = Path("/Volumes")
    if root.is_dir():
        for v in sorted(root.iterdir()):
            try:
                if v.is_dir() and not v.is_symlink() and os.access(v, os.W_OK) and v.stat().st_dev != Path.home().stat().st_dev:
                    points.append(str(v))
            except OSError:
                continue
    return points


def measure(point: str, size_mb: int = 256) -> Disk:
    """Free space, then the sequential write and read speed of a test file of ``taille_mo`` MB (written with the cache
    off where macOS allows it: F_NOCACHE), removed afterwards."""

    use = shutil.disk_usage(point)
    d = Disk(point, use.free, use.total)
    if use.free < (size_mb + 1024) * 1024**2:
        return d
    trial = Path(point) / f".pli-disque-{os.getpid()}.tmp"
    block = os.urandom(8 * 1024**2)
    try:
        fd = os.open(trial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            _without_cache(fd)
            t0 = time.perf_counter()
            for _ in range(max(1, size_mb // 8)):
                os.write(fd, block)
            os.fsync(fd)
            d.write_mb_s = round(size_mb / max(1e-6, time.perf_counter() - t0), 1)
        finally:
            os.close(fd)
        fd = os.open(trial, os.O_RDONLY)
        try:
            _without_cache(fd)
            t0 = time.perf_counter()
            while os.read(fd, 8 * 1024**2):
                pass
            d.read_mb_s = round(size_mb / max(1e-6, time.perf_counter() - t0), 1)
        finally:
            os.close(fd)
    except OSError:
        pass
    finally:
        try:
            trial.unlink()
        except OSError:
            pass
    return d


def _without_cache(fd: int) -> None:
    try:
        import fcntl
        f_nocache = getattr(fcntl, "F_NOCACHE", 48 if sys.platform == "darwin" else None)
        if f_nocache is not None:
            fcntl.fcntl(fd, f_nocache, 1)
    except (ImportError, OSError):
        pass


def proposer(disks: list[Disk], need: int) -> Disk | None:
    """The fastest disk to read from that holds ``besoin`` bytes plus the margin."""

    margin = margin_bytes()
    fits = [d for d in disks if d.free - need >= margin and d.read_mb_s]
    return max(fits, key=lambda d: d.read_mb_s) if fits else None


def command(a: argparse.Namespace) -> int:
    points = a.directory or volumes()
    disks = [measure(p, a.size_mb) for p in points]
    need = int(a.need_gb * GB)
    choices = proposer(disks, need)
    if a.json:
        print(json.dumps({"disks": [d.__dict__ for d in disks], "propose": choices.point if choices else None},
                         ensure_ascii=False, indent=1))
        return 0 if choices or not need else 1
    for d in disks:
        vit = (f"write {d.write_mb_s:>7} MB/s, read {d.read_mb_s:>7} MB/s" if d.read_mb_s
               else "speed not measured (not enough room)")
        print(f"{d.point:30} free {d.free / GB:7.1f} of {d.total / GB:7.1f} GB  {vit}")
    if need:
        print(f"for {a.need_gb:g} GB (+{margin_bytes() / GB:g} GB margin): "
              + (f"{choices.point} (fastest to read that holds it)" if choices else "no disk holds it"))
    print("set it with: PLI_MODELS_DIR=FOLDER (models) or PLI_SNAPSHOTS_DIR=FOLDER (snapshots), "
          "or pli config:set in pli.toml")
    return 0 if choices or not need else 1


def register(commands) -> None:
    p = commands.add_parser("disks", aliases=["disques"], help="measure the disks (free space, read and write speed) and propose where "
                                            "models or snapshots should go")
    p.add_argument("directory", nargs="*", help="folders to measure (default: the home folder's disk and /Volumes/*)")
    p.add_argument("--need-gb", "--besoin-go", dest='need_gb', type=float, default=0.0, help="room needed, in GB (models to download, snapshots)")
    p.add_argument("--size-mb", "--taille-mo", dest='size_mb', type=int, default=256, help="size of the test file (MB, default 256)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=command)
