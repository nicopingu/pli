"""The caches PLI exposes today, with their size limit, what they hold now, and the setting that sets the limit.

Everything is read from objects and settings that already exist (``server/checkpoints.py``, ``server/app.py``,
``cache.*`` and ``memoire.*`` settings); a number that cannot be read is ``None``, never a guess. Other code adds its own
rows with ``app.cache_reporters`` (a list of functions ``f(app) -> list of rows``): the LoRA library branch registers
its ``~/.cache/pli/lora`` cache that way, with no dependency from here to it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pli.config import settings as R
from pli import compat_keys

GIB = 1024**3
LORA_DIR = Path("~/.cache/pli/lora").expanduser()
WALK_MAX = 200_000          # files counted at most in one folder


def dir_bytes(path: Any) -> int | None:
    if not path:
        return None
    p = Path(path).expanduser()
    if not p.is_dir():
        return 0 if not p.exists() else None
    total = n = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            n += 1
            if n > WALK_MAX:
                return total
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _row(ident: str, label: str, kind: str, *, setting: str | None = None, limit: int | None = None,
         used: int | None = None, path: Any = None, note: str = "") -> dict[str, Any]:
    if setting and R.by_key(setting) is None:
        setting = None
    return {"id": ident, "label": label, "kind": kind, "setting": setting, "limit_bytes": limit, "used_bytes": used,
            "path": str(path) if path else None, "note": note}


def _call(fn: Any) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001 - a number we cannot read is left out
        return None


def _gen_rows() -> list[dict[str, Any]]:
    """The merge cache of the video generation catalogue (``cache_fusions`` and ``cache_go`` of pli-gen.json)."""

    path = os.environ.get("PLI_GEN_CONFIG", "")
    if not path or not Path(path).is_file():
        return []
    try:
        data = compat_keys.english(json.loads(Path(path).read_text(encoding="utf-8")), str(path), warn=False)
    except (OSError, ValueError):
        return []
    rows: list[dict[str, Any]] = []

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            if v.get("cache_merges"):
                gb = v.get("cache_go")
                rows.append(_row("gen-merges", "LoRA merges (video generation)", "disk", path=v["cache_merges"],
                                 limit=int(float(gb) * GIB) if gb else None, used=_call(lambda: dir_bytes(v["cache_merges"])),
                                 note="pli-gen.json: cache_fusions, cache_go"))
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(data)
    return rows[:1]


def rows(app: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    store = getattr(app, "checkpoints", None)
    if store is not None:
        nbytes = getattr(store, "nbytes", None)
        used = _call(lambda: nbytes() if callable(nbytes) else nbytes)
        out.append(_row("prompt-memory", "Prompt and conversation points, in memory", "memory",
                        setting="cache.prompt_cache_gib", limit=getattr(store, "budget_bytes", None), used=used,
                        note=f"{getattr(store, 'hits', 0)} hits, {getattr(store, 'misses', 0)} misses, "
                             f"{getattr(store, 'evictions', 0)} evicted"))
        out.append(_row("checkpoint-slots", "Points kept (count)", "count", setting="cache.checkpoint_slots",
                        used=_call(lambda: len(store._entries)), limit=getattr(store, "slots", None)))
    scheduler = getattr(app, "scheduler", None)
    session_dir = getattr(scheduler, "session_dir", None)
    out.append(_row("spill", "Conversations on disk (evicted from memory)", "disk", setting="cache.spill_gib",
                    limit=getattr(app, "spill_bytes", None) or None, used=_call(lambda: dir_bytes(session_dir)),
                    path=session_dir))
    snap = getattr(scheduler, "snapshot_dir", None)
    out.append(_row("snapshots", "Saved conversations (snapshots)", "disk", setting="cache.snapshot_dir",
                    used=_call(lambda: dir_bytes(snap)), path=snap, note="count limit: cache.max_snapshots"))
    from pli.server import http as _http

    mem = _call(lambda: _http._memory(False, admission=getattr(app, "prompt_memory", None))) or {}
    out.append(_row("mlx-cache", "MLX buffer cache (freed buffers kept for reuse)", "memory", setting="memoire.mlx_cache_gib",
                    used=mem.get("cache")))
    out.append(_row("pass-cache", "Prompt pass cache", "memory", setting="memoire.pass_cache_gib"))
    out += _gen_rows()
    if LORA_DIR.is_dir():
        out.append(_row("lora", "LoRA library cache", "disk", path=LORA_DIR, used=_call(lambda: dir_bytes(LORA_DIR)),
                        note="size limit set by the LoRA library"))
    for reporter in list(getattr(app, "cache_reporters", []) or []):
        extra = _call(lambda: reporter(app))
        if isinstance(extra, list):
            out += [r for r in extra if isinstance(r, dict) and "id" in r]
    return out
