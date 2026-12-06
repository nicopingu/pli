"""The settings file of the web page (docs/web-ui.md): one TOML, a dated backup before every write.

The file is the ``pli.toml`` of ``pli serve --config`` (config/settings.py): one table per family for the settings,
plus three reserved tables the engine ignores (``R.RESERVEES``):
- ``[runtime.priority]``: ``level1_max`` and ``[runtime.priority.clients]`` (client label -> level 1, 2 or 3);
- ``[profils.NAME.family]``: named snapshots of the settings, activated from the page;
- ``[ui]``: the page's own memory (``setup_done``, ``lang``).

Writing rules: whole-file atomic replace (temporary file, then ``os.replace``), mode 0600, and before it a copy of the
previous file in ``pli-backups/`` next to it, named ``NAME-YYYYMMDD-HHMMSS-mmm-REASON.toml``. Comments are not kept by a
write from the page (the backup keeps them). At most ``KEEP`` backups are kept, the oldest go first.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

from pli.config import settings as R

DEFAULT = Path("~/.config/pli/pli.toml").expanduser()
KEEP = 50
RESERVEES = R.RESERVEES
_NAME = re.compile(r"^[A-Za-z0-9_]+-\d{8}-\d{6}-\d{3}-[a-z0-9-]{1,24}\.toml$")
_BARE = re.compile(r"^[A-Za-z0-9_-]+$")
HEADER = ("PLI settings, written by the web page (/ui). Comments are not kept when the page writes: the previous\n"
          "version is in the pli-backups folder next to this file.")


def empty() -> dict[str, Any]:
    return {"keys": {}, "runtime": {}, "profils": {}, "ui": {}}


def load(path: Path) -> dict[str, Any]:
    """{"cles": {dotted key: value}, "runtime": {...}, "profils": {...}, "ui": {...}}; empty if there is no file."""

    path = Path(path)
    if not path.is_file():
        return empty()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    state = empty()
    state["keys"] = R.read_toml(path)
    for name in RESERVEES:
        value = raw.get(name, {})
        state[name] = value if isinstance(value, dict) else {}
    return state


def _key(k: str) -> str:
    return k if _BARE.match(k) else json.dumps(k, ensure_ascii=False)


def _tables(prefix: str, d: dict[str, Any], output: list[str]) -> None:
    simples = {k: v for k, v in d.items() if not isinstance(v, dict)}
    sous = {k: v for k, v in d.items() if isinstance(v, dict)}
    if simples or not sous:
        output += ["", f"[{prefix}]"] + [f"{_key(k)} = {R.toml_value(v)}" for k, v in sorted(simples.items())]
    for k, v in sorted(sous.items()):
        _tables(f"{prefix}.{_key(k)}", v, output)


def give_back(state: dict[str, Any]) -> str:
    """The text of the file for ``etat``; read back by ``charger`` it gives ``etat`` again."""

    text = R.to_toml_text(state["keys"], HEADER)
    lines: list[str] = []
    for name in RESERVEES:
        if state.get(name):
            _tables(name, state[name], lines)
    if lines:
        text += "\n".join(lines) + "\n"
    return text


def _backups_dir(path: Path) -> Path:
    return Path(path).parent / "pli-backups"


def _backup_name(path: Path, reason: str) -> str:
    reason = re.sub(r"[^a-z0-9-]+", "-", reason.lower()).strip("-")[:24] or "change"
    base = re.sub(r"[^A-Za-z0-9_]", "_", Path(path).stem) or "pli"
    directory = _backups_dir(path)
    now = datetime.now()
    ms = now.microsecond // 1000
    while True:
        name = f"{base}-{now:%Y%m%d-%H%M%S}-{ms:03d}-{reason}.toml"
        if not (directory / name).exists():
            return name
        ms = (ms + 1) % 1000 if ms < 999 else 0
        if ms == 0:
            now = datetime.fromtimestamp(now.timestamp() + 1)


def save(path: Path, reason: str) -> str | None:
    """Copies the current file into the backup folder; its name, or None if there is no file yet."""

    path = Path(path)
    if not path.is_file():
        return None
    directory = _backups_dir(path)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = _backup_name(path, reason)
    content = path.read_bytes()
    fd = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)       # born private, no window at 0644
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    for old in lister(path)[KEEP:]:
        (directory / old["name"]).unlink(missing_ok=True)
    return name


def write_text(path: Path, text: str, reason: str) -> str | None:
    """Backs up, checks that ``texte`` reads back and passes ``R`` (known keys), then replaces the file atomically."""

    path = Path(path)
    read_from = tomllib.loads(text)
    inconnues = [c for c in R.read_toml_text(text) if R.by_key(c) is None]
    if inconnues:
        raise ValueError("unknown key: " + ", ".join(inconnues))
    del read_from
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    copy = save(path, reason)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)            # never an existing file or a link
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)                                                               # the rename itself reaches the disk
    finally:
        os.close(dfd)
    return copy


def write(path: Path, state: dict[str, Any], reason: str) -> str | None:
    return write_text(path, give_back(state), reason)


def lister(path: Path) -> list[dict[str, Any]]:
    """The backups, newest first: name, size, time."""

    directory = _backups_dir(path)
    if not directory.is_dir():
        return []
    output = []
    for p in directory.iterdir():
        if _NAME.match(p.name) and p.is_file():
            st = p.stat()
            output.append({"name": p.name, "nbytes": st.st_size,
                           "date": datetime.strptime(p.name.split("-", 1)[1][:15], "%Y%m%d-%H%M%S").isoformat(),
                           "reason": p.name[:-5].split("-", 4)[-1]})
    return sorted(output, key=lambda e: e["name"].split("-", 1)[1], reverse=True)


def restore(path: Path, name: str, validate=None) -> str | None:
    """Puts back the backup ``nom`` (taken from ``lister`` only); the file it replaces is backed up first.

    ``valider(cles)`` gets the dotted keys of the backup and raises ``ValueError`` to refuse: nothing is written then."""

    if not _NAME.match(name or "") or name not in {e["name"] for e in lister(path)}:
        raise ValueError("unknown backup")
    text = (_backups_dir(path) / name).read_text(encoding="utf-8")
    if validate is not None:
        try:
            keys = R.read_toml_text(text)
        except Exception:  # noqa: BLE001 - a backup that does not read back is refused
            raise ValueError("the backup cannot be read") from None
        validate(keys)
    return write_text(path, text, "before-restore")
