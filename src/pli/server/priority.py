"""PLI 5.7: priority levels of the chat requests (Nicolas, 17/11/2026).

Three levels, the smallest first:
- 1: the voice assistant (Shyrka). It goes ahead of every other request and pauses those in progress (they are
  preempted and rerun, the client loses nothing). At most ``MAX_NIVEAU_1`` level-1 requests at a time, and nothing
  else beside them: further level-1 requests wait their turn, levels 2 and 3 wait until no level 1 is left.
- 2: a person at work (Hermes, Claude Code...), the default.
- 3: background work (titles, ``"priority": "background"``, scheduled tasks); the former ``background`` flag.

The level comes from, in this order: the ``priority`` field of the request body (1, 2, 3, or "background"), the
``X-PLI-Priority`` header (``X-PLI-Priorite`` of 7.6 read too) (1, 2 or 3), the ``X-Shyrka`` header or an ``X-PLI-Source`` starting with "Shyrka" (level 1),
otherwise 2. No PLI_* variable: the level never enters the checkpoint key.
"""

from __future__ import annotations

import threading
from typing import Any

MAX_LEVEL_1 = 2
DEFAULT = 2
# PLI 6 (web page): level by client label (``origine.libelle``, lowercase), set from the page or ``[runtime.priority]``
# of the settings file. Empty: nothing changes. Used after the body and the headers, before DEFAUT. Replaced whole,
# never edited, so a request thread reads a consistent dict. No PLI_* variable: it never enters the checkpoint key.
CLIENTS: dict[str, int] = {}

_local = threading.local()


def _read(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "background":
            return 3
        if value not in ("1", "2", "3"):
            return None
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n in (1, 2, 3) else None


def from_headers(headers: Any) -> None:
    """Called by the HTTP handler for each request: the level its headers ask for (None: none)."""

    _local.level = None
    if headers is None:
        return
    try:
        n = _read(headers.get("X-PLI-Priority") or headers.get("X-PLI-Priorite"))   # 7.7: Priority (gen/guard.py sends Priorite)
        if n is None and ((headers.get("X-Shyrka") or "").strip()
                          or (headers.get("X-PLI-Source") or "").strip().lower().startswith("shyrka")):
            n = 1
        _local.level = n
    except Exception:  # noqa: BLE001 - a header never stops a request
        _local.level = None


def level(fields: dict[str, Any] | None, background: bool) -> int:
    """The level of a request made on this thread."""

    if background:
        return 3
    n = _read((fields or {}).get("priority"))
    if n is None:
        n = getattr(_local, "level", None)
    if n is None and CLIENTS:
        from pli.server import origin
        label = (getattr(origin._local, "origin", None) or "").strip().lower()
        n = CLIENTS.get(label)
    return n if n in (1, 2, 3) else DEFAULT
