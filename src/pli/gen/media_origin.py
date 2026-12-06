"""Who asked for a generated media (PLI 6): written in the ``.json`` kept next to each image and video.

The parent of the generation routes (gen/routes.py) knows the origin of a request (``X-PLI-Source``, else ``X-Shyrka`` or
the client family of ``User-Agent``, server/origin.py) and its priority level (server/priority.py); the children only
receive the request. The parent sends both to the child in one header, ``X-PLI-Request-Origin`` (JSON, percent-encoded so
that any label passes), set by the parent only: a client's own value is dropped. The child copies it into the ``.json`` of
the media, under ``"origine"``: ``{"source": X-PLI-Source or null, "libelle": label, "niveau": 1|2|3}``. The dashboard's
Media screen uses it to tell tests (benches, agents) from what Nicolas asked through Hermes.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote, unquote
from pli import compat_keys

HEADER = "X-PLI-Request-Origin"
HEADER_76 = "X-PLI-Origine-Demande"   # 7.7: read one version
LIMIT = 2048


def describe(headers: Any, champs: dict[str, Any] | None = None) -> dict[str, Any]:
    """In the parent, for the request being handled: its origin and its level (body ``priority``, headers, client table)."""

    from pli.server import origin, priority

    source = ((headers.get("X-PLI-Source") if headers is not None else None) or "").strip()[:120] or None
    origin.from_headers(headers)
    priority.from_headers(headers)
    return {"source": source, "label": origin.label(headers), "level": priority.level(champs, False)}


def header(description: dict[str, Any]) -> str:
    return quote(json.dumps(description, ensure_ascii=False, separators=(",", ":")), safe="")


def read(headers: Any) -> dict[str, Any] | None:
    """In a child: the description the parent sent, or None (an old parent, a direct call, a bad value)."""

    raw = ((headers.get(HEADER) or headers.get(HEADER_76)) if headers is not None else None) or ""
    if not raw or len(raw) > LIMIT:
        return None
    try:
        d = compat_keys.english(json.loads(unquote(raw)), warn=False)
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    level = d.get("level")
    return {"source": d.get("source") if isinstance(d.get("source"), str) else None,
            "label": str(d.get("label") or "")[:120],
            "level": level if level in (1, 2, 3) else None}
