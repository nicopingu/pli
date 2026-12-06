"""Which request lines the access log writes (PLI 7.6, 28/11/2026).

Probes from this machine (health, running models, metrics, the web page's polling) were 87 % of the 27B's log
(345 MB): a probe from 127.0.0.1 is no longer written, whatever its answer; anything else is. PLI_LOG_PROBES=1 writes
them again."""

from __future__ import annotations

import os
import re
from typing import Any

PROBES = re.compile(r"^(/v1)?/(health|running|metrics|models)$|^/upstream/[^/]+/(v1/)?health$|^/ui/api/(activity|state)$")
LOCAL = {"127.0.0.1", "::1", "localhost"}


def wanted(client: str, args: tuple[Any, ...]) -> bool:
    """False for a probe from this machine (``args`` as BaseHTTPRequestHandler.log_request gives them)."""

    if os.environ.get("PLI_LOG_PROBES") == "1" or client not in LOCAL or not args:
        return True
    parts = str(args[0]).split()
    if len(parts) < 2 or parts[0] != "GET":
        return True
    return not PROBES.match(parts[1].split("?", 1)[0].rstrip("/") or "/")
