"""What the monitoring page shows: one dict from the running app, built without touching the engine's locks.

Every part is read with the same care as ``/health`` (``server/live.py``): a part that fails is left out, never an
error. Nothing here is written to disk. Requests carry their origin and an excerpt (``server/origin.py``), which is why
reading it from another machine needs the token (docs/web-ui.md).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from pli import __version__


def machine() -> dict[str, Any]:
    """RAM and a rough size of the model that fits, from the server's own memory budget rules."""

    gib = 1024**3
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return {}
    from pli.server.memory_budget import MEMORY_FRACTION, PROCESS_BYTES

    budget = ram * MEMORY_FRACTION
    weights = max(0.0, budget - PROCESS_BYTES)
    return {"ram_gib": round(ram / gib, 1), "budget_gib": round(budget / gib, 1),
            "weights_gib_max": round(weights / gib, 1),
            # 4-bit weights are about 0.55 GB per billion parameters (with scales); the caches need room on top
            "params_b_4bit_max": int(weights / gib / 0.55)}


def _part(fn, default=None):
    try:
        return fn()
    except Exception:  # noqa: BLE001 - a missing part never stops the page
        return default


def parent_state(url: str, timeout: float = 1.5) -> dict[str, Any] | None:
    """The state of the general model as the parent of ``--supervise`` sees it (gen/parent.py): asked on this machine only,
    with ``detail=1`` (the queue with the origins, which the parent gives to a loopback client only)."""

    import http.client
    from urllib.parse import urlsplit

    u = urlsplit(url)
    if u.hostname not in ("127.0.0.1", "localhost", "::1") or not u.port:
        return None
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        c.request("GET", "/ui/api/supervise?detail=1")
        r = c.getresponse()
        return json.loads(r.read()).get("general_state") if r.status == 200 else None
    except (OSError, ValueError):
        return None
    finally:
        c.close()


def snapshot(app: Any, args: Any = None) -> dict[str, Any]:
    from pli.server import http as _http
    from pli.server import live, origin

    scheduler = getattr(app, "scheduler", None)
    no_model = bool(getattr(app, "no_model", False))           # `pli web`: the page alone, no model loaded
    memory = {} if no_model else _part(lambda: _http._memory(False, admission=getattr(app, "prompt_memory", None)), {})
    out: dict[str, Any] = {
        "time": time.time(), "version": __version__, "no_model": no_model,
        "model": {"name": getattr(app, "served_name", None), "ids": list(getattr(app, "model_ids", []) or []),
                  "checkpoint": getattr(app, "checkpoint", None), "warming": bool(getattr(app, "warming", False)),
                  "context_window": getattr(app, "context_window", None),
                  "max_batch_size": getattr(app, "max_batch_size", None)},
        "memory": memory, "machine": _part(machine, {}),
        "listen": {"host": getattr(args, "host", None), "port": getattr(args, "port", None),
                   "api_keys": bool(getattr(getattr(app, "auth", None), "enabled", False))},
    }
    if scheduler is not None:
        out["live"] = _part(lambda: live.snapshot(scheduler), {})
        requests = _part(lambda: live.requests(scheduler), [])
        out["requests"] = requests
        by_level: dict[str, int] = {}
        for r in requests:
            key = str(r.get("level", "?"))
            by_level[key] = by_level.get(key, 0) + 1
        out["queue"] = {"by_state": {s: sum(1 for r in requests if r.get("state") == s)
                                     for s in ("decoding", "prefilling", "waiting")}, "by_level": by_level}
    out["history"] = _part(lambda: origin.listing()[:40], [])
    gen = getattr(app, "gen", None)
    if gen is not None:
        out["gen"] = _part(gen.general_state, {})
    parent = os.environ.get("GEN_PARENT_URL")             # under --supervise: the general model set aside and brought back
    out["supervised"] = bool(parent)
    if parent:
        out["supervise"] = _part(lambda: parent_state(parent))
    for name, function in (getattr(app, "webui_extra", None) or {}).items():     # a branch's own state, read like the others
        out.setdefault("extra", {})[name] = _part(function)
    return out
