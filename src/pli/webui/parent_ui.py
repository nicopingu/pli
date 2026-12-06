"""The web page served by the parent process of ``--supervise`` and ``--multi`` (PLI 6, docs/web-ui.md section 10).

The parent keeps the public port while the general model (the child) is set aside, loading or reloaded, so the page
lives here: it is always up, its password, sessions, settings file and backups are the parent's. What only the child
knows (its sampling defaults, caches, recent requests) is asked of it on the loopback, with the token the parent and
the child already share for the memory calls (gen/distant.py, ``X-PLI-Token``); a child that does not answer leaves
those parts out, never an error.

Live settings: the parent writes the file, then asks the child to read it again (``ui-reapply``); a child that is
not running reads the same file when it starts. The priority by client is also applied in the parent, whose gate
orders the waiting requests.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from pli import __version__
from pli.webui import state, restart
from pli.webui.server import WebUI

CHILD_DELAY_S = 2.0



def _merged_history(child: Any, limit: int = 40) -> list[dict[str, Any]]:
    """PLI 7.8.1: the text requests the child remembers and the generation requests this parent remembers
    (server/origin.py, noted by gen/supervisor.py), newest first."""

    from pli.server import origin

    rows = [r for r in (child or []) if isinstance(r, dict)]
    try:
        rows += origin.listing()
    except Exception:  # noqa: BLE001 - the child's history alone
        pass
    return sorted(rows, key=lambda r: float(r.get("t") or 0), reverse=True)[:limit]

class AppParent:
    """What WebUI reads of an app, in the parent process (no engine, no scheduler: those are the child's)."""

    no_model = False
    scheduler = None

    def __init__(self, p: Any, args: Any) -> None:
        self.p = p
        self.auth = getattr(p.app, "auth", None)
        self.gen = getattr(p, "sup", None)
        router = getattr(p, "router", None)
        names = [m["name"] for m in router.cfg["models"]] if router is not None else []
        self.served_name = (names[0] if names else None) or getattr(args, "name", None) or getattr(args, "model", None)
        # PLI 0.7.88: what the Hermes connection block needs with several models (router, virtual model, places)
        self.light_name = str(router.m.get("route_to")) if router is not None and router.m.get("route_to") else None
        self.auto_name = "pli-auto" if router is not None else None
        self.lanes = getattr(args, "parallel", None)
        self.model_ids = list(getattr(args, "alias", None) or [])
        self.default_sampling: dict | None = None
        self.default_max_tokens: int | None = None
        self.restart: list[str] | None = None

    def stop_requested(self) -> None:
        """A reload confirmed on the page: the parent stops the usual way (children stopped), then starts again."""

        threading.Thread(target=self.p.server.shutdown, daemon=True).start()


class WebUIParent(WebUI):
    """WebUI in the parent: state from the parent's gate, supervisor and models, the rest from the child."""

    def __init__(self, p: Any, args: Any, **kw: Any) -> None:
        self.p = p
        from pli.webui import measure

        self.measure = measure.Sampler()             # macmon, only while the page reads (stops 15 s after)
        super().__init__(AppParent(p, args), args, None, with_page=True, **kw)

    # the child ------------------------------------------------------------------------------------------------
    def _child(self, action: str, body: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """POST /v1/pli/general/<action> to the child, with the shared token; None if it does not answer."""

        from pli.gen import distant

        url = self.p.child.url() if hasattr(self.p.child, "url") else None
        token = distant.token(self.p.c["token_file"]) if getattr(self.p, "c", None) else ""
        if not url or not token:
            return None
        try:
            code, _, data = distant.call(url, "POST", f"/v1/pli/general/{action}",
                                             json.dumps(body or {}).encode(),
                                             {"Content-Type": "application/json", "X-PLI-Token": token},
                                             delay_s=CHILD_DELAY_S)
            return json.loads(data) if code == 200 else None
        except (OSError, ValueError):
            return None

    def _health(self) -> dict[str, Any]:
        try:
            _, d = self.p.app.relay_main.health()      # gen/parent.py's Relais: the child's /health, gate, supervisor
            return d
        except Exception:  # noqa: BLE001 - a missing part never stops the page
            return {}

    # live settings: the file is written by the page, the child reads it again --------------------------------
    def apply_hot(self, keys: dict[str, Any]) -> None:
        self._child("ui-reapply")

    def apply_priorities(self, priorite_toml: dict[str, Any]) -> None:
        super().apply_priorities(priorite_toml)          # the parent's gate orders by the same table
        self._child("ui-reapply")

    def _effective(self) -> dict[str, Any]:
        d = self._child("ui-state") or {}
        return d.get("effective") or {"sampling": {}, "max_tokens": None}

    def _caches(self) -> list[dict[str, Any]]:
        return (self._child("ui-state") or {}).get("caches") or []

    def _requests_in_progress(self) -> int:
        d = self._health()
        return len(d.get("requests") or []) + int((d.get("general_state") or {}).get("pending") or 0)

    # the monitor ---------------------------------------------------------------------------------------------
    def _ants(self) -> dict[str, Any] | None:
        """PLI 7.6 (Nicolas 28/11): the links with the ants and their activity, for the dashboard."""

        router = getattr(self.p, "router", None)
        try:
            return router.ants_view() if router is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _multi_models(self) -> list[dict[str, Any]]:
        router = getattr(self.p, "router", None)
        if router is None:
            return []
        try:
            listing = router.running()["running"]
        except Exception:  # noqa: BLE001
            return []
        states = {r["model"]: r for r in listing}
        output = []
        for mod in router.cfg["models"]:
            r = states.get(mod["name"])
            output.append({"model": mod["name"], "title": mod["title"], "aliases": list(mod["alias"]),
                           "main": bool(mod["main"]), "state": r["state"] if r else "stopped",
                           "port": self.p.child.port if mod["main"] else mod["port"],
                           "command": " ".join(restart.masquer(r["cmd"].split())) if r else None})
        return output

    def _state(self) -> dict[str, Any]:
        d = self._health()
        internal = self._child("ui-state") or {}
        requests = list(d.get("requests") or [])
        by_level: dict[str, int] = {}
        for r in requests:
            by_level[str(r.get("level", "?"))] = by_level.get(str(r.get("level", "?")), 0) + 1
        sv = d.get("general_state") or {}
        return {
            "time": time.time(), "version": __version__, "no_model": False,
            "parent": {"pid": os.getpid(), "port": getattr(self.p, "port", None)},
            "model": {"name": d.get("model") or self.app.served_name, "ids": list(d.get("model_ids") or []),
                      "checkpoint": d.get("checkpoint"), "warming": bool(d.get("warming")),
                      "context_window": internal.get("context_window"), "max_batch_size": d.get("max_batch_size")},
            "memory": d.get("memory") or {},
            "machine": {**state._part(state.machine, {}),
                        **({"ane_pct": ((d.get("live") or {}).get("ane") or {}).get("pct")}
                           if isinstance(d.get("live"), dict) and d["live"].get("ane") else {})},
            "listen": {"host": getattr(self.args, "host", None), "port": getattr(self.args, "port", None),
                       "api_keys": bool(getattr(self.app.auth, "enabled", False))},
            "live": d.get("live") or {}, "requests": requests,
            "queue": {"by_state": {s: sum(1 for r in requests if r.get("state") == s)
                                   for s in ("decoding", "prefilling", "waiting")}, "by_level": by_level},
            "history": _merged_history(internal.get("history")),
            "gen": d.get("gen") or {}, "supervised": True, "supervise": sv or None,
            "waits": d.get("waiting") or [], "models": self._multi_models(), "ants": self._ants(),
            "child_answers": bool(internal),
            "activity": d.get("activity") or [], "movements": list(reversed(d.get("movements") or [])),
            "machine_live": state._part(self.measure.read, {"available": False}),
        }

    def _activity(self) -> dict[str, Any]:
        """The Inference view alone, light enough for r2d2's dashboard: no call to the child, no excerpt."""

        d = self._health()
        ml = state._part(self.measure.read, {"available": False})
        x = ml.get("sample") if isinstance(ml, dict) else None
        machine = None
        if x:                                           # no watts: the page shows load, not consumption
            machine = {k: x.get(k) for k in ("cpu_pct", "pcpu_pct", "ecpu_pct", "gpu_pct", "gpu_mhz", "ane_active",
                                             "ram_used", "ram_total", "swap_used", "time")}
        ane = (d.get("live") or {}).get("ane") if isinstance(d.get("live"), dict) else None
        if ane:                                         # PLI 7.2: the ANE load read by PLI (macmon reads 0 W there)
            machine = dict(machine or {})
            machine["ane_pct"] = ane.get("pct")
            machine["ane_tripped"] = ane.get("tripped") or None
        base = super()._activity()
        if isinstance(d.get("requests"), list):          # PLI 7.2 (R2): the engine's requests decide who is still there
            from pli.webui import inference
            base = inference.without_missing(base, {str(r.get("id")) for r in d["requests"]}, time.time())
        return {**base, "time": time.time(), "version": __version__,
                "machine": machine, "machine_tool": ml.get("tool") if isinstance(ml, dict) else None,
                "machine_how": ml.get("how") if isinstance(ml, dict) else None,
                "live": d.get("live") or {}, "memory": d.get("memory") or {}, "gen": d.get("gen") or {},
                "activity": d.get("activity") or [],
                "models": [{k: v for k, v in m.items() if k != "command"} for m in self._multi_models()],
                "ants": self._ants(),
                "supervise": d.get("general_state") or None,
                "pressure": d.get("gen_pressure") or None}       # PLI 6.1.2: set-aside under memory pressure

    # reload: the whole parent starts again (its children with it) ------------------------------------------
    def _restart_plan(self) -> dict[str, Any]:
        plan = super()._restart_plan()
        plan["supervised"] = True
        plan["note"] = ("a reload stops PLI after the requests in progress (the general model, the generation children "
                        "and the other models), then starts the same command again; every model is loaded again")
        return plan


def start(p: Any, args: Any) -> WebUIParent | None:
    """Called by gen/parent.py and gen/multi.py once the parent exists. None without ``--web``."""

    if not getattr(args, "web", False):
        return None
    ui = WebUIParent(p, args)
    ui.apply_at_startup()
    p.app.webui = ui
    from pli.webui import addresses
    addresses.announce(getattr(args, "host", None), getattr(args, "port", None))     # where to open it
    return ui
