"""PLI 6: ``pli serve MODEL ... --multi CONFIG.toml``, PLI on the public port in place of llama-swap (docs/without-llama-swap.md).

One parent process (gen/parent.py: the gate, the generation supervisor, the 27B as a supervised child) that also:

- runs other model servers as supervised processes (gen/external.py): the router model (mlx_lm.server today), or a
  second PLI child. The 27B and these are independent: setting the 27B aside never touches them, unless the config says
  ``avec_principal = true`` for one of them (an explicit memory decision);
- routes a request by the model name of its JSON body (names and aliases of the config), applies the rewrites
  llama-swap and relais.py did (gen/filters.py) and relays it as it is, streams included;
- checks the API key on **every** route, like llama-swap (the general server's check only covers /v1/...);
- answers the routes the scripts of c3po read, with llama-swap's forms: ``GET /running``, ``GET /unload``,
  ``POST /api/models/unload[/<model>]``, ``/upstream/<model>/<path>`` (``/health``, ``/slots``...), ``GET /v1/models``,
  ``GET /health`` (text ``OK``). JSON of /running is compact, as Go writes it: ``grep '"state":"ready"'`` works.

Without ``--multi`` this module is not imported and nothing changes.

Config (TOML, see docs/without-llama-swap.md and docs/multi.exemple.toml): ``[multi]``, ``[principal]`` (the model of the
command line), ``[[modele]]`` (type ``externe`` or ``pli``).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import signal
import sys
import threading
import time
import tomllib
from typing import Any

from pli.gen import distant, external, filters, ollama, parent, gate, routes
from pli.server.errors import RequestError
from pli.server.request_body import read_body
from pli import compat_keys

BODY_LIMIT = parent.BODY_LIMIT
REMOVED_CHILD_OPTIONS = ("--multi", "--api-key", "--api-key-file")
INTERVAL_IDLENESS_S = 5.0


# config -----------------------------------------------------------------------------------------------------------


def _list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
        raise ValueError(f"{name}: a list of texts")
    return list(value)


def load_config(path: str) -> dict[str, Any]:
    """Reads and checks the TOML; returns ``{"multi": {...}, "modeles": [...]}``; the first model is the principal."""

    with open(os.path.expanduser(path), "rb") as f:
        try:
            raw = compat_keys.english(tomllib.load(f), os.path.basename(path))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{path}: {exc}") from None
    m = dict(raw.get("multi") or {})
    multi = {
        "load_wait_s": float(m.get("load_wait_s", 900.0)),   # a request waits so long for a model loading
        "unload_wait_s": float(m.get("unload_wait_s", 300.0)),       # /unload waits so long for the requests
        "recall_file": os.path.expanduser(m["recall_file"]) if m.get("recall_file") else None,
        "state_dir": os.path.expanduser(m.get("state_dir") or "~/.pli-multi"),
        # PLI 6: the main model is unloaded after so long without a request (0: never, the default); its conversations
        # are saved by its stop and read again when it comes back
        "inactivity_s": float(m.get("inactivity_s", 0.0)),
        # PLI 7.5: the model (a [[modele]] name) that judges image and video requests for the guard, in any language;
        # empty: the guard reads its lists only
        "guard_judge": str(m.get("guard_judge") or ""),
        # PLI 7.6.13 (Nicolas 02/12/2026 19 h 15 : « même routeur n'est pas bcp utilisé, il peut se décharger aussi ») :
        # [[modele]] annexes that generation (image, video, voice) may stop when it lacks memory, before
        # asking the 27B to free its caches; started again when generation gives the memory back. Empty: nothing (as before).
        "lendable_annexes": _list(m.get("lendable_annexes"), "annexes_pretables"),
        # PLI 7.6 (Nicolas 28/11 « le dernier servi reste »): no return to the 27B at rest; the last main model served
        # (the 27B or an exclusive one) stays loaded and is loaded again when PLI starts
        "keep_last_served": bool(m.get("keep_last_served", False)),
        # PLI 6: the models whose calls start the main model again at once (it loads while they answer)
        "wake_by": _list(m.get("wake_by"), "reveil_par"),
        # PLI 6: Ollama-compatible routes (gen/ollama.py), on by default; client addresses allowed without the API key
        "ollama": bool(m.get("ollama", True)),
        "ollama_clients": _list(m.get("ollama_clients"), "ollama_clients"),
        # PLI 6.1.4 (Nicolas, 25/11/2026): the router classifies each new user message for the main model and answers the
        # simple ones itself (gen/routing.py); off by default
        "routing": bool(m.get("routing", False)),
        "route_to": str(m.get("route_to") or "aiguilleur"),
        "routing_threshold": float(m.get("routing_threshold", 0.3)),          # probability of "task" under which it goes
        "routing_max_bytes": int(m.get("routing_max_bytes", 400_000)),   # a bigger request stays with the 27B
        # PLI 6.2 (Nicolas, 26/11/2026 00:10): « classer » (default) = the router only classifies, in the background, and
        # starts the image, voice or video engine it sees coming; the main model answers every turn. « repondre » = the
        # 6.1.4 behaviour (the router answers the simple turns itself; it refused some of Nicolas's prompts in Hermes).
        "routing_mode": str(m.get("routing_mode") or "classer"),
        # PLI-auto (Nicolas 05/12/2026): « observe » = the router picks a context profile for the first message of each
        # conversation and PLI writes down that plan and the tools the conversation then calls; no request is changed
        "auto_mode": str(m.get("auto_mode") or "off"),
        # PLI 7 (pli ant): while the main model is busy (at least « ant_occupe_min » requests running or waiting), a
        # simple turn (the router's "answer") goes to this model of another computer (type reseau); empty: never
        # PLI 7.6 (Nicolas 28/11: « dynamique, pas codé en dur, en fonction de la charge »): « auto » = every reseau
        # model is an ant, the least loaded one that answers takes the turn; a list names the candidates
        "ant_to": m.get("ant_to") or "",
        "ant_busy_min": int(m.get("ant_busy_min", 1)),
        # PLI 0.7.81 (Nicolas 05/12/2026: « il faudra le désactiver dans pli en mode expérimental pour le moment »): the
        # features still being tried are off unless named here; « ants » for now
        "experimental": [str(x) for x in (m.get("experimental") or [])],
    }
    if multi["inactivity_s"] < 0:
        raise ValueError("[multi] inactivite_s: 0 (never) or a number of seconds")
    p = dict(raw.get("main") or {})
    if not p.get("name"):
        raise ValueError("[principal] needs a nom (the model id of the command line)")
    models = [_model(p, main_model=True, multi=multi)]
    for raw_m in raw.get("model") or []:
        models.append(_model(dict(raw_m), main_model=False, multi=multi))
    vus: dict[str, str] = {}
    for mod in models:
        for n in [mod["name"], *mod["alias"]]:
            if n in vus:
                raise ValueError(f"the model name {n!r} is used by {vus[n]!r} and {mod['name']!r}")
            vus[n] = mod["name"]
    inconnus = [n for n in multi["wake_by"] if n not in vus]
    if inconnus:
        raise ValueError(f"[multi] reveil_par: unknown model name(s): {', '.join(inconnus)}")
    multi["wake_by"] = [vus[n] for n in multi["wake_by"]]
    if multi["routing"]:
        if multi["route_to"] not in vus or vus[multi["route_to"]] == models[0]["name"]:
            raise ValueError(f"[multi] aiguillage_vers: {multi['route_to']!r} is not a model other than the principal")
        multi["route_to"] = vus[multi["route_to"]]
        if not 0 < multi["routing_threshold"] <= 1:
            raise ValueError("[multi] aiguillage_seuil: a probability in ]0, 1]")
    av = multi["ant_to"]
    if av and "ants" not in multi["experimental"]:
        print("[multi] ant_to ignored: the ants are experimental (add experimental = [\"ants\"] to [multi] to use them)",
              flush=True)
        av = multi["ant_to"] = ""
    network = [mod["name"] for mod in models if mod.get("type") == "reseau"]
    if av == "auto":
        multi["ants"] = network
    elif isinstance(av, str):
        multi["ants"] = [av] if av else []
    elif isinstance(av, list) and all(isinstance(x, str) and x for x in av):
        multi["ants"] = list(av)
    else:
        raise ValueError("[multi] ant_vers: « auto », a model name or a list of names")
    for i, n in enumerate(multi["ants"]):
        if n not in vus or vus[n] == models[0]["name"]:
            raise ValueError(f"[multi] ant_vers: {n!r} is not a model other than the principal")
        multi["ants"][i] = vus[n]
    multi["ant_to"] = "auto" if av == "auto" else ",".join(multi["ants"])
    if av:
        if not multi["routing"]:
            raise ValueError("[multi] ant_vers needs aiguillage = true (the router tells the simple turns)")
        if multi["ant_busy_min"] < 1:
            raise ValueError("[multi] ant_occupe_min: at least 1")
    multi["startup"] = _startup(raw.get("startup") or {}, models, vus, multi)
    from pli.gen.context_profiles import MODES as _AUTO_MODES
    if multi["auto_mode"] not in _AUTO_MODES:
        raise ValueError(f"[multi] auto_mode: one of {', '.join(_AUTO_MODES)}")
    if multi["routing_mode"] not in ("classer", "repondre"):
        raise ValueError("[multi] aiguillage_mode: « classer » (the router classifies, the main model answers) or « repondre »")
    ports = [mod["port"] for mod in models if not mod["main"]]
    if len(set(ports)) != len(ports):
        raise ValueError("two models share an internal port")
    return {"multi": multi, "models": models}



# PLI 7.7: the 7.6 name, kept one version for the scripts of c3po (its result has English keys)
charger_config = load_config

def _startup(st: dict[str, Any], models: list[dict[str, Any]], vus: dict[str, str], multi: dict[str, Any]) -> dict[str, Any]:
    """PLI 7.6.4 (Nicolas 28/11: « pouvoir spécifier comment PLI démarre et avec quels modèles ») : [startup]
      main = "main" (the 27B, default) | "last" (the last main model served, as keep_last_served) | "none" (nothing until
             the first request) | the name of an exclusive model (loaded in place of the 27B)
      load = [names]   the other models started at start (default: those with charger_au_demarrage = true)
    PLI_STARTUP_MAIN and PLI_STARTUP_LOAD (comma-separated, empty: none) override them for one start."""

    main_model = models[0]["name"]
    main = os.environ.get("PLI_STARTUP_MAIN") or st.get("main")
    explicit = main is not None
    if main is None:
        main = "last" if multi.get("keep_last_served") else "main"
    main = str(main)
    exclusifs = {mod["name"] for mod in models if mod.get("exclusive")}
    if main not in ("main", "last", "none"):
        if vus.get(main) == main_model:
            main = "main"
        elif vus.get(main) in exclusifs:
            main = vus[main]
        else:
            raise ValueError(f"[startup] main: {main!r} is not « main », « last », « none » or an exclusive model")
    raw = os.environ.get("PLI_STARTUP_LOAD")
    loaded = ([x.strip() for x in raw.split(",") if x.strip()] if raw is not None else st.get("load"))
    if loaded is None:
        names = [mod["name"] for mod in models[1:] if mod.get("load_at_startup")]
    else:
        if not isinstance(loaded, list):
            raise ValueError("[startup] load: a list of model names")
        names = []
        for n in loaded:
            if n not in vus or vus[n] == main_model:
                raise ValueError(f"[startup] load: {n!r} is not a model other than the main one")
            if vus[n] in exclusifs:
                raise ValueError(f"[startup] load: {n!r} is exclusive: name it in « main » to start with it")
            names.append(vus[n])
    return {"main": main, "load": names, "explicit": explicit}


def _model(m: dict[str, Any], main_model: bool, multi: dict[str, Any]) -> dict[str, Any]:
    name = m.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("every [[model]] needs a name")
    parameters = m.get("parameters") or {}
    if not isinstance(parameters, dict) or not all(isinstance(v, dict) for v in parameters.values()):
        raise ValueError(f"{name}: parametres: one table of settings per requested name")
    mod: dict[str, Any] = {
        "name": name, "main": main_model, "alias": _list(m.get("alias"), f"{name}: alias"),
        "description": str(m.get("description") or ""), "title": str(m.get("title") or m.get("name") or name),
        "parameters": parameters, "upstream_name": m.get("upstream_name") or None,
        "merge_system": bool(m.get("merge_system", main_model)),     # relais.py's work, on for the 27B
    }
    if main_model:
        mod["port"] = None
        return mod
    typ = m.get("type", "externe")
    if typ == "reseau":
        # PLI 7 (pli ant): a model another computer serves; nothing started here, only its health watched
        from urllib.parse import urlsplit
        u = urlsplit(str(m.get("url") or ""))
        if u.scheme not in ("http", "https") or not u.hostname or not u.port:
            raise ValueError(f"{name}: a reseau model needs url = \"https://HOST:PORT\" (or http://)")
        fingerprint = str(m.get("fingerprint") or "").lower().replace(":", "")
        if u.scheme == "https" and len(fingerprint) != 64:
            raise ValueError(f"{name}: an https model needs empreinte = the SHA-256 of its certificate (pli ant pair)")
        mod.update({"type": "reseau", "host": u.hostname, "port": int(u.port), "argv": [], "health": str(m.get("health") or "/health"),
                    "tls": u.scheme == "https", "fingerprint": fingerprint,
                    "parallel": max(1, int(m.get("parallel", 2))),      # PLI 7.6: turns it takes at once
                    "key_file": os.path.expanduser(str(m.get("key_file") or "")),
                    "key_env": str(m.get("key_env") or ""), "load_at_startup": True, "with_main": False,
                    "env": {}, "log": None, "directory": None, "ready_wait_s": 10.0, "stop_s": 0.0,
                    "interval_s": 10.0, "failure_pause_s": 10.0, "max_failures": 0,
                    "pid_file": os.path.join(multi["state_dir"], f"{name}.pid")})
        return mod
    if typ not in ("externe", "pli"):
        raise ValueError(f"{name}: type is externe, pli or reseau")
    if not m.get("port"):
        raise ValueError(f"{name}: an internal port is needed")
    port = int(m["port"])
    if typ == "pli":
        if not m.get("model"):
            raise ValueError(f"{name}: a pli model needs modele (a checkpoint directory or repo id)")
        argv = [str(m.get("python") or sys.executable), "-m", "pli", "serve", str(m["model"]), *_list(m.get("args"), f"{name}: args"),
                "--host", "127.0.0.1", "--port", str(port), "--no-update-check"]
    else:
        if not m.get("command"):
            raise ValueError(f"{name}: commande is needed")
        argv = [a.replace("{port}", str(port)) for a in external.command(m["command"])]
    mod.update({
        "port": port, "argv": argv, "health": str(m.get("health") or "/health"),
        "load_at_startup": bool(m.get("load_at_startup", True)),
        "with_main": bool(m.get("with_main", False)),
        "env": dict(m.get("env") or {}), "log": m.get("log"),
        "directory": m.get("directory"),
        "ready_wait_s": float(m.get("ready_wait_s", 300.0)), "stop_s": float(m.get("stop_s", 30.0)),
        "interval_s": float(m.get("interval_s", 0.5)), "failure_pause_s": float(m.get("failure_pause_s", 2.0)),
        "max_failures": int(m.get("max_failures", 3)),
        "pid_file": os.path.join(multi["state_dir"], f"{name}.pid"),
        # PLI 7.2.1: memory it needs to start (GB, 0: not checked) and the idle stop (s, 0: never)
        "memory_gb": float(m.get("memory_gb", 0.0)), "idle_stop_s": float(m.get("idle_stop_s", 0.0)),
        # PLI 7.6 (Nicolas 28/11/2026, "c'est inkling OU qwen pas les 2"): this model and the 27B never run together
        "exclusive": bool(m.get("exclusive", False)),
    })
    if mod["memory_gb"] < 0 or mod["idle_stop_s"] < 0:
        raise ValueError(f"{name}: memoire_go and arret_inactif_s are 0 (off) or more")
    if mod["exclusive"] and (mod["load_at_startup"] or mod["with_main"]):
        raise ValueError(f"{name}: an exclusive model is never started with the 27B (charger_au_demarrage and "
                         "avec_principal false)")
    return mod


def child_serve_argv(argv_serve: list[str]) -> list[str]:
    """``pli serve ...`` for the 27B child: without --multi (and its file) and without API keys (the parent checks them)."""

    output: list[str] = []
    saute = False
    for a in argv_serve:
        if saute:
            saute = False
        elif a in REMOVED_CHILD_OPTIONS:
            saute = True
        elif not any(a.startswith(o + "=") for o in REMOVED_CHILD_OPTIONS):
            output.append(a)
    return output


# the other servers ------------------------------------------------------------------------------------------------


WAIT_MEMORY_S = 60.0          # PLI 7.6: an exclusive model waits so long for the memory the 27B gave back
WAIT_RETURN_S = 300.0          # the 27B's return waits so long for the requests of an exclusive model


class ExternalRelay(parent.Relay):
    """Relays to a supervised external server: no gate, but it is loaded on demand and waited for."""

    sauts = parent.SAUTES | {"authorization", "x-api-key", "cookie", "x-pli-csrf"}   # the client's key and the page's
    # session stay with the parent (it checks them)

    def __init__(self, ext: external.External, wait_s: float, inactivity_s: float | None) -> None:     # noqa: super not called
        self.ext = ext
        self.wait_s = wait_s
        self.inactivity_s = inactivity_s if inactivity_s and inactivity_s > 0 else None
        self.ceder: Any = None            # PLI 7.6: set by the router for an exclusive model (the 27B makes way)

    def _port(self) -> int:
        return self.ext.port

    def _host(self) -> str:
        return getattr(self.ext, "host", "127.0.0.1")

    def _extra_headers(self) -> dict[str, str]:
        return self.ext.headers() if hasattr(self.ext, "headers") else {}

    def _connect(self) -> Any:
        """PLI 7.6: a pli ant over TLS (its certificate pinned by its fingerprint); else the plain connection."""

        if getattr(self.ext, "tls", False):
            return distant.connect_tls(self._host(), self._port(), self.ext.fingerprint)
        return super()._connect()

    def serve(self, h: Any, method: str, body: bytes | None = None) -> None:
        if body is None:
            body = b""
            if h.headers.get("Content-Length") or h.headers.get("Transfer-Encoding"):
                try:
                    body = read_body(h, limit=BODY_LIMIT)
                except RequestError as exc:
                    return h._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
        take = getattr(self.ext, "take", None)
        if take:
            take()                            # before the 27B makes way: the router sees this request waiting
        try:
            if self.ceder is not None and not self.ceder(self.ext):
                return self.unavailable(h)
            manque = self.ext.memory_missing() if hasattr(self.ext, "memory_missing") else None
            if manque is not None and self.ceder is not None:
                end = time.monotonic() + WAIT_MEMORY_S        # the 27B's memory comes back a little after its stop
                while manque is not None and time.monotonic() < end:
                    time.sleep(1.0)
                    manque = self.ext.memory_missing()
            if manque is not None:               # PLI 7.2.1: not started next to the 27B when memory is short
                self.ext.refusal_memory += 1
                print(f"[multi] {self.ext.name}: not started, {manque} GB of memory missing (memoire_go)", flush=True)
                return self._memory_insufficient(h, manque)
            enter = getattr(self.ext, "enter", None)
            if enter:
                enter()
            try:
                for trial in range(parent.REPLAYS):
                    if not self.ext.assurer(self.wait_s):
                        return self.unavailable(h)
                    if self._relay(h, method, body, None) != "rejouer":
                        return
                    time.sleep(1.0 if trial else 0.2)
                self._error(h, 502, f"model {self.ext.name} unreachable")
            finally:
                if enter:
                    self.ext.leave()
        finally:
            if take:
                self.ext.give_back()

    def _memory_insufficient(self, h: Any, manque: float) -> None:
        body = json.dumps({"error": {"type": "memoire_insuffisante", "missing_gb": manque,
                                      "message": f"model {self.ext.name} not started: {manque} GB of memory missing"}}).encode()
        h.send_response(503)
        h.send_header("Content-Type", "application/json")
        h.send_header("Retry-After", "60")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def unavailable(self, h: Any) -> None:
        body = json.dumps({"error": {"type": "modele_indisponible",
                                      "message": f"model {self.ext.name} not available (state: {self.ext.state})"}}).encode()
        h.send_response(503)
        h.send_header("Content-Type", "application/json")
        h.send_header("Retry-After", "5")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)


class GeneralMulti(parent.GeneralChild):
    """The 27B: setting it aside also stops the servers that asked for it (``avec_principal``), and only those."""

    def __init__(self, c: dict[str, Any], child_: Any) -> None:
        super().__init__(c, child_)
        self.compagnons: list[external.External] = []
        self.pretables: list[external.External] = []    # PLI 7.6.13 : [multi] annexes_pretables
        self.pretes: list[external.External] = []
        self._lock_ready = threading.Lock()

    def release(self, nbytes: int) -> int:
        """PLI 7.6.13: the lendable annexes at rest stop first (their memoire_go counts as given back), then the 27B
        frees its caches for the rest; the 27B is never unloaded here."""

        render = 0
        with self._lock_ready:
            for x in self.pretables:
                if render >= nbytes:
                    break
                if x in self.pretes or x.state != external.READY or getattr(x, "running", 0):
                    continue
                print(f"[multi] {x.name} arrêté pour la génération ({x.memory_gb:.0f} GB prêtés)", flush=True)
                x.stop()
                self.pretes.append(x)
                # without memoire_go (0): 1 byte, so that the supervisor measures the memory again after this stop
                render += max(1, int(x.memory_gb * parent.service.GB))
        rest = int(nbytes) - render
        if rest > 0:
            render += int(super().release(rest) or 0)
        return render

    def give_back(self) -> None:
        super().give_back()
        with self._lock_ready:
            pretes, self.pretes = self.pretes, []
        for x in pretes:
            threading.Thread(target=self._restart, args=(x,), name=f"pli-rendre-{x.name}", daemon=True).start()

    @staticmethod
    def _restart(x: Any, wait_s: float = 600.0, pas_s: float = 2.0) -> None:
        """Starts a lent annex again as soon as its memory is there (memoire_manque), at most after ``attente_s``."""

        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            if x.state in (external.READY, external.STARTING):
                return
            if not x.memory_missing():
                print(f"[multi] {x.name} relancé après la génération", flush=True)
                x.start()
                return
            time.sleep(pas_s)
        print(f"[multi] {x.name} non relancé : mémoire toujours manquante après {wait_s:.0f} s (il se chargera à la "
              f"première demande)", flush=True)

    def set_aside(self, nbytes: int) -> int:
        render = super().set_aside(nbytes)
        if render:
            for x in self.compagnons:
                x.stop()
        return render

    def _restore(self) -> None:
        super()._restore()
        for x in self.compagnons:
            x.start()


# the routes -------------------------------------------------------------------------------------------------------


def _compact(d: Any) -> bytes:
    """JSON as Go writes it (no space): the scripts grep ``"state":"ready"``."""

    return json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def virtual_request(request: str, names: dict[str, str], main_name: str) -> str:
    """PLI-auto's virtual model to the main model: « pli-auto · effort … · raisonnement … » becomes the main model's
    alias with the same ending (so its parameters), else one with the same reasoning choice, else the main model."""

    rest = request[len("pli-auto"):] if request.startswith("pli-auto") else ""
    for end in (rest, " · " + rest.rsplit(" · ", 1)[-1] if " · " in rest else ""):   # whole ending, then the reasoning
        match = [a for a, n in names.items() if n == main_name and end and a.endswith(end)]
        if match:
            return min(match, key=len)
    return main_name


class Router:
    """What ``service.faire_serveur`` calls as ``relais``: the special routes (``avant``), then the model routing."""

    def __init__(self, p: Any, cfg: dict[str, Any], externes: dict[str, external.External]) -> None:
        self.p = p
        self.cfg = cfg
        self.m = cfg["multi"]
        self.main_model = p.app.relay_main                      # gen/parent.py's Relais: the 27B behind its gate
        self.models = {mod["name"]: mod for mod in cfg["models"]}
        self.main_name = cfg["models"][0]["name"]
        self.names: dict[str, str] = {}
        for mod in cfg["models"]:
            for n in [mod["name"], *mod["alias"]]:
                self.names[n] = mod["name"]
        self.externes = externes
        self.relay_ext = {n: ExternalRelay(x, self.m["load_wait_s"], self.main_model.inactivity_s)
                           for n, x in externes.items()}
        self.unload_manuel = False                                 # the 27B was unloaded on request, not for a generation
        self._lock = threading.Lock()
        # PLI 7.6: the models that never run beside the 27B; par_exclusif: the 27B made way for one of them
        self.exclusifs = [n for n in externes if self.models[n].get("exclusive")]
        self.par_exclusive = False
        self.return_en_cours = False
        self.bascules_exclusive = 0
        self._lock_exclusive = threading.Lock()
        for n in self.exclusifs:
            self.relay_ext[n].ceder = self.yield_main
        self.keep_last = bool(self.m.get("keep_last_served"))
        self.exclusive_start = False                              # PLI 7.6: an exclusive model loaded at start
        self._file_last = os.path.join(str(self.m.get("state_dir") or "."), "last_served")
        if self.keep_last:
            for n in self.exclusifs:
                externes[n].idle_s = 0.0                          # it stays until the 27B is asked for
        self.last_call = time.monotonic()                        # PLI 6: last request for the 27B (or one running)
        self.dechargements_idleness = 0
        self.reveils = 0
        self._aiguillages: "collections.OrderedDict[str, dict[str, Any]]" = collections.OrderedDict()
        self.aiguilles = 0                                           # PLI 6.1.4: turns answered by the router
        self.prechauffes = 0                                         # PLI 6.2: engines started ahead by the router
        self.fourmis = 0                                             # PLI 7: simple turns sent to another computer
        from pli.gen import ollama
        self.ollama = ollama.Ollama(self, lambda: self.p.port, self._token) if self.m["ollama"] else None
        p.app.token_internal = self._token                            # the API key check lets the parent's own calls in

    # helpers ------------------------------------------------------------------------------------------------

    @staticmethod
    def _text(h: Any, code: int, text: str, type_: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        h.send_response(code)
        h.send_header("Content-Type", type_)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    @staticmethod
    def _json(h: Any, code: int, d: Any) -> None:
        body = _compact(compat_keys.out(d))
        h.send_response(code)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    @staticmethod
    def _empty(h: Any) -> None:
        if h.headers.get("Content-Length") or h.headers.get("Transfer-Encoding"):
            try:
                read_body(h, limit=BODY_LIMIT)
            except RequestError:
                h.close_connection = True

    def _token(self) -> str:
        return distant.token(self.p.c["token_file"]) if getattr(self.p, "c", None) else ""

    def _internal(self, h: Any) -> bool:
        """PLI 6: a request of this parent to itself (the Ollama routes), on the loopback with the shared token."""

        import hmac
        token = h.headers.get("X-PLI-Token") or h.headers.get("X-PLI-Jeton") or ""
        try:
            local = str(h.client_address[0]) in ("127.0.0.1", "::1")
        except (AttributeError, IndexError, TypeError):
            local = False
        expected = self._token()
        return bool(local and token and expected and hmac.compare_digest(token.encode(), expected.encode()))

    def _allowed(self, h: Any) -> bool:
        """llama-swap's rule: with keys configured every route needs one (Bearer or x-api-key)."""

        store = getattr(self.p.app, "auth", None)
        if store is None or not store.enabled or store.match(h.headers) is not None or self._internal(h):
            return True
        page = getattr(self.p.app, "webui", None)            # PLI 7.6.4: the page's Try tab, with the admin session
        if page is not None and hasattr(page, "session_api") and page.session_api(h.headers):
            return True
        self._empty(h)
        body = _compact({"src": "pli", "error": {"message": "unauthorized: invalid or missing API key",
                                                    "type": "authentication_error", "param": None, "code": "unauthorized"}})
        h.close_connection = True
        h.send_response(401)
        h.send_header("WWW-Authenticate", "Bearer")
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(body)
        return False

    # states -------------------------------------------------------------------------------------------------

    def main_state(self) -> str | None:
        """llama-swap's word for the 27B, or None (not running). « ready » while a generation holds it aside: the process
        of the parent answers and the scripts read ``general_etat`` in its /health (commun-pli.sh, ``occupe``)."""

        if self.unload_manuel and self.p.gate.state == gate.DE_COTE and not self.p.general._de_cote:
            return None
        e = self.p.gate.state
        if e == gate.LOADED or (self.p.gate.load_once and self.p.general._de_cote):
            return "ready"
        return "starting"

    def external_state(self, name: str) -> str | None:
        return {external.READY: "ready", external.STARTING: "starting", external.STOP: "stopping"}.get(self.externes[name].state)

    def state(self, name: str) -> str | None:
        return self.main_state() if name == self.main_name else self.external_state(name)

    def running(self) -> dict[str, Any]:
        listing = []
        for name in sorted(self.models):
            state = self.state(name)
            if state is None:
                continue
            mod = self.models[name]
            if mod["main"]:
                cmd, proxy = " ".join(self.p.child.argv), f"http://localhost:{self.p.child.port}"
            else:
                cmd, proxy = " ".join(mod["argv"]), f"http://localhost:{mod['port']}"
            listing.append({"model": name, "state": state, "cmd": cmd, "proxy": proxy, "ttl": 0, "name": mod["title"],
                          "description": mod["description"]})
        return {"running": listing}          # exactly llama-swap's shape (scripts compare it); the ants: /v1/pli/ants

    def list_models(self) -> dict[str, Any]:
        data = []
        for n, name in sorted(self.names.items()):
            mod = self.models[name]
            data.append({"id": n, "object": "model", "created": int(time.time()), "owned_by": "pli", "name": mod["title"],
                         "meta": {"pli": {"modelID": name, "type": "model" if n == name else "alias"}},
                         "status": {"value": "loaded" if self.state(name) == "ready" else "unloaded"}})
        return {"object": "list", "data": data}

    # unload -------------------------------------------------------------------------------------------------

    def unload(self, names: list[str]) -> bool:
        """Stops the named models (all: every one); the 27B waits for its requests (``decharge_attente_s``)."""

        ok = True
        for name in names:
            if name == self.main_name:
                ok &= self._unload_main()
            else:
                self.externes[name].stop()
        return ok

    def _unload_main(self) -> bool:
        end = time.monotonic() + self.m["unload_wait_s"]
        while True:
            if self.p.child.set_aside():
                with self._lock:
                    self.unload_manuel = True
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(0.2)                                    # the 27B still busy: no hot loop until the deadline

    # PLI 6: unload after inactivity, wake-up ---------------------------------------------------------------------

    def _log(self, event: str, **champs: Any) -> None:
        watcher = getattr(self.p, "watcher", None)
        if watcher is not None:
            watcher.log.noter(self.main_name, event, genre="texte", **champs)

    def wake(self, pattern: str) -> bool:
        """Starts the 27B again in the background if it was unloaded (on request or for inactivity); never waits."""

        if not self.unload_manuel:
            return False
        self.reveils += 1
        self._log("reveil", motif=pattern)
        threading.Thread(target=self._reload_main, name="pli-reveil", daemon=True).start()
        return True

    def check_inactivity(self, now: float | None = None) -> str | None:
        """Called every few seconds by the parent: unloads the 27B after ``inactivite_s`` without a request, and brings
        it back if a request waits while it is unloaded on request. Returns what was done, for the tests."""

        now = time.monotonic() if now is None else now
        snap = self.p.gate.snapshot()
        if self.unload_manuel and self.par_exclusive and not self.return_en_cours and not self.exclusive_start and all(
                self.externes[n].state in (external.STOPPED, external.FAILURE) and not getattr(self.externes[n], "running", 0)
                for n in self.exclusifs):
            self.wake("exclusive model stopped")                  # PLI 7.6: Inkling stopped, the 27B comes back
            return "reveil"
        if self.unload_manuel and snap["pending"]:
            self.wake("request waiting")                     # a request came in during the unload itself
            return "reveil"
        if snap["running"] or snap["pending"]:
            self.last_call = now
            return None
        delay = self.m["inactivity_s"]
        if delay <= 0 or self.unload_manuel or self.p.gate.state != gate.LOADED or self.p.general._de_cote:
            return None
        idle = now - self.last_call
        if idle < delay:
            return None
        if not self.p.child.set_aside():
            self.last_call = now                         # busy after all: try again a whole delay later
            return None
        with self._lock:
            self.unload_manuel = True
        self.dechargements_idleness += 1
        self._log("decharge_inactivite", inactif_s=round(idle, 1))
        if self.p.gate.snapshot()["pending"]:
            self.wake("request waiting")
        return "decharge"

    def yield_main(self, ext: Any) -> bool:
        """PLI 7.6: before an exclusive model starts, the 27B finishes its requests and is set aside (its conversations
        are written). False: the 27B is coming back, or still busy after ``decharge_attente_s``."""

        # PLI 0.7.81 (05/12/2026): the 27B's return holds the lock while the exclusive model's requests end; a request
        # that waited here for it was counted as one of them (``take`` comes first) and held the return 300 s
        # (WAIT_RETURN_S), every other request with it. It now gets its answer at once: not available, try again.
        if self.return_en_cours:
            return False
        with self._lock_exclusive:
            if self.return_en_cours:
                return False
            if ext.state in (external.READY, external.STARTING):
                return True
            for n in self.exclusifs:                                 # one exclusive model at a time
                x = self.externes[n]
                if x is not ext and x.state not in (external.STOPPED, external.FAILURE):
                    self._wait_and_stop(x)
            if self.unload_manuel or self.p.general._de_cote:
                with self._lock:
                    self.par_exclusive = self.par_exclusive or self.unload_manuel
                self.note_last(ext.name)
                return True
            print(f"[multi] {ext.name} is exclusive: the 27B makes way (its requests end, its conversations are written)",
                  flush=True)
            if not self._unload_main():
                print(f"[multi] {ext.name}: the 27B is still busy, not started", flush=True)
                return False
            with self._lock:
                self.par_exclusive = True
            self.bascules_exclusive += 1
            self._log("exclusif", vers=ext.name)
            self.note_last(ext.name)
            return True

    def note_last(self, name: str) -> None:
        """PLI 7.6: the main model now served (the 27B or an exclusive one), for the next start of PLI."""

        if not self.keep_last:
            return
        try:
            tmp = self._file_last + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(name + "\n")
            os.replace(tmp, self._file_last)
        except OSError as exc:
            print(f"[multi] last served model not written: {exc}", flush=True)

    def last_served(self) -> str:
        """The main model served when PLI stopped: an exclusive model's name, else the 27B's."""

        try:
            with open(self._file_last, encoding="utf-8") as f:
                name = f.read().strip()
        except OSError:
            return self.main_name
        return name if name in self.exclusifs else self.main_name

    def start_last(self) -> str:
        """At start (keep_last_served): the last exclusive model served is loaded in place of the 27B."""

        return self.start_main(self.last_served() if self.keep_last else self.main_name, "last served")

    def start_without_main(self) -> bool:
        """PLI 7.6.4 ([startup] main = "none"): the 27B's first load is given up; the first request for it loads it."""

        ok = self._unload_main()
        print("[multi] started without a main model: the first request that needs one loads it" if ok
              else "[multi] [startup] main = none: the 27B could not be set aside", flush=True)
        return ok

    def start_main(self, name: str, pattern: str = "[startup] main") -> str:
        """An exclusive model loaded in place of the 27B at start (the 27B's first load is given up)."""

        if name == self.main_name:
            return name
        ext = self.externes[name]
        self.exclusive_start = True
        try:
            if not self.yield_main(ext):
                print(f"[multi] {name} ({pattern}) not loaded at start: the 27B stays", flush=True)
                return self.main_name
            print(f"[multi] {name} ({pattern}): loaded in place of the 27B", flush=True)
            ext.start()
        finally:
            self.exclusive_start = False
        return name

    def _wait_and_stop(self, x: Any) -> None:
        """Waits for the requests being relayed to ``x`` (not those still at its door), then stops it."""

        end = time.monotonic() + WAIT_RETURN_S
        while getattr(x, "inside", getattr(x, "running", 0)) and time.monotonic() < end:
            time.sleep(0.5)
        print(f"[multi] {x.name} stops: the 27B comes back", flush=True)
        x.stop()

    def _give_back_room(self) -> None:
        """PLI 7.6: the exclusive models stop (their requests end first) before the 27B comes back."""

        if not self.exclusifs:
            return
        with self._lock_exclusive:
            self.return_en_cours = True
            try:
                for n in self.exclusifs:
                    x = self.externes[n]
                    if x.state not in (external.STOPPED, external.FAILURE) or getattr(x, "running", 0):
                        self._wait_and_stop(x)
            finally:
                self.return_en_cours = False
                with self._lock:
                    self.par_exclusive = False

    def _reload_main(self) -> None:
        """A request for the 27B after an unload on request: it is loaded again (llama-swap loads on demand)."""

        with self._lock:
            if not self.unload_manuel:
                return
        self._give_back_room()
        with self._lock:
            if not self.unload_manuel:
                return
            if self.p.general._de_cote:                  # a generation holds the memory: the supervisor brings it back
                self.unload_manuel = False
                return
            self.unload_manuel = False
        self.p.child.resume()
        self.note_last(self.main_name)

    # routes -------------------------------------------------------------------------------------------------

    def before(self, h: Any, method: str) -> bool:
        """The routes that are not a model's: True if answered. The key is checked here for every path."""

        path = h.path.split("?", 1)[0].rstrip("/") or "/"
        if self.ollama is not None and path.startswith("/api/") and path in ollama.ROUTES:
            try:
                client = str(h.client_address[0])
            except (AttributeError, IndexError, TypeError):
                client = ""
            if client not in self.m["ollama_clients"] and not self._allowed(h):
                return True
            body = b""
            if h.headers.get("Content-Length") or h.headers.get("Transfer-Encoding"):
                try:
                    body = read_body(h, limit=BODY_LIMIT)
                except RequestError as exc:
                    self._json(h, 400, {"error": str(exc)})
                    return True
            self.ollama.serve(h, method, path, body)
            return True
        if not self._allowed(h):
            return True
        if method == "GET" and path == "/health":
            self._text(h, 200, "OK")
            return True
        if method == "GET" and path == "/running":
            self._json(h, 200, self.running())
            return True
        if method == "GET" and path in ("/v1/models", "/models"):
            self._json(h, 200, self.list_models())
            return True
        if method == "GET" and path in ("/v1/pli/ants", "/pli/ants"):
            self._json(h, 200, self.ants_view())
            return True
        if path in ("/v1/pli/wake", "/pli/wake", "/v1/pli/reveil", "/pli/reveil") and method in ("GET", "POST"):  # 7.7: wake
            # PLI 6: a light call that starts the main model again at once if it was unloaded (Shyrka, before its question)
            self._empty(h)
            wake = self.wake("route reveil")
            self._json(h, 202 if wake else 200, {"main": self.main_name, "state": self.main_state() or "unloaded",
                                                   "reveil": wake})
            return True
        if path == "/unload" and method in ("GET", "POST"):
            self._empty(h)
            ok = self.unload(sorted(self.models))
            self._text(h, 200 if ok else 503, "OK" if ok else "requests still running")
            return True
        if path == "/api/models/unload" and method == "POST":
            self._empty(h)
            ok = self.unload(sorted(self.models))
            self._json(h, 200 if ok else 503, {"msg": "ok"} if ok else {"msg": "requests still running"})
            return True
        if path.startswith("/api/models/unload/") and method == "POST":
            self._empty(h)
            name = self.names.get(path[len("/api/models/unload/"):])
            if name is None:
                self._text(h, 404, "model not found")
            else:
                ok = self.unload([name])
                self._text(h, 200 if ok else 503, "OK" if ok else "requests still running")
            return True
        if path.startswith("/upstream/"):
            self._upstream(h, method)
            return True
        return False

    def _upstream(self, h: Any, method: str) -> None:
        """``/upstream/<model>/<path>``: the path goes to that model's server (loading it if needed), as llama-swap does."""

        rest = h.path[len("/upstream/"):]
        request_name, _, suite = rest.partition("/")
        name = self.names.get(request_name.split("?", 1)[0])
        if name is None:
            self._empty(h)
            return self._text(h, 404, "model not found")
        h.path = "/" + suite
        route = h.path.split("?", 1)[0].rstrip("/") or "/"
        if name == self.main_name:
            if route in ("/health", "/v1/health"):
                self._empty(h)
                code, d = self.main_model.health()
                return self._json(h, code, d)
            family = routes.family_of(route) if method == "POST" else routes.read_family(route)
            if family is not None:
                return routes.serve(h, self.p.sup, family, app=self.p.app, method=method)
            self.last_call = time.monotonic()
            self._reload_main()
            return self.main_model.serve(h, method)
        if name in self.m["wake_by"] and not self.par_exclusive:     # PLI 7.6: not while an exclusive model holds the place
            self.wake(f"appel de {name}")
        self.relay_ext[name].serve(h, method)

    def health(self) -> tuple[int, dict[str, Any]]:
        return self.main_model.health()

    def serve(self, h: Any, method: str) -> None:
        """Any other route: by the model named in the JSON body (the 27B when there is none)."""

        body = b""
        if h.headers.get("Content-Length") or h.headers.get("Transfer-Encoding"):
            try:
                body = read_body(h, limit=BODY_LIMIT)
            except RequestError as exc:
                return h._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
        champs: dict[str, Any] | None = None
        if body[:1] == b"{":
            try:
                raw = json.loads(body)
                champs = raw if isinstance(raw, dict) else None
            except ValueError:
                champs = None
        request = champs.get("model") if champs else None
        auto_forced = False
        if champs is not None and isinstance(request, str):
            from pli.gen.context_profiles import VIRTUAL_MODEL
            if request.split(" · ", 1)[0] == VIRTUAL_MODEL:   # PLI-auto: the main model, its profile applied
                auto_forced = True
                request = virtual_request(request, self.names, self.main_name)
                champs["model"] = request
        if isinstance(request, str) and request:
            name = self.names.get(request)
            if name is None:
                return h._send_json({"error": {"message": f"could not find real modelID for {request}",
                                               "type": "invalid_request_error"}}, status=400)
        else:
            name = self.main_name
        if name == self.main_name and champs is not None and self.m["routing"]:
            vers, route = (None, None) if self.m["routing_mode"] == "classer" else self._route(h, champs, body)
            ant = self._ant(h, champs, body) if self._ant_candidates() else None
            if ant:
                name = ant                                         # PLI 7: a simple turn while the 27B is busy
            elif self.m["routing_mode"] == "classer":
                self._classer_en_fond(h, champs, body)
            if vers:
                name = vers
                # a plain answer comes without reasoning; an image, sound or video turn keeps it, since the router only
                # calls the tool natively after its think block (without it, it writes the call as text)
                kw = champs.get("chat_template_kwargs")
                champs["chat_template_kwargs"] = {**(kw if isinstance(kw, dict) else {}), "enable_thinking": route != "answer"}
                champs.pop("reasoning_effort", None)
        if name == self.main_name and champs is not None and (auto_forced or self.m.get("auto_mode") in ("observe", "on")):
            self._auto_observe(h, champs)
            if (auto_forced or self.m["auto_mode"] == "on") and self._auto_apply(h, champs):
                body = json.dumps(champs, ensure_ascii=False).encode("utf-8")
            elif auto_forced:
                body = json.dumps(champs, ensure_ascii=False).encode("utf-8")
        mod = self.models[name]
        if champs is not None:
            body = self._rewrite(mod, request, champs, h, body)
        if name == self.main_name:
            self.last_call = time.monotonic()
            self._reload_main()
            return self.main_model.serve(h, method, body)
        if name in self.m["wake_by"] and not self.par_exclusive:     # PLI 7.6: not while an exclusive model holds the place
            self.wake(f"appel de {name}")                       # the 27B loads while this model answers
        self.relay_ext[name].serve(h, method, body)

    def _ant(self, h: Any, champs: dict[str, Any], body: bytes) -> str | None:
        """PLI 7 (pli ant): the remote model for a simple turn when the main model is busy, else None. The router decides
        here, on the turn (only while the main model is busy: an idle 27B answers at once)."""

        try:
            snap = self.p.gate.snapshot()
        except Exception:  # noqa: BLE001
            return None
        if int(snap.get("running", 0)) + int(snap.get("pending", 0)) < self.m["ant_busy_min"]:
            return None
        vers = self.choose_ant()
        if vers is None:
            return None
        d = self._decision(h, champs, body)
        if d is None or not d["small"] or d["route"] != "answer":
            return None
        self.fourmis += 1
        self._log("fourmi", vers=vers, route=d["route"], busy=int(snap.get("running", 0)) + int(snap.get("pending", 0)))
        return vers

    def choose_ant(self) -> str | None:
        """PLI 7.6: the ant that takes a turn now: among the candidates that answer and have a free place, the least
        loaded (running turns over places), then the one that took the fewest turns. None: none can."""

        best, key = None, None
        for n in self._ant_candidates():
            x = self.externes.get(n)
            if x is None:
                continue
            ready = x.ready_without_wait() if hasattr(x, "ready_without_wait") else x.assurer(0.0)
            if not ready:                                 # a busy turn never waits on an ant's network
                continue
            slots = int(getattr(x, "parallel", 1) or 1)
            running = int(getattr(x, "running", 0))
            if running >= slots:
                continue
            k = (running / slots, int(getattr(x, "envoyes", 0)))
            if key is None or k < key:
                best, key = n, k
        return best

    def _ant_candidates(self) -> list[str]:
        c = self.m.get("ants")
        if c is None:                                    # a configuration built without charger_config
            av = self.m.get("ant_to")
            c = [av] if isinstance(av, str) and av and av != "auto" else []
        return list(c)

    def ants_view(self) -> dict[str, Any]:
        """PLI 7.6: the links with the ants and their activity (dashboard)."""

        listing = []
        for n, x in sorted(self.externes.items()):
            if not isinstance(x, external.Distant):
                continue
            x.ready_without_wait()                       # a stale reading is refreshed in the background
            listing.append({"model": n, "url": x.url(), "tls": x.tls, "fingerprint": x.fingerprint[:16],
                          "candidate": n in self._ant_candidates(), **x.activity()})
        return {"ants": listing, "turns_sent": self.fourmis, "busy_min": self.m["ant_busy_min"],
                "mode": "auto" if self.m.get("ant_to") == "auto" else ("list" if self._ant_candidates() else "off")}

    PREWARMED = {"image": "image", "sound": "audio", "video": "video"}     # route of the router -> generation family

    def _classer_en_fond(self, h: Any, champs: dict[str, Any], body: bytes) -> None:
        """PLI 6.2: the router's decision without holding the turn: the main model answers at once, and an image, voice
        or video route starts that engine's child now if it fits in memory as is (never makes room)."""

        def work() -> None:
            try:
                from pli.gen import routing
                d = self._decision(h, champs, body)
                route = d["route"] if d is not None and d["small"] else None
                suite = None
                if self.PREWARMED.get(route) is None:
                    # PLI 7.0.1: a short follow-up of a generation warms the same family
                    suite = routing.family_next(champs)
                    route = suite or route
                family = self.PREWARMED.get(route)
                sup = getattr(self.p, "sup", None)
                if family and sup is not None and hasattr(sup, "prewarm") and sup.prewarm(family):
                    self.prechauffes += 1
                    self._log("prechauffage", route=route, family=family, suite=bool(suite))
            except Exception as exc:  # noqa: BLE001 - a classification never breaks a turn
                print(f"[multi] classification: {type(exc).__name__}: {exc}", flush=True)
        threading.Thread(target=work, name="pli-classer", daemon=True).start()

    def _auto_apply(self, h: Any, champs: dict[str, Any]) -> bool:
        """PLI-auto, on mode: the request cut to the profile of its conversation (planned on its first message; each
        new user message is planned too and brings back the groups its profile keeps; the groups of tools the
        conversation has called come back). Any failure leaves the request whole."""

        path = (h.path or "").split("?")[0]
        if h.command != "POST" or not (path.endswith("/chat/completions") or path.endswith("/messages")):
            return False
        try:
            from pli.gen import context_profiles as CP, routing
            data = CP.load()
            conv = CP.conversation_key(champs)
            if getattr(self, "_auto_plans", None) is None:
                self._auto_plans = collections.OrderedDict()
            with self._lock:
                entry = self._auto_plans.get(conv)
            vers = self.m["route_to"]
            port = self.relay_ext[vers].ext.port if vers in self.relay_ext and self.external_state(vers) == "ready" else None
            humans = CP.human_texts(champs)
            if entry is None:
                text = CP.first_user_text(champs)
                d = CP.plan(port, text, data, routing.TEMPLATE) if (port and text) else None
                entry = {"profile": (d or {}).get("profile") or "complet", "seen": len(humans), "back": set()}
                with self._lock:
                    self._auto_plans[conv] = entry
                    while len(self._auto_plans) > 4000:
                        self._auto_plans.popitem(last=False)
            elif entry["profile"] != "complet" and len(humans) > entry["seen"]:
                # a new message of the user: its own profile is asked, and the groups it keeps come back for the rest
                # of the conversation (a tool the first message did not need is never missing later); the tool list
                # changes, and the cache with it, only when such a group was out
                d = CP.plan(port, humans[-1], data, routing.TEMPLATE) if port else None
                later = (d or {}).get("profile") or "complet"
                widen = CP.groups_kept_by(later, data) - CP.groups_kept_by(entry["profile"], data) - entry["back"]
                with self._lock:
                    entry["seen"] = len(humans)
                    entry["back"] |= widen
                if widen:
                    self._log("pli_auto_widen", profile=entry["profile"], later=later, groups=sorted(widen))
            if entry["profile"] != "complet" and CP.repeated_call(champs):
                # 0.7.87: the same calls three turns running under a cut profile: the conversation gets every tool
                self._log("pli_auto_loop", profile=entry["profile"], tools=len(champs.get("tools") or []))
                with self._lock:
                    entry["profile"] = "complet"
            profile = entry["profile"]
            client = CP.client_key(champs, h.headers.get("X-PLI-Source") or "")
            lines = getattr(getattr(self, "_auto", None), "lines", None)
            moved = False
            if lines is not None:                    # the lines that change per conversation moved to the end
                text = CP.system_text(champs)
                with self._lock:
                    late = self._auto_late.get(conv) if getattr(self, "_auto_late", None) is not None else None
                if late is None:                     # decided once, on the first request seen of the conversation
                    late = lines.volatile(client, text)
                    with self._lock:
                        if getattr(self, "_auto_late", None) is None:
                            self._auto_late = collections.OrderedDict()
                        self._auto_late[conv] = late
                        while len(self._auto_late) > 4000:
                            self._auto_late.popitem(last=False)
                new = CP.stable_first(text, late)
                if new != text:
                    CP.set_system_text(champs, new)
                    moved = True
            if profile == "complet":
                return moved
            back = CP.groups_called(champs, data) | CP.groups_named_in_results(champs, data) | entry["back"]
            n = CP.apply_profile(champs, profile, data, back=back)
            self._log("pli_auto", profile=profile, tools=n["tools"], kept=n["kept"])
            return True
        except Exception as exc:  # noqa: BLE001 - the whole request rather than a broken one
            print(f"[multi] pli-auto apply: {type(exc).__name__}: {exc}", flush=True)
            return False

    def _auto_observe(self, h: Any, champs: dict[str, Any]) -> None:
        """PLI-auto, observe mode: the plan of a conversation's first message and the tools it calls later, written down
        in the background (pli-auto.jsonl); the request itself is never changed or delayed."""

        path = (h.path or "").split("?")[0]
        if h.command != "POST" or not (path.endswith("/chat/completions") or path.endswith("/messages")):
            return
        from pli.gen import context_profiles as CP
        fields = {"messages": list(champs.get("messages") or []), "tools": list(champs.get("tools") or [])}
        if not fields["tools"]:
            # PLI 0.7.81 (05/12/2026): a request without tools (scripts, short questions) has nothing a profile cuts;
            # planning it only kept the router busy (up to 1 s a plan, beside the guard it also judges)
            return
        first = CP.is_first_turn(fields)
        client = CP.client_key(fields, h.headers.get("X-PLI-Source") or "")
        vers = self.m["route_to"]
        port = self.relay_ext[vers].ext.port if vers in self.relay_ext and self.external_state(vers) == "ready" else None
        if getattr(self, "_auto", None) is None:
            self._auto = CP.Observer()
            self._auto.lines = CP.LineMemory()

        def work() -> None:
            try:
                from pli.gen import routing
                data = CP.load()
                if first:
                    text = CP.first_user_text(fields)
                    decided = CP.plan(port, text, data, routing.TEMPLATE) if (port and text) else None
                    self._auto.first(fields, decided, data, client)
                else:
                    self._auto.later(fields, data)
            except Exception as exc:  # noqa: BLE001 - observing never breaks a turn
                print(f"[multi] pli-auto: {type(exc).__name__}: {exc}", flush=True)
        threading.Thread(target=work, name="pli-auto", daemon=True).start()

    def _decision(self, h: Any, champs: dict[str, Any], body: bytes) -> dict[str, Any] | None:
        """The router's decision for the last user message (cached by its hash), journaled; None if it cannot decide."""

        from pli.gen import routing
        path = (h.path or "").split("?")[0]
        if h.command != "POST" or not (path.endswith("/chat/completions") or path.endswith("/messages")):
            return None
        vers = self.m["route_to"]
        if vers not in self.relay_ext or self.external_state(vers) != "ready" or len(body) > self.m["routing_max_bytes"]:
            return None
        text = routing.last_message(champs)
        if not text:
            return None
        key = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:20]
        with self._lock:
            d = self._aiguillages.get(key)
        cache = d is not None
        if d is None:
            d = routing.decider(self.relay_ext[vers].ext.port, text, self.m["routing_threshold"])
            if d is None:
                self._log("aiguillage", route="echec", vers=self.main_name)
                return None
            with self._lock:
                self._aiguillages[key] = d
                while len(self._aiguillages) > 512:
                    self._aiguillages.popitem(last=False)
        self._log("aiguillage", route=d["route"], task=round(d["task"], 3), ms=d["ms"], cache=cache,
                      vers=self.main_name, mode="classer")
        return d

    def _route(self, h: Any, champs: dict[str, Any], body: bytes) -> tuple[str | None, str | None]:
        """PLI 6.1.4: (the router's model, the route) for a simple user message, or (None, None): the main model keeps it."""

        from pli.gen import routing
        path = (h.path or "").split("?")[0]
        if h.command != "POST" or not (path.endswith("/chat/completions") or path.endswith("/messages")):
            return None, None
        vers = self.m["route_to"]
        if vers not in self.relay_ext or self.external_state(vers) != "ready" or len(body) > self.m["routing_max_bytes"]:
            return None, None
        text = routing.last_message(champs)
        if not text:
            return None, None
        key = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:20]
        with self._lock:
            d = self._aiguillages.get(key)
        cache = d is not None
        if d is None:
            d = routing.decider(self.relay_ext[vers].ext.port, text, self.m["routing_threshold"])
            if d is None:
                self._log("aiguillage", route="echec", vers=self.main_name)
                return None, None
            with self._lock:
                self._aiguillages[key] = d
                while len(self._aiguillages) > 512:
                    self._aiguillages.popitem(last=False)
        if d["small"]:
            self.aiguilles += 1
        self._log("aiguillage", route=d["route"], task=round(d["task"], 3), ms=d["ms"], cache=cache,
                      vers=vers if d["small"] else self.main_name)
        return (vers, d["route"]) if d["small"] else (None, None)

    def _rewrite(self, mod: dict[str, Any], request: Any, champs: dict[str, Any], h: Any, body: bytes) -> bytes:
        changed = False
        if isinstance(request, str) and request in mod["parameters"]:
            changed |= filters.apply_params(champs, mod["parameters"][request])
        if mod["merge_system"] and h.command == "POST" and "/v1/messages" in h.path:
            fondus = filters.merge_system(champs)
            reminder = filters.recall(champs, self.m["recall_file"])
            if fondus or reminder:
                print(f"POST {h.path.split('?')[0]} fondus {fondus} rappel {reminder}", flush=True)
            changed |= bool(fondus or reminder)
        if mod["upstream_name"] and champs.get("model") != mod["upstream_name"]:
            champs["model"] = mod["upstream_name"]
            changed = True
        return json.dumps(champs, ensure_ascii=False).encode("utf-8") if changed else body


# the process ------------------------------------------------------------------------------------------------------



def annexes_to_lend(cfg: dict[str, Any]) -> list[str]:
    """PLI 7.6.15 (02/12/2026 22:15): the side models a generation may stop, without the guard's judge. Lent to an image
    generation, the router left every following image request with no judge for as long as the image child stayed
    loaded, and the guard refused them all (juge_indisponible). The guard is never weakened: its judge stays."""

    judge = cfg["multi"].get("guard_judge") or ""
    return [n for n in cfg["multi"]["lendable_annexes"] if n != judge]

class ParentMulti(parent.Parent):
    """The parent of gen/parent.py plus the other servers; built apart from ``run`` so that tests can drive it."""

    class_general = GeneralMulti

    def __init__(self, c: dict[str, Any], cfg: dict[str, Any], child_argv: list[str], host: str, port: int,
                 **kw: Any) -> None:
        os.makedirs(cfg["multi"]["state_dir"], exist_ok=True)
        self.cfg = cfg
        self.externes = {m["name"]: (external.Distant(m) if m.get("type") == "reseau" else external.External(m))
                         for m in cfg["models"] if not m["main"]}
        judge = cfg["multi"].get("guard_judge")
        if judge:
            from pli.gen import guard

            mod = next((m for m in cfg["models"] if m["name"] == judge and not m["main"]), None)
            if mod is None:
                raise ValueError(f"[multi] guard_judge: no [[modele]] named {judge!r}")
            guard.plug_judge(guard.http_judge(int(mod["port"]), mod.get("upstream_name") or mod["name"]))
            print(f"[multi] guard: image and video requests judged by {judge}, in any language", flush=True)
        self.router: Router | None = None

        def factory(p: Any) -> Router:
            self.router = Router(p, cfg, self.externes)
            return self.router

        super().__init__(c, child_argv, host, port, relay_factory=factory, **kw)
        self.general.compagnons = [self.externes[m["name"]] for m in cfg["models"]
                                   if not m["main"] and m["with_main"]]
        for n in cfg["multi"]["lendable_annexes"]:
            if n not in self.externes or isinstance(self.externes[n], external.Distant):
                raise ValueError(f"[multi] annexes_pretables: {n!r} is not a [[modele]] of this Mac")
        names = annexes_to_lend(cfg)
        if names != cfg["multi"]["lendable_annexes"]:
            print(f"[multi] annexes_pretables: {judge} judges the guard, never lent (7.6.15)", flush=True)
        self.general.pretables = [self.externes[n] for n in names]

    def start(self) -> None:
        for x in self.externes.values():
            x.clean_orphan()
        super().start()
        self._end_idle = threading.Event()

        def loop() -> None:                                # PLI 6: unload after inactivity (off with 0), a waiting request
            while not self._end_idle.wait(INTERVAL_IDLENESS_S):
                try:
                    if self.router is not None:
                        self.router.check_inactivity()
                except Exception as exc:  # noqa: BLE001 - never stops the parent
                    print(f"[multi] inactivity check: {type(exc).__name__}", flush=True)

        threading.Thread(target=loop, name="pli-inactivite", daemon=True).start()
        st = self.cfg["multi"].get("startup") or {"main": "last" if self.cfg["multi"].get("keep_last_served") else "main",
                                                  "load": [m["name"] for m in self.cfg["models"]
                                                           if not m["main"] and m["load_at_startup"]]}
        for name in st["load"]:                               # PLI 7.6.4: [startup] load
            self.externes[name].start()
        r = self.router
        if r is not None:
            if r.keep_last and (st["main"] == "last" or (st["main"] == "main" and not st.get("explicit"))):
                threading.Thread(target=r.start_last, name="pli-dernier-servi", daemon=True).start()
            elif st["main"] == "none":
                threading.Thread(target=r.start_without_main, name="pli-without-main", daemon=True).start()
            elif st["main"] not in ("main", "last"):
                threading.Thread(target=r.start_main, args=(st["main"],), name="pli-principal", daemon=True).start()
        print(f"[multi] startup: main {st['main']}, models {', '.join(st['load']) or 'none'}", flush=True)

    def end(self) -> None:
        if getattr(self, "_end_idle", None) is not None:
            self._end_idle.set()
        for x in self.externes.values():
            x.stop(final=True)
        super().end()


def run(args: Any) -> int:
    # PLI 7.6.3: the TLS port is the parent's alone; taken out of the environment before any child's environment is
    # made (the 27B child copied it and listened on 127.0.0.1 with the same port, answering the local calls)
    v = os.environ.pop("PLI_TLS_PORT", "").strip()
    port_tls = int(v) if v.isdigit() else 0
    cfg = load_config(args.multi)
    c, _ = parent.preparer(args, "--multi")
    argv = parent.child_argv(child_serve_argv(list(args.serve_argv)), c["child"]["port"])
    p = ParentMulti(c, cfg, argv, args.host, int(args.port),
                    auth=getattr(args, "auth", None), guard_host=getattr(args, "host_guard", None),
                    inactivity_s=getattr(args, "supervise_idle_timeout", parent.DEFAULT_IDLE_S))

    def end(signum: int, frame: Any) -> None:
        threading.Thread(target=p.server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGINT, end)
    ui = parent.start_page(p, args)
    from pli import pairing                         # PLI 7: PLI_TLS_PORT, PLI_BONJOUR (pli mobile)
    try:
        if port_tls:
            pairing.start_tls(p.server, args.host, port_tls)
    except Exception as exc:  # noqa: BLE001 - the plain port still serves
        print(f"[multi] TLS listener not started: {type(exc).__name__}: {exc}", flush=True)
    bonjour = pairing.announce(int(args.port)) if os.environ.get("PLI_BONJOUR") == "1" else None
    p.start()
    print(f"[multi] parent listening on {p.url}: {', '.join(m['name'] for m in cfg['models'])} "
          f"(27B child on port {c['child']['port']}; families: {', '.join(p.sup.families)})", flush=True)
    try:
        p.server.serve_forever()
    finally:
        if bonjour is not None:
            bonjour.terminate()
        p.end()
    parent.restart_page(ui)
    return p.code
