"""The routes of the settings and monitoring page, served by the HTTP server under ``/ui`` (docs/web-ui.md).

Reading (``GET``): the page and its two static files, then ``/ui/api/*``. Allowed from the machine itself (loopback
address of the connection) or with a session; every other client needs the token. Writing (``POST``): always the token,
as ``Authorization: Bearer`` or as a session cookie plus the CSRF header, a JSON content type, and a same-origin ``Origin``.
No answer carries a secret: the token never leaves its file, secret-looking settings are masked.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import subprocess
import re
import threading
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pli.config import settings as R
from pli.server.errors import RequestError
from pli.server.request_body import read_body
from pli.webui import caches, connection, state, file, inference, token, models, restart
from pli import compat_keys

STATIC = Path(__file__).with_name("static")
TYPES = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8",
         "style.css": "text/css; charset=utf-8", "pico.min.css": "text/css; charset=utf-8"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src blob:; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
COOKIE = "pli_ui"
BODY_MAX = 1 << 20
MASK = "***"
LANGS = ("en",)
LEVELS = ("novice", "expert")       # PLI 6: the page shows the essentials (novice) or everything (expert)

# Settings the running server takes back when they change (no restart): the sampling defaults and the reply length.
HOT_SAMPLING = {"modele.temperature": "temperature", "modele.top_p": "top_p", "modele.top_k": "top_k",
                "modele.min_p": "min_p", "modele.presence_penalty": "presence_penalty",
                "modele.repetition_penalty": "repetition_penalty"}
HOT_MAX_TOKENS = "modele.max_tokens"
HOT = {*HOT_SAMPLING, HOT_MAX_TOKENS}
HOT_RANGES = {"modele.temperature": (0.0, 5.0, False), "modele.top_p": (0.0, 1.0, False),
              "modele.top_k": (0, 100000, True), "modele.min_p": (0.0, 1.0, False),
              "modele.presence_penalty": (-2.0, 2.0, False), "modele.repetition_penalty": (0.01, 10.0, False),
              "modele.max_tokens": (1, 1 << 20, True)}   # (min, max, integer)
# The minors guard has no setting and no route to change it, and nothing the page accepts may name it.
REFUSED = re.compile(r"minor|mineur", re.I)
SECRET = re.compile(r"(api_key|token|secret|password)", re.I)
NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
LEVEL1_MAX = (1, 8)
AGING_MAX_S = 3600


def is_secret(key: str) -> bool:
    return bool(SECRET.search(key)) and not key.endswith(("_file", "_path", "_s"))


def _ip(h: Any) -> str:
    return str(h.client_address[0])


def _host_name(raw: str) -> str:
    """The host name or address of a ``Host`` header, without its port, lower case ([::1]:80, ::1, Name:80 -> ...)."""

    raw = (raw or "").strip().lower()
    if raw.startswith("["):
        return raw[1:].split("]", 1)[0]
    if raw.count(":") == 1:
        return raw.split(":", 1)[0]
    return raw


def _loopback(h: Any) -> bool:
    a = _ip(h).split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(a)
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


class WebUI:
    def __init__(self, app: Any, args: Any, model_sampling: dict | None = None, *, settings_file: Any = None,
                 token_file: Any = None, with_page: bool = True) -> None:
        self.app, self.args = app, args
        path = settings_file if settings_file is not None else getattr(args, "settings_file", None)
        self.named = path is not None
        self.file = Path(path).expanduser() if path else file.DEFAULT
        self.line_dests = set(getattr(args, "line_dests", ()) or ())
        self.model_sampling = dict(model_sampling or {})
        self.base_max_tokens = getattr(app, "default_max_tokens", None)
        self.base_sampling = dict(model_sampling or {})
        for key, name in HOT_SAMPLING.items():                    # a launch argument is the base the page goes back to
            if R.by_key(key)["dest"] in self.line_dests and getattr(args, R.by_key(key)["dest"], None) is not None:
                self.base_sampling[name] = getattr(args, R.by_key(key)["dest"])
        token_path = token_file or getattr(args, "web_token_file", None)
        if with_page and not self.file.is_file():          # the page always has a settings file to write to
            try:
                file.write(self.file, file.empty(), "create")
            except OSError as exc:
                print(f"[pli] web page: the settings file cannot be created ({exc.__class__.__name__})", flush=True)
        stored = self._load()["ui"].get("token_hash") if with_page else None
        self.tokens = token.Guardian(token_path, token_hash=stored) if with_page else None   # no page: no token
        self.lock = threading.Lock()
        self.chosen_model: str | None = None                        # chosen on the page since this process started
        self.keys_at_launch = dict(self._load()["keys"])      # what this process read: a reload applies the difference
        if with_page:
            if stored:
                print(f"[pli] web page: /ui (settings file {self.file}; admin token set, hashed in that file)", flush=True)
            else:
                print(f"[pli] web page: /ui (settings file {self.file}; first-start token in {self.tokens.path}"
                      f"{', created now' if self.tokens.created else ''}: the setup asks you to choose your own)",
                      flush=True)

    # ------------------------------------------------------------------------------------------------ answers
    def _send(self, h: Any, status: int, body: bytes, type_: str, extra: dict[str, str] | None = None) -> None:
        h.send_response(status)
        h.send_header("Content-Type", type_)
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Cache-Control", "no-store")
        h.send_header("X-Content-Type-Options", "nosniff")
        h.send_header("X-Frame-Options", "DENY")
        h.send_header("Referrer-Policy", "no-referrer")
        if type_.startswith("text/html"):
            h.send_header("Content-Security-Policy", CSP)
        for k, v in (extra or {}).items():
            h.send_header(k, v)
        if h.close_connection:
            h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(body)

    def _json(self, h: Any, payload: Any, status: int = 200, extra: dict[str, str] | None = None) -> None:
        self._send(h, status, json.dumps(compat_keys.out(payload)).encode("utf-8"), "application/json", extra)

    def _err(self, h: Any, status: int, message: str, code: str = "error", extra: dict[str, str] | None = None) -> None:
        self._json(h, {"error": {"message": message, "code": code}}, status, extra)

    # ------------------------------------------------------------------------------------------------ who
    def _session(self, h: Any) -> dict | None:
        try:
            c = SimpleCookie(h.headers.get("Cookie", ""))
            return self.tokens.session(c[COOKIE].value) if COOKIE in c else None
        except Exception:  # noqa: BLE001 - a bad cookie is no session
            return None

    def session_api(self, headers: Any) -> bool:
        """PLI 7.6.4 (Nicolas 28/11: no API key typed in the page): the admin session and its CSRF value open the /v1
        routes for the page's Try tab. The cookie alone is not enough (SameSite=Strict, and a form cannot set the header)."""

        try:
            c = SimpleCookie(headers.get("Cookie", ""))
            s = self.tokens.session(c[COOKIE].value) if COOKIE in c else None
        except Exception:  # noqa: BLE001 - a bad cookie is no session
            return False
        if s is None:
            return False
        return hmac.compare_digest(s["csrf"].encode("utf-8"), (headers.get("X-PLI-CSRF") or "").encode("utf-8", "replace"))

    def _can_read(self, h: Any) -> bool:
        """From this machine reading is open; from the network it needs the admin password (a session or the bearer)."""

        return _loopback(h) or self._authenticated(h)

    def _network_closed(self, h: Any) -> bool:
        """True from the network while no admin password is set: nothing of the page is served there."""

        return not _loopback(h) and not self.tokens.has_hash

    def _network_refusal(self, h: Any) -> None:
        self._err(h, 403, "the page is closed to the network until an admin password is set: set it from the machine "
                          "that runs PLI (the terminal asks at launch, or open the page there)", "password_not_set")

    def _complete(self, h: Any) -> bool:
        """True for the machine itself and for a client that proved the token: they see the prompt excerpts."""

        if _loopback(h) or self._session(h) is not None:
            return True
        auth = h.headers.get("Authorization", "")
        return auth.startswith("Bearer ") and self.tokens.verify(_ip(h), auth[7:].strip())[0]

    def _authenticated(self, h: Any) -> bool:
        """A session or the token itself, even from the machine itself (the connection block, the token change)."""

        if self._session(h) is not None:
            return True
        auth = h.headers.get("Authorization", "")
        return auth.startswith("Bearer ") and self.tokens.verify(_ip(h), auth[7:].strip())[0]

    def _can_write(self, h: Any) -> bool:
        """True if the write may go on; otherwise the refusal is sent."""

        if "json" not in h.headers.get("Content-Type", "").lower():
            self._err(h, 415, "a JSON body is expected", "content_type")
            return False
        auth = h.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            ok, wait = self.tokens.verify(_ip(h), auth[7:].strip())
            if ok:
                return True
            return self._token_refusal(h, wait)
        s = self._session(h)
        if s is None:
            self._err(h, 401, "the admin password is needed to change settings", "token_required")
            return False
        origin = h.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc != (h.headers.get("Host") or ""):
            self._err(h, 403, "cross-origin request refused", "origin")
            return False
        if not hmac.compare_digest(s["csrf"].encode("utf-8"), h.headers.get("X-PLI-CSRF", "").encode("utf-8", "replace")):
            self._err(h, 403, "missing or wrong CSRF value", "csrf")
            return False
        return True

    def _token_refusal(self, h: Any, wait: int) -> bool:
        if wait:
            self._err(h, 429, f"too many wrong passwords, try again in {wait} s", "locked", {"Retry-After": str(wait)})
        else:
            self._err(h, 401, "wrong password", "token_wrong")
        return False

    def _body(self, h: Any) -> dict[str, Any]:
        try:
            raw = read_body(h, limit=BODY_MAX)
            value = compat_keys.english(json.loads(raw or b"{}"), warn=False)
        except (RequestError, ValueError) as exc:
            raise ValueError(f"bad JSON body ({type(exc).__name__})") from None
        if not isinstance(value, dict):
            raise ValueError("the JSON body must be an object")
        return value

    def _host_allowed(self, h: Any) -> bool:
        """DNS rebinding guard: the Host is a loopback name, a literal IP address, or a name of ``[ui] hosts``."""

        name = _host_name(h.headers.get("Host") or "")
        if not name:
            return False
        if name == "localhost":
            return True
        try:
            ipaddress.ip_address(name.split("%", 1)[0])
            return True
        except ValueError:
            pass
        listes = self._load()["ui"].get("hosts")
        return isinstance(listes, list) and name in {str(x).strip().lower() for x in listes}

    def _host_refusal(self, h: Any) -> None:
        name = _host_name(h.headers.get("Host") or "") or "(none)"
        self._err(h, 421, f"the host name {name!r} is not accepted by the page: to use it, add it to the [ui] hosts list "
                          f"of the settings file ({self.file}), for example hosts = [{name!r}], or use the machine's IP "
                          "address (docs/web-ui.md)", "host")

    # ------------------------------------------------------------------------------------------------ GET
    def get(self, h: Any, route: str) -> None:
        try:
            self._refresh_hash()
            if (route == "/ui" or route.startswith("/ui/")) and not self._host_allowed(h):
                return self._host_refusal(h)
            if (route == "/ui" or route.startswith("/ui/")) and self._network_closed(h):
                return self._network_refusal(h)
            if route == "/ui":
                return self._static(h, "index.html")
            if route.startswith("/ui/static/"):
                return self._static(h, route[len("/ui/static/"):])
            if not route.startswith("/ui/api/"):
                return self._err(h, 404, "unknown path", "not_found")
            name = route[len("/ui/api/"):]
            if name == "session":
                return self._json(h, self._session_state(h))
            if not self._can_read(h):
                return self._err(h, 401, "the admin password is needed to read this from another machine", "token_required")
            if name == "connection":
                if not self._authenticated(h):
                    return self._err(h, 401, "the admin password is needed to see the connection details", "token_required")
                return self._json(h, self._connection_info(h))
            if name.split("?", 1)[0] == "recommend":        # PLI 7.8.0: the models that fit this Mac (pli recommend)
                return self._json(h, self._recommend(h))
            if name.split("?", 1)[0] == "search":           # PLI 7: LoRA and models on Civitai and Hugging Face
                if not self._authenticated(h):
                    return self._err(h, 401, "the admin password is needed to search from this server", "token_required")
                return self._json(h, self._search(h))
            reading = {"state": lambda: self._masquer(self._state(), self._complete(h)),
                       "settings": self._settings, "schema": self._schema, "models": self._models,
                       "reload": self._restart_plan, "profiles": self._profiles_info,
                       "backups": lambda: {"backups": file.lister(self.file)}, "guards": self._guards,
                       "caches": lambda: {"caches": self._caches()}, "activity": self._activity,
                       "downloads": lambda: {"downloads": list(self._downloads().values())},
                       "configs": self._configs, "context_profiles": self._context_profiles}
            if name not in reading:
                return self._err(h, 404, "unknown path", "not_found")
            return self._json(h, reading[name]())
        except Exception as exc:  # noqa: BLE001
            print(f"[pli] web page error: {type(exc).__name__}", flush=True)
            self._err(h, 500, f"internal error ({type(exc).__name__})", "internal")

    def _recommend(self, h: Any) -> dict[str, Any]:
        """GET /ui/api/recommend?use=server|workstation: install/recommend.plan for this Mac (disk measured once)."""

        import urllib.parse
        from dataclasses import asdict
        from pli.install import recommend
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(h.path).query)
        use = (q.get("use") or ["server"])[0]
        use = use if use in recommend.SHARES else "server"
        if getattr(self, "_machine_seen", None) is None:
            self._machine_seen = recommend.probe_machine(measure_disk=True)
        catalog = recommend.load_catalog()
        choices, notes, budget = recommend.plan(self._machine_seen, use, catalog)
        jobs = self._downloads()
        return {"machine": asdict(self._machine_seen), "use": use, "budget_gb": budget, "notes": notes,
                "choices": [{**asdict(c), "download": jobs.get(c.model)} for c in choices],
                "shares": recommend.SHARES}

    def _context_profiles(self) -> dict[str, Any]:
        """GET /ui/api/context_profiles: PLI-auto's profiles (the file, or the defaults) and what the observer saw."""

        from pli.gen import context_profiles as CP
        return {"profiles": CP.load(), "stats": CP.stats(), "file": str(CP.profiles_file()),
                "default": CP.DEFAULT}

    def _save_context_profiles(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST /ui/api/context_profiles {profiles}: checked, saved (the replaced file kept), read back."""

        from pli.gen import context_profiles as CP
        CP.save(body.get("profiles"))
        return {"ok": True, **self._context_profiles()}

    def _configs(self) -> dict[str, Any]:
        """GET /ui/api/configs: the saved configurations (pli config:saved) and the settings file they replace."""

        from pli.config import commands as C
        return {"configs": [{"name": r["name"], "mtime": r["mtime"]} for r in C.saved()], "file": str(self.file)}

    def _config_save(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST /ui/api/config_save {name, replace}: the settings file kept under a name."""

        from pli.config import commands as C
        C.save(self.file, str(body.get("name") or ""), bool(body.get("replace")))
        return {"ok": True, **self._configs()}

    def _config_use(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST /ui/api/config_use {name}: a saved configuration becomes the settings file (applied at the next restart)."""

        from pli.config import commands as C
        r = C.use(str(body.get("name") or ""), self.file)
        return {"ok": True, "kept": r["kept"], **self._configs()}

    def _downloads(self) -> dict[str, dict[str, Any]]:
        if getattr(self, "_jobs", None) is None:
            self._jobs = {}
        return self._jobs

    def _download(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST /ui/api/download {model}: the repos of a catalog model downloaded in a thread (adaptive parallel files)."""

        import threading
        from pli.install import adaptive_download, recommend
        catalog = recommend.load_catalog()
        m = next((x for x in catalog["models"] if x["id"] == body.get("model")), None)
        if m is None:
            raise ValueError("unknown model of the catalog")
        jobs = self._downloads()
        if (jobs.get(m["id"]) or {}).get("state") == "running":
            raise _Refusal(409, "this model is already downloading", "busy")
        job = jobs[m["id"]] = {"model": m["id"], "title": m["title"], "state": "running", "repo": "", "done_bytes": 0,
                                "total_bytes": 0, "workers": 0, "error": ""}

        def work() -> None:
            try:
                for repo in m["repos"]:
                    job["repo"] = repo
                    adaptive_download.download(repo, on_progress=lambda d, t, n: job.update(done_bytes=d, total_bytes=t, workers=n))
                if m.get("tokenizer_from"):
                    adaptive_download.copy_tokenizer(m["tokenizer_from"], m["repos"][0])
                job["state"] = "done"
            except Exception as exc:  # noqa: BLE001 - shown on the page
                job.update(state="failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")

        threading.Thread(target=work, name=f"pli-download-{m['id']}", daemon=True).start()
        return {"started": True, "model": m["id"]}

    @staticmethod
    def _search(h: Any) -> dict[str, Any]:
        """GET /ui/api/search?q=...&source=tout|civitai|huggingface&tache=image|video|texte|voix&base=...&type=LORA."""

        import urllib.parse
        from pli.gen import lora_search
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(h.path).query)
        summarize = lambda k, d=None: (q.get(k) or [d])[0]           # noqa: E731
        text = (summarize("q", "") or "").strip()[:200]
        if not text:
            return {"results": [], "errors": {}}
        source = summarize("source", "tout") if summarize("source", "tout") in ("tout", "civitai", "huggingface") else "tout"
        try:
            limit = max(1, min(50, int(summarize("limit", "20"))))
        except ValueError:
            limit = 20
        return lora_search.search(text, source=source, type_=summarize("type", "LORA") or "LORA", base=summarize("base") or None,
                                  task=summarize("tache") or None, limit=limit, nsfw=summarize("nsfw") == "1")

    @staticmethod
    def _masquer(s: dict[str, Any], complete: bool) -> dict[str, Any]:
        """Without the token, from another machine: no prompt excerpt (they are the users' own words)."""

        if not complete:
            for r in s.get("requests", []):
                r.pop("extrait", None)
            for r in s.get("history", []):
                r["extrait"] = ""
        return s

    def _connection_info(self, h: Any) -> dict[str, Any]:
        host = h.headers.get("Host") or f"127.0.0.1:{getattr(self.args, 'port', 8080)}"
        ui = self._load()["ui"]
        required = bool(getattr(getattr(self.app, "auth", None), "enabled", False))
        model = getattr(self.app, "served_name", None) or "model"
        key_file = self._file_key()
        return {"base": f"http://{host}", "model": model, "key_required": required,
                "key": ui.get("client_key") or key_file or (None if required else connection.NO_KEY_VALUE),
                "key_source": "stored" if ui.get("client_key") else "file" if key_file else None,
                "placeholder": connection.PLACEHOLDER,
                "snippets": connection.snippets(f"http://{host}", model, light=getattr(self.app, "light_name", None),
                                                auto=getattr(self.app, "auto_name", None),
                                                lanes=getattr(self.app, "lanes", None))}

    def _file_key(self) -> str | None:
        """The API key the settings file holds (generated at the first launch, or put there by hand), for the signed-in."""

        value = self._load()["keys"].get("reseau.api_key")
        first = value[0] if isinstance(value, list) and value else value
        return first if isinstance(first, str) and first else None

    @staticmethod
    def _ui_public(ui: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ui.items() if k not in ("token_hash", "client_key")}

    def _static(self, h: Any, name: str) -> None:
        if name not in TYPES:
            return self._err(h, 404, "unknown file", "not_found")
        self._send(h, 200, (STATIC / name).read_bytes(), TYPES[name])

    def _session_state(self, h: Any) -> dict[str, Any]:
        s = self._session(h)
        ui = self._load()["ui"]
        return {"can_write": s is not None, "csrf": s["csrf"] if s else None, "can_read": self._can_read(h),
                "token_set": self.tokens.has_hash, "password_set": self.tokens.has_hash, "full_view": self._complete(h),
                "no_model": bool(getattr(self.app, "no_model", False)),
                "loopback": _loopback(h), "lang": ui.get("lang") if ui.get("lang") in LANGS else "en",
                "level": ui.get("level") if ui.get("level") in LEVELS else "novice",
                "file": str(self.file)}

    def _load(self) -> dict[str, Any]:
        try:
            return file.load(self.file)
        except Exception:  # noqa: BLE001 - an unreadable file shows as empty, the page says so
            return file.empty()

    # the parts the parent's page (webui/parent_ui.py) takes from elsewhere ------------------------------------
    def _state(self) -> dict[str, Any]:
        return state.snapshot(self.app, self.args)

    def _caches(self) -> list[dict[str, Any]]:
        return caches.rows(self.app)

    def _effective(self) -> dict[str, Any]:
        scheduler = getattr(self.app, "scheduler", None)
        return {"sampling": dict(getattr(self.app, "default_sampling", None) or {}),
                "max_tokens": getattr(self.app, "default_max_tokens", None),
                "level1_max": getattr(scheduler, "level1_max", None),
                "aging_s": getattr(getattr(scheduler, "_queue", None), "aging_s", None)}

    def internal(self, action: str) -> dict[str, Any]:
        """The child's side of the parent's page (``POST /v1/pli/general/ui-*``, checked by the shared token):
        ``ui-reapply`` reads the settings file again and applies its live settings; ``ui-state`` gives what only
        this process knows."""

        if action == "ui-reapply":
            state_file = self._load()
            self.apply_hot(state_file["keys"])
            self.apply_priorities(state_file["runtime"].get("priority") or {})
            return {"ok": True, "effective": self._effective()}
        if action == "ui-state":
            from pli.server import origin

            return {"effective": self._effective(), "caches": state._part(lambda: caches.rows(self.app), []),
                    "history": state._part(lambda: origin.listing()[:40], []),
                    "context_window": getattr(self.app, "context_window", None)}
        raise KeyError(action)

    def _refresh_hash(self) -> None:
        """A password set by ``pli web-password`` while PLI runs is taken at the next request (sessions end)."""

        stored = self._load()["ui"].get("token_hash")
        if self.tokens is not None and isinstance(stored, str) and stored and stored != self.tokens._hash:
            self.tokens.set_hash(stored)

    def _settings(self) -> dict[str, Any]:
        state_file = self._load()
        exists = self.file.is_file()
        values = {c: (MASK if is_secret(c) else v) for c, v in state_file["keys"].items()}
        eff = self._effective()
        from pli.server import origin, priority

        connus = sorted({e["origin"].split(" · ")[0] for e in origin.listing()})
        return {
            "file": str(self.file), "exists": exists, "named_at_launch": self.named,
            "first_run": not state_file["ui"].get("setup_done") and not useful_keys(state_file),
            "values": values, "profiles": sorted(state_file["profils"]), "ui": self._ui_public(state_file["ui"]),
            "launch_overrides": sorted(c for c in HOT | {k for k in state_file["keys"]}
                                       if R.by_key(c) and R.by_key(c)["source"] == "option"
                                       and R.by_key(c)["dest"] in self.line_dests),
            "effective": {"sampling": dict(eff.get("sampling") or {}), "max_tokens": eff.get("max_tokens")},
            "priority": {"level1_max": eff.get("level1_max"), "aging_s": eff.get("aging_s"), "clients": dict(priority.CLIENTS),
                         "known_clients": connus, "default": priority.DEFAULT},
            "machine": state.machine(),
        }

    def _schema(self) -> dict[str, Any]:
        from pli.additions import code_key

        output = []
        for r in R.settings():
            key_points = (r["source"] == "variable" and r["variable"] not in code_key.SETTINGS_EXCLUDED
                          and not r["variable"].startswith(code_key.SETTINGS_EXCLUDED_PREFIXES + code_key.DRAFT_PREFIXES))
            output.append({"key": r["key"], "family": r["family"], "type": r["type"], "choices": r.get("choices") or [],
                           "default": r.get("default"), "help": r.get("aide") or "", "status": r.get("status"),
                           "source": r["source"], "hot": r["key"] in HOT, "secret": is_secret(r["key"]),
                           "checkpoint_key": key_points, "ranges": HOT_RANGES.get(r["key"])})
        return {"families": R.families(), "settings": output}

    def _activity(self) -> dict[str, Any]:
        """Inference view (PLI 6): requests step by step and model movements, from the event log."""

        import time

        return inference.read(inference.path(), time.time())

    def _cancel(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stop the generation in progress of one family (the trash button of the Inference view)."""

        gen = getattr(self.app, "gen", None)
        family = body.get("family")
        if gen is None or not hasattr(gen, "cancel"):
            raise _Refusal(404, "generation is not enabled in this server", "no_generation")
        if not isinstance(family, str):
            raise ValueError("family: text expected")
        try:
            return {"ok": True, "cancelled": bool(gen.cancel(family))}
        except KeyError:
            raise _Refusal(404, f"unknown family {family!r}", "unknown_family") from None

    def _pair(self, h: Any) -> None:
        from pli import pairing
        try:
            length = int(h.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 < length <= 65536:
            self._discard(h)
            return self._err(h, 400, "a JSON body {pin, nom} is expected", "bad_request")
        try:
            body = compat_keys.english(json.loads(h.rfile.read(length) or b"{}"), warn=False)
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._err(h, 400, "a JSON body {pin, nom} is expected", "bad_request")
        try:
            r = pairing.pair(str(body.get("pin") or ""), body.get("name"), getattr(self.args, "api_key_file", None),
                                   body.get("certificate"))
        except PermissionError as exc:
            return self._err(h, 403, str(exc), "pairing_refused")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            return self._err(h, 400, str(exc), "pairing_refused")
        print(f"[pli] client {r['label']} paired", flush=True)
        return self._json(h, r)

    def _guards(self) -> dict[str, Any]:
        return {"minors": {"state": "always_on", "changeable": False},
                "persons": {"state": "on", "changeable": False,
                            "names_list": bool(os.environ.get("PLI_GEN_GARDE_NOMS")),
                            "second_opinion": os.environ.get("PLI_GEN_GARDE_LLM") == "1"},
                "generation_enabled": getattr(self.app, "gen", None) is not None}

    # ------------------------------------------------------------------------------------------------ POST
    def post(self, h: Any, route: str) -> None:
        try:
            self._refresh_hash()
            if not self._host_allowed(h):
                self._discard(h)
                return self._host_refusal(h)
            if not route.startswith("/ui/api/"):
                self._discard(h)
                return self._err(h, 404, "unknown path", "not_found")
            if route == "/ui/api/pair":                  # PLI 7: a client pairs with its PIN (no session: the PIN is the proof)
                return self._pair(h)
            if self._network_closed(h):
                self._discard(h)
                return self._network_refusal(h)
            name = route[len("/ui/api/"):]
            writes = {"settings": self._write_settings, "priority": self._write_priority,
                         "profile": self._profile, "restore": self._restore, "wizard": self._assistant,
                         "guards": self._refuse_guards, "token": self._changed_token,
                         "connection": self._write_connection, "model": self._choose_model, "level": self._level,
                         "reload": self._restart, "cancel": self._cancel, "download": self._download,
                         "config_save": self._config_save, "config_use": self._config_use,
                         "context_profiles": self._save_context_profiles}
            if name == "login":
                return self._connection(h)
            if name == "logout":
                self._discard(h)                      # the body is read: it must not become the next request's start
                c = SimpleCookie(h.headers.get("Cookie", ""))
                self.tokens.logout(c[COOKIE].value if COOKIE in c else None)
                return self._json(h, {"ok": True}, extra={"Set-Cookie": f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; "
                                                                       "SameSite=Strict"})
            if name not in writes:
                self._discard(h)
                return self._err(h, 404, "unknown path", "not_found")
            if not self._can_write(h):
                self._discard(h)
                return
            try:
                body = self._body(h)
                with self.lock:
                    result = writes[name](body)
            except _Refusal as exc:
                return self._err(h, exc.status, str(exc), exc.code)
            except ValueError as exc:
                return self._err(h, 400, str(exc), "bad_request")
            self._json(h, result)
        except Exception as exc:  # noqa: BLE001
            print(f"[pli] web page error: {type(exc).__name__}", flush=True)
            self._err(h, 500, f"internal error ({type(exc).__name__})", "internal")

    def _discard(self, h: Any) -> None:
        try:
            read_body(h, limit=BODY_MAX)
        except RequestError:
            pass

    def _connection(self, h: Any) -> None:
        if "json" not in h.headers.get("Content-Type", "").lower():
            self._discard(h)
            return self._err(h, 415, "a JSON body is expected", "content_type")
        origin = h.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc != (h.headers.get("Host") or ""):
            self._discard(h)
            return self._err(h, 403, "cross-origin request refused", "origin")
        try:
            body = self._body(h)
        except ValueError as exc:
            return self._err(h, 400, str(exc), "bad_request")
        session, waiting = self.tokens.login(_ip(h), str(body.get("token") or ""))
        if session is None:
            self._token_refusal(h, waiting)
            return
        # PLI 7.6.4: Path=/ so that the Try tab's /v1 requests carry the session (with the CSRF value: session_api)
        cookie = f"{COOKIE}={session['id']}; Path=/; Max-Age={token.SESSION_S}; HttpOnly; SameSite=Strict"
        self._json(h, {"ok": True, "csrf": session["csrf"]}, extra={"Set-Cookie": cookie})

    # ------------------------------------------------------------------------------------------------ writes
    def validate(self, values: dict[str, Any]) -> tuple[list[str], list[str]]:
        errors, avert = [], []
        for key, v in values.items():
            if REFUSED.search(str(key)):
                errors.append(f"{key}: the minors guard cannot be changed (ACCEPTABLE_USE.md)")
                continue
            r = R.by_key(key)
            if r is None:
                errors.append(f"unknown setting: {key}{R.proposer(key)}")
                continue
            if v is None or (is_secret(key) and v == MASK):
                continue
            if isinstance(v, dict) or (isinstance(v, list) and not all(isinstance(x, (str, int, float)) for x in v)):
                errors.append(f"{key}: a simple value is expected")
                continue
            try:
                if isinstance(v, list):
                    R.option_value(r, v) if r["source"] == "option" else None
                else:
                    e, a = R.check(r, R.to_text(r, v))
                    errors += e
                    avert += a
                    if r["source"] == "option":
                        R.option_value(r, v)
            except ValueError as exc:
                errors.append(str(exc))
            plage = HOT_RANGES.get(key)
            if plage and not isinstance(v, bool):
                try:
                    x = float(v)
                    if not plage[0] <= x <= plage[1] or (plage[2] and x != int(x)):
                        raise ValueError
                except (TypeError, ValueError):
                    errors.append(f"{key}: a {'whole ' if plage[2] else ''}number from {plage[0]} to {plage[1]} "
                                   "is expected")
        return errors, avert

    def _report(self, changes: set[str], copy: str | None, avert: list[str], everything: bool = False) -> dict[str, Any]:
        from pli.additions import code_key

        chauds = sorted(c for c in (HOT if everything else changes) if c in HOT)
        restart = sorted(c for c in changes if c not in HOT)
        key_points = []
        for c in restart:
            r = R.by_key(c)
            if r and r["source"] == "variable" and r["variable"] not in code_key.SETTINGS_EXCLUDED \
                    and not r["variable"].startswith(code_key.SETTINGS_EXCLUDED_PREFIXES + code_key.DRAFT_PREFIXES):
                key_points.append(c)
        launched = [c for c in changes if R.by_key(c) and R.by_key(c)["source"] == "option"
                 and R.by_key(c)["dest"] in self.line_dests]
        return {"saved": True, "backup": copy, "applied_live": chauds, "needs_restart": restart,
                "changes_checkpoint_key": key_points, "launch_argument_wins": sorted(launched), "warnings": avert,
                "file": str(self.file)}

    def apply_hot(self, keys: dict[str, Any]) -> None:
        """Gives the running server the sampling defaults and reply length of ``cles`` (absent: the launch value)."""

        sampling = dict(self.base_sampling)
        for key, name in HOT_SAMPLING.items():
            if keys.get(key) is not None:
                sampling[name] = keys[key]
        self.app.default_sampling = sampling or None          # replaced whole: a request reads one consistent dict
        if self.base_max_tokens is not None or keys.get(HOT_MAX_TOKENS) is not None:
            self.app.default_max_tokens = int(keys.get(HOT_MAX_TOKENS) or self.base_max_tokens)

    def apply_priorities(self, priorite_toml: dict[str, Any]) -> None:
        from pli.server import priority

        clients = priorite_toml.get("clients") or {}
        priority.CLIENTS = {str(k).strip().lower(): int(v) for k, v in clients.items() if v in (1, 2, 3)}
        n = priorite_toml.get("level1_max")
        scheduler = getattr(self.app, "scheduler", None)
        if isinstance(n, int) and not isinstance(n, bool) and LEVEL1_MAX[0] <= n <= LEVEL1_MAX[1] and scheduler is not None:
            scheduler.level1_max = n
        # PLI 6: [runtime.priority] aging_s, a level-3 request waiting so long is served as level 2 (0: never). Same rule
        # as PLI_PRIORITY_AGING_S, which it replaces when set; not a PLI_* name, so the checkpoint key does not change
        a = priorite_toml.get("aging_s")
        file_ = getattr(scheduler, "_queue", None)
        if isinstance(a, (int, float)) and not isinstance(a, bool) and 0 <= a <= AGING_MAX_S and file_ is not None \
                and hasattr(file_, "aging_s"):
            file_.aging_s = float(a)

    def _write_state(self, state_file: dict[str, Any], reason: str) -> str | None:
        copy = file.write(self.file, state_file, reason)
        print(f"[pli] web page: settings file written ({reason})", flush=True)
        return copy

    def _write_settings(self, body: dict[str, Any]) -> dict[str, Any]:
        sets = body.get("set")
        if not isinstance(sets, dict) or not sets:
            raise ValueError("\"set\" must be an object {key: value or null}")
        errors, avert = self.validate(sets)
        if errors:
            raise ValueError("; ".join(errors))
        state_file = file.load(self.file)
        touches: set[str] = set()
        for key, v in sets.items():
            if is_secret(key) and v == MASK:
                continue
            if v is None:
                state_file["keys"].pop(key, None)
            else:
                state_file["keys"][key] = v
            touches.add(key)
        copy = self._write_state(state_file, "settings")
        self.apply_hot(state_file["keys"])
        return self._report(touches, copy, avert)

    def _write_priority(self, body: dict[str, Any]) -> dict[str, Any]:
        state_file = file.load(self.file)
        pr = dict(state_file["runtime"].get("priority") or {})
        if "level1_max" in body:
            n = body["level1_max"]
            if isinstance(n, bool) or not isinstance(n, int) or not LEVEL1_MAX[0] <= n <= LEVEL1_MAX[1]:
                raise ValueError(f"level1_max: a whole number from {LEVEL1_MAX[0]} to {LEVEL1_MAX[1]} is expected")
            pr["level1_max"] = n
        if "aging_s" in body:
            a = body["aging_s"]
            if isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 <= a <= AGING_MAX_S:
                raise ValueError(f"aging_s: seconds from 0 (never) to {AGING_MAX_S}")
            pr["aging_s"] = a
        if "clients" in body:
            clients = body["clients"]
            if not isinstance(clients, dict) or len(clients) > 100:
                raise ValueError("clients: an object {label: level}, 100 at most")
            propres: dict[str, int] = {}
            for etiquette, level in clients.items():
                e = str(etiquette).strip().lower()
                if not 1 <= len(e) <= 60 or REFUSED.search(e):
                    raise ValueError("a client label has 1 to 60 characters")
                if isinstance(level, bool) or level not in (1, 2, 3):
                    raise ValueError(f"{etiquette}: the level is 1, 2 or 3")
                propres[e] = level
            if propres:
                pr["clients"] = propres
            else:
                pr.pop("clients", None)
        if not pr:
            state_file["runtime"].pop("priority", None)
        else:
            state_file["runtime"]["priority"] = pr
        copy = self._write_state(state_file, "priority")
        self.apply_priorities(pr)
        return {"saved": True, "backup": copy, "applied_live": ["priority"], "needs_restart": [],
                "file": str(self.file)}

    def _profile(self, body: dict[str, Any]) -> dict[str, Any]:
        action, name = body.get("action"), str(body.get("name") or "")
        if action not in ("save", "activate", "delete") or not NAME.match(name) or REFUSED.search(name):
            raise ValueError("action save, activate or delete, and a name of letters, digits, _ and - (40 at most)")
        state_file = file.load(self.file)
        if action == "save":
            profile: dict[str, Any] = {}
            for key, v in state_file["keys"].items():
                if is_secret(key):                       # a key or a token never goes into a snapshot
                    continue
                fam, court = R.family_and_name(R.by_key(key))
                profile.setdefault(fam, {})[court] = v
            state_file["profils"][name] = profile
            return {"saved": True, "backup": self._write_state(state_file, "profile-save"), "needs_restart": [],
                    "applied_live": []}
        if name not in state_file["profils"]:
            raise _Refusal(404, "unknown profile", "not_found")
        if action == "delete":
            del state_file["profils"][name]
            return {"saved": True, "backup": self._write_state(state_file, "profile-delete"), "needs_restart": [],
                    "applied_live": []}
        nouvelles = self._profile_keys(state_file["profils"][name])
        for key, v in state_file["keys"].items():             # the API key of the file stays: a profile never opens the server
            if is_secret(key):
                nouvelles.setdefault(key, v)
        errors, avert = self.validate(nouvelles)
        if errors:
            raise ValueError("; ".join(errors))
        changes = {c for c in set(state_file["keys"]) | set(nouvelles) if state_file["keys"].get(c) != nouvelles.get(c)}
        state_file["keys"] = nouvelles
        copy = self._write_state(state_file, "profile-activate")
        self.apply_hot(nouvelles)
        return self._report(changes, copy, avert)

    @staticmethod
    def _profile_keys(profile: Any) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for fam, vals in (profile.items() if isinstance(profile, dict) else []):
            for court, v in (vals.items() if isinstance(vals, dict) else []):
                output[f"{fam}.{court}"] = v
        return output

    def _profiles_info(self) -> dict[str, Any]:
        """Each profile with what activating it would change in the file now (secrets never listed)."""

        state_file = self._load()
        current = state_file["keys"]
        output: dict[str, Any] = {}
        for name, prof in sorted(state_file["profils"].items()):
            keys = self._profile_keys(prof)
            diff = [{"key": c, "from": current.get(c), "to": keys.get(c), "hot": c in HOT}
                    for c in sorted(set(current) | set(keys)) if not is_secret(c) and current.get(c) != keys.get(c)]
            output[name] = {"keys": len([c for c in keys if not is_secret(c)]), "active": not diff, "changes": diff[:200],
                           "hot": [d["key"] for d in diff if d["hot"]],
                           "needs_restart": [d["key"] for d in diff if not d["hot"]]}
        return {"profiles": output, "machine_profiles": models.machine()["profiles"]}

    # ------------------------------------------------------------------------------------------------ model and reload
    def _model_dirs(self) -> list[str]:
        listing = self._load()["ui"].get("model_dirs")
        return [x for x in listing if isinstance(x, str)] if isinstance(listing, list) else []

    def _models(self) -> dict[str, Any]:
        ui = self._load()["ui"]
        infos = models.machine()
        trouves = models.candidates(self._model_dirs(), infos=infos)
        presents = {c["id"] for c in trouves}
        no_model = bool(getattr(self.app, "no_model", False))
        return {"machine": infos, "candidates": trouves, "known": [{**k, "on_disk": k["id"] in presents} for k in models.connus()],
                "current": None if no_model else getattr(self.args, "model", None),
                "chosen": self.chosen_model or (ui.get("model") if no_model else None), "no_model": no_model,
                "model_dirs": self._model_dirs()}

    def _choose_model(self, body: dict[str, Any]) -> dict[str, Any]:
        """Remembers the model to serve (``[ui] model``) and, if asked, the machine profile PLI suggests for this Mac."""

        evalu = models.evaluate(body.get("model"), self._model_dirs())
        state_file = file.load(self.file)
        state_file["ui"]["model"] = evalu["id"]
        self.chosen_model = evalu["id"]
        if body.get("apply_profile") and evalu["machine"]["profile_suggested"]:
            state_file["keys"]["modele.profile"] = evalu["machine"]["profile_suggested"]
        copy = self._write_state(state_file, "model")
        return {"saved": True, "backup": copy, "evaluation": evalu, "needs_restart": ["modele.profile"] if body.get("apply_profile") else []}

    GROUPES = {"draft": ("brouillons.drafter", "brouillons.no_drafts", "brouillons.mtp_drafts", "brouillons.drafter_bits"),
               "context": ("cache.context", "cache.prompt_cache_gib"),
               "ane": ("ane.ffn", "ane.blocks", "ane.ffn_units", "ane.keepawake", "ane.requant_cpu", "ane.requant_threads")}

    def _group_of(self, key: str) -> str:
        return next((g for g, ks in self.GROUPES.items() if key in ks), "other")

    def _pending(self) -> list[dict[str, Any]]:
        """The settings of the file that differ from the file the server started with: what a reload would change."""

        current = self._load()["keys"]
        output = []
        for key in sorted(set(current) | set(self.keys_at_launch)):
            if key in HOT or is_secret(key) or current.get(key) == self.keys_at_launch.get(key):
                continue
            r = R.by_key(key)
            gain = bool(r and r["source"] == "option" and r["dest"] in self.line_dests)
            output.append({"key": key, "from": self.keys_at_launch.get(key), "to": current.get(key),
                           "group": self._group_of(key), "launch_wins": gain})
        return output

    def _requests_in_progress(self) -> int:
        from pli.server import live

        scheduler = getattr(self.app, "scheduler", None)
        if scheduler is None:
            return 0
        try:
            return len(live.requests(scheduler))
        except Exception:  # noqa: BLE001 - unknown: the caller treats it as none, the stop itself waits for the engine
            return 0

    def _restart_argv(self, model: str | None) -> list[str] | None:
        if getattr(self.app, "no_model", False):
            if not model:
                return None
            return restart.argv_serve(model, str(self.file), getattr(self.args, "host", None) or "127.0.0.1",
                                      getattr(self.args, "port", None) or 8080, getattr(self.args, "web_token_file", None))
        courant = restart.argv_courant()
        if courant is None:
            return None
        return restart.with_model(courant, getattr(self.args, "model", None), model)

    def _restart_plan(self) -> dict[str, Any]:
        ui = self._load()["ui"]
        no_model = bool(getattr(self.app, "no_model", False))
        target = self.chosen_model or (ui.get("model") if no_model else getattr(self.args, "model", None))
        argv = self._restart_argv(target)
        pending = self._pending()
        return {"no_model": no_model, "model": target, "running_model": None if no_model else getattr(self.args, "model", None),
                "can_reload": argv is not None, "command": restart.masquer(argv) if argv else None,
                "pending": pending, "groups": {g: [k for k in ks if R.by_key(k)] for g, ks in self.GROUPES.items()},
                "in_flight": self._requests_in_progress(), "file": str(self.file),
                "backup_folder": str(file._backups_dir(self.file)),
                "supervised": bool(os.environ.get("GEN_PARENT_PID")),
                "note": "a reload stops the server after the requests in progress, then starts the same command again "
                        "(same process number, same environment); the model is loaded again"}

    def _restart(self, body: dict[str, Any]) -> dict[str, Any]:
        """The guided reload: confirmed, the file backed up first, then a clean stop and the same command again."""

        if body.get("confirm") is not True:
            raise ValueError('"confirm": true is needed: a reload stops the server')
        no_model = bool(getattr(self.app, "no_model", False))
        ui = self._load()["ui"]
        model = body.get("model") or self.chosen_model or (ui.get("model") if no_model else None)
        if no_model and not model:
            raise ValueError("choose a model first")
        if model and (no_model or model != getattr(self.args, "model", None)):
            evalu = models.evaluate(model, self._model_dirs())
            if evalu["state"] == "no" and body.get("override") is not True:
                raise _Refusal(409, f"the weights of {model} ({evalu['weights_gib']} GiB) do not fit this machine's memory budget "
                                  f"({evalu['machine']['budget_gib']} GiB)", "too_big")
        argv = self._restart_argv(model if (no_model or model != getattr(self.args, "model", None)) else None)
        if argv is None:
            raise _Refusal(501, "this process cannot start itself again (its command line is unknown): restart it by hand",
                         "unsupported")
        en_cours = self._requests_in_progress()
        if en_cours and body.get("force") is not True:
            raise _Refusal(409, f"{en_cours} request(s) in progress: wait for them, or confirm with force to cut them", "busy")
        copy = file.save(self.file, "before-reload")
        if model and ui.get("model") != model:
            state_file = file.load(self.file)
            state_file["ui"]["model"] = model
            self._write_state(state_file, "model")
        print("[pli] web page: reload confirmed", flush=True)
        restart.plan(self.app, argv)
        return {"ok": True, "restarting": True, "backup": copy, "command": restart.masquer(argv), "cut_requests": en_cours}

    def _validate_restore(self, keys: dict[str, Any]) -> None:
        errors, _ = self.validate(keys)
        if errors:
            raise ValueError("the backup is refused: " + "; ".join(errors))

    def _restore(self, body: dict[str, Any]) -> dict[str, Any]:
        current = file.load(self.file)["ui"]           # the token and the client key are not part of a restore
        try:
            copy = file.restore(self.file, str(body.get("name") or ""), self._validate_restore)
        except ValueError as exc:
            raise _Refusal(404 if "unknown backup" in str(exc) else 400, str(exc), "restore") from None
        state_file = file.load(self.file)
        if any(state_file["ui"].get(k) != current.get(k) for k in ("token_hash", "client_key")):
            for k in ("token_hash", "client_key"):           # an old backup holds a retired token: the current one stays
                state_file["ui"].pop(k, None)
                if k in current:
                    state_file["ui"][k] = current[k]
            self._write_state(state_file, "keep-token")
        self.apply_hot(state_file["keys"])
        self.apply_priorities(state_file["runtime"].get("priority") or {})
        print("[pli] web page: settings file restored from a backup", flush=True)
        return {**self._report(set(state_file["keys"]), copy, [], everything=True), "applied_live": sorted(HOT)}

    def _assistant(self, body: dict[str, Any]) -> dict[str, Any]:
        state_file = file.load(self.file)
        if useful_keys(state_file) or state_file["ui"].get("setup_done"):
            raise _Refusal(409, "the settings already exist", "already_set")
        lang = body.get("lang") if body.get("lang") in LANGS else "en"
        new = body.get("new_token")
        if new is not None or not self.tokens.has_hash:
            reason = token.validate_new(new)
            if reason:
                raise ValueError(reason)
        guard = {k: v for k, v in state_file["ui"].items() if k in ("token_hash", "client_key", "api_key_auto")}
        state_file["ui"] = {**guard, "setup_done": True, "lang": lang, "generation_wanted": bool(body.get("generation"))}
        if new is not None:
            state_file["ui"]["token_hash"] = token.hacher(new)
        copy = self._write_state(state_file, "wizard")
        if new is not None:
            self.tokens.set_hash(state_file["ui"]["token_hash"])          # the first-start token stops working at once
        return {"saved": True, "backup": copy, "file": str(self.file), "loaded_next_start": True,
                "needs_restart": [], "applied_live": [], "relogin": new is not None}

    def _changed_token(self, body: dict[str, Any]) -> dict[str, Any]:
        """The token change: the old one is asked again, even with a session, and wrong ones count towards the lock."""

        ok, waiting = self.tokens.verify("token-change", str(body.get("old") or ""))
        if not ok:
            raise _Refusal(429 if waiting else 401, f"too many wrong passwords, try again in {waiting} s" if waiting
                         else "the current password is wrong", "locked" if waiting else "token_wrong")
        reason = token.validate_new(body.get("new"))
        if reason:
            raise ValueError(reason)
        state_file = file.load(self.file)
        state_file["ui"]["token_hash"] = token.hacher(body["new"])
        copy = self._write_state(state_file, "token")
        self.tokens.set_hash(state_file["ui"]["token_hash"])
        return {"saved": True, "backup": copy, "relogin": True}

    def _write_connection(self, body: dict[str, Any]) -> dict[str, Any]:
        key = body.get("key")
        if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 200 or any(c.isspace() for c in key)):
            raise ValueError("the key is 1 to 200 characters, no space (or null to forget it)")
        state_file = file.load(self.file)
        if key is None:
            state_file["ui"].pop("client_key", None)
        else:
            state_file["ui"]["client_key"] = key
        return {"saved": True, "backup": self._write_state(state_file, "connection")}

    def _level(self, body: dict[str, Any]) -> dict[str, Any]:
        """PLI 6: novice or expert page, kept in ``[ui] level`` of the settings file."""

        level = body.get("level")
        if level not in LEVELS:
            raise ValueError(f"level: {' or '.join(LEVELS)}")
        state_file = file.load(self.file)
        if state_file["ui"].get("level") == level:
            return {"ok": True, "level": level, "backup": None}
        state_file["ui"]["level"] = level
        return {"ok": True, "level": level, "backup": self._write_state(state_file, "level")}

    def _refuse_guards(self, body: dict[str, Any]) -> dict[str, Any]:
        if "minors" in body or any(REFUSED.search(str(k)) for k in body):
            raise _Refusal(403, "The minors guard cannot be changed: it is always on (ACCEPTABLE_USE.md).", "guard_fixed")
        raise _Refusal(400, "no guard setting can be changed from the page yet", "not_supported")

    # ------------------------------------------------------------------------------------------------ launch
    def apply_at_startup(self) -> None:
        """[runtime.priority] of the file, then the sampling defaults of its keys the launch line did not give."""

        state_file = self._load()
        self.apply_priorities(state_file["runtime"].get("priority") or {})


def useful_keys(state_file: dict[str, Any]) -> dict[str, Any]:
    from pli import webui

    return webui.useful_keys(state_file)


class _Refusal(Exception):
    def __init__(self, status: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code
