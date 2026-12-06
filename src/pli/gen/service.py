"""PLI 5.7: the generation service, ``python -m pli.gen.service --port N`` (see gen/distant.py).

The supervisor and its children (voice, image, video) live here, apart from the general model. Memory, in this order
when a child lacks room (Superviseur._lancer_controle): idle families stopped; the general model frees its cache and
caps itself (calls to its server, when it is loaded); room asked of the bench queue; then the general model is **set
aside whole**: ``general.de-cote`` is written and llama-swap unloads it (``POST /api/models/unload/<modele>``); its
launcher waits while that file names this live service. When no child that needed it is alive any more, the file is
removed and the general model is loaded again through llama-swap (``GET /upstream/<modele>/health``), so it comes back
before the next text request.
Same routes as the general model's server: POST /v1/audio/speech, /v1/audio/transcriptions, /v1/images/generations,
/v1/images/edits, /v1/videos; GET and DELETE /v1/videos/<id>[/content]; GET /health (``gen``).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pli.server import access_log
from pli.gen import config as gen_config
from pli.gen import distant, guard, routes
from pli import compat_keys

GB = 1024**3


class General:
    """The general model, seen from the service: its address, its memory calls, its loading through llama-swap."""

    def __init__(self, c: dict[str, Any]) -> None:
        self.c = c
        self.set_asides = 0
        self._de_cote = False

    def url(self) -> str | None:
        return distant.address(self.c["general_json"])

    def ready(self) -> bool:
        url = self.url()
        if not url:
            return False
        try:
            code, _, d = distant.call(url, "GET", "/health", delay_s=2.0)
            return code == 200 and not json.loads(d).get("warming")
        except (OSError, ValueError):
            return False

    def generation_hold(self) -> int:
        """PLI 5.8.2: 1 if the general model holds a request for a generation to give memory back (its /health), else 0."""

        url = self.url()
        if not url:
            return 0
        try:
            code, _, d = distant.call(url, "GET", "/health", delay_s=2.0)
            return int(json.loads(d).get("generation_hold") or 0) if code == 200 else 0
        except (OSError, ValueError, TypeError):
            return 0

    def _memory(self, action: str, body: dict[str, Any], delay_s: float = 90.0) -> Any:
        url = self.url()
        if not url:
            return None
        h = {"Content-Type": "application/json", "X-PLI-Token": distant.token(self.c["token_file"])}
        try:
            code, _, d = distant.call(url, "POST", f"/v1/pli/general/{action}", json.dumps(body).encode(), h, delay_s)
        except OSError as exc:
            print(f"[gen] general model unreachable ({action}): {exc}", flush=True)
            return None
        if code != 200:
            print(f"[gen] general model refused {action}: {code} {d[:200]!r}", flush=True)
            return None
        return json.loads(d).get("result")

    # callbacks of the supervisor
    def release(self, nbytes: int) -> int:
        return int(self._memory("release", {"nbytes": int(nbytes)}) or 0)

    def cap(self, required: int | None = None, free: int | None = None, family: str | None = None) -> bool:
        body = {} if required is None or free is None else {"required": int(required), "free": int(free),
                                                           "family": family or ""}
        return bool(self._memory("cap", body))

    def parallel(self, n: int | None) -> None:
        self._memory("parallel", {"n": n}, delay_s=10.0)

    def give_back(self) -> None:
        self._memory("give_back", {}, delay_s=10.0)
        if self._de_cote:
            self._restore()

    def set_aside(self, nbytes: int) -> int:
        """Unloads the general model through llama-swap; bytes given back (estimate: its footprint), 0 if not done."""

        ls = self.c["llama_swap"]
        if not ls.get("model") or not ls.get("key_file"):
            return 0
        url = self.url()
        if url is None:
            return 0
        fingerprint = 0
        try:
            code, _, d = distant.call(url, "GET", "/health", delay_s=2.0)
            fingerprint = int((json.loads(d).get("memory") or {}).get("footprint") or 0) if code == 200 else 0
        except (OSError, ValueError):
            pass
        distant.write_json(self.c["de_cote"], {"pid": os.getpid(), "since": time.time(), "nbytes": int(nbytes)})
        self._de_cote = True
        try:
            code, _, d = distant.call(ls["url"], "POST", f"/api/models/unload/{ls['model']}", b"",
                                       {"Authorization": "Bearer " + distant.token(ls["key_file"])}, delay_s=200.0)
        except OSError as exc:
            print(f"[gen] general model not unloaded: {exc}", flush=True)
            self._restore()
            return 0
        if code >= 300:
            print(f"[gen] general model not unloaded: llama-swap {code} {d[:200]!r}", flush=True)
            self._restore()
            return 0
        start = time.monotonic()
        while self.url() is not None and time.monotonic() - start < self.c["return_wait_s"]:
            time.sleep(0.5)
        if self.url() is not None:
            print("[gen] general model still running after its unload", flush=True)
            self._restore()
            return 0
        self.set_asides += 1
        print(f"[gen] general model set aside ({fingerprint / GB:.1f} GB) in {time.monotonic() - start:.0f} s", flush=True)
        return max(fingerprint, int(nbytes))

    def _restore(self) -> None:
        self._de_cote = False
        try:
            os.unlink(self.c["de_cote"])
        except FileNotFoundError:
            pass
        ls = self.c["llama_swap"]
        if not ls.get("model") or not ls.get("key_file"):
            return

        def load() -> None:                       # loads it back now, so that the next text request finds it ready
            try:
                distant.call(ls["url"], "GET", f"/upstream/{ls['model']}/health", b"",
                              {"Authorization": "Bearer " + distant.token(ls["key_file"])}, delay_s=600.0)
                print("[gen] general model loaded again", flush=True)
            except OSError as exc:
                print(f"[gen] general model not loaded again: {exc}", flush=True)

        threading.Thread(target=load, name="pli-gen-remettre", daemon=True).start()

    # the guard's second opinion, asked of the general model when it is loaded (never loads it)
    def second_opinion(self, text: str) -> bool:
        if not self.ready():
            return False
        body = json.dumps({"messages": [{"role": "user", "content": guard.SECOND_OPINION_QUESTION + text[:guard.MAX_SECOND_OPINION_TEXT]}],
                            "max_tokens": 4, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        code, _, d = distant.call(self.url(), "POST", "/v1/chat/completions", body.encode(),
                                   {"Content-Type": "application/json"}, delay_s=guard.second_opinion_delay())
        if code != 200:
            raise RuntimeError(f"second opinion: {code}")
        message = (json.loads(d).get("choices") or [{}])[0].get("message") or {}
        return guard._yes({"content": message.get("content") or ""})


class App:
    """What routes.servir reads of an app: the guard, and whether the general model is loaded."""

    def __init__(self, general: General) -> None:
        self.general = general
        self.guard = guard.Guard.from_env()
        if self.guard.llm:
            self.guard.second_opinion = general.second_opinion

    def general_loaded(self) -> bool:
        return self.general.url() is not None


def make_server(port: int, sup: Any, app: App, host: str = "127.0.0.1", relay: Any = None) -> ThreadingHTTPServer:
    """The generation routes. With ``relais`` (gen/parent.py, ``pli serve --supervise``) every other route is relayed
    to the general model through it, and /health is its own."""

    before = getattr(relay, "before", None)       # PLI 6 (--multi, gen/multi.py): routes of its own, before every other

    class Manager(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if access_log.wanted(self.address_string(), args):      # PLI 7.6: local probes are not written
                print(f"[gen] {self.address_string()} {format % args}", flush=True)

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(compat_keys.out(payload)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self) -> str:
            r = self.path.split("?", 1)[0].rstrip("/")
            return r if r.startswith("/v1/") or r == "/health" else "/v1" + r

        def _page(self, method: str) -> bool:
            """PLI 6: the settings page of the parent (webui/parent_ui.py), with its own password; True if answered."""

            ui = getattr(app, "webui", None)
            path = self.path.split("?", 1)[0].rstrip("/")
            if ui is not None and path == "" and method == "GET":
                from pli.webui import addresses
                addresses.redirect_to_page(self)
                return True
            if ui is None or not (path == "/ui" or path.startswith("/ui/")):
                return False
            (ui.get if method == "GET" else ui.post)(self, path)
            return True

        def do_GET(self) -> None:
            if self._page("GET"):
                return
            if relay is not None and self.path.split("?", 1)[0] == "/ui/api/supervise":
                return relay.supervision(self)            # the web page's view of the general model (gen/parent.py)
            if before is not None and before(self, "GET"):
                return
            route = self._route()
            if route in ("/health", "/v1/health"):
                if relay is not None:
                    code, loaded = relay.health()
                    return self._send_json(loaded, code)
                return self._send_json({"status": "ok", "gen": sup.general_state(),
                                        "general": {"charge": app.general_loaded(), "set_aside": app.general._de_cote,
                                                    "set_asides": app.general.set_asides}})
            family = routes.read_family(route)
            if family is None:
                if relay is not None:
                    return relay.serve(self, "GET")
                return self._send_json({"error": {"message": f"unknown path {self.path}"}}, 404)
            routes.serve(self, sup, family, app=app, method="GET")

        def do_DELETE(self) -> None:
            if before is not None and before(self, "DELETE"):
                return
            family = routes.read_family(self._route())
            if family is None:
                if relay is not None:
                    return relay.serve(self, "DELETE")
                return self._send_json({"error": {"message": f"unknown path {self.path}"}}, 404)
            routes.serve(self, sup, family, app=app, method="DELETE")

        def do_POST(self) -> None:
            if self._page("POST"):
                return
            if before is not None and before(self, "POST"):
                return
            family = routes.family_of(self._route())
            if family is None:
                if relay is not None:
                    return relay.serve(self, "POST")
                return self._send_json({"error": {"message": f"unknown path {self.path}"}}, 404)
            routes.serve(self, sup, family, app=app)

    classe: Any = Manager
    if getattr(app, "auth", None) is not None or getattr(app, "host_guard", None) is not None:
        from pli.server import auth_http                 # API keys and the Host guard, as the general model's server does
        classe = auth_http.handler(Manager, app)
    server = ThreadingHTTPServer((host, port), classe)
    server.daemon_threads = True
    return server


def main() -> None:
    p = argparse.ArgumentParser(description="PLI generation service (voice, image, video), apart from the general model")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    a = p.parse_args()
    path = os.environ.get("PLI_GEN_CONFIG", "")
    with open(path, encoding="utf-8") as f:
        c = distant.config_service(compat_keys.english(json.load(f), path), path)
    if c is None:
        raise SystemExit("PLI_GEN_CONFIG has no « service » key: the supervisor runs inside the general model's server")
    distant.create_token(c["token_file"])
    general = General(c)
    sup = gen_config.supervisor_from_env(flag=c["flag"], release=general.release, give_back=general.give_back,
                                            cap=general.cap, parallel=general.parallel,
                                            set_aside=general.set_aside)
    sup.generation_hold = general.generation_hold
    if os.path.exists(c["de_cote"]):                 # left by a previous service: the general model may come back
        general._restore()
    app = App(general)
    server = make_server(a.port, sup, app, a.host)
    distant.write_json(c["service_json"], {"url": f"http://{a.host}:{a.port}", "pid": os.getpid()})
    print(f"[gen] service listening on {a.host}:{a.port} (families: {', '.join(sup.families)})", flush=True)

    def end(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGINT, end)
    try:
        server.serve_forever()
    finally:
        try:
            if (distant.read_json(c["service_json"]) or {}).get("pid") == os.getpid():
                os.unlink(c["service_json"])
        except OSError:
            pass
        if general._de_cote:
            general._restore()
        sup.stop()
        server.server_close()


if __name__ == "__main__":
    main()
