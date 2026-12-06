"""``pli web``: the settings page alone, with no model loaded (docs/web-ui.md, section Page alone).

Serves ``/ui`` and a small ``/health`` from the same ``WebUI`` as ``pli serve --web``, on an app that holds no model and
imports no MLX. The person chooses a model from the memory of the machine and confirms; the process then stops its server
and replaces itself with ``pli serve MODEL --web --config FILE --host H --port P`` (``relance.executer``), so a service
manager keeps watching the same process. No API route (``/v1``) exists here: nothing can be asked of a model.
"""

from __future__ import annotations

import json
import os
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

from pli import webui
from pli.webui import file


class AppWithoutModel(SimpleNamespace):
    """What the page reads of an app, with nothing loaded."""

    def __init__(self) -> None:
        super().__init__(no_model=True, served_name=None, model_ids=[], checkpoint=None, warming=False,
                         context_window=None, max_batch_size=None, scheduler=None, auth=None, gen=None,
                         default_sampling=None, default_max_tokens=None, cache_reporters=[], webui=None,
                         prompt_memory=None, relancer=None, arret_demande=None)


def make_server(host: str, port: int, app: Any) -> ThreadingHTTPServer:
    class Manager(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:       # nothing about the requests is written
            pass

        def _json(self, loaded: dict[str, Any], status: int = 200, extra: dict[str, str] | None = None) -> None:
            body = json.dumps(loaded).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0].rstrip("/")
            if route == "":
                return self._json({}, 302, {"Location": "/ui"})
            if route == "/health":
                return self._json({"status": "ok", "model": None, "web_only": True})
            if route == "/ui" or route.startswith("/ui/"):
                return app.webui.get(self, route)
            self._json({"error": {"message": "no model is loaded: this is the page alone (pli web)", "type": "no_model"}}, 404)

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0].rstrip("/")
            if route.startswith("/ui/"):
                return app.webui.post(self, route)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if 0 < n <= 1 << 20:
                    self.rfile.read(n)
            except (ValueError, OSError):
                pass
            self.close_connection = True
            self._json({"error": {"message": "no model is loaded: this is the page alone (pli web)", "type": "no_model"}}, 404)

        do_PUT = do_DELETE = do_POST

    server = ThreadingHTTPServer((host, port), Manager)
    server.daemon_threads = True
    return server


def run(args: Any, environ: Any = os.environ) -> int:
    argv = ["--web"]
    if getattr(args, "config", None):
        argv += ["--config", args.config]
    argv = webui.prepare_launch(argv, environ)
    path = webui.file_path(argv, environ)
    try:
        keys = file.load(path)["keys"]
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"the settings file {path} cannot be read ({type(exc).__name__})") from None
    host = args.host or keys.get("reseau.host") or "127.0.0.1"
    port = int(args.port if args.port is not None else keys.get("reseau.port") or 8080)
    ns = SimpleNamespace(host=host, port=port, web=True, web_token_file=getattr(args, "web_token_file", None),
                         settings_file=str(path), line_dests=set(), model=None, api_key=[])
    app = AppWithoutModel()
    from pli.webui.server import WebUI

    app.webui = WebUI(app, ns, None, settings_file=path, token_file=ns.web_token_file, with_page=True)
    app.webui.apply_at_startup()
    server = make_server(host, port, app)
    app.stop_requested = lambda: threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: app.stop_requested())
    print(f"[pli] web page alone (no model loaded) at http://{host}:{server.server_address[1]}/ui", flush=True)
    from pli.webui import addresses
    addresses.announce(host, server.server_address[1])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    webui.restart_if_requested(app)
    return 0


def password(args: Any, demander: Any = None, output: Any = print) -> int:
    """``pli web-password [--config FILE]``: the admin password of the page, asked twice at the terminal, hidden, kept
    as a PBKDF2 hash in ``[ui] token_hash`` of the settings file (after a backup). A running PLI takes it at its next
    page request and ends the sessions. Nothing is printed of the password."""

    import sys

    from pli.webui import token

    argv = ["--config", args.config] if getattr(args, "config", None) else []
    path = webui.file_path(argv)
    if demander is None and not sys.stdin.isatty():
        output("pli web-password: run it at a terminal (the password is asked, hidden)")
        return 2
    state_file = file.load(path) if path.is_file() else file.empty()
    already = bool(state_file["ui"].get("token_hash"))
    if already:
        output(f"[pli] {path} already has an admin password: the new one replaces it")
    word = webui.prompt_password(demander, output)
    if not word:
        output("[pli] nothing changed")
        return 1
    state_file["ui"]["token_hash"] = token.hacher(word)
    copy = file.write(path, state_file, "token")
    output(f"[pli] admin password {'changed' if already else 'set'} in {path}" + (f" (backup {copy})" if copy else ""))
    return 0
