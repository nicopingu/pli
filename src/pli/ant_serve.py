"""pli ant-serve (PLI 7.6, Nicolas 28/11/2026: "pli ant ... un sous-traitant à la demande pour pli (sur c3po)", first node
luke): the gateway that runs on the ant.

Always on, it holds no model: a few MB of Python on a TLS port (PLI's own certificate, pli pair). A request with a paired
key starts the model (``pli serve`` on a local port, as multi.py starts an external model) and is relayed; the model
stops after ``--inactif`` seconds without a request, so the ant's own use (luke: browser, mail, Spotify) keeps its
memory the rest of the time. Routes: ``/health`` (the gateway; ``model`` says whether the model runs), ``/ui/api/pair``
(the PIN pairing, pli pair), everything else to the model.

    pli ant-serve MODEL_DIR --name NAME --port 8443 --api-key-file ~/.config/pli/ant.keys [--inactif 300] [--serve "ARGS"]
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pli.gen import external
from pli.server.request_body import read_body


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def model_config(directory: str, name: str, idle_s: float, plus: list[str], state: str) -> dict[str, Any]:
    port = _free_port()
    argv = [sys.executable, "-m", "pli", "serve", directory, "--name", name, "--host", "127.0.0.1", "--port", str(port),
            "--snapshot-dir", "none", "--no-update-check", *plus]
    import pli
    root = os.path.dirname(os.path.dirname(os.path.abspath(pli.__file__)))   # the child env is filtered: say where pli is
    return {"name": name, "port": port, "argv": argv, "health": "/health",
            "env": {"PLI_NO_UPDATE_CHECK": "1", "PYTHONPATH": root},
            "log": os.path.join(state, f"{name}.log"), "directory": None, "ready_wait_s": 300.0, "stop_s": 20.0,
            "interval_s": 0.5, "failure_pause_s": 2.0, "max_failures": 3, "pid_file": os.path.join(state, f"{name}.pid"),
            "memory_gb": 0.0, "idle_stop_s": float(idle_s)}


def make_server(a: argparse.Namespace) -> ThreadingHTTPServer:
    from pli import pairing
    from pli.gen import multi
    from pli.server.authentication import KeyStore

    state = os.path.expanduser(a.state)
    os.makedirs(state, exist_ok=True)
    ext = external.External(model_config(os.path.expanduser(a.model), a.name, a.idle, a.serve_args, state))
    relay = multi.ExternalRelay(ext, 300.0, None)
    file = os.path.expanduser(a.api_key_file)
    if not os.path.exists(file) or not open(file).read().strip():   # a first key of its own: the file is never empty
        import secrets
        with open(file, "a", encoding="utf-8") as f:
            f.write(f"ant-local: {secrets.token_urlsafe(32)}\n")
    os.chmod(file, 0o600)
    keys = KeyStore(key_file=file)

    class Gateway(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass                                              # nothing about the requests is written on the ant

        def _json(self, code: int, d: dict[str, Any]) -> None:
            b = json.dumps(d).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _serve(self, method: str) -> None:
            route = self.path.split("?", 1)[0]
            if method == "POST" and route == "/ui/api/pair":
                try:
                    d = json.loads(read_body(self, limit=65536) or b"{}")
                    r = pairing.pair(d.get("pin", ""), d.get("name", ""), file, d.get("certificate"))
                    keys.request_reload()                     # the new key is good at once
                    self._json(200, r)
                except PermissionError as exc:
                    self._json(403, {"error": str(exc)})
                except (ValueError, TypeError) as exc:
                    self._json(400, {"error": str(exc)})
                return
            if keys.match(self.headers) is None:
                self.close_connection = True
                return self._json(401, {"error": {"message": "unauthorized: invalid or missing API key",
                                                  "type": "authentication_error"}})
            if method == "GET" and route == "/health":
                return self._json(200, {"status": "ok", "ant": a.name, "model": ext.state})
            relay.serve(self, method)

        def do_GET(self) -> None:
            self._serve("GET")

        def do_POST(self) -> None:
            self._serve("POST")

    s = ThreadingHTTPServer((a.host, a.port), Gateway)
    s.socket = pairing.tls_context().wrap_socket(s.socket, server_side=True)
    s.external = ext
    return s


def command(a: argparse.Namespace) -> int:
    from pli import pairing
    s = make_server(a)
    os.environ["PLI_TLS_PORT"] = str(a.port)                   # what appairer tells the client
    print(f"[pli] ant {a.name} on https://{a.host}:{a.port} (certificate "
          f"{pairing.fingerprint(pairing.certificate()[0].read_text())}); model started on demand, stopped after "
          f"{a.idle:.0f} s idle", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        s.external.stop(final=True)
    return 0


def register(commands) -> None:
    p = commands.add_parser("ant-serve", help="pli ant: serve a model on demand to the PLI of another computer (TLS, paired keys)")
    p.add_argument("model", help="model folder (MLX)")
    p.add_argument("--name", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--api-key-file", required=True, help="the keys pairing writes (mode 600)")
    p.add_argument("--idle", "--inactif", dest='idle', type=float, default=300.0, help="seconds without a request before the model stops")
    p.add_argument("--state", "--etat", dest='state', default="~/.config/pli/ant", help="folder of the model's log and pid file")
    p.add_argument("--serve", default="", help='arguments for pli serve, one string ("--temperature 0.2 --parallel 2")')
    p.set_defaults(func=lambda a: command(_with_serve(a)))


def _with_serve(a: argparse.Namespace) -> argparse.Namespace:
    import shlex
    a.serve_args = shlex.split(a.serve or "")
    return a
