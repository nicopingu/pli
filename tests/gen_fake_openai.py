"""A minimal fake OpenAI server for the tests of ``pli serve --multi`` (gen/multi.py, gen/external.py): no engine, no model.

    python tests/gen_fake_openai.py --port N --journal FILE [--attente S] [--sortie CODE]

Stands for the router model (mlx_lm.server): GET /health ({"status": "ok"}, as mlx_lm.server answers), GET /v1/models,
any other GET is a 404 (no /slots, as mlx_lm.server); POST /v1/chat/completions and /v1/completions answer the body they
received (``recu``) with the process id (``pid``); ``stream`` true: an SSE stream of ``chunks`` pieces every ``pause``
seconds; ``mourir`` true: the process dies after reading the request, before any byte of answer. Every request is noted
in the journal, one JSON line each; so are the start (``demarrage``) and the stop on SIGTERM (``arret``).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--journal", dest='log', required=True)
    p.add_argument("--attente", dest='waiting', type=float, default=0.0)
    p.add_argument("--sortie", dest='output', type=int, default=None)
    a, _ = p.parse_known_args()
    lock = threading.Lock()

    def noter(**d) -> None:
        with lock, open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), **d}) + "\n")

    if a.output is not None:
        sys.exit(a.output)
    time.sleep(a.waiting)
    noter(event="demarrage", env=sorted(k for k in os.environ if k.startswith(("PLI_", "MLX_"))))

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _json(self, code: int, d: dict) -> None:
            b = json.dumps(d).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            noter(event="get", path=self.path)
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._json(200, {"data": [{"id": "default_model"}]})
            self._json(404, {"error": "Not Found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            body = json.loads(raw or b"{}")
            noter(event="requete", path=self.path, etiquette=body.get("etiquette"), model=body.get("model"),
                  key=self.headers.get("Authorization"), nbytes=len(raw))
            if body.get("mourir"):
                os._exit(1)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for i in range(int(body.get("chunks", 3))):
                        self.wfile.write(f"data: {json.dumps({'i': i, 'pid': os.getpid(), 'etiquette': body.get('etiquette')})}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(float(body.get("pause", 0.05)))
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    noter(event="coupure", etiquette=body.get("etiquette"))
                return
            self._json(200, {"etiquette": body.get("etiquette"), "pid": os.getpid(), "model": body.get("model"), "recu": body})

    server = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    server.daemon_threads = True

    def halt(signum, frame) -> None:
        noter(event="arret")
        os._exit(0)

    signal.signal(signal.SIGTERM, halt)
    server.serve_forever()


if __name__ == "__main__":
    main()
