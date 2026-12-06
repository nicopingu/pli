"""A fake general model for the tests of ``pli serve --supervise`` (gen/parent.py): a small HTTP server, no engine.

    python tests/gen_fake_general.py --port N --journal FILE [--attente S] [--sortie CODE]

GET /health, POST /v1/chat/completions and /v1/messages (``stream`` true: an SSE stream of ``chunks`` pieces, one every
``pause`` seconds, closed at the end like the real server; ``lent`` S: waits before answering), POST
/v1/pli/general/<action> (answers 0). Every request is noted in the journal, one JSON line each, in arrival order; so
are the start (``demarrage``), the stop on SIGTERM (``arret``) and a client that left a stream (``coupure``).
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
    p.add_argument("--attente", dest='waiting', type=float, default=0.0)       # seconds before listening (loading)
    p.add_argument("--sortie", dest='output', type=int, default=None)         # exit at once with this code (a model that does not start)
    a, _ = p.parse_known_args()
    lock = threading.Lock()

    def noter(**d) -> None:
        with lock, open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), **d}) + "\n")

    if a.output is not None:
        sys.exit(a.output)
    time.sleep(a.waiting)
    noter(event="demarrage")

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
            if self.path == "/v1/mourir-une-fois":        # dies the first time only (a marker file beside the journal)
                marque = a.log + ".marque"
                if not os.path.exists(marque):
                    open(marque, "w").close()
                    os._exit(1)
            if self.path == "/health":
                return self._json(200, {"status": "ok", "model": "faux", "warming": False,
                                        "memory": {"footprint": 30 * 2**30}})
            self._json(200, {"data": [{"id": "faux"}]})

        def _openai(self, body: dict) -> None:
            outils = bool(body.get("tools"))
            call = {"index": 0, "id": "call_0", "type": "function",
                     "function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo"})}}
            use = {"prompt_tokens": 5, "completion_tokens": 2}
            noter(event="openai", recu=body)
            if not body.get("stream"):
                m = {"role": "assistant", "content": "" if outils else "bonjour"}
                if outils:
                    m["tool_calls"] = [call]
                return self._json(200, {"choices": [{"message": m, "finish_reason": "tool_calls" if outils else "stop"}],
                                        "usage": use})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            chunks = [{"choices": [{"delta": {"role": "assistant"}}], "prompt_progress": {"processed": 0}}]
            if outils:
                a = json.dumps({"city": "Tokyo"})
                chunks += [{"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "get_weather", "arguments": a[:6]}}]}}]},
                             {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": a[6:]}}]}, "finish_reason": "tool_calls"}]}]
            else:
                chunks += [{"choices": [{"delta": {"content": "bon"}}]}, {"choices": [{"delta": {"content": "jour"}, "finish_reason": "stop"}]}]
            chunks.append({"choices": [], "usage": use})
            for m in chunks:
                self.wfile.write(f"data: {json.dumps(m)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            if self.path.startswith("/v1/pli/general/ui-"):     # PLI 6: the parent's web page asks the child
                noter(event="ui", path=self.path, token=self.headers.get("X-PLI-Token") or self.headers.get("X-PLI-Jeton"))
                return self._json(200, {"ok": True, "effective": {"sampling": {"temperature": 0.3}, "max_tokens": 77,
                                                                  "level1_max": 2},
                                        "caches": [{"name": "faux"}], "context_window": 4096,
                                        "history": [{"t": 1.0, "origin": "hermes", "extrait": "mots de la personne"}]})
            if self.path.startswith("/v1/pli/general/"):
                return self._json(200, {"result": 0})
            body = json.loads(raw or b"{}")
            noter(event="requete", path=self.path, etiquette=body.get("etiquette"),
                  level=self.headers.get("X-PLI-Priority") or self.headers.get("X-PLI-Priorite"), key=self.headers.get("Authorization"),
                  nbytes=len(raw))
            if self.headers.get("X-PLI-Source") == "ollama":   # PLI 6: OpenAI shapes, for the Ollama routes' tests
                return self._openai(body)
            if body.get("mourir"):                       # dies after the whole request, before any byte of answer
                os._exit(1)
            if body.get("lent"):
                time.sleep(float(body["lent"]))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for i in range(int(body.get("chunks", 3))):
                        self.wfile.write(f"data: {json.dumps({'i': i, 'etiquette': body.get('etiquette')})}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(float(body.get("pause", 0.05)))
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    noter(event="coupure", etiquette=body.get("etiquette"))
                return
            self._json(200, {"etiquette": body.get("etiquette"), "pid": os.getpid(), "echo": body.get("echo", ""), "recu": body})

    server = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    server.daemon_threads = True

    def halt(signum, frame) -> None:
        noter(event="arret")
        os._exit(0)

    signal.signal(signal.SIGTERM, halt)
    server.serve_forever()


if __name__ == "__main__":
    main()
