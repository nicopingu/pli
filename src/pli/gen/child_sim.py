"""Simulated generation child process, for supervisor tests: no model, only fake responses.

    python -m pli.gen.child_sim --port N [--etapes K] [--duree-etape S] [--planter-apres N] [--memoire-mo M]
                                  [--chargement S] [--sans-activite]

Routes : GET /sante ; POST /v1/audio/speech, /v1/audio/transcriptions, /v1/images/generations, /v1/images/edits.
GET /activite (PLI 5.8.2): the state, the task, the model and the step, like the real children (the first request
"loads" the model for --chargement seconds; --sans-activite: no such route, like an older child).
For images, K steps; before each step the child waits as long as the PLI_GEN_DRAPEAU file exists
(the general model is working: preemption between two steps).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pli.gen.activity import Activity

MAX_WAIT_S = 600.0     # a flag never removed does not block a child forever
WAIT_STEP_S = 0.02


def make_server(port: int, *, steps: int = 1, step_duration: float = 0.0, crash_after: int = 0,
                  memory_mb: int = 0, loading: float = 0.0, without_activity: bool = False,
                  soft_mb: int = 0) -> ThreadingHTTPServer:
    flag = os.environ.get("PLI_GEN_DRAPEAU", "")
    activity = Activity("simule")
    models = {"audio": "simule-audio", "image": "simule-image"}
    loaded = {"audio": False, "image": False}
    lock = threading.Lock()
    counter = [0]
    fixed = memory_mb * 1024 * 1024               # PLI 7: what /memoire declares
    soft = [soft_mb * 1024 * 1024]            # PLI 7: the flexible part /reduire gives back (simulated)
    # bytes actually touched, so that the simulated memory is resident
    tampon = bytearray(memory_mb * 1024 * 1024)
    for i in range(0, len(tampon), 4096):
        tampon[i] = 1

    def wait_flag() -> int:
        """Number of waits spent waiting behind the flag (0 if the path is free)."""

        if not flag:
            return 0
        start = time.monotonic()
        waits = 0
        while os.path.exists(flag) and time.monotonic() - start < MAX_WAIT_S:
            waits += 1
            time.sleep(WAIT_STEP_S)
        return waits

    class Manager(BaseHTTPRequestHandler):
        def log_message(self, format, *args):      # silencieux
            pass

        def _send(self, code: int, body: bytes, type_: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", type_)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        @contextmanager
        def _tracking(self, req, family: str, task: str):
            """The activity of a request: the first one of a family loads the model for --chargement seconds."""

            activity.family = family
            with activity.follow(req, task, real_model=models[family]) as act:
                if not loaded[family]:
                    activity.state("chargement", {"name": "poids", "done": 0, "total": None})
                    time.sleep(loading)
                    loaded[family] = True
                activity.state("calcule")
                yield act

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] in ("/memory", "/memoire"):
                self._send(200, json.dumps({"fixed_bytes": fixed, "soft_bytes": soft[0]}).encode(), "application/json")
                return
            if self.path.split("?", 1)[0] in ("/health", "/sante"):
                self._send(200, b'{"ok": true}', "application/json")
            elif self.path.split("?", 1)[0] == "/activite" and not without_activity:
                self._send(200, json.dumps(activity.view()).encode(), "application/json")
            else:
                self._send(404, b'{"error": {"message": "inconnu"}}', "application/json")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            path = self.path.split("?", 1)[0].rstrip("/")
            req = self.headers.get("X-PLI-Req")
            if path == "/reduire":                 # PLI 7: gives back its flexible part
                donne, soft[0] = soft[0], 0
                self._send(200, json.dumps({"released_bytes": donne, "fixed_bytes": fixed, "soft_bytes": 0}).encode(),
                              "application/json")
                return
            if path == "/v1/audio/speech":
                with self._tracking(req, "audio", "synthese") as act:
                    body = b"RIFF" + bytes(64)
                    act.end("ok", nbytes=len(body))
                self._send(200, body, "audio/wav")
            elif path == "/v1/audio/transcriptions":
                with self._tracking(req, "audio", "transcription") as act:
                    act.end("ok", nbytes=len("simulated text"))
                self._send(200, json.dumps({"text": "simulated text"}).encode(), "application/json")
            elif path in ("/v1/images/generations", "/v1/images/edits"):
                waits = 0
                with self._tracking(req, "image", "retouche" if path.endswith("edits") else "image") as act:
                    for i in range(max(1, steps)):
                        waits += wait_flag()
                        time.sleep(step_duration)
                        activity.step("diffusion", i + 1, max(1, steps))
                    act.end("ok", nbytes=len(b"image-simulee"))
                loaded = {"created": int(time.time()),
                          "data": [{"b64_json": base64.b64encode(b"image-simulee").decode()}],
                          "simulated": {"steps": max(1, steps), "waits": waits}}
                self._send(200, json.dumps(loaded).encode(), "application/json")
            else:
                self._send(404, b'{"error": {"message": "inconnu"}}', "application/json")
                return
            with lock:
                counter[0] += 1
                finished = crash_after > 0 and counter[0] >= crash_after
            if finished:
                os._exit(3)       # brutal crash after the N-th response

    server = ThreadingHTTPServer(("127.0.0.1", port), Manager)
    server.tampon = tampon       # type: ignore[attr-defined]
    return server


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--steps", "--etapes", dest='steps', type=int, default=1)
    p.add_argument("--step-duration", "--duree-etape", dest='step_duration', type=float, default=0.0)
    p.add_argument("--crash-after", "--planter-apres", dest='crash_after', type=int, default=0)
    p.add_argument("--memory-mb", "--memoire-mo", dest='memory_mb', type=int, default=0)
    p.add_argument("--loading", "--chargement", dest='loading', type=float, default=0.0)
    p.add_argument("--no-activity", "--sans-activite", dest='without_activity', action="store_true")
    p.add_argument("--soft-mb", "--souple-mo", type=int, default=0, dest='soft_mb')
    a, _ = p.parse_known_args()          # --catalogue, --voix: accepted and ignored (supervisor tests)
    make_server(a.port, steps=a.steps, step_duration=a.step_duration, crash_after=a.crash_after,
                  memory_mb=a.memory_mb, loading=a.loading,
                  without_activity=a.without_activity, soft_mb=a.soft_mb).serve_forever()


if __name__ == "__main__":
    main()
