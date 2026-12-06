"""PLI 5.8: the general model as a child process of ``pli serve --supervise`` (gen/parent.py).

The parent keeps the public address, the generation supervisor and the gate (gen/gate.py). The general model is a
plain ``pli serve`` on an internal port, started and stopped here:

- ``mettre_de_cote()``: the gate closes, the requests in progress end (``attente_requetes_s``), the child gets one
  SIGTERM (it saves its conversations, exactly as under llama-swap) and is waited for; the operating system gives back
  all its memory. False if requests were still running at the end of the delay: nothing was stopped.
- ``reprendre()``: the child starts again (the startup cache makes it quick) and the gate opens when its /health
  answers and it is no longer warming. Called once no generation needs the memory any more.
- a child that dies by itself is started again; after ``echecs_max`` failed starts in a row the parent stops.

The child's address is written in ``general.json`` (``distant.adresse`` reads it) only while it can answer. Nothing
here imports the engine, and the child's environment is the parent's, with no PLI_* added: a PLI_* variable would
change the key of the saved conversations.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
from typing import Any, Callable

from pli.gen import distant, gate


class Child:
    def __init__(self, c: dict[str, Any], argv: list[str], gate_: gate.Gate, env: dict[str, str] | None = None,
                 fatal: Callable[[str], None] | None = None) -> None:
        self.c = c
        self.e = c["child"]
        self.port = int(self.e["port"])
        self.argv = list(argv)
        self.env = env
        self.gate = gate_
        self.fatal = fatal or (lambda pattern: None)
        self.proc: subprocess.Popen | None = None
        self.failures = 0
        self._epoch = 0                     # each start or stop of the child changes it: older waits give up
        self._lock = threading.RLock()
        self._end = threading.Event()
        self._standby: threading.Thread | None = None

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # reading ----------------------------------------------------------------------------------------------------

    def ready(self) -> bool:
        try:
            code, _, d = distant.call(self.url(), "GET", "/health", delay_s=2.0)
            return code == 200 and not json.loads(d).get("warming")
        except (OSError, ValueError):
            return False

    def pid(self) -> int | None:
        p = self.proc
        return p.pid if p is not None and p.poll() is None else None

    # life -------------------------------------------------------------------------------------------------------

    def clean_orphan(self) -> None:
        """A child left by a parent that was killed: the file names it. One SIGTERM, then the same wait."""

        d = distant.read_json(self.c["general_json"])
        if not d:
            return
        pid = d.get("pid")
        if pid and pid != os.getpid() and distant.alive(pid) and not self._is_my_child(pid):
            print(f"[gen] pid {pid} of general.json is not the general model (pid reused): not touched", flush=True)
        elif pid and pid != os.getpid() and distant.alive(pid):
            print(f"[gen] general model left by a previous parent (pid {pid}): stopped", flush=True)
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass
            end = time.monotonic() + float(self.e["stop_s"])
            while distant.alive(pid) and time.monotonic() < end:
                time.sleep(0.2)
            if distant.alive(pid):
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except OSError:
                    pass
        self._erase_address()

    def _is_my_child(self, pid: Any) -> bool:
        """True if the process is a ``pli serve`` on our port (ps: macOS has no /proc), not one that took its pid since."""

        try:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(int(pid))], capture_output=True, text=True,
                                 timeout=5.0).stdout.split()
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return "pli" in cmd and any(cmd[i:i + 2] == ["--port", str(self.port)] for i in range(len(cmd) - 1))

    def start(self) -> None:
        """First start (the gate is in ``demarrage``), then the watch over the child."""

        with self._lock:
            self._epoch += 1
            epoch = self._epoch
            self.gate.changer(gate.STARTING)
        threading.Thread(target=self._cycle, args=(epoch,), name="pli-enfant-demarrage", daemon=True).start()
        self._standby = threading.Thread(target=self._watch, name="pli-enfant-veille", daemon=True)
        self._standby.start()

    def set_aside(self) -> bool:
        """Stops the general model for a generation. True: it is stopped (or was); False: requests were still running."""

        with self._lock:
            state = self.gate.state
            if state == gate.DE_COTE:
                return True
            if state in (gate.STARTING, gate.RESUME):    # still loading: that load is given up
                self._epoch += 1
                self._stop_proc()
                self._erase_address()
                self.gate.changer(gate.DE_COTE)
                self.gate.set_asides += 1
                return True
            if not self.gate.close(gate.DE_COTE, float(self.e["requests_wait_s"])):
                print("[gen] general model not set aside: requests still running", flush=True)
                return False
            self._epoch += 1
            self._erase_address()
            self._stop_proc()
            return True

    def resume(self) -> None:
        """Starts the general model again (in the background); the gate opens when it answers."""

        with self._lock:
            if self.gate.state != gate.DE_COTE:
                return
            self._epoch += 1
            epoch = self._epoch
            self.failures = 0
            self.gate.changer(gate.RESUME)
        # PLI 0.7.83: who brought it back, in the log (05/12/2026: after a manual /unload the general model came back
        # 4 s later with no request and no wake-up noted; the two callers above this one tell which path did it)
        import sys
        f = sys._getframe(1)
        callers = " < ".join(x.f_code.co_name for x in (f, f.f_back) if x is not None)
        print(f"[gen] general model resumes (asked by {callers})", flush=True)
        threading.Thread(target=self._cycle, args=(epoch,), name="pli-enfant-reprise", daemon=True).start()

    def stop(self) -> None:
        """Parent shutdown: the child stops too, the gate stays closed."""

        self._end.set()
        with self._lock:
            self._epoch += 1
            self._erase_address()
            self._stop_proc()
            self.gate.changer(gate.DE_COTE)

    # internals --------------------------------------------------------------------------------------------------

    def _erase_address(self) -> None:
        try:
            os.unlink(self.c["general_json"])
        except FileNotFoundError:
            pass

    def _port_pris(self) -> bool:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", self.port))
            except OSError:
                return True
        return False

    def _launch(self) -> None:                               # lock held
        # its own session: the child receives the one SIGTERM of _arreter_proc and nothing else (a second one would
        # break the saving of the conversations)
        if self._port_pris():
            # another answer on the port would pass for the child (pret() true): nothing is started
            print(f"[gen] port {self.port} already taken: general model not started", flush=True)
            self.proc = None
            return
        self.proc = subprocess.Popen(self.argv, env=self.env, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"[gen] general model started (pid {self.proc.pid}, port {self.port})", flush=True)

    def _stop_proc(self) -> None:                         # lock held
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        start = time.monotonic()
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=float(self.e["stop_s"]))
        except subprocess.TimeoutExpired:
            print("[gen] general model did not stop in time: killed", flush=True)
            p.kill()
            p.wait()
        print(f"[gen] general model stopped in {time.monotonic() - start:.1f} s", flush=True)

    def _wait_ready(self, p: subprocess.Popen | None, epoch: int) -> bool:
        if p is None:
            return False
        limit = time.monotonic() + float(self.e["ready_wait_s"])
        while time.monotonic() < limit:
            if self._epoch != epoch or self._end.is_set():
                return False
            if p.poll() is not None:
                print(f"[gen] general model exited during its start (code {p.returncode})", flush=True)
                return False
            if self.ready():
                return p.poll() is None
            time.sleep(float(self.e["interval_s"]))
        print("[gen] general model not ready in time", flush=True)
        return False

    def _cycle(self, epoch: int) -> None:
        """Starts the child and opens the gate when it answers; starts again after a failure, up to echecs_max."""

        while True:
            start = time.monotonic()
            with self._lock:
                if self._epoch != epoch or self._end.is_set():
                    return
                self._launch()
                p = self.proc
                resume = self.gate.state == gate.RESUME
            ok = self._wait_ready(p, epoch)
            with self._lock:
                if self._epoch != epoch or self._end.is_set():
                    return
                if ok:
                    distant.write_json(self.c["general_json"], {"url": self.url(), "pid": p.pid})
                    self.failures = 0
                    if resume:
                        self.gate.resumes += 1
                    print(f"[gen] general model ready in {time.monotonic() - start:.1f} s", flush=True)
                    self.gate.open_gate()
                    return
                self._stop_proc()
                self.failures += 1
                if self.failures >= int(self.e["max_failures"]):
                    print(f"[gen] general model failed to start {self.failures} times: parent stops", flush=True)
                    self.fatal("general model does not start")
                    return
                waiting = min(30.0, float(self.e["failure_pause_s"]) * self.failures)
            time.sleep(waiting)

    def _watch(self) -> None:
        """A child that dies while the gate is open is started again."""

        while not self._end.wait(1.0):
            with self._lock:
                p = self.proc
                if self.gate.state != gate.LOADED or p is None or p.poll() is None:
                    continue
                print(f"[gen] general model died (code {p.returncode}): starting it again", flush=True)
                self._epoch += 1
                epoch = self._epoch
                self.proc = None
                self._erase_address()
                self.gate.changer(gate.RESUME)
            threading.Thread(target=self._cycle, args=(epoch,), name="pli-enfant-reprise", daemon=True).start()
