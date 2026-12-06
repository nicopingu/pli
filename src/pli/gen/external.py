"""PLI 6, ``--multi``: a second model server run and supervised by the parent (gen/multi.py), instead of llama-swap.

The process is anything that answers HTTP on an internal port: ``mlx_lm.server`` today (the router model LFM2.5), or a
plain ``pli serve`` (a PLI child, family lfm2_moe). It is described by a command, a port and a health route.

States (the words of llama-swap's /running): ``arrete`` (not running, not listed), ``demarrage``, ``pret``,
``arret`` (SIGTERM sent). ``echec`` is ours: the starts failed ``echecs_max`` times in a row; the next request tries
again.

- ``assurer()``: makes sure it runs (loads it on demand, like llama-swap) and waits for it to answer.
- a process that dies while ready is started again at once (llama-swap waited for the next request); failures are
  never fatal for the parent (the 27B's are: gen/child.py).
- ``arreter()``: one SIGTERM, ``arret_s`` seconds, then SIGKILL, then the whole process group is swept.
- the process is started in its own session; its pid, start time and exact argv are written in ``fichier_pid`` so that a parent killed without
  warning does not leave an orphan holding the port (``nettoyer_orphelin``).
- its environment is minimal (PATH, HOME, LANG, TMPDIR, USER) plus the ``env`` table of the config: the parent's own
  PLI_* / MLX_* settings, made for the 27B, must not leak into another engine.

Nothing here imports the engine.
"""

from __future__ import annotations

import json
import os
import sys
import shlex
import signal
import socket
import subprocess
import threading
import time
from typing import Any

from pli.gen import distant

STOPPED, STARTING, READY, STOP, FAILURE = "arrete", "demarrage", "pret", "arret", "echec"
ENV_HERITEES = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "LOGNAME", "SHELL")


def fingerprint(pid: Any) -> dict[str, str] | None:
    """Identity of a live process: its start time (``ps -o lstart=``, to the second) and its exact command line.

    A pid alone is not an identity (pids are reused); the pair (pid, start time) is. None: ``ps`` does not know it.
    """

    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    try:
        n = str(int(pid))
        lstart = subprocess.run(["ps", "-ww", "-o", "lstart=", "-p", n], capture_output=True, text=True, timeout=5.0,
                                env=env).stdout.strip()
        command = subprocess.run(["ps", "-ww", "-o", "command=", "-p", n], capture_output=True, text=True, timeout=5.0,
                                  env=env).stdout.strip()
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None
    if not lstart or not command:
        return None
    return {"lstart": " ".join(lstart.split()), "command": command}


class External:
    def __init__(self, c: dict[str, Any], environ: dict[str, str] | None = None) -> None:
        self.c = c
        self.name: str = c["name"]
        self.port = int(c["port"])
        self.argv: list[str] = list(c["argv"])
        base = os.environ if environ is None else environ
        self.env = {k: base[k] for k in ENV_HERITEES if k in base}
        self.env.update({str(k): str(v) for k, v in (c.get("env") or {}).items()})
        self.proc: subprocess.Popen | None = None
        self.state = STOPPED
        self.since = time.time()
        self.failures = 0
        self.starts = 0                      # starts of the process (the first one included)
        self.deaths = 0                        # deaths seen while ready
        self._epoch = 0
        self._lock = threading.RLock()
        self._end = threading.Event()
        self._ready = threading.Condition(self._lock)
        # PLI 7.2.1 (Nicolas 27/11/2026): an external model under PLI's memory rule
        self.memory_gb = float(c.get("memory_gb") or 0.0)          # memory it needs to start (0: not checked)
        self.idle_s = float(c.get("idle_stop_s") or 0.0)      # stopped after this many idle seconds (0: never)
        self.running = 0
        self.inside = 0          # requests being relayed (past the door): the 27B's return waits for them
        self.last_used = time.monotonic()
        self.refusal_memory = 0
        self.arrets_idleness = 0
        self._standby: threading.Thread | None = None
        self._log: Any = None

    # reading ------------------------------------------------------------------------------------------------

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def pid(self) -> int | None:
        p = self.proc
        return p.pid if p is not None and p.poll() is None else None

    def sain(self) -> bool:
        try:
            code, _, d = distant.call(self.url(), "GET", self.c["health"], delay_s=2.0)
        except OSError:
            return False
        if code != 200:
            return False
        try:
            return not (json.loads(d) or {}).get("warming")
        except (ValueError, AttributeError):
            return True                      # an answer that is not JSON ("OK"): the server is up

    def _changer(self, state: str) -> None:   # lock held
        if state != self.state:
            self.state = state
            self.since = time.time()
        self._ready.notify_all()

    def snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "since": self.since, "pid": self.pid(), "port": self.port, "starts": self.starts,
                "deaths": self.deaths, "failures": self.failures}

    # life ---------------------------------------------------------------------------------------------------

    def clean_orphan(self) -> None:
        d = distant.read_json(self.c["pid_file"]) if self.c.get("pid_file") else None
        if not d:
            return
        pid = d.get("pid")
        if pid and pid != os.getpid() and distant.alive(pid):
            if self._is_my_process(pid, d):
                print(f"[multi] {self.name}: process {pid} left by a previous parent: stopped", flush=True)
                self._kill(int(pid))
            else:
                print(f"[multi] {self.name}: pid {pid} of the pid file is not ours (pid reused): not touched", flush=True)
        self._erase_pid()

    def _is_my_process(self, pid: Any, fiche: dict[str, Any]) -> bool:
        """True only if the live process has the start time AND the exact command line written when it was started.

        A pid file without them (older format) is not believed: better an orphan left than an innocent process killed.
        """

        lstart, argv = fiche.get("lstart"), fiche.get("argv")
        if not lstart or not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            return False
        e = fingerprint(pid)
        return e is not None and e["lstart"] == " ".join(str(lstart).split()) and e["command"] == " ".join(argv)

    def _kill(self, pid: int) -> None:
        """SIGTERM to the process group (the orphan was started in its own session: its children hold the port too),
        ``arret_s`` seconds, then SIGKILL to the group."""

        try:
            group = os.getpgid(pid) == pid            # a session leader: the group is its own
        except OSError:
            return

        def send(sig: int) -> None:
            try:
                if group:
                    os.killpg(pid, sig)
                else:
                    os.kill(pid, sig)
            except OSError:
                pass

        send(signal.SIGTERM)
        end = time.monotonic() + float(self.c["stop_s"])
        while distant.alive(pid) and time.monotonic() < end:
            time.sleep(0.2)
        send(signal.SIGKILL)                        # what is left of the group

    def _erase_pid(self) -> None:
        if self.c.get("pid_file"):
            try:
                os.unlink(self.c["pid_file"])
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

    def start(self) -> None:
        """Starts it in the background (nothing if it runs or is starting) and begins the watch."""

        with self._lock:
            if self._end.is_set() or self.state in (STARTING, READY, STOP):
                return
            self._epoch += 1
            epoch = self._epoch
            self.failures = 0
            self._changer(STARTING)
        threading.Thread(target=self._cycle, args=(epoch,), name=f"pli-externe-{self.name}", daemon=True).start()
        if self._standby is None:
            self._standby = threading.Thread(target=self._watch, name=f"pli-externe-veille-{self.name}", daemon=True)
            self._standby.start()

    def assurer(self, delay_s: float) -> bool:
        """Starts it if it is not running and waits (``delai_s``) until it answers. False: not ready in time."""

        if self.state in (STOPPED, FAILURE):
            self.start()
        end = time.monotonic() + delay_s
        with self._lock:
            while self.state != READY:
                if self._end.is_set() or self.state in (STOPPED, FAILURE):
                    return False
                rest = end - time.monotonic()
                if rest <= 0:
                    return False
                self._ready.wait(min(rest, 0.5))
            return True

    def take(self) -> None:
        with self._lock:
            self.running += 1
            self.last_used = time.monotonic()

    def enter(self) -> None:
        """PLI 0.7.81: a request past the door (the 27B made way, memory there) and being relayed to this server; the
        27B's return waits only for these (``running`` also counts the requests still at the door)."""

        with self._lock:
            self.inside = getattr(self, "inside", 0) + 1

    def leave(self) -> None:
        with self._lock:
            self.inside = max(0, getattr(self, "inside", 0) - 1)

    def give_back(self) -> None:
        with self._lock:
            self.running = max(0, self.running - 1)
            self.last_used = time.monotonic()

    def memory_missing(self, mem: dict[str, float] | None = None, plancher_gb: float | None = None) -> float | None:
        """PLI 7.2.1: GB of memory missing to start it (its ``memoire_go`` plus the reading floor); None when there is
        enough, when it already runs, when nothing is asked or when the platform gives no reading."""

        if self.memory_gb <= 0 or self.state in (READY, STARTING):
            return None
        if mem is None or plancher_gb is None:
            from pli.server import single_read        # ctypes and os only: the engine is not imported
            mem = single_read.memory() if mem is None else mem
            plancher_gb = single_read.FLOOR_GB if plancher_gb is None else plancher_gb
        if not mem or mem.get("free_gb") is None:
            return None
        manque = self.memory_gb + plancher_gb - float(mem["free_gb"])
        return round(manque, 1) if manque > 0 else None

    def idle_since(self, now: float | None = None) -> float | None:
        """Seconds it has been ready with no request, past ``arret_inactif_s``; None otherwise."""

        now = time.monotonic() if now is None else now
        with self._lock:
            if self.idle_s <= 0 or self.state != READY or self.running:
                return None
            idle = now - self.last_used
            return idle if idle >= self.idle_s else None

    def stop(self, final: bool = False) -> None:
        """One SIGTERM, the wait of ``arret_s``, SIGKILL; the group swept. ``definitif``: parent shutdown (no restart)."""

        with self._lock:
            if final:
                self._end.set()
            self._epoch += 1                # the cycle and the watch in progress give up
            if self.proc is None and self.state in (STOPPED, FAILURE):
                self._changer(STOPPED)
                return
            self._changer(STOP)
            self._stop_proc()
            self._erase_pid()
            self._changer(STOPPED)

    # internals ----------------------------------------------------------------------------------------------

    def _launch(self) -> bool:               # lock held
        if self._port_pris():
            print(f"[multi] {self.name}: port {self.port} already taken: not started", flush=True)
            self.proc = None
            return False
        output: Any = None
        if self.c.get("log"):
            if self._log is None or self._log.closed:
                self._log = open(os.path.expanduser(self.c["log"]), "ab", buffering=0)
            output = self._log
        self.proc = subprocess.Popen(self.argv, env=self.env, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                     cwd=self.c.get("directory") or None, start_new_session=True)
        self.starts += 1
        if self.c.get("pid_file"):
            e = fingerprint(self.proc.pid) or {}
            distant.write_json(self.c["pid_file"], {"pid": self.proc.pid, "port": self.port, "lstart": e.get("lstart"),
                                                        "argv": list(self.argv)})
        print(f"[multi] {self.name} started (pid {self.proc.pid}, port {self.port})", flush=True)
        return True

    def _stop_proc(self) -> None:         # lock held
        p, self.proc = self.proc, None
        if p is None:
            return
        start = time.monotonic()
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(timeout=float(self.c["stop_s"]))
            except subprocess.TimeoutExpired:
                print(f"[multi] {self.name} did not stop in time: killed", flush=True)
                p.kill()
                p.wait()
        try:
            os.killpg(p.pid, signal.SIGKILL)  # what the process left behind in its session
        except (OSError, ProcessLookupError):
            pass
        print(f"[multi] {self.name} stopped in {time.monotonic() - start:.1f} s", flush=True)

    def _cycle(self, epoch: int) -> None:
        """Starts the process and waits for its answer; starts again after a failure, up to ``echecs_max``."""

        while True:
            start = time.monotonic()
            with self._lock:
                if self._epoch != epoch or self._end.is_set():
                    return
                launched = self._launch()
                p = self.proc
            ok = launched and self._wait_ready(p, epoch)
            with self._lock:
                if self._epoch != epoch or self._end.is_set():
                    return
                if ok:
                    self.failures = 0
                    self._changer(READY)
                    print(f"[multi] {self.name} ready in {time.monotonic() - start:.1f} s", flush=True)
                    return
                self._stop_proc()
                self._erase_pid()
                self.failures += 1
                if self.failures >= int(self.c["max_failures"]):
                    print(f"[multi] {self.name} failed to start {self.failures} times: given up until the next request",
                          flush=True)
                    self._changer(FAILURE)
                    return
                waiting = min(30.0, float(self.c["failure_pause_s"]) * self.failures)
            time.sleep(waiting)

    def _wait_ready(self, p: subprocess.Popen | None, epoch: int) -> bool:
        if p is None:
            return False
        limit = time.monotonic() + float(self.c["ready_wait_s"])
        while time.monotonic() < limit:
            if self._epoch != epoch or self._end.is_set():
                return False
            if p.poll() is not None:
                print(f"[multi] {self.name} exited during its start (code {p.returncode})", flush=True)
                return False
            if self.sain():
                return p.poll() is None
            time.sleep(float(self.c["interval_s"]))
        print(f"[multi] {self.name} not ready in time", flush=True)
        return False

    def _watch(self) -> None:
        """A process that dies while ready is started again."""

        while not self._end.wait(0.5):
            idle = self.idle_since()
            if idle is not None:
                print(f"[multi] {self.name}: idle for {idle:.0f} s: stopped (arret_inactif_s)", flush=True)
                self.arrets_idleness += 1
                self.stop()
                continue
            with self._lock:
                p = self.proc
                if self.state != READY or p is None or p.poll() is None:
                    continue
                print(f"[multi] {self.name} died (code {p.returncode}): starting it again", flush=True)
                self.deaths += 1
                self._epoch += 1
                epoch = self._epoch
                self.proc = None
                self._erase_pid()
                self.failures = 0
                self._changer(STARTING)
            threading.Thread(target=self._cycle, args=(epoch,), name=f"pli-externe-{self.name}", daemon=True).start()


def command(value: Any) -> list[str]:
    """``"a b 'c d'"`` or ``["a", "b"]`` as an argument list."""

    if isinstance(value, str):
        return shlex.split(value)
    if isinstance(value, list) and value and all(isinstance(x, str) for x in value):
        return list(value)
    raise ValueError("a command is a text or a non-empty list of texts")


class Distant:
    """PLI 7 (« pli ant », Nicolas 25/11/2026 14:21): a model served by another computer of the network (luke...). Same
    surface as Externe for the parent: nothing to start or stop, only its health watched (every 10 s while asked)."""

    def __init__(self, c: dict[str, Any], environ: dict[str, str] | None = None) -> None:
        self.c = c
        self.name: str = c["name"]
        self.host: str = c["host"]
        self.port = int(c["port"])
        base = os.environ if environ is None else environ
        self.key = str(base.get(c.get("key_env") or "", "")).strip()
        self.tls = bool(c.get("tls"))
        self.fingerprint = str(c.get("fingerprint") or "")
        if not self.key and c.get("key_file"):               # PLI 7.6: the key pli ant pair wrote (mode 600)
            try:
                with open(c["key_file"], encoding="utf-8") as f:
                    self.key = f.read().strip()
            except OSError:
                self.key = ""
        self.state = STOPPED
        self.since = time.time()
        self.failures = self.starts = self.deaths = 0
        self.proc = None
        self._was_read = 0.0
        self._lock = threading.Lock()
        # PLI 7.6: activity of the link (dashboard) and the turns it takes at once (choice of the ant)
        self.parallel = int(c.get("parallel", 2) or 2)
        self.running = self.envoyes = 0
        self.last_send: float | None = None
        self.latence_ms: float | None = None
        self.health_lue: float | None = None
        self.error: str | None = None           # why the last health reading failed (dashboard)

    def take(self) -> None:
        with self._lock:
            self.running += 1
            self.envoyes += 1
            self.last_send = time.time()

    def give_back(self) -> None:
        with self._lock:
            self.running = max(0, self.running - 1)

    def activity(self) -> dict[str, Any]:
        with self._lock:
            return {"state": self.state, "since": self.since, "running": self.running, "slots": self.parallel,
                    "sent": self.envoyes, "last_sent": self.last_send, "health_ms": self.latence_ms,
                    "health_read": self.health_lue, "failures": self.failures, "error": self.error,
                    "key": bool(self.key)}

    def url(self) -> str:
        return f"{'https' if self.tls else 'http'}://{self.host}:{self.port}"

    def pid(self) -> int | None:
        return None

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def sain(self) -> bool:
        t = time.monotonic()
        try:
            code, _, d = distant.call(self.url(), "GET", self.c.get("health") or "/health", delay_s=2.0,
                                       en_tetes=self.headers(), fingerprint=self.fingerprint)
        except (OSError, TypeError) as exc:
            self.error, self.health_lue = f"{type(exc).__name__}: {exc}"[:160], time.time()
            if sys.platform == "darwin" and getattr(exc, "errno", None) == 65:   # EHOSTUNREACH
                self.error = ("no route to host from this process: macOS « Local Network » permission (TN3179), allow "
                               "Python in System Settings > Privacy & Security > Local Network, or exempt the address")
            return False
        self.latence_ms, self.health_lue = round((time.monotonic() - t) * 1000.0, 1), time.time()
        self.error = None if code == 200 else f"HTTP {code}" + (" (key refused)" if code == 401 else "")
        return code == 200

    def _read(self, age_max_s: float = 10.0) -> str:
        with self._lock:
            if time.monotonic() - self._was_read < age_max_s:
                return self.state
            self._was_read = time.monotonic()
        new = READY if self.sain() else FAILURE
        with self._lock:
            if new != self.state:
                self.state, self.since = new, time.time()
                if new == FAILURE:
                    self.failures += 1
        return new

    def snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "since": self.since, "pid": None, "port": self.port, "host": self.host,
                "starts": 0, "deaths": 0, "failures": self.failures}

    def clean_orphan(self) -> None:
        pass

    def start(self) -> None:
        threading.Thread(target=self._read, args=(0.0,), name=f"pli-distant-{self.name}", daemon=True).start()

    def assurer(self, delay_s: float) -> bool:
        return self._read() == READY

    def ready_without_wait(self) -> bool:
        """PLI 7.6: the state last read, never waiting on the network (a stale reading is refreshed in the background)."""

        with self._lock:
            old = time.monotonic() - self._was_read >= 10.0
        if old:
            threading.Thread(target=self._read, name=f"pli-distant-{self.name}", daemon=True).start()
        return self.state == READY

    def stop(self, final: bool = False) -> None:
        pass
