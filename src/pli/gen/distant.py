"""PLI 5.7: generation in its own service, so that the general model can be set aside whole (17/11/2026).

Before 5.7 the generation supervisor lived in the general model's process: unloading the 27B killed the image, voice
and video children. With ``"service": {...}`` in PLI_GEN_CONFIG, the supervisor runs in ``python -m pli.gen.service``
(its own process, started by llama-swap as a persistent model) and the general model's server only:

- relays the generation routes to the service (``SuperviseurDistant.relayer``), for clients that still call the
  general model's address;
- raises the preemption flag while it writes (``general_debut``/``general_fin``: the same file the children read);
- answers the service's memory calls (``POST /v1/pli/general/<release|cap|give_back|parallel>``, with the token
  of ``jeton_fichier``), on its engine thread as before (gen/general_memory.py);
- shows the service's state in ``/health`` (``gen``).

Files, in the folder of PLI_GEN_CONFIG unless the ``service`` object names them: ``service.json`` (address of the
service, written by it), ``general.json`` (address of the general model, written by its launcher), ``jeton`` (shared
token, written by the service, mode 600), ``general.de-cote`` (the service set the general model aside: its launcher
waits while this file names a live service).
This module does not import MLX.
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlsplit
from pli import compat_keys


def config_service(data: dict[str, Any], config_path: str) -> dict[str, Any] | None:
    """The ``service`` object of PLI_GEN_CONFIG with its paths filled in, or None (supervisor in this process)."""

    s = data.get("service")
    if not s:
        return None
    if s is True:
        s = {}
    if not isinstance(s, dict):
        raise ValueError("PLI_GEN_CONFIG: \"service\": true or an object")
    directory = os.path.dirname(os.path.abspath(config_path))
    c = dict(s)
    for key, name in (("service_json", "service.json"), ("general_json", "general.json"), ("token_file", "jeton"),
                     ("de_cote", "general.de-cote"), ("flag", "general.drapeau")):
        c[key] = os.path.expanduser(c.get(key) or os.path.join(directory, name))
    ls = dict(c.get("llama_swap") or {})
    ls.setdefault("url", "http://127.0.0.1:8080")
    ls["key_file"] = os.path.expanduser(ls.get("key_file") or "")
    ls.setdefault("model", "")
    c["llama_swap"] = ls
    c["return_wait_s"] = float(c.get("return_wait_s", 180))
    # PLI 5.8, ``pli serve --supervise`` (gen/parent.py): the general model as a child of the parent process
    e = dict(c.get("child") or {})
    for key, default in (("requests_wait_s", 120.0),    # requests in progress that a set-aside waits for
                        ("ready_wait_s", 900.0),        # a start that is not ready by then is a failure
                        ("stop_s", 90.0),                # after the one SIGTERM (it saves the conversations), then SIGKILL; pli.sh waits 100 s
                        ("interval_s", 0.5), ("failure_pause_s", 2.0),
                        ("max_wait_s", 3600.0),        # longest wait of a text request in the gate (then 503)
                        ("get_wait_s", 5.0)):          # same for the GET routes (/v1/models...): they do not wait long
        e[key] = float(e.get(key, default))
    e["max_failures"] = int(e.get("max_failures", 3))
    e["port"] = None if e.get("port") is None else int(e["port"])    # None: the public port + 1000
    c["child"] = e
    return c


def read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            d = compat_keys.english(json.load(f), path, warn=False)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def write_json(path: str, data: dict[str, Any], mode: int = 0o644) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def address(path: str) -> str | None:
    """URL written in an address file whose process is alive."""

    d = read_json(path)
    if not d or not d.get("url") or not alive(d.get("pid")):
        return None
    return str(d["url"])


def pinned_context() -> "ssl.SSLContext":
    """PLI 7.6 (pli ant): TLS without a certificate authority; the peer's certificate is checked by its fingerprint."""

    import ssl
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def check_fingerprint(sock: Any, fingerprint: str) -> None:
    """Raises ssl.SSLError unless the peer's certificate has this SHA-256 fingerprint (hex, the one pli pair shows)."""

    import hashlib
    import ssl
    der = sock.getpeercert(binary_form=True)
    view = hashlib.sha256(der or b"").hexdigest()
    if not fingerprint or view != fingerprint.lower().replace(":", ""):
        raise ssl.SSLError(f"certificate fingerprint {view[:16]}... is not the paired one")


def connect_tls(host: str, port: int, fingerprint: str, delay_s: float = 10.0) -> Any:
    """A TLS socket to HOST:PORT whose certificate is the paired one (pli ant)."""

    import socket
    raw = socket.create_connection((host, port), timeout=delay_s)
    try:
        s = pinned_context().wrap_socket(raw, server_hostname=host)
        check_fingerprint(s, fingerprint)
        return s
    except Exception:
        raw.close()
        raise


class _PinnedConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, fingerprint: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout, context=pinned_context())
        self._fingerprint = fingerprint

    def connect(self) -> None:
        super().connect()
        check_fingerprint(self.sock, self._fingerprint)


def call(url: str, method: str, path: str, body: bytes = b"", en_tetes: dict[str, str] | None = None,
          delay_s: float = 30.0, fingerprint: str = "") -> tuple[int, dict[str, str], bytes]:
    p = urlsplit(url)
    if p.scheme == "https":
        c: Any = _PinnedConnection(p.hostname or "127.0.0.1", p.port or 443, fingerprint, delay_s)
    else:
        c = http.client.HTTPConnection(p.hostname or "127.0.0.1", p.port or 80, timeout=delay_s)
    try:
        h = dict(en_tetes or {})
        if body:
            h["Content-Length"] = str(len(body))
        c.request(method, path, body=body or None, headers=h)
        r = c.getresponse()
        return r.status, {k: v for k, v in r.getheaders()}, r.read()
    finally:
        c.close()


def token(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def create_token(path: str) -> str:
    j = secrets.token_hex(24)
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(j)
    os.replace(tmp, path)
    return j


class RemoteSupervisor:
    """In the general model's process: the face of the supervisor that http.py and routes.py use."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.flag = config["flag"]
        self._general = 0
        self._lock_general = threading.Lock()
        self._state: tuple[float, dict[str, Any]] = (0.0, {})
        self.release = self.give_back = self.cap = self.parallel = self.set_aside = None

    def general_start(self) -> None:
        with self._lock_general:
            self._general += 1
            if self._general == 1:
                try:
                    open(self.flag, "w").close()
                except OSError:
                    pass

    def general_end(self) -> None:
        with self._lock_general:
            self._general = max(0, self._general - 1)
            if self._general == 0:
                try:
                    os.unlink(self.flag)
                except FileNotFoundError:
                    pass

    def _url(self) -> str | None:
        return address(self.config["service_json"])

    def relay(self, family: str, method: str, path: str, en_tetes: dict[str, str], body: bytes,
                client_gone: Any = None) -> tuple[int, dict[str, str], bytes]:
        url = self._url()
        if url is None:
            return _error(503, "service", "generation service not running")
        h = {k: v for k, v in en_tetes.items() if k.lower() not in ("host", "content-length", "connection")}
        try:
            return call(url, method, path, body, h, delay_s=3600.0)
        except OSError as exc:
            return _error(502, "service", f"generation service unreachable: {exc}")

    def general_state(self) -> dict[str, Any]:
        t, d = self._state
        if time.monotonic() - t < 2.0:
            return d
        url = self._url()
        d = {}
        if url:
            try:
                code, _, data = call(url, "GET", "/health", delay_s=1.0)
                if code == 200:
                    d = json.loads(data).get("gen") or {}
            except (OSError, ValueError):
                d = {}
        self._state = (time.monotonic(), d)
        return d

    @property
    def families(self) -> dict[str, Any]:
        return self.general_state()

    def child_state(self, name: str) -> dict[str, Any]:
        """State of one family (actifs: requests in progress), for ChatApp._generation_busy."""

        return self.general_state().get(name) or {}

    def stop(self) -> None:
        pass


def _error(code: int, type_: str, message: str) -> tuple[int, dict[str, str], bytes]:
    return code, {"Content-Type": "application/json"}, json.dumps({"error": {"type": type_, "message": message}}).encode()


ACTIONS = ("release", "cap", "give_back", "parallel")
ACTIONS_76 = {"liberer": "release", "plafonner": "cap", "rendre": "give_back", "parallele": "parallel"}   # 7.7: read one version


def reply_memory(memory: Any, action: str, body: dict[str, Any]) -> dict[str, Any]:
    """In the general model's process: one memory call of the service (POST /v1/pli/general/<action>)."""

    action = ACTIONS_76.get(action, action)
    if action == "release":
        return {"result": int(memory.release_for_gen(int(body.get("nbytes") or 0)))}
    if action == "cap":
        required, free = body.get("required"), body.get("free")
        return {"result": bool(memory.cap_for_gen(None if required is None else int(required),
                                                            None if free is None else int(free),
                                                            body.get("family") or None))}
    if action == "give_back":
        memory.give_back_after_gen()
        return {"result": True}
    if action == "parallel":
        n = body.get("n")
        memory.limit_parallel(None if n is None else int(n))
        return {"result": True}
    raise ValueError(action)
