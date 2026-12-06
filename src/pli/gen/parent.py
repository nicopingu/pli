"""PLI 5.8: ``pli serve MODEL ... --supervise``, the general model set aside and brought back by PLI itself.

Two processes:

- the **parent** (this module) keeps the public address, the generation supervisor (gen/service.py: the same memory
  decisions as the generation service of 5.7) and the gate (gen/gate.py);
- the **child** is a plain ``pli serve`` of the same arguments on an internal port (default: public port + 1000),
  started and stopped by the parent (gen/child.py).

Text requests go through the parent to the child, byte for byte (streams included). When a generation lacks memory
the supervisor asks to set the general model aside: the parent lets the requests in progress end, stops the child (one
SIGTERM, the operating system gives the memory back) and keeps the new text requests in the gate, in the order of
their priority level. When no generation needs the memory any more, the child starts again (the startup cache makes it
quick) and the gate lets the queue through, level 1 first. No llama-swap call is made.

Needs ``PLI_GEN=1`` and a ``"service"`` key in PLI_GEN_CONFIG (docs/pli-gen.exemple.json). The ``"service"."enfant"``
keys (defaults in gen/distant.py): ``port``, ``attente_requetes_s``, ``attente_pret_s``, ``arret_s``, ``echecs_max``.
Without ``--supervise`` nothing here is imported.

/health is the child's, plus ``gen`` (the supervisor's) and ``general_etat``: ``etat`` (``demarrage``, ``charge``,
``de_cote``, ``reprise``), ``depuis``, ``actifs``, ``en_attente``, ``file`` (level, wait, origin), ``mises_de_cote``,
``reprises``, ``pid``, ``port``. This module does not import the engine.
"""

from __future__ import annotations

import json
import os
import select
import signal
import socket
import ssl
import sys
import threading
import time
from typing import Any

from pli.gen import config as gen_config
from pli.gen import distant, child, gate, service
from pli.server import origin, priority
from pli.server.errors import RequestError
from pli.server.request_body import read_body
from pli import compat_keys

BODY_LIMIT = 256 * 1024**2
SAUTES = {"connection", "content-length", "transfer-encoding", "keep-alive", "expect", "proxy-connection", "upgrade"}
IDEMPOTENTES = ("GET", "HEAD")               # the only requests that may be sent again once their sending has begun
DEFAULT_IDLE_S = 1800.0                 # silence of the child tolerated per read; see --supervise-idle-timeout
REPLAYS = 3                                   # a request is sent again if the child fails before its first byte


class GeneralChild(service.General):
    """The general model seen from the supervisor: stopped and started by the parent (no llama-swap)."""

    def __init__(self, c: dict[str, Any], child_: child.Child) -> None:
        super().__init__(c)
        self.child = child_

    def set_aside(self, nbytes: int) -> int:
        """Stops the general model; bytes given back (its footprint, measured first), 0 if it was not stopped."""

        fingerprint = 0
        url = self.url()
        if url is not None:
            try:
                code, _, d = distant.call(url, "GET", "/health", delay_s=2.0)
                fingerprint = int((json.loads(d).get("memory") or {}).get("footprint") or 0) if code == 200 else 0
            except (OSError, ValueError):
                pass
        start = time.monotonic()
        if not self.child.set_aside():
            return 0
        self.set_asides += 1
        self._de_cote = True
        print(f"[gen] general model set aside ({fingerprint / service.GB:.1f} GB) in {time.monotonic() - start:.0f} s",
              flush=True)
        return max(fingerprint, int(nbytes))

    def _restore(self) -> None:
        self._de_cote = False
        self.child.resume()


def _client_local(h: Any) -> bool:
    try:
        return str(h.client_address[0]) in ("127.0.0.1", "::1") or str(h.client_address[0]).startswith("::ffff:127.")
    except (AttributeError, IndexError, TypeError):
        return False


def end_of_stream_counts() -> bool:
    """PLI 7.6: whether a client's end of stream is a departure (default). PLI_HALF_CLOSE_KEEPS=1 brings back the 5.8 rule
    (a client that only ended its sending, shutdown(SHUT_WR), still gets the answer; a close then goes unseen)."""

    return os.environ.get("PLI_HALF_CLOSE_KEEPS") != "1"


def regarder(sock: Any) -> bytes:
    """PLI 7.6.13: one byte of the connection without consuming it; on HTTPS (SSLSocket refuses MSG_PEEK), the one of
    the TCP socket underneath, without touching the encrypted stream (b"": the client closed)."""

    if isinstance(sock, ssl.SSLSocket):
        return socket.socket.recv(sock, 1, socket.MSG_PEEK)
    return sock.recv(1, socket.MSG_PEEK)


def _client_gone(h: Any) -> bool:
    """True if the client left: a broken connection, or (PLI 7.6) an end of stream. Hermes closes its connection when
    a new message interrupts its turn (busy_input_mode interrupt, non-streaming call): before 7.6 that close went
    unseen and the child wrote its whole answer for nobody while the next request waited."""

    try:
        readable, _, _ = select.select([h.connection], [], [], 0)
        if readable and regarder(h.connection) == b"" and end_of_stream_counts():
            return True
    except (OSError, ValueError):
        return True
    return False


class Relay:
    """The text routes: through the gate, then to the child as they are."""

    sauts = SAUTES                       # the headers not relayed (a subclass may add some)

    def __init__(self, c: dict[str, Any], gate_: gate.Gate, child_: child.Child, sup: Any,
                 inactivity_s: float | None = DEFAULT_IDLE_S) -> None:
        self.c = c
        self.inactivity_s = inactivity_s if inactivity_s and inactivity_s > 0 else None
        self.e = c["child"]
        self.gate = gate_
        self.child = child_
        self.sup = sup

    # /health ----------------------------------------------------------------------------------------------------

    def supervision(self, h: Any) -> None:
        """``GET /ui/api/supervise`` (the web page of ``--web``): the state of the general model, answered by the parent
        itself so that it is there while the child is stopped. The queue with its origins only goes to this machine
        (the child's page, which asks the password for the network); the rest is what /health already gives."""

        snap = self.gate.snapshot()
        if not _client_local(h):
            snap = {k: v for k, v in snap.items() if k != "file"}
        h._send_json({"general_state": {**snap, "pid": self.child.pid(), "port": self.child.port}})

    def health(self) -> tuple[int, dict[str, Any]]:
        snap = self.gate.snapshot()
        d: dict[str, Any] = {}
        if snap["state"] == gate.LOADED:
            try:
                code, _, data = distant.call(self.child.url(), "GET", "/health", delay_s=2.0)
                if code == 200:
                    d = json.loads(data)
            except (OSError, ValueError):
                d = {}
        d.setdefault("status", "ok")
        d["gen"] = self.sup.general_state()
        view = getattr(self.sup, "pressure_view", None)
        if view is not None:                        # PLI 6.1.2: set-aside under memory pressure
            d["gen_pressure"] = view()
        # PLI 5.8.2: why each request waits (the general model's own holds, then the gate's)
        waiting = [{"id": r.get("id"), **r["waiting"]} for r in d.get("requests") or [] if r.get("waiting")]
        now = time.time()
        waiting += [{"id": None, "reason": "general model set aside for a generation, waiting for it to come back",
                     "since": round(now - float(b.get("wait_s") or 0), 1)} for b in snap.get("file") or []]
        d["waiting"] = waiting
        d["general_state"] = {**snap, "pid": self.child.pid(), "port": self.child.port}
        # PLI 6: the movements of the models (load, unload, set aside, resumption) and what each one does now
        p = getattr(self, "parent", None)
        if p is not None and getattr(p, "watcher", None) is not None:
            from pli.gen import movements
            try:
                d["movements"] = p.watcher.log.derniers(30)
                d["activity"] = movements.activity(d, movements.external_models(p))
            except Exception:  # noqa: BLE001 - /health never fails for these
                pass
        # the first start is not ready: a probe (llama-swap) waits; afterwards the model being set aside is normal
        return (200 if self.gate.load_once or snap["state"] != gate.STARTING else 503), d

    # routes -----------------------------------------------------------------------------------------------------

    def serve(self, h: Any, method: str, body: bytes | None = None) -> None:
        """``corps``: the body already read (gen/multi.py reads it to choose the model); None: read it here."""

        if body is None:
            body = b""
            if h.headers.get("Content-Length") or h.headers.get("Transfer-Encoding"):
                try:
                    body = read_body(h, limit=BODY_LIMIT)
                except RequestError as exc:
                    return h._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
        level = self._level(h, body)
        delay = float(self.e["max_wait_s"] if method == "POST" else self.e["get_wait_s"])
        info = {"origin": origin.label(h.headers), "route": h.path.split("?", 1)[0]}
        for trial in range(REPLAYS):
            billet = self.gate.enter(level, delay, gone=lambda: _client_gone(h), info=info)
            if billet is None:
                if _client_gone(h):
                    h.close_connection = True
                    return
                return self._unavailable(h)
            try:
                result = self._relay(h, method, body, billet)
            finally:
                self.gate.leave(billet)
            if result != "rejouer":
                return
            time.sleep(1.0 if trial else 0.2)         # the child failed before answering: through the gate again
        self._error(h, 502, "general model unreachable")

    @staticmethod
    def _error(h: Any, code: int, message: str) -> str:
        """An error in the OpenAI format; the request is over ('ok': it is not sent again)."""

        h.close_connection = True
        try:
            h._send_json({"error": {"message": message, "type": "server_error"}}, status=code)
        except OSError:
            pass
        return "ok"

    def _failure(self, h: Any, method: str, message: str) -> str:
        """The child failed after the sending began: 'rejouer' for a GET/HEAD, otherwise never (a POST may have been
        taken into account: a second generation would be paid twice) and the client gets a 502."""

        if method in IDEMPOTENTES:
            return "rejouer"
        return self._error(h, 502, message)

    def _level(self, h: Any, body: bytes) -> int:
        priority.from_headers(h.headers)
        champs: dict[str, Any] = {}
        if body[:1] == b"{":
            try:
                raw = json.loads(body)
                champs = raw if isinstance(raw, dict) else {}
            except ValueError:
                champs = {}
        return priority.level(champs, champs.get("priority") == "background")

    def _unavailable(self, h: Any) -> None:
        body = json.dumps({"error": {"type": "general_indisponible",
                                      "message": f"general model not available (state: {self.gate.state})"}}).encode()
        h.send_response(503)
        h.send_header("Content-Type", "application/json")
        h.send_header("Retry-After", "5")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def _port(self) -> int:
        return int(self.child.port)

    def _host(self) -> str:
        return "127.0.0.1"

    def _extra_headers(self) -> dict[str, str]:
        return {}

    def _connect(self) -> socket.socket:
        return socket.create_connection((self._host(), self._port()), timeout=10.0)

    @staticmethod
    def _ready(s: socket.socket, client: Any, listen_client: bool) -> list:
        """select on the child and the client; bytes an SSL socket already decrypted count as readable (PLI 7.6)."""

        if getattr(s, "pending", None) and s.pending():
            return [s]
        ready, _, _ = select.select([s, client] if listen_client else [s], [], [], 1.0)
        return ready

    def _relay(self, h: Any, method: str, body: bytes, billet: gate.Billet | None) -> str:
        """'ok' (answered, or the client left), or 'rejouer' (the child failed before its first byte)."""

        tete = f"{h.command} {h.path} HTTP/1.1\r\n"
        for key, value in h.headers.items():
            if key.lower() not in self.sauts:
                tete += f"{key}: {value}\r\n"
        for key, value in self._extra_headers().items():      # PLI 7: a remote model's own key (pli ant)
            tete += f"{key}: {value}\r\n"
        if body or method in ("POST", "PUT"):
            tete += f"Content-Length: {len(body)}\r\n"
        tete += "Connection: close\r\n\r\n"
        try:
            s = self._connect()
        except OSError:
            return "rejouer"                         # nothing was sent: whatever the method, it can go again
        try:
            try:
                s.settimeout(30.0)
                s.sendall(tete.encode("latin-1") + body)
            except OSError:
                return self._failure(h, method, "general model failed while the request was being sent")
            finally:
                if billet is not None:               # (None: a model that has no gate, gen/multi.py)
                    self.gate.sent(billet)        # the next request may leave: this one is with the child
            s.settimeout(None)
            return self._response(h, s, method)
        finally:
            s.close()

    @staticmethod
    def _client_gone(client: socket.socket) -> bool:
        """PLI 7.6 (Nicolas 28/11/2026: a second prompt sent from Hermes without waiting, the first one went on): an end
        of stream (the client closed: what an OpenAI client does when its user interrupts) is a departure, as a broken
        connection is; the child sees our side close and stops (server/cancellation.py reads the same end). Before
        7.6 only a broken connection counted, and a clean close let the child write its whole answer for nobody."""

        try:
            # PLI 7.6.13 (02/12/2026, 500 on Hermes' images through 8443): an SSLSocket refuses MSG_PEEK (ValueError);
            # the TCP socket underneath is looked at, without reading the encrypted stream (b"" = the client closed)
            gone = regarder(client) == b"" and end_of_stream_counts()
        except OSError:
            gone = True
        except ValueError:                       # a socket that cannot peek: the client is assumed to be there
            gone = False
        if gone:
            print("[multi] the client left before the end of the answer: request cancelled", flush=True)
        return gone

    def _response(self, h: Any, s: socket.socket, method: str = "POST") -> str:
        client = h.connection
        tampon = b""
        listen_client = True
        last = time.monotonic()                      # last byte from the child: the idle limit counts from here
        while b"\r\n\r\n" not in tampon:                 # the answer's head
            ready = self._ready(s, client, listen_client)
            if client in ready:
                if self._client_gone(client):           # the client left: closing our side cancels the request
                    h.close_connection = True
                    return "ok"
                listen_client = False                    # more bytes (a pipelined request): not a departure
            if s in ready:
                try:
                    chunk = s.recv(65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    return self._failure(h, method, "general model stopped before answering")
                tampon += chunk
                last = time.monotonic()
            elif self._silent(last):
                return self._error(h, 504, f"general model silent for {self.inactivity_s:.0f} s")
        tete, _, rest = tampon.partition(b"\r\n\r\n")
        lines = tete.decode("latin-1").split("\r\n")
        length = None
        output = [lines[0]]
        for line in lines[1:]:
            name, _, value = line.partition(":")
            bas = name.strip().lower()
            if bas == "content-length":
                try:
                    length = int(value.strip())
                except ValueError:
                    length = None
            if bas in ("connection", "keep-alive"):
                continue
            output.append(line)
        if length is None:                             # a stream: it ends when the child closes
            output.append("Connection: close")
            h.close_connection = True
        try:
            h.wfile.write(("\r\n".join(output) + "\r\n\r\n").encode("latin-1") + rest)
        except OSError:
            h.close_connection = True
            return "ok"
        restant = None if length is None else length - len(rest)
        last = time.monotonic()
        while restant is None or restant > 0:
            ready = self._ready(s, client, listen_client)
            if client in ready:
                if self._client_gone(client):
                    h.close_connection = True
                    return "ok"
                listen_client = False
            if s not in ready:
                if self._silent(last):                 # the child is silent: cut (the client sees a truncated answer)
                    h.close_connection = True
                    return "ok"
                continue
            try:
                chunk = s.recv(65536 if restant is None else min(65536, restant))
            except OSError:
                chunk = b""
            if not chunk:
                h.close_connection = True                # the child ended before the end of its answer
                return "ok"
            last = time.monotonic()
            try:
                h.wfile.write(chunk)
            except OSError:
                h.close_connection = True
                return "ok"
            if restant is not None:
                restant -= len(chunk)
        return "ok"


    def _silent(self, last: float) -> bool:
        return self.inactivity_s is not None and time.monotonic() - last > self.inactivity_s


class Parent:
    """Everything the parent process holds, built apart from ``run`` so that tests can drive it."""

    class_general = GeneralChild               # gen/multi.py puts its own (``--multi``)

    def __init__(self, c: dict[str, Any], child_argv: list[str], host: str, port: int, auth: Any = None,
                 guard_host: Any = None, env: dict[str, str] | None = None,
                 inactivity_s: float | None = DEFAULT_IDLE_S, relay_factory: Any = None,
                 **surcharges: Any) -> None:
        self.c = c
        self.code = 0
        self.gate = gate.Gate()
        self.child = child.Child(c, child_argv, self.gate, env=env if env is not None else child_env(),
                                    fatal=self._fatal)
        self.general = self.class_general(c, self.child)
        distant.create_token(c["token_file"])
        g = self.general
        self.sup = gen_config.supervisor_from_env(flag=c["flag"], release=g.release, give_back=g.give_back,
                                                     cap=g.cap, parallel=g.parallel,
                                                     set_aside=g.set_aside, **surcharges)
        self.sup.pending_text = self.gate.blocked
        self.sup.generation_hold = g.generation_hold
        self.sup.priority_text = self.gate.level1
        self.sup.general_loaded = lambda: self.gate.state != gate.DE_COTE
        self.app = service.App(g)
        self.app.supervise = True                  # routes.py leaves the « general loaded » header to the supervisor
        self.app.auth = auth
        self.app.host_guard = guard_host
        self.relay = Relay(c, self.gate, self.child, self.sup, inactivity_s)
        self.app.relay_main = self.relay    # with ``relais_fabrique`` (gen/multi.py) the routes go through another object
        self.relay.parent = self                  # PLI 6: /health reads the movements and the activity of the models
        from pli.gen import movements
        self.watcher = movements.Watcher(self)
        if relay_factory is not None:
            self.relay = relay_factory(self)
        self.server = service.make_server(port, self.sup, self.app, host, relay=self.relay)
        self.port = self.server.server_address[1]
        self.url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{self.port}"
        # the child's web page (--web) reads the state of the general model here: GEN_PARENT_URL is no PLI_* name (those
        # enter the checkpoint key), so it changes nothing in the child's settings
        self.child.env = {**(self.child.env if self.child.env is not None else os.environ), "GEN_PARENT_URL": self.url}

    def _fatal(self, pattern: str) -> None:
        self.code = 1
        print(f"[gen] parent stops: {pattern}", flush=True)
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def start(self) -> None:
        self.child.clean_orphan()
        distant.write_json(self.c["service_json"], {"url": self.url, "pid": os.getpid()})
        self.child.start()
        self.watcher.start()

    def end(self) -> None:
        self.watcher.stop()
        self.child.stop()
        try:
            if (distant.read_json(self.c["service_json"]) or {}).get("pid") == os.getpid():
                os.unlink(self.c["service_json"])
        except OSError:
            pass
        self.sup.stop()
        self.server.server_close()


def child_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The child's environment: the parent's, without the setting that made it a parent. GEN_PARENT_PID tells the child
    not to become one itself (a pli.toml read by both would make it so); it is no PLI_* name: those enter the key of
    the saved conversations."""

    env = {k: v for k, v in (os.environ if environ is None else environ).items() if k != "PLI_RESEAU_SUPERVISE"}
    env["GEN_PARENT_PID"] = str(os.getpid())
    return env


def child_argv(argv_serve: list[str], port: int) -> list[str]:
    """The arguments of ``pli serve`` for the child: the same, without --supervise, on the internal port."""

    output: list[str] = []
    saute = False
    for a in argv_serve:
        if saute:                                # the value of --supervise-idle-timeout or --web-token-file
            saute = False
        elif a in ("--supervise-idle-timeout", "--web-token-file"):
            saute = True
        elif a not in ("--supervise", "--web") and not a.startswith(("--supervise-idle-timeout=", "--web-token-file=")):
            output.append(a)                     # PLI 6: the page is the parent's, the child keeps --config
    return [sys.executable, "-m", "pli", *output, "--host", "127.0.0.1", "--port", str(port)]


def preparer(args: Any, option: str = "--supervise") -> tuple[dict[str, Any], list[str]]:
    """The service configuration (PLI_GEN_CONFIG, ``"service"`` key) and the child's command line, from ``pli serve ...``."""

    serve_argv = getattr(args, "serve_argv", None)
    if serve_argv is None:
        raise ValueError(f"{option} needs the command line of `pli serve ...` (serve_argv): start it as `pli serve MODEL ... {option}`")
    path = os.environ.get("PLI_GEN_CONFIG", "")
    if os.environ.get("PLI_GEN") != "1" or not path:
        raise ValueError(f"{option} needs PLI_GEN=1 and PLI_GEN_CONFIG (docs/pli-gen.exemple.json)")
    with open(path, encoding="utf-8") as f:
        c = distant.config_service(compat_keys.english(json.load(f), path), path)
    if c is None:
        raise ValueError(f'{option} needs a "service" key in PLI_GEN_CONFIG')
    if c["child"]["port"] is None:
        c["child"]["port"] = int(args.port) + 1000
    if c["child"]["port"] == int(args.port):
        raise ValueError('"service"."enfant"."port" must differ from --port')
    return c, child_argv(list(serve_argv), c["child"]["port"])


def run(args: Any) -> int:
    c, argv = preparer(args)
    p = Parent(c, argv, args.host, int(args.port),
               auth=getattr(args, "auth", None), guard_host=getattr(args, "host_guard", None),
               inactivity_s=getattr(args, "supervise_idle_timeout", DEFAULT_IDLE_S))

    def end(signum: int, frame: Any) -> None:
        threading.Thread(target=p.server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGINT, end)
    ui = start_page(p, args)
    p.start()
    print(f"[gen] parent listening on {p.url} (general model: child on port {c['child']['port']}; "
          f"families: {', '.join(p.sup.families)})", flush=True)
    try:
        p.server.serve_forever()
    finally:
        p.end()
    restart_page(ui)
    return p.code


def start_page(p: Any, args: Any) -> Any:
    """PLI 6: the settings and monitoring page of the parent (``--web``), up while the child is set aside or loading."""

    if not getattr(args, "web", False):
        return None
    from pli.webui import parent_ui

    return parent_ui.start(p, args)


def restart_page(ui: Any) -> None:
    """After a clean stop: the same command again if the page asked for a reload (children already stopped)."""

    if ui is not None and getattr(ui.app, "restart", None):
        from pli.webui import restart

        restart.executer(ui.app.restart)
