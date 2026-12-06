"""PLI 7 (« pli mobile », Nicolas 25/11/2026 14:21): pairing of a client (the phone, another Hermes) with PLI, and the
link secured both ways without a public certificate authority.

- PLI makes its own certificate once (``~/.config/pli/appairage/cert.pem``, an EC P-256 key by ``openssl``, 10 years).
- ``pli pair`` shows a 6-digit PIN valid 5 minutes, the certificate's SHA-256 fingerprint and a link to put in a QR
  code (``pli://HOST:PORT?fp=...&pin=...&tls=PORT``). Only a digest of the PIN is kept (salted, one use).
- The client sends ``POST /ui/api/pair {"pin": ..., "nom": ..., "certificat": PEM?}``: with the right PIN it gets a
  new API key (a line « mobile-NAME: KEY » added to the server's ``--api-key-file``, read again by the server at once)
  and PLI's fingerprint, which it pins: the TLS port then needs no certificate authority. A client that sends its own
  certificate is added to the clients PLI accepts on the TLS port (mutual TLS for the calls back).
- ``PLI_TLS_PORT``: a second listener, same routes, over TLS with PLI's certificate (client certificates checked
  against the paired ones when it has any); empty or 0: none (the default). PLI 7.6: the TLS handshake happens in
  the connection's own thread (a slow client no longer holds the others' accept).
- ``PLI_TLS_NAMES`` (PLI 7.6, HTTPS for Hermes): the names and addresses written in the certificate when it is made
  (subjectAltName, comma-separated, e.g. ``c3po,c3po.home,192.168.1.72``), so a client that checks the host name
  against a trusted certificate (Hermes with the certificate in its CA bundle) accepts it; default: the short host
  name, localhost and 127.0.0.1. A certificate already made keeps its names (delete it to make a new one: paired
  clients then pair again).
- ``pli pair --annoncer`` (or ``PLI_BONJOUR=1`` at serve) announces ``_pli._tcp`` on the network with macOS's
  ``dns-sd``, so a client finds PLI by a network scan.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from pli import compat_keys

PIN_DURATION_S = 300
NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")


def directory() -> Path:
    d = Path(os.environ.get("PLI_PAIRING_DIR", "~/.config/pli/appairage")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)  # 0o700: owner only; nosemgrep: python.lang.security.audit.insecure-file-permissions.insecure-file-permissions
    return d


def certificate(d: Path | None = None, name: str | None = None) -> tuple[Path, Path]:
    """(cert.pem, key.pem), made once with openssl (EC P-256, self-signed, 10 years)."""

    d = d or directory()
    cert, key = d / "cert.pem", d / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    court = socket.gethostname().split('.')[0]
    subject = f"/CN=pli-{name or court}"
    subprocess.run(["/usr/bin/openssl" if os.path.exists("/usr/bin/openssl") else "openssl", "req", "-x509",
                    "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-days", "3650", "-subj", subject,
                    "-addext", "subjectAltName=" + san_names(os.environ.get("PLI_TLS_NAMES", ""), court),
                    "-addext", "basicConstraints=critical,CA:TRUE",
                    "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
    os.chmod(key, 0o600)
    return cert, key


def san_names(listing: str, court: str) -> str:
    """subjectAltName of the certificate: DNS names and IP addresses (PLI_TLS_NAMES, else the host, localhost)."""

    import ipaddress
    names = [x.strip() for x in listing.split(",") if x.strip()] or [court, "localhost", "127.0.0.1"]
    parts = []
    for n in dict.fromkeys(names):
        try:
            ipaddress.ip_address(n)
            parts.append(f"IP:{n}")
        except ValueError:
            if not re.fullmatch(r"[A-Za-z0-9.-]{1,253}", n):
                raise ValueError(f"PLI_TLS_NAMES: {n!r} is neither a host name nor an address")
            parts.append(f"DNS:{n}")
    return ",".join(parts)


def fingerprint(cert_pem: str) -> str:
    der = ssl.PEM_cert_to_DER_cert(cert_pem)
    return hashlib.sha256(der).hexdigest()


def _state(d: Path) -> Path:
    return d / "pin.json"


def new_pin(d: Path | None = None, duration_s: int = PIN_DURATION_S) -> str:
    d = d or directory()
    pin = f"{secrets.randbelow(10**6):06d}"
    sel = secrets.token_hex(16)
    f = _state(d)
    f.write_text(json.dumps({"sel": sel, "hash": hashlib.sha256((sel + pin).encode()).hexdigest(),
                             "expire": time.time() + duration_s, "tries": 0}))
    os.chmod(f, 0o600)
    return pin


def check_pin(pin: str, d: Path | None = None) -> bool:
    """One use; at most 5 wrong tries, then the PIN is gone (ask a new one with pli pair)."""

    d = d or directory()
    f = _state(d)
    try:
        e = compat_keys.english(json.loads(f.read_text()), str(f), warn=False)
    except (OSError, ValueError):
        return False
    if time.time() > float(e.get("expire", 0)) or int(e.get("tries", 0)) >= 5:
        f.unlink(missing_ok=True)
        return False
    bon = hmac.compare_digest(hashlib.sha256((e["sel"] + str(pin)).encode()).hexdigest(), e["hash"])
    if bon:
        f.unlink(missing_ok=True)
    else:
        e["tries"] = int(e.get("tries", 0)) + 1
        f.write_text(json.dumps(e))
    return bon


def pair(pin: str, name: str, keys_file: str | None, cert_client: str | None = None,
             d: Path | None = None) -> dict[str, Any]:
    """The pairing itself; raises ValueError with a message for the client."""

    d = d or directory()
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError("nom: 1 to 32 lowercase letters, digits, . _ -")
    if not keys_file:
        raise ValueError("this server reads no API key file (--api-key-file): pairing gives a key, so it needs one")
    if not check_pin(str(pin), d):
        raise PermissionError("wrong or expired PIN (ask a new one with pli pair)")
    cert, _ = certificate(d)
    key = secrets.token_urlsafe(32)
    path = Path(keys_file).expanduser()
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"mobile-{name}: {key}\n")
    os.chmod(path, 0o600)
    if cert_client:
        fingerprint(cert_client)                           # refuses what is not a certificate
        with open(d / "clients.pem", "a", encoding="utf-8") as f:
            f.write(cert_client.strip() + "\n")
        os.chmod(d / "clients.pem", 0o600)
    port = os.environ.get("PLI_TLS_PORT", "").strip()
    return {"key": key, "label": f"mobile-{name}", "fingerprint": fingerprint(cert.read_text()),
            "port_tls": int(port) if port.isdigit() and int(port) else None}


def tls_context(d: Path | None = None) -> ssl.SSLContext:
    d = d or directory()
    cert, key = certificate(d)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(cert), str(key))
    clients = d / "clients.pem"
    if clients.exists() and clients.stat().st_size:
        ctx.load_verify_locations(str(clients))
        ctx.verify_mode = ssl.CERT_OPTIONAL             # the API key still decides; a paired certificate is checked
    return ctx


def start_tls(server: Any, host: str, port: int | None = None) -> Any:
    """A second listener with the same routes over TLS (PLI_TLS_PORT); the new server, or None."""

    if port is None:
        v = os.environ.get("PLI_TLS_PORT", "").strip()
        port = int(v) if v.isdigit() else 0
    if not port:
        return None
    ctx = tls_context()
    base = server.__class__

    class TLSServer(base):                             # PLI 7.6: the handshake in the connection's thread
        def get_request(self):
            raw, address = self.socket.accept()
            return ctx.wrap_socket(raw, server_side=True, do_handshake_on_connect=False), address

    other = TLSServer((host, int(port)), server.RequestHandlerClass)
    for attr in ("app", "routeur"):                     # what some handlers read from their server
        if hasattr(server, attr):
            setattr(other, attr, getattr(server, attr))
    threading.Thread(target=other.serve_forever, name="pli-tls", daemon=True).start()
    print(f"[pli] TLS listener on {host}:{port} (certificate {fingerprint(certificate()[0].read_text())[:16]}...)", flush=True)
    return other


def announce(port: int, name: str | None = None) -> subprocess.Popen | None:
    """Bonjour/mDNS: « _pli._tcp » on the network (macOS dns-sd), so a client finds PLI by a scan."""

    if not os.path.exists("/usr/bin/dns-sd"):
        return None
    tls = os.environ.get("PLI_TLS_PORT", "").strip()
    txt = [f"fp={fingerprint(certificate()[0].read_text())[:32]}"] + ([f"tls={tls}"] if tls.isdigit() and int(tls) else [])
    return subprocess.Popen(["/usr/bin/dns-sd", "-R", name or f"PLI {socket.gethostname().split('.')[0]}", "_pli._tcp",
                             "local", str(port), *txt], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def pair_ant(url: str, pin: str, name: str, fingerprint: str, key_file: str) -> dict[str, Any]:
    """PLI 7.6 (pli ant): pairs THIS computer with a PLI of the network that showed ``pin`` and ``empreinte`` (pli pair
    there). The TLS link is checked against that fingerprint before the PIN leaves; the key received is written to
    ``fichier_cle`` (mode 600). Returns the [[modele]] block for multi.toml."""

    from urllib.parse import urlsplit
    from pli.gen import distant
    u = urlsplit(url)
    if u.scheme != "https" or not u.hostname or not u.port:
        raise ValueError("url: https://HOST:TLS_PORT (the PLI_TLS_PORT of the ant)")
    body = json.dumps({"pin": str(pin), "name": name}).encode()
    code, _, d = distant.call(url, "POST", "/ui/api/pair", body, {"Content-Type": "application/json"}, 15.0,
                               fingerprint=fingerprint)
    r = json.loads(d or b"{}")
    if code != 200:
        raise PermissionError(f"pairing refused ({code}): {r.get('error') or r}")
    if str(r.get("fingerprint", "")).lower() != fingerprint.lower().replace(":", ""):
        raise PermissionError("the ant answered with another certificate than the one shown")
    path = Path(key_file).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r["key"] + "\n")
    os.chmod(path, 0o600)
    return {"key_file": str(path), "label": r.get("label"),
            "block": (f'[[modele]]\nnom = "ant-{u.hostname}"\ntype = "reseau"\nurl = "{url}"\n'
                     f'empreinte = "{fingerprint.lower()}"\ncle_fichier = "{path}"\n')}


def command(a: argparse.Namespace) -> int:
    d = directory()
    cert, _ = certificate(d)
    fp = fingerprint(cert.read_text())
    pin = new_pin(d, a.minutes * 60)
    host = a.host or socket.gethostname()
    tls = os.environ.get("PLI_TLS_PORT", "").strip()
    link = f"pli://{host}:{a.port}?fp={fp}&pin={pin}" + (f"&tls={tls}" if tls.isdigit() and int(tls) else "")
    print(f"PIN: {pin}  (valid {a.minutes} min, one use)")
    print(f"certificate fingerprint (SHA-256): {fp}")
    print(f"link for a QR code: {link}")
    print("the client sends POST /ui/api/pair {\"pin\", \"nom\", \"certificat\"?} and pins the fingerprint")
    if a.announce:
        p = announce(a.port)
        if p is not None:
            print("announced on the network (_pli._tcp) until Ctrl-C")
            try:
                p.wait()
            except KeyboardInterrupt:
                p.terminate()
    return 0


def register(commands) -> None:
    p = commands.add_parser("pair", help="pair a client (phone, Hermes): PIN, certificate fingerprint, QR link")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", "--hote", dest='host', help="name or address the client uses (default: this Mac's name)")
    p.add_argument("--minutes", type=int, default=5)
    p.add_argument("--announce", "--annoncer", dest='announce', action="store_true", help="also announce PLI on the network (Bonjour) until Ctrl-C")
    p.set_defaults(func=command)
    q = commands.add_parser("ant-pair", help="pair THIS computer with a pli ant (the PIN and fingerprint its pli pair showed)")
    q.add_argument("url", help="https://HOST:TLS_PORT of the ant (its PLI_TLS_PORT)")
    q.add_argument("--pin", required=True)
    q.add_argument("--fingerprint", "--empreinte", dest='fingerprint', required=True, help="the certificate fingerprint the ant showed (SHA-256, hex)")
    q.add_argument("--name", "--nom", dest='name', default=socket.gethostname().split(".")[0].lower(), help="name this computer gets on the ant")
    q.add_argument("--key-file", "--cle-fichier", dest='key_file', required=True, help="where the key received is written (mode 600)")
    q.set_defaults(func=lambda a: _ant_command(a))


def _ant_command(a: argparse.Namespace) -> int:
    try:
        r = pair_ant(a.url, a.pin, a.name, a.fingerprint, a.key_file)
    except (OSError, ValueError, PermissionError) as exc:
        print(f"[pli] ant-pair: {exc}", file=sys.stderr)
        return 1
    print(f"paired as {r['label']}; key written to {r['key_file']}")
    print("block for multi.toml (then ant_vers = its name, with aiguillage = true):")
    print(r["block"])
    return 0
