"""PLI 7 (pli mobile): pairing with a PIN, PLI's own certificate pinned by the client, the TLS listener."""

import hashlib
import json
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pli import pairing
from pli.server.authentication import KeyStore


def test_certificate_pin_and_pairing(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_PAIRING_DIR", str(tmp_path / "ap"))
    d = pairing.directory()
    cert, key = pairing.certificate(d)
    assert cert.exists() and oct(key.stat().st_mode & 0o777) == "0o600"
    fp = pairing.fingerprint(cert.read_text())
    assert len(fp) == 64 and pairing.certificate(d) == (cert, key)              # made once
    pin = pairing.new_pin(d)
    assert len(pin) == 6 and pin not in (d / "pin.json").read_text()          # only a digest is kept
    keys = tmp_path / "cles"
    keys.write_text("hermes: ancienne\n")
    keys.chmod(0o600)
    with pytest.raises(ValueError):
        pairing.pair(pin, "Mauvais Nom", str(keys), d=d)
    with pytest.raises(PermissionError):
        pairing.pair("000000" if pin != "000000" else "111111", "m10", str(keys), d=d)
    r = pairing.pair(pin, "m10", str(keys), d=d)
    assert r["fingerprint"] == fp and r["label"] == "mobile-m10"
    store = KeyStore(key_file=str(keys))
    assert store.match({"Authorization": f"Bearer {r['key']}"}) and store.match({"Authorization": "Bearer ancienne"})
    with pytest.raises(PermissionError):                                       # one use
        pairing.pair(pin, "m10", str(keys), d=d)


def test_pin_expires_and_tries_are_limited(tmp_path):
    pin = pairing.new_pin(tmp_path, duration_s=-1)
    assert pairing.check_pin(pin, tmp_path) is False
    pin = pairing.new_pin(tmp_path)
    fake = "123456" if pin != "123456" else "654321"
    for _ in range(5):
        assert pairing.check_pin(fake, tmp_path) is False
    assert pairing.check_pin(pin, tmp_path) is False                      # gone after 5 wrong tries


def test_tls_listener_with_the_pinned_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_PAIRING_DIR", str(tmp_path / "ap"))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
    base = ThreadingHTTPServer(("127.0.0.1", 0), H)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    tls = pairing.start_tls(base, "127.0.0.1", port)
    try:
        fp = pairing.fingerprint(pairing.certificate()[0].read_text())
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE                          # no authority: the client checks the fingerprint
        with socket.create_connection(("127.0.0.1", port), timeout=5) as raw, ctx.wrap_socket(raw) as c:
            assert hashlib.sha256(c.getpeercert(binary_form=True)).hexdigest() == fp
            c.sendall(b"GET / HTTP/1.0\r\n\r\n")
            assert b"200" in c.recv(100)
    finally:
        tls.shutdown()
    assert pairing.start_tls(base, "127.0.0.1", 0) is None
