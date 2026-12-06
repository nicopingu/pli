"""PLI 7.6 (pli ant): TLS to a PLI of the network, its certificate pinned by its fingerprint; the pairing client."""

from __future__ import annotations

import json
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pli import pairing
from pli.gen import distant, multi


@pytest.fixture
def tls_server(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_PAIRING_DIR", str(tmp_path / "pair"))
    vus = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _rep(self, code, d):
            b = json.dumps(d).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            vus.append((self.path, self.headers.get("Authorization")))
            self._rep(200, {"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            vus.append((self.path, body))
            try:
                self._rep(200, pairing.pair(body["pin"], body["name"], str(tmp_path / "cles")))
            except PermissionError as e:
                self._rep(403, {"error": str(e)})

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.socket = pairing.tls_context().wrap_socket(s.socket, server_side=True)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    fp = pairing.fingerprint(pairing.certificate()[0].read_text())
    yield s.server_address[1], fp, vus
    s.shutdown()


def test_good_fingerprint(tls_server):
    port, fp, vus = tls_server
    code, _, d = distant.call(f"https://127.0.0.1:{port}", "GET", "/health", en_tetes={"Authorization": "Bearer k"},
                               delay_s=5, fingerprint=fp)
    assert code == 200 and json.loads(d)["status"] == "ok" and vus[-1] == ("/health", "Bearer k")


def test_wrong_fingerprint_refused(tls_server):
    port, fp, vus = tls_server
    with pytest.raises(ssl.SSLError, match="not the paired one"):
        distant.call(f"https://127.0.0.1:{port}", "GET", "/health", delay_s=5, fingerprint="0" * 64)
    assert vus == []                                     # nothing was sent to an unknown server


def test_ant_pairing(tls_server, tmp_path):
    port, fp, vus = tls_server
    pin = pairing.new_pin()
    r = pairing.pair_ant(f"https://127.0.0.1:{port}", pin, "c3po", fp, str(tmp_path / "ant.key"))
    key = (tmp_path / "ant.key").read_text().strip()
    assert key and f"mobile-c3po: {key}" in (tmp_path / "cles").read_text()
    assert (tmp_path / "ant.key").stat().st_mode & 0o777 == 0o600
    assert 'type = "reseau"' in r["block"] and fp in r["block"]
    with pytest.raises(PermissionError):                 # one use
        pairing.pair_ant(f"https://127.0.0.1:{port}", pin, "c3po", fp, str(tmp_path / "ant2.key"))


def test_config_https_requires_fingerprint(tmp_path):
    f = tmp_path / "multi.toml"
    base = f'[multi]\ndossier_etat = "{tmp_path / "etat"}"\n[principal]\nnom = "qwen"\n[[modele]]\nnom = "ant"\ntype = "reseau"\n'
    f.write_text(base + 'url = "https://luke:8443"\n')
    with pytest.raises(ValueError, match="empreinte"):
        multi.load_config(str(f))
    f.write_text(base + 'url = "https://luke:8443"\nempreinte = "' + "ab" * 32 + '"\ncle_fichier = "~/k"\n')
    m = [x for x in multi.load_config(str(f))["models"] if x["name"] == "ant"][0]
    assert m["tls"] and m["fingerprint"] == "ab" * 32 and not m["key_file"].startswith("~")


def test_relay_to_an_ant_over_tls(tls_server):
    import email.message
    import io
    import socket
    from types import SimpleNamespace
    from pli.gen import external

    port, fp, vus = tls_server
    ext = external.Distant({"name": "ant", "host": "127.0.0.1", "port": port, "tls": True, "fingerprint": fp})
    r = multi.ExternalRelay(ext, 5.0, None)
    a, b = socket.socketpair()
    h = SimpleNamespace(command="GET", path="/health", headers=email.message.Message(), connection=a,
                        wfile=io.BytesIO(), close_connection=False)
    assert r._relay(h, "GET", b"", None) == "ok"
    assert h.wfile.getvalue().startswith(b"HTTP/1.0 200") and b'"status": "ok"' in h.wfile.getvalue()
    a.close(); b.close()


def test_ant_pair_prints_label_and_key(monkeypatch, capsys):
    import argparse
    from pli import pairing
    monkeypatch.setattr(pairing, "pair_ant", lambda *a: {"label": "ant-c3po", "key_file": "/tmp/k", "block": "[[modele]]"})
    a = argparse.Namespace(url="https://h:8443", pin="1", name="c3po", fingerprint="ab", key_file="/tmp/k")
    assert pairing._ant_command(a) == 0
    out = capsys.readouterr().out
    assert "paired as ant-c3po; key written to /tmp/k" in out and "[[modele]]" in out



def test_certificate_names_for_hermes(tmp_path, monkeypatch):
    import subprocess
    from pli import pairing
    assert pairing.san_names("c3po, c3po.home,192.168.1.72", "x") == "DNS:c3po,DNS:c3po.home,IP:192.168.1.72"
    assert pairing.san_names("", "c3po") == "DNS:c3po,DNS:localhost,IP:127.0.0.1"
    monkeypatch.setenv("PLI_TLS_NAMES", "c3po,192.168.1.72")
    cert, _ = pairing.certificate(tmp_path)
    txt = subprocess.run(["openssl", "x509", "-in", str(cert), "-noout", "-text"], capture_output=True, text=True).stdout
    assert "DNS:c3po" in txt and "IP Address:192.168.1.72" in txt


def test_tls_listener_serves_with_the_handshake_in_the_thread(tmp_path, monkeypatch):
    import http.server, ssl, threading, urllib.request
    from pli import pairing
    monkeypatch.setenv("PLI_PAIRING_DIR", str(tmp_path))
    monkeypatch.setenv("PLI_TLS_NAMES", "localhost,127.0.0.1")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    base = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    other = pairing.start_tls(base, "127.0.0.1", port)
    try:
        lent = socket.create_connection(("127.0.0.1", port))      # a client that never shakes hands
        ctx = ssl.create_default_context(cafile=str(tmp_path / "cert.pem"))
        r = urllib.request.urlopen(f"https://127.0.0.1:{port}/", context=ctx, timeout=10)
        assert r.read() == b"ok"                                  # served, host name checked against the certificate
        lent.close()
    finally:
        other.shutdown(); other.server_close(); base.server_close()



def test_ehostunreach_on_macos_names_the_local_network_permission(monkeypatch):
    import errno, sys
    from pli.gen import distant, external
    def refuse(*a, **k):
        raise OSError(errno.EHOSTUNREACH if sys.platform == "darwin" else 65, "No route to host")
    monkeypatch.setattr(distant, "call", refuse)
    x = external.Distant({"name": "ant", "host": "h", "port": 1, "tls": False})
    assert x.sain() is False
    if sys.platform == "darwin":
        assert "Local Network" in x.error
