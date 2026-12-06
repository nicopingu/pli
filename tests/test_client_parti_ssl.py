"""PLI 7.6.13 : le contrôle « le client est-il parti ? » ne plante plus sur une connexion HTTPS (SSLSocket)."""

import socket
import ssl
import threading

from pli.gen import parent


def test_a_socket_that_refuses_the_peek_does_not_make_the_client_leave():
    class Refusal:
        def recv(self, n, flags=0):
            raise ValueError("non-zero flags not allowed")
    assert parent.Relay._client_gone(Refusal()) is False


def test_ssl_socket_ouverte_then_fermee(tmp_path):
    import subprocess
    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    r = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
                        "-days", "1", "-subj", "/CN=localhost"], capture_output=True)
    if r.returncode != 0:
        import pytest
        pytest.skip("openssl absent")
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    ctx_s = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx_s.load_cert_chain(str(cert), str(key))
    pris = {}

    def accept():
        c, _ = srv.accept()
        pris["s"] = ctx_s.wrap_socket(c, server_side=True)
    t = threading.Thread(target=accept); t.start()
    ctx_c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); ctx_c.check_hostname = False; ctx_c.verify_mode = ssl.CERT_NONE
    cli = ctx_c.wrap_socket(socket.create_connection(("127.0.0.1", port)))
    t.join(5)
    server = pris["s"]
    server.settimeout(2)
    cli.sendall(b"x")                         # des données en attente : le client est là
    assert parent.Relay._client_gone(server) is False
    cli.close()
