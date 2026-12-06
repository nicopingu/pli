"""HTTP server generation routes (PLI 5, step 1): behind PLI_GEN=1, simulated child processes."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import pli
from pli.server.authentication import KeyStore
from pli.server.http import Server, make_handler

SRC = str(Path(pli.__file__).resolve().parent.parent)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server(app):
    srv = Server(("127.0.0.1", 0), make_handler(app))
    worker = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    worker.start()
    try:
        yield srv.server_port
    finally:
        srv.shutdown()
        srv.server_close()
        worker.join(2)
        gen = getattr(app, "gen", None)
        if gen is not None and hasattr(gen, "stop"):
            gen.stop()


def request(port, path, body=b"{}", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        c.request("POST", path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    finally:
        c.close()


def make_app(**plus):
    return SimpleNamespace(served="f", served_name="f", model_ids=["f"], max_batch_size=1, auth=None, **plus)


@pytest.fixture
def config(tmp_path, monkeypatch):
    def fam(name):
        return {"argv": ["{python}", "-m", "pli.gen.child_sim", "--port", "{port}"], "port": free_port(),
                "memory_gb": 0, "sante_delai_s": 20}
    path = tmp_path / "gen.json"
    path.write_text(json.dumps({"reserve_gb": 0, "families": {"audio": fam("audio"), "image": fam("image")}}))
    monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
    monkeypatch.setenv("PLI_GEN_RESERVE_GO", "0")
    monkeypatch.setenv("PYTHONPATH", SRC)
    return path


def test_without_pli_gen_generation_routes_are_unknown(monkeypatch, config):
    monkeypatch.delenv("PLI_GEN", raising=False)
    with server(make_app()) as port:
        for path in ("/v1/images/generations", "/v1/audio/speech", "/v1/audio/transcriptions", "/v1/images/edits"):
            code, _, body = request(port, path)
            assert code == 404 and json.loads(body) == {"error": {"message": f"unknown path {path}"}}


def test_with_pli_gen_the_four_routes_reach_the_child(monkeypatch, config):
    monkeypatch.setenv("PLI_GEN", "1")
    with server(make_app()) as port:
        code, _, body = request(port, "/v1/images/generations", b'{"prompt": "chat"}')
        assert code == 200 and json.loads(body)["data"][0]["b64_json"]
        assert request(port, "/v1/images/edits")[0] == 200
        code, type_, body = request(port, "/v1/audio/speech")
        assert code == 200 and type_ == "audio/wav" and body.startswith(b"RIFF")
        assert json.loads(request(port, "/v1/audio/transcriptions")[2]) == {"text": "simulated text"}


def test_same_authentication_as_other_v1_routes(monkeypatch, config):
    monkeypatch.setenv("PLI_GEN", "1")
    app = make_app()
    app.auth = KeyStore(["cle-test"])
    with server(app) as port:
        code, _, body = request(port, "/v1/images/generations")
        assert code == 401 and json.loads(body)["error"]["code"] == "invalid_api_key"
        assert request(port, "/v1/images/generations", headers={"Authorization": "Bearer cle-test"})[0] == 200
        # without /v1 the route is not routed: it therefore does not bypass the guard
        assert request(port, "/images/generations", headers={"Authorization": "Bearer cle-test"})[0] == 404


def test_general_model_requests_set_and_clear_the_flag(monkeypatch, config):
    monkeypatch.setenv("PLI_GEN", "1")
    appels = []
    gen = SimpleNamespace(general_start=lambda: appels.append("debut"), general_end=lambda: appels.append("fin"))
    with server(make_app(gen=gen)) as port:
        request(port, "/v1/chat/completions", b"{}")       # refused by the general model, the flag turned anyway
        assert appels == ["debut", "fin"]
        request(port, "/v1/messages", b"{}")
        assert appels == ["debut", "fin", "debut", "fin"]
