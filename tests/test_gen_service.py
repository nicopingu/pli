"""PLI 5.7: generation service apart from the general model (gen/distant.py, gen/service.py), with fake servers."""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pli.gen import distant, service


def server(gestion):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _rep(self, code, d):
            b = json.dumps(d).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._rep(*gestion(self, "GET", b""))

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self._rep(*gestion(self, "POST", self.rfile.read(n) if n else b""))

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


@pytest.fixture
def conf(tmp_path):
    path = tmp_path / "pli-gen.json"
    key = tmp_path / "llama.key"
    key.write_text("cle-secrete")
    c = distant.config_service({"service": {"llama_swap": {"key_file": str(key), "model": "qwen"},
                                            "return_wait_s": 5}}, str(path))
    return c


def test_default_paths(conf, tmp_path):
    assert conf["service_json"] == str(tmp_path / "service.json") and conf["de_cote"] == str(tmp_path / "general.de-cote")
    assert conf["flag"] == str(tmp_path / "general.drapeau") and conf["llama_swap"]["url"] == "http://127.0.0.1:8080"
    assert distant.config_service({}, str(tmp_path / "x.json")) is None


def test_remote_relays_and_reads_state(conf):
    vus = []

    def gestion(h, m, body):
        vus.append((m, h.path, body))
        if h.path == "/health":
            return 200, {"status": "ok", "gen": {"image": {"state": "pret", "running": 1}}}
        return 200, {"data": [{"b64_json": "x"}]}

    s, url = server(gestion)
    d = distant.RemoteSupervisor(conf)
    assert d.relay("image", "POST", "/v1/images/generations", {}, b"{}")[0] == 503      # no service yet
    distant.write_json(conf["service_json"], {"url": url, "pid": os.getpid()})
    code, _, body = d.relay("image", "POST", "/v1/images/generations", {"Host": "x"}, b'{"prompt":"p"}')
    assert code == 200 and json.loads(body)["data"][0]["b64_json"] == "x" and vus[-1][2] == b'{"prompt":"p"}'
    assert d.child_state("image")["running"] == 1 and "image" in d.families
    s.shutdown()


def test_flag_counts_requests(conf):
    d = distant.RemoteSupervisor(conf)
    d.general_start(); d.general_start(); d.general_end()
    assert os.path.exists(conf["flag"])
    d.general_end()
    assert not os.path.exists(conf["flag"])


def test_set_aside_then_back(conf):
    appels = []
    retour = threading.Event()

    def llama(h, m, body):
        appels.append((m, h.path, h.headers.get("Authorization")))
        if h.path == "/api/models/unload/qwen":
            os.unlink(conf["general_json"])          # its launcher removes the address when the model stops
        if h.path == "/upstream/qwen/health":
            retour.set()
        return 200, {"msg": "ok"}

    def general(h, m, body):
        return 200, {"status": "ok", "memory": {"footprint": 30 * 2**30}}

    sl, url_l = server(llama)
    sg, url_g = server(general)
    conf["llama_swap"]["url"] = url_l
    distant.write_json(conf["general_json"], {"url": url_g, "pid": os.getpid()})
    g = service.General(conf)
    assert g.set_aside(5 * 2**30) == 30 * 2**30
    assert os.path.exists(conf["de_cote"]) and g._de_cote and g.set_asides == 1
    assert appels[0] == ("POST", "/api/models/unload/qwen", "Bearer cle-secrete")
    g.give_back()                                         # no general model: only the return through llama-swap
    assert not os.path.exists(conf["de_cote"]) and retour.wait(5)
    sl.shutdown(); sg.shutdown()


def test_set_aside_refused_without_llama_swap(conf):
    conf["llama_swap"]["key_file"] = ""
    assert service.General(conf).set_aside(2**30) == 0


def test_general_memory_per_token(conf):
    class Memory:
        def __init__(self):
            self.vu = []

        def release_for_gen(self, o):
            self.vu.append(("liberer", o)); return o // 2

        def cap_for_gen(self, required=None, free=None, family=None):
            self.vu.append(("plafonner",)); return True

        def give_back_after_gen(self):
            self.vu.append(("rendre",))

        def limit_parallel(self, n):
            self.vu.append(("parallele", n))

    m = Memory()
    assert distant.reply_memory(m, "liberer", {"nbytes": 10}) == {"result": 5}
    assert distant.reply_memory(m, "parallele", {"n": 1}) == {"result": True}
    assert distant.reply_memory(m, "parallele", {}) == {"result": True}
    assert m.vu[-1] == ("parallele", None)
    with pytest.raises(ValueError):
        distant.reply_memory(m, "detruire", {})
    j = distant.create_token(conf["token_file"])
    assert distant.token(conf["token_file"]) == j and oct(os.stat(conf["token_file"]).st_mode & 0o777) == "0o600"
