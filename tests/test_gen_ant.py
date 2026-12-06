"""PLI 7 (pli ant): a model of another computer (type reseau) and simple turns sent to it while the 27B is busy."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from pli.gen import routing, external, multi


def server(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            state["auth"] = self.headers.get("Authorization")
            self.send_response(200 if state.get("sain", True) else 503)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def test_distant_watches_health_with_its_key(monkeypatch):
    state = {}
    s = server(state)
    try:
        d = external.Distant({"name": "luke", "host": "127.0.0.1", "port": s.server_port, "key_env": "CLE_LUKE"},
                            environ={"CLE_LUKE": "secret"})
        assert d.url() == f"http://127.0.0.1:{s.server_port}" and d.headers() == {"Authorization": "Bearer secret"}
        assert d.assurer(0.0) is True and state["auth"] == "Bearer secret" and d.state == external.READY
        state["sain"] = False
        d._was_read = 0.0
        assert d.assurer(0.0) is False and d.state == external.FAILURE
        d.stop(); d.clean_orphan()                          # nothing to stop
        assert d.pid() is None and d.snapshot()["host"] == "127.0.0.1"
    finally:
        s.shutdown()


def _write(tmp_path, text):
    f = tmp_path / "m.toml"
    f.write_text(text)
    return str(f)


BASE = ('[multi]\naiguillage = true\nexperimental = ["ants"]\nant_vers = "luke"\n[principal]\nnom = "qwen"\n'
        '[[modele]]\nnom = "aiguilleur"\ntype = "pli"\nport = 9100\nmodele = "/m/lfm"\n'
        '[[modele]]\nnom = "luke"\ntype = "reseau"\nurl = "http://luke.home:8080"\ncle_env = "CLE"\nnom_amont = "qwen-9b"\n')


def test_config_of_a_network_model_and_of_the_ant(tmp_path):
    c = multi.load_config(_write(tmp_path, BASE))
    luke = next(m for m in c["models"] if m["name"] == "luke")
    assert luke["type"] == "reseau" and luke["host"] == "luke.home" and luke["port"] == 8080 and luke["upstream_name"] == "qwen-9b"
    assert c["multi"]["ant_to"] == "luke" and c["multi"]["ant_busy_min"] == 1
    with pytest.raises(ValueError, match="url"):
        multi.load_config(_write(tmp_path, BASE.replace('url = "http://luke.home:8080"', 'url = "luke"')))
    with pytest.raises(ValueError, match="aiguillage"):
        multi.load_config(_write(tmp_path, BASE.replace("aiguillage = true", "aiguillage = false")))
    with pytest.raises(ValueError, match="ant_vers"):
        multi.load_config(_write(tmp_path, BASE.replace('ant_vers = "luke"', 'ant_vers = "qwen"')))


class _H:
    command = "POST"
    path = "/v1/chat/completions"


def test_simple_turn_goes_to_the_ant_only_while_the_27b_is_busy(monkeypatch):
    import collections
    r = multi.Router.__new__(multi.Router)
    r.m = {"routing": True, "route_to": "aiguilleur", "routing_threshold": 0.3, "routing_max_bytes": 10_000,
           "routing_mode": "classer", "ant_to": "luke", "ant_busy_min": 1}
    r.main_name = "qwen"
    r.relay_ext = {"aiguilleur": SimpleNamespace(ext=SimpleNamespace(port=1))}
    r.external_state = lambda name: "ready"
    r._lock = threading.Lock()
    r._aiguillages = collections.OrderedDict()
    r.log = []
    r._log = lambda ev, **c: r.log.append((ev, c))
    r.fourmis = 0
    occupation = {"running": 0, "pending": 0}
    r.p = SimpleNamespace(gate=SimpleNamespace(snapshot=lambda: dict(occupation)))
    r.externes = {"luke": SimpleNamespace(assurer=lambda d: True)}
    decision = {"route": "answer", "task": 0.0, "small": True, "ms": 40}
    monkeypatch.setattr(routing, "decider", lambda port, text, threshold: dict(decision))
    champs = {"messages": [{"role": "user", "content": "bonjour"}]}
    assert r._ant(_H(), champs, b"{}") is None                        # idle 27B: it answers
    occupation["running"] = 1
    assert r._ant(_H(), champs, b"{}") == "luke" and r.fourmis == 1
    decision.update(route="task", small=False, task=0.9)
    assert r._ant(_H(), {"messages": [{"role": "user", "content": "corrige le bug"}]}, b"{}") is None
    r.externes = {"luke": SimpleNamespace(assurer=lambda d: False)}      # luke unreachable: stays on c3po
    assert r._ant(_H(), champs, b"{}") is None



def test_the_least_loaded_ant_that_answers_takes_the_turn():
    """PLI 7.6 (Nicolas 28/11: dynamic, by load, over several ants)."""
    r = multi.Router.__new__(multi.Router)
    r.m = {"ants": ["luke", "leia", "han"], "ant_to": "auto", "ant_busy_min": 1}
    ant = lambda ok, running, slots=2, envoyes=0: SimpleNamespace(assurer=lambda d: ok, running=running, parallel=slots,
                                                                  envoyes=envoyes)
    r.externes = {"luke": ant(True, 1), "leia": ant(True, 0, envoyes=5), "han": ant(False, 0)}
    assert r.choose_ant() == "leia"                     # han does not answer; leia has a free place and no turn running
    r.externes["leia"].running = 2
    assert r.choose_ant() == "luke"                     # leia full
    r.externes["luke"].running = 2
    assert r.choose_ant() is None                       # every place taken: the turn stays on c3po


def test_ant_to_auto_takes_every_network_model(tmp_path):
    text = BASE.replace('ant_vers = "luke"', 'ant_vers = "auto"')
    c = multi.load_config(_write(tmp_path, text))
    assert c["multi"]["ants"] == ["luke"] and c["multi"]["ant_to"] == "auto"


def test_the_ants_are_off_unless_named_experimental(tmp_path, capsys):
    """Nicolas 05/12/2026: the ants stay in PLI as an experimental feature, off by default."""

    c = multi.load_config(_write(tmp_path, BASE.replace('experimental = ["ants"]\n', "")))
    assert c["multi"]["ants"] == [] and c["multi"]["ant_to"] == "" and "experimental" in capsys.readouterr().out
