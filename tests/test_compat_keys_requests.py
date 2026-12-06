"""PLI 7.7: a client that still sends the 7.6 field names is understood on PLI's own routes (pli72, 04/12/2026)."""

from contextlib import contextmanager
import http.client
import json
import threading
from types import SimpleNamespace

from pli.server.http import Server, make_handler


@contextmanager
def serving(app):
    app.served, app.served_name, app.model_ids, app.max_batch_size, app.auth = "fixture", "fixture", ["fixture"], 1, None
    server = Server(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def post(port, path, body):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        client.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        response = client.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    finally:
        client.close()


def test_choose_reads_the_76_names_and_keeps_the_users_words():
    seen = []
    app = SimpleNamespace(choose=lambda body: seen.append(body) or {"choice": "a"})
    with serving(app) as port:
        code, reply = post(port, "/v1/pli/choisir", {
            "messages": [{"role": "user", "content": "salut", "nom": "Paul"}],
            "options": ["reponse", "tache"], "prefixe_sortie": '{"route": "', "modele": "aiguilleur", "priorite": 2})
    assert code == 200 and reply["choice"] == "a"
    body = seen[0]
    assert body["output_prefix"] == '{"route": "' and body["model"] == "aiguilleur" and body["priority"] == 2
    assert not {"prefixe_sortie", "modele", "priorite"} & set(body)
    assert body["messages"] == [{"role": "user", "content": "salut", "nom": "Paul"}]      # the user's content as sent
    assert body["options"] == ["reponse", "tache"]


def test_decisions_take_both_names_and_the_english_one_wins():
    seen = []
    app = SimpleNamespace(decisions=lambda body: seen.append(body) or {"ok": True})
    with serving(app) as port:
        code, _ = post(port, "/v1/decisions", {"prompt": "x", "options": ["a", "b"],
                                                "prefixe_sortie": "vieux", "output_prefix": "neuf"})
    assert code == 200
    assert seen[0]["output_prefix"] == "neuf" and "prefixe_sortie" not in seen[0]


def test_english_names_pass_unchanged():
    seen = []
    app = SimpleNamespace(choose=lambda body: seen.append(body) or {})
    body = {"prompt": "x", "options": ["a", "b"], "output_prefix": "ab", "model": "m", "priority": 1}
    with serving(app) as port:
        post(port, "/v1/pli/choisir", body)
    assert seen[0] == body
