"""PLI 7.7: routes, actions and headers of PLI in English; the 7.6 French names are still read one version
(pli72, 04/12/2026). /v1/pli/choisir and X-PLI-Priorite stay read for gen/guard.py, which does not change."""

import http.client
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from pli.gen import distant, media_origin
from pli.server import priority

from tests.test_compat_keys_requests import post, serving


class Headers(dict):
    def get(self, k, d=None):
        return super().get(k, d)


@pytest.mark.parametrize("path", ["/v1/pli/choose", "/pli/choose", "/v1/pli/choisir"])
def test_choose_and_its_76_name(path):
    seen = []
    app = SimpleNamespace(choose=lambda body: seen.append(body) or {"choice": "a"})
    with serving(app) as port:
        code, reply = post(port, path, {"messages": [{"role": "user", "content": "x"}], "options": ["a", "b"]})
    assert code == 200 and reply["choice"] == "a" and len(seen) == 1


@pytest.mark.parametrize("path", ["/v1/pli/requests", "/v1/pli/requetes", "/pli/requests"])
def test_requests_list_and_its_76_name(path):
    with serving(SimpleNamespace()) as port:
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            client.request("GET", path)
            response = client.getresponse()
            assert response.status == 200 and json.loads(response.read())["object"] == "list"
        finally:
            client.close()


def test_priority_header_both_names():
    try:
        priority.from_headers(Headers({"X-PLI-Priority": "3"}))
        assert priority.level({}, False) == 3
        priority.from_headers(Headers({"X-PLI-Priorite": "1"}))          # gen/guard.py
        assert priority.level({}, False) == 1
        priority.from_headers(Headers({"X-PLI-Priority": "3", "X-PLI-Priorite": "1"}))
        assert priority.level({}, False) == 3
    finally:
        priority.from_headers(Headers())


def test_request_origin_header_both_names():
    d = {"source": "web-ui", "level": 2}
    assert media_origin.HEADER == "X-PLI-Request-Origin"
    for name in ("X-PLI-Request-Origin", "X-PLI-Origine-Demande"):
        got = media_origin.read(Headers({name: quote(json.dumps(d))}))
        assert got is not None and got.get("source") == "web-ui"


def test_memory_actions_english_and_76():
    class Memory:
        def __init__(self):
            self.seen = []

        def release_for_gen(self, n):
            self.seen.append(("release", n)); return n // 2

        def give_back_after_gen(self):
            self.seen.append(("give_back",))

    assert distant.ACTIONS == ("release", "cap", "give_back", "parallel")
    m = Memory()
    assert distant.reply_memory(m, "release", {"nbytes": 10}) == {"result": 5}
    assert distant.reply_memory(m, "liberer", {"nbytes": 4}) == {"result": 2}
    assert distant.reply_memory(m, "rendre", {}) == {"result": True}
    assert m.seen == [("release", 10), ("release", 4), ("give_back",)]


def test_pli_calls_its_own_routes_by_their_english_names():
    src = Path(distant.__file__).resolve().parents[1]
    routing = (src / "gen" / "routing.py").read_text()
    assert "/v1/pli/choose" in routing and "X-PLI-Priority" in routing and "/v1/pli/choisir\"" not in routing
    service = (src / "gen" / "service.py").read_text()
    assert '"X-PLI-Token"' in service and '"liberer"' not in service
    for child in ("child_audio", "child_image", "child_video", "child_sim"):
        text = (src / "gen" / f"{child}.py").read_text()
        assert '"/health"' in text and '"/memory"' in text, child


def test_old_choose_route_always_answers_with_the_76_names_for_the_guard(monkeypatch):
    monkeypatch.delenv("PLI_OLD_KEYS", raising=False)
    reply = {"object": "pli.choix", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}, "index": 0}
    app = SimpleNamespace(choose=lambda body: dict(reply))
    with serving(app) as port:
        _, old = post(port, "/v1/pli/choisir", {"prompt": "x", "options": ["a", "b"]})
        _, new = post(port, "/v1/pli/choose", {"prompt": "x", "options": ["a", "b"]})
    assert old["probabilites"] == {"a": 0.9, "b": 0.1} and old["probabilities"] == {"a": 0.9, "b": 0.1}   # gen/guard.py
    assert "probabilites" not in new


def test_choose_names_the_chosen_option_choice_and_choix_for_76_readers(monkeypatch):
    from pli import compat_keys
    monkeypatch.setenv("PLI_OLD_KEYS", "1")
    d = compat_keys.out({"choice": "a", "index": 0, "probabilities": {"a": 1.0}})
    assert d["choice"] == d["choix"] == "a" and d["indice"] == 0 and "choices" not in d
