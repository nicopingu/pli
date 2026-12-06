"""PLI 5.6.6: origin, excerpt and full text of the requests, in memory only (server/origin.py)."""
from __future__ import annotations

import threading

from pli.server import origin


def test_label_by_headers():
    assert origin.label({"X-PLI-Source": "Hermes · moneypenny"}) == "Hermes · moneypenny"
    assert origin.label({"X-Shyrka": "1", "User-Agent": "python-httpx/0.27"}) == "Shyrka"
    assert origin.label({"User-Agent": "OpenAI/Python 1.99.0"}) == "SDK OpenAI (Python)"
    assert origin.label({"User-Agent": "claude-cli/2.1 (external, cli)"}) == "Claude Code"
    assert origin.label({"User-Agent": "monclient/3"}) == "monclient"
    assert origin.label({}) == "inconnu"


def test_excerpt_of_last_user_message():
    messages = [{"role": "system", "content": "tu es"}, {"role": "user", "content": "premier"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}},
                                             {"type": "text", "text": "  décris   cette\nimage " + "z" * 300}]}]
    e = origin.extrait(messages)
    assert e.startswith("décris cette image zz") and e.endswith("…") and len(e) == origin.EXTRAIT + 1
    assert origin.extrait([], "un prompt brut") == "un prompt brut"


def test_note_short_list_detail_and_forget():
    origin._registry.clear()
    origin.from_headers({"X-Shyrka": "1"})
    origin.noter("req-000000000001", [{"role": "user", "content": "allume la lumière"}], None, "expert")
    assert origin.court("req-000000000001") == {"origin": "Shyrka · expert", "extrait": "allume la lumière"}
    assert origin.listing()[0]["id"] == "req-000000000001" and "messages" not in origin.listing()[0]
    assert origin.detail("req-000000000001")["messages"][0]["content"] == "allume la lumière"
    assert origin.detail("../etc/passwd") is None and origin.court("req-inconnue") == {}
    for i in range(origin.KEPT_IN_FULL + 5):
        origin.noter(f"req-{i + 2:012x}", [{"role": "user", "content": str(i)}])
    assert len(origin.listing()) == origin.KEPT_IN_FULL and origin.detail("req-000000000001") is None


def test_origin_specific_to_each_child():
    origin._registry.clear()
    vu = {}

    def worker(name, headers):
        origin.from_headers(headers)
        origin.noter(f"req-{name:012x}", [{"role": "user", "content": "x"}])
        vu[name] = origin.court(f"req-{name:012x}")["origin"]

    t = [threading.Thread(target=worker, args=(1, {"X-Shyrka": "1"})), threading.Thread(target=worker, args=(2, {"User-Agent": "curl/8"}))]
    for x in t:
        x.start()
    for x in t:
        x.join()
    assert vu == {1: "Shyrka", 2: "curl"}
