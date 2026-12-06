"""PLI 7.8.1: generation prompts in the request history (gen/supervisor.py, webui/parent_ui.py)."""

from __future__ import annotations

from pli.gen.supervisor import Supervisor
from pli.server import origin
from pli.webui import parent_ui


def test_requested_prompt_reads_prompt_or_input():
    assert Supervisor._requested_prompt(b'{"model": "qwen21", "prompt": "a red fox"}') == "a red fox"
    assert Supervisor._requested_prompt(b'{"model": "kokoro", "input": "Bonjour"}') == "Bonjour"
    assert Supervisor._requested_prompt(b'{"prompt": "  "}') is None
    assert Supervisor._requested_prompt(b"--multipart") is None


def test_generation_request_joins_the_history_newest_first(monkeypatch):
    monkeypatch.setattr(origin, "ACTIVE", True)
    monkeypatch.setattr(origin, "_registry", origin.OrderedDict())
    Supervisor._note_origin("gen-0123456789ab", b'{"model": "qwen21", "prompt": "a red fox in the snow"}')
    child = [{"id": "req-aaaaaaaaaaaa", "t": 1.0, "origin": "Hermes", "extrait": "hello"}]
    rows = parent_ui._merged_history(child)
    assert [r["id"] for r in rows] == ["gen-0123456789ab", "req-aaaaaaaaaaaa"]
    assert rows[0]["extrait"] == "a red fox in the snow" and rows[0]["origin"].endswith("qwen21")
