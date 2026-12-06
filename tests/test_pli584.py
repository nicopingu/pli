"""PLI 5.8.4: the progress Hermes reads (role chunk with prompt_progress, return_progress, status text)."""

import json

from pli.server import live
from tests.test_pli582 import AppLente, _flux

MSG = [{"role": "user", "content": "Hi"}]


def _chunks(recus):
    return [(t, json.loads(d)) for t, d in recus if d != "[DONE]"]


def test_role_chunk_carries_prompt_progress():
    recus = _chunks(_flux("/v1/chat/completions", {"model": "fake-model", "messages": MSG, "stream": True, "max_tokens": 8},
                          "15", AppLente()))
    t, first = recus[0]
    assert t < 1.0 and first["choices"][0]["delta"] == {"role": "assistant"}
    assert set(first["prompt_progress"]) == {"total", "processed", "cache", "time_ms"}
    assert isinstance(first["pli_status"], str) and first["pli_status"]
    assert first["choices"][0]["finish_reason"] is None


def test_hermes_classifies_role_chunk_as_progress():
    """Hermes's agent/local_prompt_progress.py:prompt_progress, as read (dict chunk, content fields and finish_reason)."""
    champs = ("content", "tool_calls", "reasoning_content", "reasoning", "refusal")

    def prompt_progress(chunk):
        progress = chunk.get("prompt_progress")
        if not isinstance(progress, dict):
            return None
        for choice in chunk.get("choices") or []:
            if choice.get("finish_reason"):
                return None
            if any((choice.get("delta") or {}).get(f) for f in champs):
                return None
        return progress

    recus = _chunks(_flux("/v1/chat/completions", {"model": "fake-model", "messages": MSG, "stream": True, "max_tokens": 8},
                          "1", AppLente()))
    classes = [prompt_progress(c) is not None for _, c in recus]
    assert classes[0] is True                       # the role chunk
    reels = [c for (_, c), is_ in zip(recus, classes) if not is_]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in reels if c.get("choices")) == "Hello"


def test_return_progress_gives_one_chunk_per_second(monkeypatch):
    recus = _chunks(_flux("/v1/chat/completions", {"model": "fake-model", "messages": MSG, "stream": True, "max_tokens": 8,
                                                   "return_progress": True}, "15", AppLente()))
    vies = [t for t, c in recus if c["choices"][0]["delta"].get("role") is None and "prompt_progress" in c]
    assert len(vies) >= 2 and 0.8 < vies[0] < 1.6          # 15 s asked, 1 s because of return_progress


def test_without_return_progress_interval_stays_the_setting_one():
    recus = _chunks(_flux("/v1/chat/completions", {"model": "fake-model", "messages": MSG, "stream": True, "max_tokens": 8,
                                                   "return_progress": False}, "15", AppLente()))
    assert not [1 for t, c in recus if c["choices"][0]["delta"].get("role") is None and "prompt_progress" in c]


def test_an_unknown_field_is_not_refused():
    recus = _chunks(_flux("/v1/chat/completions", {"model": "fake-model", "messages": MSG, "stream": True, "max_tokens": 8,
                                                   "champ_inconnu": 1}, "15", AppLente()))
    assert recus and recus[-1][1]["choices"][0]["finish_reason"]


def test_reply_write_status():
    assert live.job_status(None, None) == "preparing the request"
