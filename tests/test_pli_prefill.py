"""PLI 6.2 (P2): POST /v1/pli/prefill reads a chat prompt and keeps its checkpoints without answering."""

import json

from tests.http_fakes import post
from tests.test_server_openai_compat import FakeApp


class PrefillApp(FakeApp):
    def __init__(self, **kw):
        super().__init__(cached=40, **kw)
        self.kwargs = None

    def chat(self, messages, **kwargs):
        self.kwargs = kwargs
        return super().chat(messages, **{k: v for k, v in kwargs.items()
                                         if k in ("max_tokens", "temperature", "on_delta", "tools")})


def test_prefill_reads_one_token_in_the_background_and_answers_a_small_json():
    app = PrefillApp()
    base = {"model": "fake-model", "stream": True, "max_tokens": 4000, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": "Tu es Hermes."}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]}
    status, body = post(app, base, "/v1/pli/prefill")
    assert status == 200, body
    d = json.loads(body)
    assert d["object"] == "pli.prefill" and d["cached_tokens"] == 40 and "prompt_tokens" in d
    assert "choices" not in d                                         # nothing of the answer comes back
    assert app.kwargs["max_tokens"] == 1 and app.kwargs.get("on_delta") is None   # one token, not streamed
    assert app.messages[0]["role"] == "system" and app.tools and app.tools[0]["function"]["name"] == "f"


def test_a_base_without_a_user_turn_gets_one_short_user_message():
    app = PrefillApp()
    status, _ = post(app, {"model": "fake-model", "messages": [{"role": "system", "content": "Tu es Hermes."}]},
                     "/v1/pli/prefill")
    assert status == 200
    assert [m["role"] for m in app.messages] == ["system", "user"] and app.messages[0]["content"] == "Tu es Hermes."
