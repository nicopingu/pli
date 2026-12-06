"""PLI 6: Ollama-compatible routes of the parent (gen/ollama.py), shapes from Ollama's docs/api.md."""

from __future__ import annotations

import http.client
import json

from pli.gen import ollama
from tests.test_gen_multi import KEY, factory  # noqa: F401 - the fixture
from tests.test_gen_parent import call, read

K = {"Authorization": f"Bearer {KEY}"}


def test_chat_request_conversion():
    o = ollama.to_openai({"model": "expert:latest", "stream": False, "think": "high",
                            "options": {"temperature": 0.2, "num_predict": 64, "stop": ["\n"]}, "format": "json",
                            "tools": [{"type": "function", "function": {"name": "f"}}],
                            "messages": [{"role": "user", "content": "x", "images": ["QUJD"]},
                                         {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]},
                                         {"role": "tool", "content": "42", "tool_name": "f"}]}, chat=True)
    assert o["model"] == "expert" and o["stream"] is False and o["temperature"] == 0.2 and o["max_tokens"] == 64
    assert o["response_format"] == {"type": "json_object"} and o["chat_template_kwargs"] == {"enable_thinking": True}
    assert o["reasoning_effort"] == "high" and o["stop"] == ["\n"] and o["tools"]
    image = o["messages"][0]["content"][1]
    assert image == {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    assert json.loads(o["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert o["messages"][2]["role"] == "tool" and o["messages"][2]["tool_call_id"] == "f"
    g = ollama.to_openai({"model": "m", "prompt": "p", "system": "s"}, chat=False)
    assert g["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "p"}]
    assert g["stream"] is True and g["stream_options"] == {"include_usage": True}


def test_stream_assembles_tool_calls():
    f = ollama.Flux("m", chat=True)
    assert f.chunk({"choices": [{"delta": {"role": "assistant"}}], "prompt_progress": {}}) == []   # PLI's progress: dropped
    f.chunk({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "g", "arguments": "{\"ci"}}]}}]})
    f.chunk({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "ty\": 1}"}}]}, "finish_reason": "tool_calls"}]})
    f.chunk({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}})
    a, b = f.end()
    assert a["message"]["tool_calls"] == [{"function": {"name": "g", "arguments": {"city": 1}}}]
    assert b["done"] is True and b["done_reason"] == "stop" and b["prompt_eval_count"] == 3 and b["eval_count"] == 4


def test_version_tags_ps_show(factory):
    p = factory(key=KEY)
    assert call(p.port, "/api/tags", method="GET")[0] == 401          # the API key, as every route
    code, _, body = call(p.port, "/api/version", method="GET", headers=K)
    assert code == 200 and json.loads(body)["version"] == ollama.VERSION
    names = {m["name"] for m in json.loads(call(p.port, "/api/tags", method="GET", headers=K)[2])["models"]}
    assert {"qwen:latest", "expert:latest", "aiguilleur:latest", "petit:latest"} <= names
    assert json.loads(call(p.port, "/api/ps", method="GET", headers=K)[2])["models"]
    code, _, body = call(p.port, "/api/show", {"model": "expert"}, headers=K)
    assert code == 200 and "tools" in json.loads(body)["capabilities"]
    assert call(p.port, "/api/show", {"model": "inconnu"}, headers=K)[0] == 404
    assert call(p.port, "/api/embed", {"model": "qwen"}, headers=K)[0] == 501


def test_clients_without_key(factory):
    p = factory(key=KEY)
    p.router.m["ollama_clients"] = ["127.0.0.1"]                          # Home Assistant's address, here the test's
    assert call(p.port, "/api/tags", method="GET")[0] == 200
    assert call(p.port, "/v1/models", method="GET")[0] == 401          # only the Ollama routes


def test_chat_without_stream_and_with_tools(factory):
    p = factory(key=KEY)
    code, _, body = call(p.port, "/api/chat", {"model": "expert", "stream": False,
                                                   "messages": [{"role": "user", "content": "salut"}]}, headers=K)
    d = json.loads(body)
    assert code == 200 and d["message"] == {"role": "assistant", "content": "bonjour"} and d["done"] is True
    assert d["prompt_eval_count"] == 5 and d["eval_count"] == 2
    received = [e for e in read(p.log) if e.get("event") == "openai"][-1]["recu"]
    assert received["messages"] == [{"role": "user", "content": "salut"}] and received["stream"] is False
    code, _, body = call(p.port, "/api/chat", {"model": "expert", "stream": False, "tools": [{"type": "function"}],
                                                   "messages": [{"role": "user", "content": "météo"}]}, headers=K)
    assert json.loads(body)["message"]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]


def test_chat_en_flux_ndjson(factory):
    p = factory(key=KEY)
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=30)
    c.request("POST", "/api/chat", body=json.dumps({"model": "qwen:latest", "messages": [{"role": "user", "content": "x"}]}),
              headers={**K, "Content-Type": "application/json"})
    r = c.getresponse()
    lines = [json.loads(l) for l in r.read().decode().splitlines() if l.strip()]
    c.close()
    assert r.status == 200 and r.getheader("Content-Type") == "application/x-ndjson"
    assert "".join(l["message"]["content"] for l in lines) == "bonjour"
    assert lines[-1]["done"] is True and lines[-1]["eval_count"] == 2 and all(not l["done"] for l in lines[:-1])


def test_generate_and_loading(factory):
    p = factory(key=KEY)
    code, _, body = call(p.port, "/api/generate", {"model": "expert", "prompt": "p", "stream": False}, headers=K)
    assert code == 200 and json.loads(body)["response"] == "bonjour"
    code, _, body = call(p.port, "/api/generate", {"model": "expert"}, headers=K)
    assert code == 200 and json.loads(body)["done_reason"] == "load"
    assert call(p.port, "/api/chat", {"model": "inconnu", "messages": [{"role": "user", "content": "x"}]}, headers=K)[0] == 404
