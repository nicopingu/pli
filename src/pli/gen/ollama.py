"""Ollama-compatible API of the PLI parent (PLI 6, ``--multi``): for clients that speak only Ollama, Home Assistant first.

Routes and shapes from Ollama's official API documentation (github.com/ollama/ollama, docs/api.md, read on 24/11/2026):
``GET /api/version``, ``GET /api/tags``, ``GET /api/ps``, ``POST /api/show``, ``POST /api/chat``, ``POST /api/generate``.
Model names are the names and aliases of the multi file; ``NAME:latest`` is accepted for ``NAME``.

A chat or a generation becomes an OpenAI ``/v1/chat/completions`` request sent to this same parent on the loopback
(so routing, gate, priorities, rewrites and progress are the usual ones), and the answer goes back as Ollama's
newline-delimited JSON stream (``"stream": false``: one object). Durations are nanoseconds, as Ollama gives them.
``keep_alive`` is not followed (PLI manages memory itself); an empty request loads (``done_reason: load``) or, with
``keep_alive: 0``, unloads (``done_reason: unload``) as Ollama documents. Embeddings, pull, push, create, copy and delete
answer 501.

Access: like every route of the parent, the API key is required; ``[multi] ollama_clients`` lists client addresses
allowed without a key (Home Assistant's Ollama integration sends none).
"""

from __future__ import annotations

import http.client
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any
from pli import compat_keys

VERSION = "0.12.0"            # the Ollama API level these routes follow; PLI's own number is in "pli"
ROUTES = ("/api/version", "/api/tags", "/api/ps", "/api/show", "/api/chat", "/api/generate", "/api/embed",
          "/api/embeddings", "/api/pull", "/api/push", "/api/create", "/api/copy", "/api/delete")
NON_PRISES = ("/api/embed", "/api/embeddings", "/api/pull", "/api/push", "/api/create", "/api/copy", "/api/delete")
OPTIONS = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "seed": "seed",
           "num_predict": "max_tokens", "stop": "stop", "presence_penalty": "presence_penalty",
           "frequency_penalty": "frequency_penalty", "repeat_penalty": "repetition_penalty"}
LEVELS = {"low": "low", "medium": "medium", "high": "high", "max": "xhigh"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def name_without_tag(name: Any) -> str:
    name = str(name or "")
    return name[:-len(":latest")] if name.endswith(":latest") else name


# requests -------------------------------------------------------------------------------------------------------

def _message_openai(m: dict[str, Any], i: int) -> dict[str, Any]:
    role = m.get("role") or "user"
    content: Any = m.get("content") or ""
    images = m.get("images") or []
    if images:
        content = ([{"type": "text", "text": content}] if content else []) + [
            {"type": "image_url", "image_url": {"url": img if str(img).startswith("data:") else f"data:image/png;base64,{img}"}}
            for img in images]
    output: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant" and m.get("tool_calls"):
        output["tool_calls"] = [{"id": f"call_{i}_{k}", "type": "function",
                                 "function": {"name": (c.get("function") or {}).get("name"),
                                              "arguments": json.dumps((c.get("function") or {}).get("arguments") or {},
                                                                      ensure_ascii=False)}}
                                for k, c in enumerate(m["tool_calls"])]
    if role == "tool":
        output["tool_call_id"] = str(m.get("tool_call_id") or m.get("tool_name") or f"call_{i}")
        if m.get("tool_name"):
            output["name"] = m["tool_name"]
    return output


def to_openai(body: dict[str, Any], chat: bool) -> dict[str, Any]:
    """The OpenAI chat body of an Ollama /api/chat or /api/generate body."""

    if chat:
        messages = [_message_openai(m, i) for i, m in enumerate(body.get("messages") or []) if isinstance(m, dict)]
    else:
        messages = []
        if body.get("system"):
            messages.append({"role": "system", "content": body["system"]})
        messages.append(_message_openai({"role": "user", "content": body.get("prompt") or "",
                                         "images": body.get("images")}, 0))
    o: dict[str, Any] = {"model": name_without_tag(body.get("model")), "messages": messages,
                         "stream": body.get("stream", True) is not False}
    if o["stream"]:
        o["stream_options"] = {"include_usage": True}
    if body.get("tools"):
        o["tools"] = body["tools"]
    for key, name in OPTIONS.items():
        value = (body.get("options") or {}).get(key)
        if value is not None:
            o[name] = value
    fmt = body.get("format")
    if fmt == "json":
        o["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        o["response_format"] = {"type": "json_schema", "json_schema": {"name": "format", "schema": fmt}}
    think = body.get("think")
    if think is not None:
        o["chat_template_kwargs"] = {"enable_thinking": think is not False}
        if isinstance(think, str) and think in LEVELS:
            o["reasoning_effort"] = LEVELS[think]
    return o


# answers --------------------------------------------------------------------------------------------------------

def _calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for c in tool_calls or []:
        f = c.get("function") or {}
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"_texte": args}
        output.append({"function": {"name": f.get("name"), "arguments": args or {}}})
    return output


def _end(model: str, use: dict[str, Any], t0: float, reason: str | None, chat: bool) -> dict[str, Any]:
    total = int((time.monotonic() - t0) * 1e9)
    d: dict[str, Any] = {"model": model, "created_at": now(), "done": True,
                         "done_reason": {"length": "length", "tool_calls": "stop"}.get(reason or "stop", "stop"),
                         "total_duration": total, "load_duration": 0,
                         "prompt_eval_count": int(use.get("prompt_tokens") or 0), "prompt_eval_duration": 0,
                         "eval_count": int(use.get("completion_tokens") or 0), "eval_duration": total}
    if chat:
        d["message"] = {"role": "assistant", "content": ""}
    else:
        d["response"] = ""
    return d


def from_openai(r: dict[str, Any], model: str, t0: float, chat: bool) -> dict[str, Any]:
    """The single Ollama object of a non-streamed OpenAI answer."""

    choices = (r.get("choices") or [{}])[0]
    m = choices.get("message") or {}
    d = _end(model, r.get("usage") or {}, t0, choices.get("finish_reason"), chat)
    if chat:
        d["message"] = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            d["message"]["thinking"] = m["reasoning_content"]
        if m.get("tool_calls"):
            d["message"]["tool_calls"] = _calls(m["tool_calls"])
    else:
        d["response"] = m.get("content") or ""
        if m.get("reasoning_content"):
            d["thinking"] = m["reasoning_content"]
    return d


class Flux:
    """Turns the OpenAI SSE chunks into Ollama NDJSON objects (tool call pieces gathered, PLI's progress chunks dropped)."""

    def __init__(self, model: str, chat: bool) -> None:
        self.model, self.chat = model, chat
        self.t0 = time.monotonic()
        self.appels: dict[int, dict[str, Any]] = {}
        self.use: dict[str, Any] = {}
        self.reason: str | None = None

    def _object(self, content: str = "", thought: str = "") -> dict[str, Any]:
        d: dict[str, Any] = {"model": self.model, "created_at": now(), "done": False}
        if self.chat:
            d["message"] = {"role": "assistant", "content": content}
            if thought:
                d["message"]["thinking"] = thought
        else:
            d["response"] = content
            if thought:
                d["thinking"] = thought
        return d

    def chunk(self, chunk: dict[str, Any]) -> list[dict[str, Any]]:
        if chunk.get("usage"):
            self.use = chunk["usage"]
        output = []
        for c in chunk.get("choices") or []:
            delta = c.get("delta") or {}
            if c.get("finish_reason"):
                self.reason = c["finish_reason"]
            for tc in delta.get("tool_calls") or []:
                a = self.appels.setdefault(int(tc.get("index", 0)), {"function": {"name": None, "arguments": ""}})
                f = tc.get("function") or {}
                if f.get("name"):
                    a["function"]["name"] = f["name"]
                a["function"]["arguments"] += f.get("arguments") or ""
            content, thought = delta.get("content") or "", delta.get("reasoning_content") or ""
            if content or thought:
                output.append(self._object(content, thought))
        return output

    def end(self) -> list[dict[str, Any]]:
        output = []
        if self.appels and self.chat:
            d = self._object()
            d["message"]["tool_calls"] = _calls([self.appels[k] for k in sorted(self.appels)])
            output.append(d)
        output.append(_end(self.model, self.use, self.t0, self.reason, self.chat))
        return output


# the routes -----------------------------------------------------------------------------------------------------

def _details(name: str) -> dict[str, Any]:
    return {"parent_model": "", "format": "mlx", "family": "pli", "families": ["pli"], "parameter_size": "",
            "quantization_level": ""}


def tags(router: Any, in_memory: bool = False) -> dict[str, Any]:
    models = []
    for n, name in sorted(router.names.items()):
        if in_memory and router.state(name) != "ready":
            continue
        d = {"name": f"{n}:latest", "model": f"{n}:latest", "modified_at": now(), "size": 0,
             "digest": uuid.uuid5(uuid.NAMESPACE_URL, f"pli:{n}").hex, "details": _details(n)}
        if in_memory:
            d.update({"expires_at": "2999-01-01T00:00:00Z", "size_vram": 0})
        models.append(d)
    return {"models": models}


def show(router: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    n = name_without_tag(body.get("model") or body.get("name"))
    name = router.names.get(n)
    if name is None:
        return 404, {"error": f"model '{n}' not found"}
    mod = router.models[name]
    capacites = ["completion", "tools"] + (["vision", "thinking"] if mod["main"] else [])
    return 200, {"modelfile": "", "parameters": "", "template": "", "details": _details(n),
                 "model_info": {"general.architecture": "pli", "general.basename": mod["title"]},
                 "capabilities": capacites, "modified_at": now()}


class Ollama:
    def __init__(self, router: Any, port: Any, token: Any) -> None:
        self.r = router
        self.port = port                  # callable -> the parent's own port (known once it listens)
        self.token = token                # callable -> the token parent and child share (gen/distant.py)

    def _json(self, h: Any, code: int, d: Any) -> None:
        body = json.dumps(d, ensure_ascii=False).encode("utf-8")
        h.send_response(code)
        h.send_header("Content-Type", "application/json; charset=utf-8")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def serve(self, h: Any, method: str, path: str, body: bytes) -> None:
        if path == "/api/version" and method in ("GET", "HEAD"):
            from pli import __version__
            return self._json(h, 200, {"version": VERSION, "pli": __version__})
        if path in ("/api/tags", "/api/ps") and method == "GET":
            return self._json(h, 200, tags(self.r, in_memory=path == "/api/ps"))
        if path in NON_PRISES:
            return self._json(h, 501, {"error": f"{path} is not served by PLI (models are managed by PLI itself)"})
        try:
            raw = compat_keys.english(json.loads(body or b"{}"), warn=False)
        except ValueError:
            return self._json(h, 400, {"error": "invalid JSON body"})
        if not isinstance(raw, dict):
            return self._json(h, 400, {"error": "the body must be a JSON object"})
        if path == "/api/show" and method == "POST":
            code, d = show(self.r, raw)
            return self._json(h, code, d)
        if path in ("/api/chat", "/api/generate") and method == "POST":
            return self._generate(h, raw, path == "/api/chat")
        return self._json(h, 404, {"error": f"unknown path {path}"})

    def _generate(self, h: Any, raw: dict[str, Any], chat: bool) -> None:
        model = str(raw.get("model") or "")
        name = self.r.names.get(name_without_tag(model))
        if name is None:
            return self._json(h, 404, {"error": f"model '{model}' not found"})
        empty = not (raw.get("messages") if chat else raw.get("prompt"))
        if empty:                                       # load or unload, as Ollama documents it
            if raw.get("keep_alive") in (0, "0", "0s", "0m"):
                self.r.unload([name])
                reason = "unload"
            else:
                if name == self.r.main_name:
                    self.r.wake("ollama")
                reason = "load"
            d = {"model": model, "created_at": now(), "done": True, "done_reason": reason}
            d.update({"message": {"role": "assistant", "content": ""}} if chat else {"response": ""})
            return self._json(h, 200, d)
        o = to_openai(raw, chat)
        headers = {"Content-Type": "application/json", "X-PLI-Token": self.token(),
                   "X-PLI-Source": h.headers.get("X-PLI-Source") or "ollama"}
        for k in ("X-PLI-Priority", "X-PLI-Priorite", "User-Agent"):
            if h.headers.get(k):
                headers[k] = h.headers[k]
        c = http.client.HTTPConnection("127.0.0.1", self.port(), timeout=3600)
        t0 = time.monotonic()
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(o, ensure_ascii=False).encode("utf-8"),
                      headers=headers)
            r = c.getresponse()
            if r.status != 200:
                text = r.read().decode("utf-8", "replace")
                try:
                    message = (json.loads(text).get("error") or {}).get("message") or text
                except (ValueError, AttributeError):
                    message = text
                return self._json(h, r.status, {"error": str(message)[:2000]})
            if not o["stream"]:
                return self._json(h, 200, from_openai(json.loads(r.read()), model, t0, chat))
            h.send_response(200)
            h.send_header("Content-Type", "application/x-ndjson")
            h.send_header("Transfer-Encoding", "chunked")
            h.end_headers()
            flux = Flux(model, chat)
            flux.t0 = t0

            def write(objets: list[dict[str, Any]]) -> None:
                for d in objets:
                    line = (json.dumps(d, ensure_ascii=False) + "\n").encode("utf-8")
                    h.wfile.write(f"{len(line):x}\r\n".encode() + line + b"\r\n")
                    h.wfile.flush()

            for raw_line in r:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    write(flux.chunk(json.loads(data)))
                except ValueError:
                    continue
            write(flux.end())
            h.wfile.write(b"0\r\n\r\n")
            h.wfile.flush()
        except (OSError, http.client.HTTPException) as exc:
            try:
                self._json(h, 502, {"error": f"PLI: {type(exc).__name__}"})
            except OSError:
                pass
        finally:
            c.close()
