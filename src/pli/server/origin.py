"""PLI 5.6.6: who sent each request, an excerpt of it, and its full text on demand, in memory only.

For a supervision dashboard (which request a given prompt reading or writing belongs to). Nothing here is written to
disk:
- ``origine``: a short label from the HTTP headers (``X-PLI-Source`` if the client sets it, ``X-Shyrka``, otherwise
  the client's family read from ``User-Agent``), with the model name the request asked for;
- ``extrait``: the first ``EXTRAIT`` characters of the last user message (text parts only, spaces collapsed);
- the request's messages in full, kept for the last ``GARDE`` requests, read by ``GET /v1/pli/requests/<id>``.

``/health`` gives ``origine`` and ``extrait`` with each request in progress; ``GET /v1/pli/requests`` lists the last
requests (id, time, origin, excerpt). Off with ``PLI_ORIGINE=0`` (nothing kept, nothing shown).
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any

ACTIVE = os.environ.get("PLI_ORIGINE", "1") != "0"
EXTRAIT = 100                   # characters of the excerpt
KEPT_IN_FULL = 64                      # requests kept in full
MAX_SIZE = 2 * 1024 * 1024    # characters of messages kept per request (beyond: cut, marked)
RE_ID = re.compile(r"^req-[0-9a-f]{12}$")

_local = threading.local()
_lock = threading.Lock()
_registry: OrderedDict[str, dict[str, Any]] = OrderedDict()

_UA_FAMILIES = (("claude-cli", "Claude Code"), ("claude-code", "Claude Code"), ("anthropic", "SDK Anthropic"),
                ("openai/python", "SDK OpenAI (Python)"), ("openai/js", "SDK OpenAI (JS)"), ("hermes", "Hermes"),
                ("python-httpx", "httpx"), ("python-requests", "requests"), ("python-urllib", "urllib"),
                ("curl", "curl"), ("mozilla", "navigateur"))


def from_headers(headers: Any) -> None:
    """Called by the HTTP handler before the request is read: the origin of the requests made in this thread."""

    if not ACTIVE:
        return
    _local.model = None
    try:
        _local.origin = label(headers)
    except Exception:  # noqa: BLE001 - never stop a request for its label
        _local.origin = "?"


def label(headers: Any) -> str:
    get = (lambda k: (headers.get(k) or "").strip()) if headers is not None else (lambda k: "")
    source = get("X-PLI-Source")
    if source:
        return source[:60]
    if get("X-Shyrka"):
        return "Shyrka"
    ua = get("User-Agent").lower()
    for pattern, name in _UA_FAMILIES:
        if pattern in ua:
            return name
    return ua.split("/")[0][:30] or "inconnu"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return ""


def extrait(messages: Any, prompt: Any = None) -> str:
    text = ""
    if isinstance(messages, list):
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") == "user":
                text = _text(m.get("content"))
                if text.strip():
                    break
    if not text and isinstance(prompt, str):
        text = prompt
    text = " ".join(text.split())
    return text[:EXTRAIT] + ("…" if len(text) > EXTRAIT else "")


def noter(job_id: str, messages: Any, prompt: Any = None, model: str | None = None) -> None:
    """Records a request when its job is made (engine thread of the HTTP request)."""

    if not ACTIVE:
        return
    try:
        origin = getattr(_local, "origin", None) or "interne"
        complete: Any = messages if messages else prompt
        raw = repr(complete)
        if len(raw) > MAX_SIZE:
            complete = {"truncated": True, "start": raw[:MAX_SIZE]}
        entry = {"id": job_id, "t": time.time(), "origin": origin + (f" · {model}" if model else ""),
                  "extrait": extrait(messages, prompt), "messages": complete}
        with _lock:
            _registry[job_id] = entry
            while len(_registry) > KEPT_IN_FULL:
                _registry.popitem(last=False)
    except Exception:  # noqa: BLE001
        pass


def court(job_id: str) -> dict[str, str]:
    """``origine`` and ``extrait`` of a request, for /health (empty if unknown)."""

    e = _registry.get(job_id)
    return {"origin": e["origin"], "extrait": e["extrait"]} if e else {}


def listing() -> list[dict[str, Any]]:
    with _lock:
        return [{k: e[k] for k in ("id", "t", "origin", "extrait")} for e in reversed(_registry.values())]


def detail(job_id: str) -> dict[str, Any] | None:
    if not RE_ID.match(job_id or ""):
        return None
    with _lock:
        e = _registry.get(job_id)
        return dict(e) if e else None
