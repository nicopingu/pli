"""PLI 6, ``--multi``: the request rewrites that llama-swap and relais.py did in front of the models (gen/multi.py).

Three pure functions on the JSON body of a request, no I/O but the "rappel" marker file:

- ``appliquer_params``: llama-swap's ``filters.setParamsByID``. A key is a path (``chat_template_kwargs.enable_thinking``);
  a trailing ``?`` ("set if undefined") fills the value only when the request does not carry it. The ``model`` key is
  never touched. Same semantics as docs/kb/guides/api-integration/set-if-undefined.md of llama-swap (a value present in
  the body counts as defined, even ``0``, ``false``, ``""`` and ``null``; a hard key wins over a ``?`` key of the same
  name in the same block).
- ``fondre_system``: the work of ``~/serveurs/protocole/relais.py``: Claude Code sends ``system`` messages in the middle
  of a conversation, which the Qwen template refuses; they are folded into the previous user turn between
  ``<system-reminder>`` tags.
- ``rappeler``: the « rappel » of relais.py (a human question in a conversation already going on gets one more line at
  its end) while the marker file exists.
"""

from __future__ import annotations

import copy
import os
import re
from typing import Any

PROTEGES = {"model"}


def _path(key: str) -> list[str]:
    return [p for p in key.split(".") if p]


def _present(body: dict[str, Any], path: list[str]) -> bool:
    cur: Any = body
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return False
        cur = cur[p]
    return True


def _write(body: dict[str, Any], path: list[str], value: Any) -> None:
    cur = body
    for p in path[:-1]:
        suite = cur.get(p)
        if not isinstance(suite, dict):
            suite = {}
            cur[p] = suite
        cur = suite
    cur[path[-1]] = copy.deepcopy(value)


def apply_params(body: dict[str, Any], rules: dict[str, Any]) -> bool:
    """Applies ``regles`` to ``corps`` in place; True if the body changed.

    The keys written by this call count as defined for its ``?`` keys (the order of the dictionary does not matter:
    hard keys first, then the ``?`` ones, as llama-swap does it).
    """

    changes = False
    if not rules:
        return False
    fermes: dict[str, Any] = {}
    souples: dict[str, Any] = {}
    for key, value in rules.items():
        (souples if key.endswith("?") else fermes)[key.rstrip("?") if key.endswith("?") else key] = value
    for key, value in fermes.items():
        path = _path(key)
        if not path or path[0] in PROTEGES:
            continue
        _write(body, path, value)
        changes = True
    for key, value in souples.items():
        path = _path(key)
        if not path or path[0] in PROTEGES or key in fermes or _present(body, path):
            continue
        _write(body, path, value)
        changes = True
    return changes


def _blocks(c: Any) -> list[Any]:
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return list(c) if isinstance(c, list) else []          # a content that is neither text nor list: ignored, no error


def merge_system(body: dict[str, Any]) -> int:
    """Folds the ``system`` messages of ``messages`` into the user turn before them; the number folded."""

    ms = body.get("messages")
    if not isinstance(ms, list):
        return 0
    output: list[Any] = []
    n = 0
    for m in ms:
        if isinstance(m, dict) and m.get("role") == "system":
            n += 1
            t = "\n\n".join(b.get("text", "") for b in _blocks(m.get("content")) if isinstance(b, dict) and b.get("type") == "text")
            b = {"type": "text", "text": "<system-reminder>\n%s\n</system-reminder>" % t}
            if output and isinstance(output[-1], dict) and output[-1].get("role") == "user":
                output[-1] = dict(output[-1], content=_blocks(output[-1].get("content")) + [b])
            else:
                output.append({"role": "user", "content": [b]})
        else:
            output.append(m)
    if n:
        body["messages"] = output
    return n


REMINDER = "Réponds d'abord à cette question, directement dans la conversation, avant de reprendre la tâche en cours."
_RAPPELS = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)


def _human_text(m: dict[str, Any]) -> str:
    parts = []
    for b in _blocks(m.get("content")):
        if isinstance(b, dict) and b.get("type") == "text":
            t = _RAPPELS.sub("", b.get("text", "")).strip()
            if t:
                parts.append(t)
    return "\n".join(parts)


def recall(body: dict[str, Any], file: str | None) -> int:
    """relais.py's « rappel »: 1 if the line was added (needs the marker ``fichier`` to exist)."""

    ms = body.get("messages")
    if not file or not os.path.exists(os.path.expanduser(file)):
        return 0
    if not isinstance(ms, list) or not ms or not isinstance(ms[-1], dict) or ms[-1].get("role") != "user":
        return 0
    if not any(isinstance(m, dict) and m.get("role") == "assistant" for m in ms[:-1]):
        return 0
    t = _human_text(ms[-1])
    if not t or "?" not in t or REMINDER in t:
        return 0
    ms[-1] = dict(ms[-1], content=_blocks(ms[-1].get("content")) + [{"type": "text", "text": REMINDER}])
    return 1
