"""Read the "pythonic" tool calls of Liquid AI's LFM2.5: ``<|tool_call_start|>[f(a=1), g(b="x")]<|tool_call_end|>``.

The semantics are those of mlx-lm 0.32's ``mlx_lm.tool_parsers.pythonic``: the text between the first ``[`` and the last
``]`` is read as a Python list of keyword-only calls whose values are literals (``true``/``false``/``null`` accepted, as the
template renders nested containers as JSON); anything else falls back to a regex reading of the first call. Differences,
all on malformed input: a value Python cannot hold in JSON (set, bytes, NaN) or an unhashable dict key makes the block
unreadable (mlx-lm would crash later); ``None`` replaces its ``ValueError`` ("No function provided").
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

OPEN = "<|tool_call_start|>"
CLOSE = "<|tool_call_end|>"

_CALL_RE = re.compile(r"\[(?P<name>[\w.]+)\((?P<args>.*?)\)\]", re.DOTALL)
# mlx-lm names both quoted alternatives ``quoted``; the standard library needs two names
_ARG_RE = re.compile(
    r"""(?<!\w)(?P<key>\w+)="""
    r"""(?:"(?P<double>[^"]*)"|'(?P<single>[^']*)'|(?P<bare>[^,]+))"""
    r"""(?:,\s*|$)""",
    re.DOTALL,
)
_JSON_NAMES = {"true": True, "false": False, "null": None}
_UNREADABLE = (SyntaxError, ValueError, TypeError, RecursionError)


class _JsonNames(ast.NodeTransformer):
    """The template renders nested containers as JSON: ``true``, ``false`` and ``null`` read as their Python values."""

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id not in _JSON_NAMES:
            return node
        return ast.copy_location(ast.Constant(_JSON_NAMES[node.id]), node)


def _function_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parent = _function_name(func.value)
        return f"{parent}.{func.attr}" if parent else func.attr
    return None


def _call(node: ast.expr) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(node, ast.Call) or node.args:
        return None
    name = _function_name(node.func)
    if name is None:
        return None
    arguments: dict[str, Any] = {}
    for keyword in node.keywords:
        if keyword.arg is None:                    # f(**kwargs)
            return None
        arguments[keyword.arg] = ast.literal_eval(_JsonNames().visit(keyword.value))
    return name, arguments


def _as_json(calls: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]] | None:
    """The calls with tuples as lists, or None when their arguments are not JSON (a set, bytes, NaN)."""

    try:
        return [(name, json.loads(json.dumps(arguments, ensure_ascii=False, allow_nan=False)))
                for name, arguments in calls]
    except (TypeError, ValueError):
        return None


def _python_calls(text: str) -> list[tuple[str, dict[str, Any]]] | None:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    parsed = ast.parse(text[start:end + 1], mode="eval").body
    if not isinstance(parsed, ast.List) or not parsed.elts:
        return None
    calls = [_call(element) for element in parsed.elts]
    return None if any(call is None for call in calls) else calls   # type: ignore[return-value]


def _regex_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """mlx-lm's fallback for what is not valid Python: the first ``[name(key=value, ...)]``; values are literals if they read as such."""

    end = text.rfind(")]")              # no match can start past the last ")]": searching only up to it keeps this linear
    if end < 0:
        return None
    found = _CALL_RE.search(text, 0, end + 2)
    if found is None:
        return None
    arguments: dict[str, Any] = {}
    for match in _ARG_RE.finditer(found.group("args")):
        bare = match.group("bare")
        if bare is not None:
            value: Any = bare.strip()
        else:
            value = match.group("double") if match.group("double") is not None else match.group("single")
        try:                                       # as mlx-lm does, quoted values too: "5" reads as 5
            value = ast.literal_eval(value)
        except _UNREADABLE:
            pass
        arguments[match.group("key").strip()] = value
    return found.group("name"), arguments


def parse_pythonic_calls(text: str) -> list[tuple[str, dict[str, Any]]] | None:
    """The calls (name, arguments) of the text between the call markers, or None when it holds none that can be read."""

    try:
        calls = _python_calls(text)
    except _UNREADABLE:
        calls = None
    if calls is None:
        one = _regex_call(text)
        calls = None if one is None else [one]
    return None if calls is None else _as_json(calls)


def parse_pythonic_block(block: str) -> list[tuple[str, dict[str, Any]]] | None:
    """The calls of a whole ``<|tool_call_start|>...<|tool_call_end|>`` block."""

    if not (block.startswith(OPEN) and block.endswith(CLOSE)):
        return None
    return parse_pythonic_calls(block[len(OPEN):len(block) - len(CLOSE)])
