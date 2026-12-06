"""LFM2.5's pythonic tool calls, ``<|tool_call_start|>[f(a=1), g(b="x")]<|tool_call_end|>``: the parser against mlx-lm's,
the reply parsing and streaming, both HTTP routes (OpenAI chat, Anthropic messages) and the template's history.

Nothing here loads a model: the server runs on the lane fakes with a script that writes the reply, and the real
checkpoint's tokenizer is read only where its template is the point (skipped when it is not on this machine).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest

from http_fakes import post
from pli.engine.tool_draft import ToolCallStreamer
from pli.server.app import ChatApp
from pli.server.text import hide_tool_calls, render_prompt_ids, split_thinking
from pli.server.tool_policy import ToolCallPolicy
from pli.server.tools import parse_tool_calls_from_content
from pli.tool_pythonic import parse_pythonic_block, parse_pythonic_calls
from tests.lane_fakes import FakeEngine, FakeFamily

START, END = "<|tool_call_start|>", "<|tool_call_end|>"
CHECKPOINT = Path("/Users/c3po/modeles-mlx/lfm25/8bit")
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "search", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}, "opts": {"type": "object"}}}}},
]
BLOCK = START + '[get_weather(city="Metz", days=3), search(query="a \\"b\\"", opts={"x": [1, null, true]})]' + END
REPLY = "Checking." + BLOCK
CALLS = [("get_weather", {"city": "Metz", "days": 3}), ("search", {"query": 'a "b"', "opts": {"x": [1, None, True]}})]


def calls_of(parsed: list[dict[str, Any]] | None) -> list[tuple[str, Any]]:
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in parsed or []]


# --- the parser ----------------------------------------------------------------------------------------------------

PARSER_CASES = [
    ('[get_weather(city="Metz")]', [("get_weather", {"city": "Metz"})]),
    ('[a(x=1), b(y="z")]', [("a", {"x": 1}), ("b", {"y": "z"})]),
    ("[f()]", [("f", {})]),
    ("[f(a=1, b=-2.5, c=1e3, d=0)]", [("f", {"a": 1, "b": -2.5, "c": 1000.0, "d": 0})]),
    ("[f(a=True, b=False, c=None, d=true, e=false, g=null)]",
     [("f", {"a": True, "b": False, "c": None, "d": True, "e": False, "g": None})]),
    ('[f(a=[1, "x", [2, None]], d={"k": {"z": true, "n": null}})]',
     [("f", {"a": [1, "x", [2, None]], "d": {"k": {"z": True, "n": None}}})]),
    ('[f(s="say \\"hi\\"", t=\'it\\\'s\', u="it\'s")]', [("f", {"s": 'say "hi"', "t": "it's", "u": "it's"})]),
    ('[f(s="a\\nb \u00e9 \\u00e8")]', [("f", {"s": "a\nb \u00e9 \u00e8"})]),
    ('[f(s="a]b), c(d", t="x")]', [("f", {"s": "a]b), c(d", "t": "x"})]),
    ('[tools.search(q="x")]', [("tools.search", {"q": "x"})]),
    ("[f(t=(1, 2))]", [("f", {"t": [1, 2]})]),
    ('[f(a="1", b=\'\')]', [("f", {"a": "1", "b": ""})]),
    ('[\n  f(a=1),\n  g(b=2),\n]', [("f", {"a": 1}), ("g", {"b": 2})]),
    ('  [f(a=1)]  ', [("f", {"a": 1})]),
    ("[f(a=hello, b='x y')]", [("f", {"a": "hello", "b": "x y"})]),        # not Python: the regex reading
    ("[f(a=1, **rest)]", [("f", {"a": 1})]),                                # **: the regex reading of the first call
    ("[f(1)]", [("f", {})]),                                                # a positional value: the regex reading
    ("[f(a=g(1))]", [("f", {"a": "g(1)"})]),                                # a call as a value is not a literal: text
    ('[f(a="x")', None),
    ("[]", None),
    ("f(a=1)", None),
    ("", None),
    ("[1, 2]", None),
    ('[f(s={1, 2})]', None),                                                # a set is not JSON
    ("[f(a=1e999)]", None),
    ('["f"]', None),
]


@pytest.mark.parametrize("text,expected", PARSER_CASES)
def test_parser_cases(text, expected) -> None:
    assert parse_pythonic_calls(text) == expected


def test_block_needs_both_markers() -> None:
    assert parse_pythonic_block(START + "[f(a=1)]" + END) == [("f", {"a": 1})]
    assert parse_pythonic_block("[f(a=1)]" + END) is None and parse_pythonic_block(START + "[f(a=1)]") is None


def mlx_calls(text: str) -> list[tuple[str, Any]] | None:
    """What mlx-lm's own parser reads from the text between the markers, as (name, JSON-able arguments) pairs."""

    from mlx_lm.tool_parsers.pythonic import parse_tool_call

    try:
        found = parse_tool_call(text, TOOLS)
    except ValueError:
        return None
    found = found if isinstance(found, list) else [found]
    return [(c["name"], json.loads(json.dumps(c["arguments"]))) for c in found]


def test_same_reading_as_mlx_lm_on_model_outputs() -> None:
    pytest.importorskip("mlx_lm.tool_parsers.pythonic")
    outputs = [case for case, _ in PARSER_CASES
               if not case.startswith("[f(s={1") and "1e999" not in case] + [
        '[get_weather(city="Paris", unit="celsius")]',
        '[search(query="what is the weather in Metz?")]',
        '[get_weather(city="Metz"), get_weather(city="Nancy"), search(query="x")]',
        "[search(query='single quoted with \"double\" inside')]",
        '[f(path="C:\\\\dir\\\\file.txt", n=007)]',
        '[f(code="def g(x):\\n    return [x]\\n")]',
        '[f(items=[{"a": 1}, {"b": [true, false]}], flag=true)]',
        "[f(a=1,b=2)]", "[f( a = 1 )]", '[f(a="x"]', "[f(a=)]", "[ ]", "[f(a=1)] trailing",
    ]
    assert len(outputs) >= 30
    for text in outputs:
        assert parse_pythonic_calls(text) == mlx_calls(text), text


def test_known_differences_from_mlx_lm_are_only_unreadable_values() -> None:
    pytest.importorskip("mlx_lm.tool_parsers.pythonic")
    from mlx_lm.tool_parsers.pythonic import parse_tool_call

    assert parse_tool_call("[f(s={1, 2})]")["arguments"]["s"] == {1, 2}      # mlx-lm keeps a set and fails later, in json
    assert parse_pythonic_calls("[f(s={1, 2})]") is None


# --- a reply with calls ---------------------------------------------------------------------------------------------


def test_reply_with_text_before_and_after_and_two_calls() -> None:
    content, parsed = parse_tool_calls_from_content(f"Checking.\n{BLOCK}\nDone.", TOOLS)
    assert content == "Checking.\n\nDone."
    assert calls_of(parsed) == CALLS
    assert all(c["type"] == "function" and c["id"].startswith("call_") for c in parsed)
    assert len({c["id"] for c in parsed}) == 2


def test_two_blocks_and_one_call_only() -> None:
    text = START + '[get_weather(city="A")]' + END + "mid" + START + '[search(query="B")]' + END
    content, parsed = parse_tool_calls_from_content(text, TOOLS)
    assert content == "mid" and calls_of(parsed) == [("get_weather", {"city": "A"}), ("search", {"query": "B"})]
    content, parsed = parse_tool_calls_from_content(REPLY, TOOLS, max_calls=1)
    assert content == "Checking." and calls_of(parsed) == CALLS[:1]


def test_names_match_without_case_and_come_back_as_offered() -> None:
    _, parsed = parse_tool_calls_from_content(START + '[GET_WEATHER(city="x")]' + END, TOOLS)
    assert calls_of(parsed) == [("get_weather", {"city": "x"})]


@pytest.mark.parametrize("block", [START + '[nope(a=1)]' + END, START + '[get_weather(a=1), nope()]' + END,
                                   START + "not python" + END, START + "[]" + END, START + '[get_weather(city="x"' + END])
def test_a_block_that_is_not_a_call_stays_text(block) -> None:
    assert parse_tool_calls_from_content(f"Hi {block}", TOOLS) == (f"Hi {block}", None)


def test_brackets_without_markers_are_text_and_without_tools_nothing_is_parsed() -> None:
    text = '[get_weather(city="Metz")]'
    assert parse_tool_calls_from_content(text, TOOLS) == (text, None)
    assert parse_tool_calls_from_content(REPLY, []) == (REPLY, None)


def test_other_formats_read_as_before_beside_a_pythonic_block() -> None:
    qwen = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
    content, parsed = parse_tool_calls_from_content(f"{qwen}\n{BLOCK}", TOOLS)
    assert content == "" and calls_of(parsed) == [("search", {"query": "x"})] + CALLS


# --- hiding the markup while the reply streams ----------------------------------------------------------------------


def test_hide_tool_calls_holds_a_partial_marker_and_a_block_in_progress() -> None:
    assert hide_tool_calls("Hi <|tool_call_s", finished=False) == "Hi "
    assert hide_tool_calls("Hi <|tool_call_s", finished=True) == "Hi <|tool_call_s"
    assert hide_tool_calls(START + "[f(a=", finished=False) == ""
    assert hide_tool_calls(f"A{BLOCK}B", finished=False) == "AB"
    assert hide_tool_calls("a < b <|im", finished=False) == "a < b <|im"


def test_a_call_before_the_think_block_closes_is_kept_apart() -> None:
    reasoning, answer = split_thinking("plan " + BLOCK, finished=True)
    assert (reasoning, answer) == ("plan ", BLOCK)
    assert split_thinking("plan <|tool_call_s", finished=False) == ("plan ", "")


def test_single_call_policy_filters_the_block_across_deltas() -> None:
    policy = ToolCallPolicy({"parallel_tool_calls": False})
    pieces = [REPLY[i:i + 3] for i in range(0, len(REPLY), 3)]
    assert "".join(policy.delta(piece) for piece in pieces) + policy.flush() == "Checking."
    assert policy.content("x " + BLOCK + " y") == "x  y"
    assert policy.content("1 < 2 <|im_end|>") == "1 < 2 <|im_end|>"
    tail = ToolCallPolicy({"parallel_tool_calls": False})
    assert tail.delta("go <|tool_call_s") == "go " and tail.flush() == "<|tool_call_s"   # the reply ended inside it: text


# --- the call streamer, one character at a time ---------------------------------------------------------------------


def stream_chars(text: str, tools=TOOLS) -> tuple[ToolCallStreamer, list[dict[str, Any]]]:
    streamer, deltas = ToolCallStreamer(tools), []
    for end in range(1, len(text) + 1):
        deltas.extend(streamer.feed(text[:end]))
    return streamer, deltas


def assemble(deltas: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    calls: dict[int, dict[str, str]] = {}
    for delta in deltas:
        for call in delta["tool_calls"]:
            into = calls.setdefault(call["index"], {"name": "", "arguments": ""})
            into["name"] += (call.get("function") or {}).get("name", "")
            into["arguments"] += (call.get("function") or {}).get("arguments", "")
    return [(c["name"], json.loads(c["arguments"])) for _, c in sorted(calls.items())]


def test_streamer_gives_each_call_when_the_block_closes() -> None:
    streamer, deltas = ToolCallStreamer(TOOLS), []
    for end in range(1, len(REPLY) + 1):
        found = streamer.feed(REPLY[:end])
        assert (end >= len(REPLY)) == bool(found) or not found       # nothing before the closing marker is complete
        deltas.extend(found)
    assert assemble(deltas) == CALLS and streamer.streamed
    assert [d["tool_calls"][0]["index"] for d in deltas if "id" in d["tool_calls"][0]] == [0, 1]
    assert _final_calls(REPLY) == CALLS


def _final_calls(text: str) -> list[tuple[str, Any]]:
    return calls_of(parse_tool_calls_from_content(text, TOOLS)[1])


def test_streamer_reads_two_blocks_and_prose_between() -> None:
    text = "a" + START + '[search(query="B")]' + END + "b" + START + '[get_weather(city="A")]' + END
    _, deltas = stream_chars(text)
    assert assemble(deltas) == [("search", {"query": "B"}), ("get_weather", {"city": "A"})] == _final_calls(text)


def test_streamer_leaves_an_unknown_tool_or_a_broken_block_to_the_final_parser() -> None:
    for block in (START + "[nope(a=1)]" + END, START + "[get_weather(city=" + END, START + "[]" + END):
        streamer, deltas = stream_chars("x" + block)
        assert deltas == [] and not streamer.streamed and streamer.state == "abort"


def test_streamer_still_reads_qwen_calls() -> None:
    qwen = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
    _, deltas = stream_chars(qwen)
    assert assemble(deltas) == [("search", {"query": "x"})]


# --- the server: a scripted reply through both routes ----------------------------------------------------------------

EOS = 49
PIECE_BASE = 100


class PieceTokenizer:
    """Chat template as in ``test_lane_server`` (a prompt is its characters); a reply's tokens are the script's pieces."""

    eos_token_ids = {EOS}

    def __init__(self) -> None:
        self.pieces: dict[int, str] = {}

    def piece(self, text: str) -> int:
        for token, known in self.pieces.items():
            if known == text:
                return token
        self.pieces[PIECE_BASE + len(self.pieces)] = text
        return PIECE_BASE + len(self.pieces) - 1

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        ids: list[int] = []
        for message in messages:
            ids.extend(2 + ord(ch) % 40 for ch in str(message.get("content") or ""))
            ids.append(1)
        return ids + ([3, 4] if kwargs.get("add_generation_prompt", True) else [])

    def decode(self, ids: list[int], **_: Any) -> str:
        return "".join(self.pieces.get(int(t), "") for t in ids)

    def encode(self, text: str, **_: Any) -> list[int]:
        return [2 + ord(ch) % 40 for ch in text]

    def convert_tokens_to_ids(self, token: str) -> None:
        return None                                  # the drafts ask for the end and call tokens: this vocabulary has neither


class ScriptFamily(FakeFamily):
    """The target writes a fixed script after a prompt of ``prompt_len`` tokens, then the end token."""

    VOCAB = 512

    def __init__(self, script: list[int], prompt_len: int) -> None:
        super().__init__()
        self.script, self.prompt_len = script, prompt_len

    def hidden(self, inputs: Any, cache: list[Any], parents: Any = None) -> Any:
        import mlx.core as mx
        import numpy as np

        history, out = cache[0].rows[0], []
        for token in np.array(inputs).reshape(-1).tolist():
            history.append(int(token))
            at = len(history) - self.prompt_len
            out.append(self.script[at] if 0 <= at < len(self.script) else EOS)
        return mx.array(out, dtype=mx.float32).reshape(1, -1, 1)

    def head(self, hidden: Any) -> Any:
        import mlx.core as mx
        import numpy as np

        picks = np.array(hidden).reshape(-1).astype(np.int64)
        logits = np.zeros((1, len(picks), self.VOCAB), dtype=np.float32)
        logits[0, np.arange(len(picks)), picks] = 10.0
        return mx.array(logits)


def scripted_app(reply: str, messages: list[dict[str, Any]], *, whole_markers: bool = True,
                 use_proposer: bool = False) -> ChatApp:
    """An app whose model answers ``messages`` with ``reply``, one character a token (the markers whole, or not)."""

    tokenizer = PieceTokenizer()
    pieces = re.findall(r"<\|tool_call_(?:start|end)\|>|.", reply, re.DOTALL) if whole_markers else list(reply)
    script = [tokenizer.piece(p) for p in pieces] + [EOS]
    prompt_len = len(render_prompt_ids(tokenizer, messages))        # as the server renders it
    return ChatApp(None, tokenizer, served_name="lfm", lanes=1, max_rows=16, max_draft=4, default_max_tokens=400,
                   checkpoint_slots=2, model_aliases=[], use_proposer=use_proposer,
                   engine_factory=lambda model=None, **kw: FakeEngine(ScriptFamily(script, prompt_len), **kw))


def sse(body: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ") and "[DONE]" not in line]


USER = [{"role": "user", "content": "Weather in Metz, and search?"}]
WHOLE = [True, False]


@pytest.mark.parametrize("whole", WHOLE)
def test_openai_complete_reply(whole) -> None:
    app = scripted_app(REPLY, USER, whole_markers=whole)
    try:
        status, body = post(app, {"messages": USER, "tools": TOOLS, "max_tokens": 400})
    finally:
        app.close()
    choice = json.loads(body)["choices"][0]
    assert status == 200 and choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None and calls_of(choice["message"]["tool_calls"]) == CALLS   # as for every family


@pytest.mark.parametrize("whole", WHOLE)
def test_openai_stream_hides_the_markup_and_sends_the_calls(whole) -> None:
    app = scripted_app("Before. " + BLOCK + " After.", USER, whole_markers=whole)
    try:
        status, body = post(app, {"messages": USER, "tools": TOOLS, "max_tokens": 400, "stream": True})
    finally:
        app.close()
    chunks = sse(body)
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    text = "".join(d["content"] for d in deltas if isinstance(d.get("content"), str))
    assert status == 200 and "tool_call" not in text and text.split() == ["Before.", "After."]
    assert assemble([{"tool_calls": d["tool_calls"]} for d in deltas if d.get("tool_calls")]) == CALLS
    assert [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices")][-1] == "tool_calls"


def test_openai_stream_with_one_call_at_a_time() -> None:
    app = scripted_app(REPLY, USER)
    try:
        status, body = post(app, {"messages": USER, "tools": TOOLS, "max_tokens": 400, "stream": True,
                                  "parallel_tool_calls": False})
        _, full = post(app, {"messages": USER, "tools": TOOLS, "max_tokens": 400, "parallel_tool_calls": False})
    finally:
        app.close()
    deltas = [c["choices"][0]["delta"] for c in sse(body) if c.get("choices")]
    assert "".join(d["content"] for d in deltas if isinstance(d.get("content"), str)) == "Checking."
    assert assemble([{"tool_calls": d["tool_calls"]} for d in deltas if d.get("tool_calls")]) == CALLS[:1]
    message = json.loads(full)["choices"][0]["message"]
    assert message["content"] is None and calls_of(message["tool_calls"]) == CALLS[:1]


def test_without_tools_the_reply_is_text() -> None:
    app = scripted_app(REPLY, USER)
    try:
        status, body = post(app, {"messages": USER, "max_tokens": 400})
    finally:
        app.close()
    message = json.loads(body)["choices"][0]["message"]
    assert status == 200 and message["content"] == REPLY and not message.get("tool_calls")


ANTHROPIC = {"model": "lfm", "messages": USER, "max_tokens": 400, "tools": [
    {"name": "get_weather", "input_schema": TOOLS[0]["function"]["parameters"]},
    {"name": "search", "input_schema": TOOLS[1]["function"]["parameters"]}]}


@pytest.mark.parametrize("whole", WHOLE)
def test_anthropic_complete_reply(whole) -> None:
    app = scripted_app(REPLY, USER, whole_markers=whole)
    try:
        status, body = post(app, ANTHROPIC, path="/v1/messages")
    finally:
        app.close()
    reply = json.loads(body)
    assert status == 200 and reply["stop_reason"] == "tool_use"
    assert [(b["name"], b["input"]) for b in reply["content"] if b["type"] == "tool_use"] == CALLS


@pytest.mark.parametrize("whole", WHOLE)
def test_anthropic_stream(whole) -> None:
    app = scripted_app(REPLY, USER, whole_markers=whole)
    try:
        status, body = post(app, {**ANTHROPIC, "stream": True}, path="/v1/messages")
    finally:
        app.close()
    events = sse(body)
    starts = [e for e in events if e["type"] == "content_block_start"]
    assert status == 200 and [s["content_block"]["type"] for s in starts] == ["text", "tool_use", "tool_use"]
    text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta")
    assert text == "Checking."
    arguments: dict[int, str] = {}
    for event in events:
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta":
            arguments[event["index"]] = arguments.get(event["index"], "") + event["delta"]["partial_json"]
    assert [(s["content_block"]["name"], json.loads(arguments[s["index"]])) for s in starts[1:]] == CALLS
    assert [e for e in events if e["type"] == "message_delta"][-1]["delta"]["stop_reason"] == "tool_use"


def test_history_with_calls_and_results_is_accepted_by_both_routes() -> None:
    openai = USER + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "get_weather", "arguments": json.dumps({"city": "Metz"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
    anthropic = USER + [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Metz"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "sunny"}]}]
    app = scripted_app("It is sunny.", openai)
    try:
        status, body = post(app, {"messages": openai, "tools": TOOLS, "max_tokens": 50})
        assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "It is sunny."
    finally:
        app.close()
    from pli.server.anthropic_translate import messages as anthropic_messages

    app = scripted_app("It is sunny.", anthropic_messages(anthropic))
    try:
        status, body = post(app, {**ANTHROPIC, "messages": anthropic}, path="/v1/messages")
        assert status == 200 and json.loads(body)["content"][0]["text"] == "It is sunny."
    finally:
        app.close()


@pytest.mark.parametrize("form,opens", [((START, "[", "("), False), (("<tool_call>", "\n<function=", ">"), True), (None, True)])
def test_the_structure_drafts_open_with_a_qwen_call_only_for_templates_that_write_one(monkeypatch, form, opens) -> None:
    import pli.engine.tool_draft as draft

    seen: list[bool] = []

    class Spy(draft.ToolCallProposer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs.get("open_at_start", True))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(draft, "ToolCallProposer", Spy)
    app = scripted_app(REPLY, USER, use_proposer=True)
    monkeypatch.setattr(app, "_call_form", lambda: form)
    try:
        status, _ = post(app, {"messages": USER, "tools": TOOLS, "max_tokens": 400})
    finally:
        app.close()
    assert status == 200 and seen == [opens]


# --- the real template ---------------------------------------------------------------------------------------------

needs_checkpoint = pytest.mark.skipif(not (CHECKPOINT / "chat_template.jinja").exists(), reason="LFM2.5 checkpoint absent")


@pytest.fixture(scope="module")
def lfm_tokenizer():
    from mlx_lm.utils import load_tokenizer

    return load_tokenizer(CHECKPOINT)


HISTORY = USER + [
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps(
            {"city": "Metz", "n": 3, "ok": True, "z": None, "l": [1, "a'b"], "d": {"a": True, "b": None}})}},
        {"id": "c2", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    {"role": "assistant", "content": "done", "tool_calls": []},
    {"role": "assistant", "content": "again", "tool_calls": None},
    {"role": "user", "content": "ok"},
]


@needs_checkpoint
def test_template_renders_the_history_and_the_parser_reads_it_back(lfm_tokenizer) -> None:
    text = lfm_tokenizer.decode(render_prompt_ids(lfm_tokenizer, HISTORY, tools=TOOLS))
    block = re.search(re.escape(START) + r".*?" + re.escape(END), text).group(0)
    assert block == (START + "[get_weather(city='Metz', n=3, ok=True, z=None, l=[1, \"a'b\"], "
                     'd={"a": true, "b": null}), search()]' + END)
    assert "<|im_start|>tool\nsunny<|im_end|>" in text
    assert text.count(START) == 1                                    # an empty or null tool_calls writes no block
    assert "done<|im_end|>" in text and "again<|im_end|>" in text
    assert parse_pythonic_block(block) == [
        ("get_weather", {"city": "Metz", "n": 3, "ok": True, "z": None, "l": [1, "a'b"], "d": {"a": True, "b": None}}),
        ("search", {})]


@needs_checkpoint
def test_template_renders_anthropic_history(lfm_tokenizer) -> None:
    from pli.server.anthropic_translate import messages as anthropic_messages

    history = anthropic_messages(USER + [
        {"role": "assistant", "content": [{"type": "text", "text": "Let me look."},
                                          {"type": "tool_use", "id": "c1", "name": "search", "input": {"query": "q"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "found"}]}])
    text = lfm_tokenizer.decode(render_prompt_ids(lfm_tokenizer, history, tools=TOOLS))
    assert "Let me look." + START + "[search(query='q')]" + END + "<|im_end|>" in text
    assert "<|im_start|>tool\nfound<|im_end|>" in text


@needs_checkpoint
def test_the_markers_are_whole_tokens_that_decode_in_place(lfm_tokenizer) -> None:
    for marker in (START, END):
        assert lfm_tokenizer.convert_tokens_to_ids(marker) >= 0 and len(lfm_tokenizer.encode(marker)) == 1
    assert lfm_tokenizer.decode(lfm_tokenizer.encode(REPLY)) == REPLY       # not special tokens: decode keeps them


@needs_checkpoint
def test_a_required_call_is_gated_on_the_pythonic_opener(lfm_tokenizer) -> None:
    from pli.server.request_options import RequestOptions

    class Options(RequestOptions):
        def __init__(self) -> None:
            self.tokenizer, self.tokenizer_lock = lfm_tokenizer, threading.Lock()

    assert Options()._call_form() == (START, "[", "(")


def test_a_long_unkeyed_argument_is_read_in_linear_time() -> None:
    """The regex fallback restarted its key match at every character: 40 000 characters took seconds."""
    import time

    from pli.tool_pythonic import parse_pythonic_calls

    started = time.monotonic()
    calls = parse_pythonic_calls("[f(" + "x" * 50_000 + ")]")
    assert calls == [("f", {})]
    assert time.monotonic() - started < 2.0


def test_many_unclosed_calls_are_read_in_linear_time():
    import time
    from pli.tool_pythonic import _regex_call
    text = "[a(" * 20000
    start = time.perf_counter()
    assert _regex_call(text) is None
    assert time.perf_counter() - start < 1.0
    # same first match as the unbounded search (mlx-lm semantics): the first "[a(" runs to the closing ")]"
    import re
    sample = "x [a(" * 50 + "[f(k=1)]"
    assert re.search(r"\[(?P<name>[\w.]+)\((?P<args>.*?)\)\]", sample, re.DOTALL).group("name") == _regex_call(sample)[0]
