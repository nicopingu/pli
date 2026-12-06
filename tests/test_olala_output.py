"""PLI 7.6.6: Olala's reply channels read as Qwen's markup (server/text.py olala_text)."""

from __future__ import annotations

import json

from pli.server.text import INKLING_MARKERS, olala_text, split_thinking

S, C, E = "<|channel_start|>", "<|content|>", "<|channel_end|>"


def test_thinking_then_answer():
    raw = "Je réfléchis." + E + S + "final" + C + "Bonjour !" + E + "<|im_end|>"
    t = olala_text(raw, thinking=True, finished=True)
    assert t == "<think>Je réfléchis.</think>Bonjour !"
    assert split_thinking(t, finished=True, markers=INKLING_MARKERS) == ("Je réfléchis.", "Bonjour !")


def test_thinking_off_starts_with_the_final_channel():
    raw = S + "final" + C + "Réponse." + E + "<|im_end|>"
    assert olala_text(raw, thinking=False, finished=True) == "Réponse."


def test_a_tool_call():
    raw = ("Il faut la météo." + E + S + "tools" + C + '<toolcalls><call id="c1"><name>meteo</name>'
           '<arguments>{"ville": "Metz"}</arguments></call></toolcalls>' + E + "<|im_end|>")
    t = olala_text(raw, thinking=True, finished=True)
    call = t[t.index("<tool_call>") + 11:t.index("</tool_call>")]
    assert json.loads(call) == {"name": "meteo", "arguments": {"ville": "Metz"}}


def test_streaming_holds_partial_markers():
    assert olala_text("Je réfléchis<|chan", thinking=True, finished=False) == "<think>Je réfléchis"
    assert olala_text("Fini." + E + S + "fi", thinking=True, finished=False) == "<think>Fini.</think>"


def test_olala_template_turns_reasoning_off_by_the_effort_none():
    from types import SimpleNamespace

    from pli.server.text import effort_off_named
    tpl = '{%- if reasoning_effort|lower in ["none", "disabled"] -%}{%- endif -%}'
    assert effort_off_named(SimpleNamespace(chat_template=tpl))
    assert not effort_off_named(SimpleNamespace(chat_template="{{ enable_thinking }}"))


def test_no_empty_think_block_after_olalas_closed_analysis():
    from pli.server.text import _empty_think_block

    class Tok:
        chat_template = "{{ preserve_thinking }}<|im_start|><|channel_start|>analysis<|content|><|channel_end|>"

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]
    assert _empty_think_block(Tok(), [9, 9]) == [9, 9]


def test_text_between_channels_is_not_the_reply():
    raw = ("Je réfléchis." + E + S + "final" + C + "Bonjour, je suis Olala." + E + "Bonjour, je suis Olala." + "<|im_end|>")
    assert olala_text(raw, thinking=True, finished=True) == "<think>Je réfléchis.</think>Bonjour, je suis Olala."
    raw = S + "final" + C + "Bonjour." + E + " Bonjour! (But the user asked"
    assert olala_text(raw, thinking=False, finished=True) == "Bonjour."
