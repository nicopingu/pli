from types import SimpleNamespace

from pli.server import text


def test_inkling_template_hears_none_when_thinking_is_off():
    ink = SimpleNamespace(chat_template='{%- set effort_map = {"none": 0.0, "minimal": 0.1, "high": 0.9} -%}')
    qwen = SimpleNamespace(chat_template="{%- if reasoning_effort == 'low' %}x{% endif %}")
    assert text.effort_off_named(ink) and not text.effort_off_named(qwen)
    assert not text.effort_off_named(SimpleNamespace(chat_template=None))
