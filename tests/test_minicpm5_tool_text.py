"""MiniCPM5 tool calls (<function name=..><param name=..>) read as Qwen coder markup, typed by the tool schema."""
import json

from pli.server.text import hide_tool_calls, minicpm_text
from pli.server.tools import parse_tool_calls_from_content

T = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object", "properties": {
         "commande": {"type": "string"}}}}},
     {"type": "function", "function": {"name": "agenda", "parameters": {"type": "object", "properties": {
         "titre": {"type": "string"}, "duree": {"type": "integer"}, "tags": {"type": "array"}}}}}]
S = 'Je vais vérifier.\n<function name="terminal"><param name="commande">df -h /</param></function>'


def test_one_call():
    content, calls = parse_tool_calls_from_content(minicpm_text(S, finished=True), T)
    assert content == "Je vais vérifier." and calls[0]["function"]["name"] == "terminal"
    assert json.loads(calls[0]["function"]["arguments"]) == {"commande": "df -h /"}


def test_typed_cdata_two_calls():
    s2 = ('<function name="agenda"><param name="titre"><![CDATA[point <budget>\n& co]]></param>'
          '<param name="duree">45</param><param name="tags">["a", "b"]</param></function>\n'
          '<function name="terminal"><param name="commande">ls</param></function>')
    content, calls = parse_tool_calls_from_content(minicpm_text(s2, finished=True), T)
    assert content == "" and [c["function"]["name"] for c in calls] == ["agenda", "terminal"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"titre": "point <budget>\n& co", "duree": 45,
                                                             "tags": ["a", "b"]}


def test_streaming_holds_partial_call():
    head = "Je vais vérifier.\n"
    for cut in (5, 12, 30, 60):
        assert hide_tool_calls(minicpm_text(S[:len(head) + cut], finished=False), finished=False) == head
    assert minicpm_text("pas d'appel ici <function", finished=False) == "pas d'appel ici "
    assert minicpm_text("pas d'appel ici", finished=True) == "pas d'appel ici"
