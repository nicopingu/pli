"""PLI 7.6: Inkling 2's reply messages read as Qwen's markup (reasoning, text, tool calls)."""

from pli.server.text import INKLING_MARKERS, inkling_text, split_thinking
from pli.server.tools import parse_tool_calls_from_content

R = ("<|message_model|><|content_thinking|>The user asks.<|end_message|>"
     "<|message_model|><|content_text|>Je suis Hermes.<|end_message|><|content_model_end_sampling|>")


def test_thinking_then_text():
    t = inkling_text(R, finished=True)
    assert t == "<think>The user asks.</think>Je suis Hermes."
    reasoning, response = split_thinking(t, finished=True, markers=INKLING_MARKERS)
    assert reasoning == "The user asks." and response == "Je suis Hermes."


def test_text_only():
    t = inkling_text("<|message_model|><|content_text|>Bonjour.<|end_message|>", finished=True)
    assert split_thinking(t, finished=True, markers=INKLING_MARKERS) == ("", "Bonjour.")


def test_stream_grows_and_holds_header():
    vus = []
    for n in range(1, len(R) + 1):
        t = inkling_text(R[:n], finished=False)
        _, rep = split_thinking(t, finished=False, markers=INKLING_MARKERS)
        vus.append(rep)
    assert all("<|" not in v for v in vus)
    assert all(vus[i].startswith(vus[i - 1]) for i in range(1, len(vus)) if vus[i - 1])
    assert vus[-1] == "Je suis Hermes."


def test_tool_call():
    r = ('<|message_model|><|content_thinking|>Read it.<|end_message|>'
         '<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"a.txt"}}'
         '<|end_message|><|content_model_end_sampling|>')
    t = inkling_text(r, finished=True)
    _, rep = split_thinking(t, finished=True, markers=INKLING_MARKERS)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object",
              "properties": {"path": {"type": "string"}}}}}]
    rest, appels = parse_tool_calls_from_content(rep, tools)
    assert appels, rep
    assert rest.strip() == ""
    assert appels[0]["function"]["name"] == "read_file" and '"a.txt"' in appels[0]["function"]["arguments"]


def test_header_being_written_is_held():
    assert inkling_text("<|message_model|><|content_text|>Ok.<|end_message|><|message_model|>read_fi",
                        finished=False) == "Ok."


def test_two_text_messages():
    r = "<|message_model|><|content_text|>A<|end_message|><|message_model|><|content_text|>B<|end_message|>"
    assert inkling_text(r, finished=True) == "A\n\nB"



def test_thinking_off_reply_starts_inside_the_text_message():
    from pli.server.text import INKLING_TEXT_OPEN
    r = "Bonjour.<|end_message|><|message_model|>meteo<|content_invoke_tool_json|>{\"name\":\"meteo\",\"args\":{}}<|end_message|>"
    t = inkling_text(INKLING_TEXT_OPEN + r, finished=True)
    assert t == 'Bonjour.<tool_call>{"name":"meteo","args":{}}</tool_call>'
    assert inkling_text(INKLING_TEXT_OPEN + "Bon", finished=False) == "Bon"


def test_prompt_opens_the_text_message_with_thinking_off():
    from pli.server import text as tx

    class T:
        chat_template = "x"
        unk_token_id = 0
        ids = {"<|message_model|>": 5, "<|content_text|>": 6, "<|content_thinking|>": 7}

        def convert_tokens_to_ids(self, s):
            return self.ids.get(s, 0)

    assert tx._inkling_text_open(T(), [1, 2]) == [1, 2, 5, 6]

    class Q(T):
        ids = {}

    assert tx._inkling_text_open(Q(), [1, 2]) == [1, 2]
