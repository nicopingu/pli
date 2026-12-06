"""PLI 6.1.4 (Nicolas, 25/11/2026 22:39): the router answers Hermes's simple turns instead of the main model.

For a chat request addressed to the main model, the parent asks the router (LFM2.5 served by PLI, ``/v1/pli/choose``,
about 50 ms) to classify the LAST USER MESSAGE with the routes of Shyrka's router: ``answer`` (greeting, short
question), ``task`` (anything that needs work), ``image``, ``sound``, ``video``. Every route but ``task``, with the
probability of ``task`` under the threshold, sends the request to the router model; ``task`` keeps the main model.
The decision is kept per user message, so the steps of one turn (tool call, tool result, final answer) stay on the
same model. Any failure (router down, timeout, unreadable answer) keeps the main model. Nothing of the content is
logged: the event gives the route, the probability and the time only.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

ROUTES = ["answer", "task", "image", "sound", "video"]
PETITES = {"answer", "image", "sound", "video"}
PREFIX = '{"route": "'
# the classification prompt for Hermes's messages (PLI 7.5: in English, the routes too; the short answer comes in the
# message's own language)
# PLI 7.5 (27/11/2026): the English instruction measured by bench aig-fr-en4 against the French one (cases 49/58
# against 47/58; messages sent to the small model 7 against 5, the same mistakes on follow-ups)
SYSTEM = (
    "You are the router of Hermes, Nicolas's assistant. You only see his last message, not the conversation. For each message received, choose ONE route:\n"
    "- answer: only a message that is complete on its own and needs nothing else: a greeting, a thank-you, a stable general-knowledge question or a small mental calculation, which you answer in one sentence, without a tool, without a search and without today's information.\n"
    "- task: everything else that is text: acting or working (house control, today's information, internet, servers, writing, coding, explaining, planning, comparing), and any message that refers to the conversation, to earlier work, to a test, to a result, or to you, your model, your tools or your settings (why?, is it ok?, did it pass?, go on, which model are you?).\n"
    '- image: creating or changing an image, a drawing, a poster, a logo, a photo.\n'
    '- sound: creating music, a sound effect, a song, or reading a text aloud.\n'
    '- video: creating a video or an animation, making an image move.\n'
    'Rule: when in doubt between answer and task, choose task.\n'
    'Reply only in JSON: {"route": "..."}; if the route is answer, add "answer": "your short answer, in the language of the message".\n'
    'Examples (a sentence, then the expected reply):\n'
    '"Hi, how are you?" -> {"route": "answer", "answer": "Very well, thank you!"}\n'
    '"Thanks a lot" -> {"route": "answer", "answer": "You\'re welcome!"}\n'
    '"What is six times seven?" -> {"route": "answer", "answer": "Forty-two."}\n'
    '"Who painted the Mona Lisa?" -> {"route": "answer", "answer": "Leonardo da Vinci."}\n'
    '"Turn off the kitchen light" -> {"route": "task"}\n'
    '"Is it going to rain this afternoon?" -> {"route": "task"}\n'
    '"why?" -> {"route": "task"}\n'
    '"Is it ok now?" -> {"route": "task"}\n'
    '"Which model are you using?" -> {"route": "task"}\n'
    '"Draw a house by a lake" -> {"route": "image"}\n'
    '"Play me a calm guitar tune" -> {"route": "sound"}\n'
    '"Make an animation of a bird taking off" -> {"route": "video"}')
# LFM2's chat template with an empty reasoning block, as Shyrka sends it (raw prompt: the same prefix cache every time)
TEMPLATE = ("<|startoftext|><|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n"
           "<|im_start|>assistant\n<think>\n</think>\n")
LENGTH_MAX = 2000            # characters of the message that are read (a long message is work anyway)


def message_text(content: Any) -> str:
    """The text of an OpenAI or Anthropic message content (a string, or a list of parts)."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text")
                         and isinstance(p.get("text"), str))
    return ""


def last_message(champs: dict[str, Any]) -> str:
    """The last message of role user, or "" (none, or images in it: the router does not read images)."""

    messages = champs.get("messages")
    if not isinstance(messages, list):
        return ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") not in ("text", "input_text", None)
                                           and "tool" not in str(p.get("type")) for p in c):
                return ""
            if isinstance(c, list) and any(isinstance(p, dict) and str(p.get("type")) == "tool_result" for p in c):
                continue                             # Anthropic: a tool result travels as a user message
            return message_text(c).strip()
    return ""


# PLI 7.0.1 (Nicolas 26/11/2026): a short message that follows a generation ("flip it", "more to the side") does not
# look like an image request on its own: the router reads one message, not the conversation, and missed 14 of 31 such
# follow-ups on Hermes's real messages. The family of the previous generation tool call is warmed for it.
MARQUES_SUITE = (("video", ("video-c3po", "pli-video", "generer_video", "h3mlx")),
                 ("image", ("image-c3po", "pli-image", "generer_image", "/v1/images")),
                 ("sound", ("pli-voix", "voix-c3po", "generer_son", "/v1/audio/speech")))
LENGTH_SUITE = 400           # characters: a longer message is a new request, judged on its own


def _calls_text(message: dict[str, Any]) -> str:
    """The tool calls of an assistant message as text (OpenAI tool_calls, Anthropic tool_use parts)."""

    chunks = []
    for tc in message.get("tool_calls") or []:
        if isinstance(tc, dict):
            f = tc.get("function") or {}
            chunks.append(f"{f.get('name', '')} {f.get('arguments', '')}")
    c = message.get("content")
    if isinstance(c, list):
        for p in c:
            if isinstance(p, dict) and p.get("type") == "tool_use":
                chunks.append(f"{p.get('name', '')} {json.dumps(p.get('input', {}), ensure_ascii=False)}")
    return " ".join(chunks)


def family_next(champs: dict[str, Any]) -> str | None:
    """The route (image, sound, video) of the generation the previous turn called, if the last user message is short;
    else None. Only the assistant messages before the last user message are read (the turn of the request itself is
    not: its own steps keep the decision of its first one)."""

    messages = champs.get("messages")
    if not isinstance(messages, list):
        return None
    last = len(messages) - 1
    while last >= 0 and not (isinstance(messages[last], dict) and messages[last].get("role") == "user"
                                and last_message({"messages": [messages[last]]})):
        last -= 1
    if last < 0 or len(last_message({"messages": [messages[last]]})) > LENGTH_SUITE:
        return None
    for m in reversed(messages[:last]):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        text = _calls_text(m).lower()
        if not text:
            continue
        for route, marques in MARQUES_SUITE:
            if any(x in text for x in marques):
                return route
        return None                                  # the latest tool call was not a generation
    return None


def decider(port: int, text: str, threshold: float, delay_s: float = 2.0) -> dict[str, Any] | None:
    """{"route", "task", "petit", "ms"}, or None when the router cannot answer in time."""

    body = {"model": "default_model", "prompt": TEMPLATE.format(s=SYSTEM, u=text[:LENGTH_MAX]),
             "output_prefix": PREFIX, "options": ROUTES}
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/pli/choose", json.dumps(body).encode("utf-8"),
                                {"Content-Type": "application/json", "X-PLI-Priority": "1"})
    t = time.monotonic()
    try:
        with urllib.request.urlopen(rq, timeout=delay_s) as f:  # http://host:port of the local PLI server; nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            d = json.loads(f.read())
        route = d["choice"]
        task = float(d["probabilities"]["task"])
    except Exception:                                # noqa: BLE001 -- any failure keeps the main model
        return None
    return {"route": route, "task": task, "small": route in PETITES and task < threshold,
            "ms": round(1e3 * (time.monotonic() - t), 1)}
