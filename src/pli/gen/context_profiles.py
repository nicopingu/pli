"""PLI-auto context profiles (Nicolas, 05/12/2026: « le premier message de chaque nouvelle conversation, brut, analysé,
puis enrichi par ce qu'il faut ; avoir une vue et pouvoir éditer les profils dans la page web »).

A profile is the context a conversation gets from its first message on: which groups of known tools it drops (a tool no
group knows always stays) and which skill categories it keeps. The router picks the profile from the raw first user
message. This module holds the profiles (a JSON file the web page edits), the plan (the router's choice), and the
observer: in ``observe`` mode PLI only writes down, per conversation, the profile it would have chosen and the tools the
conversation really called, so the profiles can be checked and learned before they change any request. Nothing of the
messages is written: profile names, tool names, probabilities and times only.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

MODES = ("off", "observe", "on")
VIRTUAL_MODEL = "pli-auto"     # a client that names this model gets the main model with its profile applied (on mode for its requests)
FILE_VARIABLE = "PLI_PROFILES_FILE"
LOG_VARIABLE = "PLI_AUTO_LOG"
DEFAULT_FILE = "~/.config/pli/context-profiles.json"
DEFAULT_LOG = "~/.config/pli/pli-auto.jsonl"
LOG_MAX_BYTES = 20 * 1024 * 1024
BACKUPS_KEPT = 10
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
MEMORY_BLOCK = re.compile(r"<memory-context>.*?</memory-context>", re.S)

# The starting point (bench of 05/12/2026: 4 profiles right out of 5, 1.5 to 2.6 s to the first word when warmed).
DEFAULT: dict[str, Any] = {
    "version": 1,
    "threshold": 0.8,
    "groups": {
        "kanban": ["kanban_*"],
        "notes": ["topaze_*", "mcp__topaze__*", "obsidian_*"],
        "code": ["terminal", "read_file", "write_file", "patch", "search_files", "execute_code", "process_manage"],
        "web": ["web_search", "web_extract", "browser_*"],
        "media": ["image_generate", "vision_analyze", "video_*", "text_to_speech", "pli_medias_*"],
        "home": ["ha_*"],
    },
    "profiles": {
        "conversation": {"description": "greeting, simple question, general knowledge, small talk",
                         "drop": ["kanban", "notes", "web", "media", "home"], "skills": []},
        "image": {"description": "create or change an image, a drawing, a photo, a poster, a video, a voice",
                  "drop": ["kanban", "notes", "code", "web", "home"], "skills": ["creative", "media"]},
        "code": {"description": "write, fix or run code, scripts, servers, disks, logs, files, the terminal",
                 "drop": ["kanban", "web", "media", "home"], "skills": ["software-development", "devops"]},
        "web": {"description": "search the internet, today's information, prices, news",
                "drop": ["kanban", "notes", "code", "media", "home"], "skills": ["research", "web"]},
        "notes": {"description": "notes, the Topaze vault, Obsidian, documentation",
                  "drop": ["kanban", "code", "web", "media", "home"], "skills": ["obsidian", "note-taking"]},
        "home": {"description": "the lights, heating and shutters of the house (Home Assistant)",
                 "drop": ["kanban", "notes", "code", "web", "media"], "skills": ["home", "home-assistant"]},
        "complet": {"description": "anything else, or several of these", "drop": [], "skills": ["*"],
                    "pinned": True},
    },
    "examples": [
        ["Hi!", "conversation"], ["What is 6 x 7?", "conversation"], ["Draw a cat", "image"],
        ["Write a Python script that renames files", "code"], ["Fix this bash error", "code"],
        ["What is the weather today?", "web"], ["Latest news about Apple", "web"],
        ["Find my note about the backup in Topaze", "notes"], ["Turn off the kitchen light", "home"],
        ["Plan my week and send an email", "complet"],
    ],
}


def profiles_file() -> Path:
    return Path(os.environ.get(FILE_VARIABLE) or DEFAULT_FILE).expanduser()


def log_file() -> Path:
    return Path(os.environ.get(LOG_VARIABLE) or DEFAULT_LOG).expanduser()


# ----------------------------------------------------------------------------------------------- the profiles file
def validate(data: Any) -> dict[str, Any]:
    """The profiles as PLI uses them, or ValueError saying what is wrong (the web page shows it)."""

    if not isinstance(data, dict):
        raise ValueError("the profiles are a JSON object")
    groups = data.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups: an object of group name -> list of tool name patterns")
    for g, pats in groups.items():
        if not NAME.fullmatch(str(g)) or not isinstance(pats, list) or not all(isinstance(p, str) and p for p in pats):
            raise ValueError(f"group {g!r}: a short lowercase name and a list of tool name patterns")
    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("profiles: an object of profile name -> profile")
    for name, p in profiles.items():
        if not NAME.fullmatch(str(name)):
            raise ValueError(f"profile {name!r}: lowercase letters, digits, dash or underscore (32 at most)")
        if not isinstance(p, dict) or not isinstance(p.get("description", ""), str) or not p.get("description"):
            raise ValueError(f"profile {name}: a description (the router reads it)")
        drop = p.get("drop", [])
        if not isinstance(drop, list) or any(g not in groups for g in drop):
            raise ValueError(f"profile {name}: drop lists known groups only ({', '.join(groups)})")
        if not isinstance(p.get("skills", []), list) or not all(isinstance(s, str) for s in p.get("skills", [])):
            raise ValueError(f"profile {name}: skills is a list of skill categories")
    if "complet" not in profiles or profiles["complet"].get("drop"):
        raise ValueError("the profile « complet » must exist and drop nothing (the fallback)")
    threshold = data.get("threshold", 0.8)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 <= threshold <= 1:
        raise ValueError("threshold: a probability between 0 and 1")
    examples = data.get("examples", [])
    if not isinstance(examples, list) or any(not (isinstance(e, list) and len(e) == 2 and e[1] in profiles)
                                             for e in examples):
        raise ValueError("examples: a list of [message, profile] with known profiles")
    return {"version": 1, "threshold": float(threshold), "groups": groups, "profiles": profiles, "examples": examples}


def load(path: Path | None = None) -> dict[str, Any]:
    """The profiles of this installation; the defaults while no file was saved (or when it is unreadable)."""

    path = path or profiles_file()
    try:
        return validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return json.loads(json.dumps(DEFAULT))


def save(data: Any, path: Path | None = None) -> dict[str, Any]:
    """Checked, then written atomically; the file it replaces is kept (the last ten), so a save can be undone."""

    clean = validate(data)
    path = path or profiles_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        keep = path.with_name(f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.json")
        shutil.copyfile(path, keep)
        olds = sorted(path.parent.glob(f"{path.stem}.2*.json"))
        for old in olds[:-BACKUPS_KEPT]:
            old.unlink(missing_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return clean


# ------------------------------------------------------------------------------------------------ requests
def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
    return ""


def raw_text(content: Any) -> str:
    """The user's own words: the blocks a harness adds to the message (recalled memory) taken out."""

    return MEMORY_BLOCK.sub("", message_text(content)).strip()


def is_first_turn(fields: dict[str, Any]) -> bool:
    """One user message and nothing answered yet: the first request of a new conversation."""

    msgs = [m for m in fields.get("messages") or [] if isinstance(m, dict)]
    roles = [m.get("role") for m in msgs if m.get("role") not in ("system", "developer")]
    return roles == ["user"]


def first_user_text(fields: dict[str, Any]) -> str:
    for m in fields.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user":
            return raw_text(m.get("content"))
    return ""


def human_texts(fields: dict[str, Any]) -> list[str]:
    """The user's own messages, raw, in order: tool results (OpenAI ``tool`` role, Anthropic ``tool_result`` blocks)
    are not the user speaking and are left out."""

    out = []
    for m in fields.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user":
            text = raw_text(m.get("content"))
            if text:
                out.append(text)
    return out


def groups_kept_by(profile: str, data: dict[str, Any]) -> set[str]:
    """The tool groups a profile keeps (every group for one that drops none, such as « complet »)."""

    prof = data["profiles"].get(profile) or data["profiles"]["complet"]
    return set(data["groups"]) - set(prof.get("drop", []))


def conversation_key(fields: dict[str, Any]) -> str:
    """The same for every request of one conversation: its first user message (raw) hashed."""

    return hashlib.sha256(first_user_text(fields).encode("utf-8", "replace")).hexdigest()[:16]


def tool_names(fields: dict[str, Any]) -> list[str]:
    out = []
    for t in fields.get("tools") or []:
        if isinstance(t, dict):
            n = (t.get("function") or {}).get("name") if isinstance(t.get("function"), dict) else t.get("name")
            if isinstance(n, str):
                out.append(n)
    return out


def called_tools(fields: dict[str, Any]) -> list[str]:
    """The tools the conversation has called so far, in order (OpenAI tool_calls and Anthropic tool_use blocks)."""

    out = []
    for m in fields.get("messages") or []:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            n = (tc.get("function") or {}).get("name") if isinstance(tc, dict) else None
            if isinstance(n, str):
                out.append(n)
        if isinstance(m.get("content"), list):
            out += [b.get("name") for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_use"
                    and isinstance(b.get("name"), str)]
    return out


def tool_results(fields: dict[str, Any]) -> list[str]:
    """The text of the tools' results so far (OpenAI ``tool`` messages, Anthropic ``tool_result`` blocks)."""

    out = []
    for m in fields.get("messages") or []:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "tool":
            text = m.get("content") if isinstance(m.get("content"), str) else message_text(m.get("content"))
            if text:
                out.append(text)
        elif isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    c = b.get("content")
                    text = c if isinstance(c, str) else message_text(c)
                    if text:
                        out.append(text)
    return out


def groups_named_in_results(fields: dict[str, Any], data: dict[str, Any]) -> set[str]:
    """PLI 0.7.87 (06/12/2026): the groups of the offered tools a tool result names. An agent that searches its tools
    (Hermes's tool_search) is told the tool to call: cut from the request, it was searched again every turn (Hermes,
    morning of 06/12: the same search 60 times, profile « image » holding 11 tools of 39)."""

    texts = tool_results(fields)
    if not texts:
        return set()
    blob = "\n".join(texts)
    out = set()
    for name in set(tool_names(fields)):
        g = group_of(name, data["groups"])
        if g and g not in out and re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", blob):
            out.add(g)
    return out


def repeated_call(fields: dict[str, Any], times: int = 3) -> bool:
    """Whether the last ``times`` assistant turns each made the same tool calls (names and arguments): a loop."""

    turns = []
    for m in fields.get("messages") or []:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        calls = []
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(f, dict):
                calls.append((f.get("name"), str(f.get("arguments"))))
        if isinstance(m.get("content"), list):
            calls += [(b.get("name"), json.dumps(b.get("input"), sort_keys=True, ensure_ascii=False))
                      for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
        turns.append(tuple(calls))
    last = turns[-times:]
    return len(last) == times and bool(last[0]) and all(c == last[0] for c in last)


def client_key(fields: dict[str, Any], source: str = "") -> str:
    """Which client a request comes from: its X-PLI-Source header, else the fingerprint of its tool set (each harness,
    and each Hermes profile, sends its own set), so the line memory of one client never mixes with another's."""

    if source:
        return source[:40]
    names = sorted(tool_names(fields))
    return "tools-" + hashlib.sha256("|".join(names).encode()).hexdigest()[:8] if names else "no-tools"


def group_of(name: str, groups: dict[str, list[str]]) -> str | None:
    for g, pats in groups.items():
        if any(fnmatch.fnmatchcase(name, p) for p in pats):
            return g
    return None


def kept_tools(names: list[str], profile: str, data: dict[str, Any]) -> list[str]:
    """The tools a profile keeps: every tool but those of its dropped groups (a tool no group knows stays)."""

    drop = set(data["profiles"].get(profile, {}).get("drop", []))
    return [n for n in names if group_of(n, data["groups"]) not in drop]


SKILL_HEADER = re.compile(r"^  (?P<cat>[^ \-][^:\[]*?)(?: \[names only\])?:")


def filter_skills_index(text: str, keep: list[str]) -> str:
    """The skills index of a system prompt (Hermes's <available_skills> block) cut to the categories kept; a row whose
    category cannot be told stays. « * » keeps everything."""

    if "*" in keep or "<available_skills>" not in text:
        return text
    head, _, rest = text.partition("<available_skills>")
    body, sep, tail = rest.partition("</available_skills>")
    if not sep:
        return text
    out, current = [], None
    for line in body.split("\n"):
        m = SKILL_HEADER.match(line)
        if m and not line.startswith("  - "):
            current = m.group("cat").strip()
            if current.split("/", 1)[0] in keep or current in keep:
                out.append(line)
            continue
        if line.startswith("    ") and current is not None:
            if current.split("/", 1)[0] in keep or current in keep:
                out.append(line)
            continue
        current = None
        out.append(line)                                   # top-level rows and blank lines stay
    return head + "<available_skills>" + "\n".join(out) + "</available_skills>" + tail


def apply_profile(fields: dict[str, Any], profile: str, data: dict[str, Any], back: set[str] | frozenset = frozenset()) -> dict[str, int]:
    """On mode: the request cut to the profile, in place: tools of its dropped groups out (except the groups brought
    ``back`` because the conversation called one of their tools), skills index cut to its categories. Returns counts."""

    prof = data["profiles"].get(profile) or data["profiles"]["complet"]
    drop = set(prof.get("drop", [])) - set(back)
    tools = fields.get("tools") or []
    kept = []
    for t in tools:
        n = (t.get("function") or {}).get("name") if isinstance(t, dict) and isinstance(t.get("function"), dict) else (t.get("name") if isinstance(t, dict) else None)
        if not isinstance(n, str) or group_of(n, data["groups"]) not in drop:
            kept.append(t)
    if tools:
        fields["tools"] = kept
    keep = list(prof.get("skills", []))
    for m in fields.get("messages") or []:
        if isinstance(m, dict) and m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
            m["content"] = filter_skills_index(m["content"], keep)
    if isinstance(fields.get("system"), str):
        fields["system"] = filter_skills_index(fields["system"], keep)
    elif isinstance(fields.get("system"), list):
        for b in fields["system"]:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                b["text"] = filter_skills_index(b["text"], keep)
    return {"tools": len(tools), "kept": len(kept)}


def groups_called(fields: dict[str, Any], data: dict[str, Any]) -> set[str]:
    return {g for g in (group_of(n, data["groups"]) for n in called_tools(fields)) if g}


# ------------------------------------------------------------------------------------------------ the plan
def plan_prompt(data: dict[str, Any]) -> str:
    profs = "; ".join(f"{k}: {p['description']}" for k, p in data["profiles"].items())
    ex = "; ".join(f'"{m}" -> {p}' for m, p in data.get("examples", []))
    return ("Choose the context profile the assistant needs for the user's first message. Profiles: " + profs + ". "
            + (f"Examples: {ex}. " if ex else "") + 'Reply in JSON: {"profile": "..."}')


# Liquid AI's d1 decision models (d1-2B: LFM3-VL-2B post-trained to answer typed questions in one forward pass) read
# a ChatML prompt of their own: the state (here the user's message), « QUESTION: », the instructions, the options under
# single-token codes, « Reply with the option code only. », then the assistant turn opened with an empty think block;
# the answer is the softmax of the codes' logits there, divided by the release's temperature (calibration.json). This
# is the format of their prompt.py (choice questions, text state, prompt 1); PLI's /v1/pli/choose reads the codes.
D1_BOS, D1_LEAD = "<|startoftext|>", "<think></think>"
D1_INSTRUCTIONS = ("This is the first message of a new conversation with an assistant that has tools. Which context "
                   "profile does the assistant need to answer it?")


def d1_codes(n: int) -> list[str]:
    if not 1 <= n <= 26:
        raise ValueError("d1 choice: 1 to 26 options")
    return [chr(ord("A") + i) for i in range(n)]


def d1_names(data: dict[str, Any]) -> list[str]:
    """The profiles d1 chooses among: every one but those that drop nothing (« complet »). Offered a catch-all, d1 took
    it whenever it hesitated (15 of its 16 errors on 40 first messages, 05/12/2026); the threshold is its fallback."""

    names = [n for n, p in data["profiles"].items() if p.get("drop")]
    return names or list(data["profiles"])


def d1_prompt(text: str, data: dict[str, Any]) -> tuple[str, list[str]]:
    """The d1 prompt for the profile of a first message, and the option codes in ``d1_names`` order."""

    names = d1_names(data)
    codes = d1_codes(len(names))
    lines = "\n".join(f"{c} {data['profiles'][n].get('description') or n.replace('_', ' ')}" for c, n in zip(codes, names))
    ex = "; ".join(f'"{m}" -> {data["profiles"][p].get("description") or p}' for m, p in data.get("examples", [])
                   if p in names)
    instructions = D1_INSTRUCTIONS + (f" Examples: {ex}." if ex else "")
    state = text.replace("<|", "<\u200b|")              # a special token's text in the message is not the token
    prompt = (f"{D1_BOS}<|im_start|>user\n{state}\n\nQUESTION:\n{instructions}\n\nOptions:\n{lines}\n\n"
              f"Reply with the option code only.<|im_end|>\n<|im_start|>assistant\n{D1_LEAD}")
    return prompt, codes


def calibrated(probabilities: dict[str, float], temperature: float) -> dict[str, float]:
    """Option probabilities through a temperature: p ** (1 / t), normalized (d1's calibration)."""

    import math
    logs = {k: math.log(max(v, 1e-30)) / temperature for k, v in probabilities.items()}
    top = max(logs.values())
    exps = {k: math.exp(v - top) for k, v in logs.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def plan(port: int, text: str, data: dict[str, Any], template: str, delay_s: float = 3.0,
         headers: dict[str, str] | None = None, style: str = "json", temperature: float = 1.0) -> dict[str, Any] | None:
    """The router's choice for a first message: {"profile", "choice", "probability", "ms"}; under the threshold, the
    profile is « complet ». None when the router cannot answer in time. ``style`` « d1 »: the router is a d1 decision
    model, asked in its own prompt (``template`` unused), its answer through ``temperature``."""

    names = list(data["profiles"])
    if style == "d1":
        prompt, codes = d1_prompt(text[:4000], data)
        body = {"model": "default_model", "prompt": prompt, "output_prefix": "", "options": codes}
        rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/pli/choose", json.dumps(body).encode("utf-8"),
                                    {"Content-Type": "application/json", "X-PLI-Priority": "1", **(headers or {})})
        t = time.monotonic()
        try:
            with urllib.request.urlopen(rq, timeout=delay_s) as f:  # http://127.0.0.1:port of the local router; nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
                d = json.loads(f.read())
            offered = d1_names(data)
            probs = calibrated({offered[codes.index(c)]: float(v) for c, v in d["probabilities"].items()}, temperature)
        except Exception:  # noqa: BLE001 -- no plan: nothing changes
            return None
        choice = max(probs, key=probs.__getitem__)
        return {"profile": choice if probs[choice] >= data["threshold"] else "complet", "choice": choice,
                "probability": round(probs[choice], 3), "ms": round(1e3 * (time.monotonic() - t))}
    body = {"model": "default_model", "prompt": template.format(s=plan_prompt(data), u=text[:4000]),
            "output_prefix": '{"profile": "', "options": names}
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/pli/choose", json.dumps(body).encode("utf-8"),
                                {"Content-Type": "application/json", "X-PLI-Priority": "1", **(headers or {})})
    t = time.monotonic()
    try:
        with urllib.request.urlopen(rq, timeout=delay_s) as f:  # http://127.0.0.1:port of the local router; nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            d = json.loads(f.read())
        choice = d["choice"]
        prob = float(d["probabilities"][choice])
    except Exception:  # noqa: BLE001 -- no plan: nothing changes
        return None
    return {"profile": choice if prob >= data["threshold"] else "complet", "choice": choice,
            "probability": round(prob, 3), "ms": round(1e3 * (time.monotonic() - t))}


# ------------------------------------------------------------------------------------------------ stable prefix
# A harness rewrites part of its system prompt for each conversation (date, session, recalled memory): when that part
# comes early, nothing after it is in PLI's cache at the first message (Hermes: 30 different prompts for 39
# conversations in 7 days, the first word at 13 to 37 s). PLI learns, per client, which lines come back from one
# conversation to the next (hashes only, no text) and, in on mode, moves the lines it has never seen to the end.

def system_text(fields: dict[str, Any]) -> str:
    for m in fields.get("messages") or []:
        if isinstance(m, dict) and m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
            return m["content"]
    sysf = fields.get("system")
    if isinstance(sysf, str):
        return sysf
    if isinstance(sysf, list):
        return "\n".join(b.get("text", "") for b in sysf if isinstance(b, dict))
    return ""


def line_hash(line: str) -> str:
    return hashlib.sha256(line.strip().encode("utf-8", "replace")).hexdigest()[:10]


class LineMemory:
    """Per client: how many first messages carried each line of the system prompt (line hashes and counts only)."""

    MAX_LINES = 6000

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or log_file().with_name("pli-auto-lines.json")
        self.lock = threading.Lock()
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def record(self, client: str, text: str) -> None:
        with self.lock:
            c = self.data.setdefault(client or "-", {"firsts": 0, "lines": {}})
            c["firsts"] += 1
            for h in {line_hash(l) for l in text.split("\n") if l.strip()}:
                c["lines"][h] = c["lines"].get(h, 0) + 1
            if len(c["lines"]) > self.MAX_LINES:
                keep = sorted(c["lines"].items(), key=lambda kv: -kv[1])[: self.MAX_LINES // 2]
                c["lines"] = dict(keep)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                pass

    def volatile(self, client: str, text: str, min_firsts: int = 3) -> frozenset[str]:
        """The hashes of the lines never seen in earlier first messages of this client (decided once per conversation);
        empty until ``min_firsts`` first messages were seen, or when most of the prompt is new."""

        c = self.data.get(client or "-")
        if not c or c["firsts"] < min_firsts:
            return frozenset()
        hs = [line_hash(l) for l in text.split("\n") if l.strip()]
        new = frozenset(h for h in hs if c["lines"].get(h, 0) < 2)
        return frozenset() if len(new) * 2 > len(hs) else new


def stable_first(text: str, moved: frozenset[str]) -> str:
    """The lines whose hash is not in ``moved`` first, in their order; the moved ones at the end."""

    if not moved:
        return text
    lines = text.split("\n")
    stable = [l for l in lines if not l.strip() or line_hash(l) not in moved]
    late = [l for l in lines if l.strip() and line_hash(l) in moved]
    return "\n".join(stable).rstrip("\n") + "\n\n" + "\n".join(late) if late else text


def set_system_text(fields: dict[str, Any], text: str) -> None:
    for m in fields.get("messages") or []:
        if isinstance(m, dict) and m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
            m["content"] = text
            return
    if isinstance(fields.get("system"), str):
        fields["system"] = text


# ------------------------------------------------------------------------------------------------ the observer
class Observer:
    """Writes down, per conversation, the plan of its first message and the tools it calls afterwards (observe mode)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or log_file()
        self.lock = threading.Lock()
        self.seen: OrderedDict[str, int] = OrderedDict()      # conversation -> tool calls already written
        self.plans: OrderedDict[str, str] = OrderedDict()      # conversation -> profile
        self.lines: LineMemory | None = None

    def write(self, row: dict[str, Any]) -> None:
        row = {"t": round(time.time(), 3), **row}
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                if self.path.stat().st_size > LOG_MAX_BYTES:
                    os.replace(self.path, self.path.with_suffix(self.path.suffix + ".1"))
            except FileNotFoundError:
                pass
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def first(self, fields: dict[str, Any], decided: dict[str, Any] | None, data: dict[str, Any],
              client: str = "") -> None:
        conv = conversation_key(fields)
        names = tool_names(fields)
        profile = (decided or {}).get("profile")
        kept = kept_tools(names, profile, data) if profile else names
        if self.lines is not None:
            self.lines.record(client, system_text(fields))
        with self.lock:
            self.plans[conv] = profile or ""
            while len(self.plans) > 4000:
                self.plans.popitem(last=False)
        self.write({"event": "plan", "conv": conv, "client": client, "profile": profile,
                    "choice": (decided or {}).get("choice"), "probability": (decided or {}).get("probability"),
                    "ms": (decided or {}).get("ms"), "tools": len(names), "kept": len(kept)})

    def later(self, fields: dict[str, Any], data: dict[str, Any]) -> None:
        conv = conversation_key(fields)
        calls = called_tools(fields)
        with self.lock:
            done = self.seen.get(conv, 0)
            profile = self.plans.get(conv)
            if len(calls) <= done:
                return
            self.seen[conv] = len(calls)
            self.seen.move_to_end(conv)
            while len(self.seen) > 4000:
                self.seen.popitem(last=False)
        new = calls[done:]
        outside = []
        if profile:
            drop = set(data["profiles"].get(profile, {}).get("drop", []))
            outside = [n for n in new if group_of(n, data["groups"]) in drop]
        self.write({"event": "tools", "conv": conv, "profile": profile, "called": new, "outside": outside})


def stats(path: Path | None = None, days: float = 14.0) -> dict[str, Any]:
    """Per profile, over the last days: first messages planned, conversations that called tools, the share of those
    whose every call stayed inside the profile, and the tools called from outside it (what learning would add)."""

    path = path or log_file()
    since = time.time() - days * 86400
    plans: dict[str, str] = {}
    out: dict[str, dict[str, Any]] = {}
    convs_outside: dict[str, bool] = {}
    for p in (path.with_suffix(path.suffix + ".1"), path):
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("t", 0) < since:
                continue
            prof = r.get("profile") or "none"
            s = out.setdefault(prof, {"plans": 0, "with_tools": 0, "inside": 0, "outside_tools": {}, "ms": []})
            if r.get("event") == "plan":
                s["plans"] += 1
                plans[r["conv"]] = prof
                if isinstance(r.get("ms"), (int, float)):
                    s["ms"].append(r["ms"])
            elif r.get("event") == "tools":
                convs_outside[r["conv"]] = convs_outside.get(r["conv"], False) or bool(r.get("outside"))
                for n in r.get("outside") or []:
                    s["outside_tools"][n] = s["outside_tools"].get(n, 0) + 1
    for conv, outside in convs_outside.items():
        s = out.get(plans.get(conv, "none"))
        if s is not None:
            s["with_tools"] += 1
            s["inside"] += 0 if outside else 1
    for s in out.values():
        ms = sorted(s.pop("ms"))
        s["median_ms"] = ms[len(ms) // 2] if ms else None
        s["inside_pct"] = round(100 * s["inside"] / s["with_tools"]) if s["with_tools"] else None
    return {"days": days, "profiles": out}
