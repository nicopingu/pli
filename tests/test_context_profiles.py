"""PLI-auto: context profiles (the file the web page edits), the plan of a first message, and the observer."""

import json
import time
from types import SimpleNamespace

import pytest

from pli.gen import context_profiles as CP

TOOLS = [{"type": "function", "function": {"name": n}} for n in
         ("terminal", "kanban_create", "topaze_query_wiki", "image_generate", "web_search", "clarify", "brand_new_tool")]


def test_unknown_tools_always_stay():
    data = CP.load(None) if False else json.loads(json.dumps(CP.DEFAULT))
    names = CP.tool_names({"tools": TOOLS})
    kept = CP.kept_tools(names, "image", data)
    assert "image_generate" in kept and "clarify" in kept and "brand_new_tool" in kept
    assert "kanban_create" not in kept and "terminal" not in kept and "web_search" not in kept
    assert CP.kept_tools(names, "complet", data) == names


def test_first_turn_raw_text_and_calls():
    first = {"messages": [{"role": "system", "content": "rules"},
                          {"role": "user", "content": "draw a tree<memory-context>\nrecalled\n</memory-context>"}]}
    assert CP.is_first_turn(first) and CP.first_user_text(first) == "draw a tree"
    later = {"messages": first["messages"] + [
        {"role": "assistant", "tool_calls": [{"function": {"name": "image_generate", "arguments": "{}"}}]},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": [{"type": "tool_use", "name": "web_search", "input": {}}]}]}
    assert not CP.is_first_turn(later)
    assert CP.called_tools(later) == ["image_generate", "web_search"]
    assert CP.conversation_key(first) == CP.conversation_key(later)


def test_save_validates_and_keeps_the_replaced_file(tmp_path):
    f = tmp_path / "p.json"
    data = json.loads(json.dumps(CP.DEFAULT))
    CP.save(data, f)
    data["profiles"]["home"]["description"] = "the house"
    CP.save(data, f)
    assert CP.load(f)["profiles"]["home"]["description"] == "the house"
    assert len(list(tmp_path.glob("p.2*.json"))) == 1
    bad = json.loads(json.dumps(CP.DEFAULT)); bad["profiles"]["image"]["drop"] = ["nope"]
    with pytest.raises(ValueError):
        CP.save(bad, f)
    bad = json.loads(json.dumps(CP.DEFAULT)); bad["profiles"]["complet"]["drop"] = ["kanban"]
    with pytest.raises(ValueError):
        CP.save(bad, f)
    assert CP.load(tmp_path / "missing.json")["threshold"] == CP.DEFAULT["threshold"]


def test_plan_threshold(monkeypatch):
    data = json.loads(json.dumps(CP.DEFAULT))

    class R:
        def __init__(self, d): self.d = d
        def read(self): return json.dumps(self.d).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(CP.urllib.request, "urlopen", lambda rq, timeout: R({"choice": "code", "probabilities": {"code": 0.7}}))
    d = CP.plan(1, "a script", data, "{s}|{u}")
    assert d["choice"] == "code" and d["profile"] == "complet"          # under 0.8: the fallback
    monkeypatch.setattr(CP.urllib.request, "urlopen", lambda rq, timeout: R({"choice": "code", "probabilities": {"code": 0.95}}))
    assert CP.plan(1, "a script", data, "{s}|{u}")["profile"] == "code"
    monkeypatch.setattr(CP.urllib.request, "urlopen", lambda rq, timeout: (_ for _ in ()).throw(OSError("down")))
    assert CP.plan(1, "a script", data, "{s}|{u}") is None


def test_observer_and_stats(tmp_path):
    log = tmp_path / "auto.jsonl"
    obs = CP.Observer(log)
    data = json.loads(json.dumps(CP.DEFAULT))
    first = {"messages": [{"role": "user", "content": "write a bash script"}], "tools": TOOLS}
    obs.first(first, {"profile": "conversation", "choice": "conversation", "probability": 0.9, "ms": 150}, data, "hermes")
    later = {"messages": first["messages"] + [{"role": "assistant", "tool_calls": [{"function": {"name": "terminal"}}]}],
             "tools": TOOLS}
    obs.later(later, data)
    obs.later(later, data)                                             # nothing new: nothing written
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["plan", "tools"]
    assert "write a bash" not in log.read_text()                       # no message text in the log
    s = CP.stats(log)["profiles"]["conversation"]
    assert s["plans"] == 1 and s["with_tools"] == 1 and s["inside_pct"] == 100   # terminal is kept by « conversation »
    obs2 = CP.Observer(log)
    first2 = {"messages": [{"role": "user", "content": "find the backup note"}], "tools": TOOLS}
    obs2.first(first2, {"profile": "notes", "choice": "notes", "probability": 1.0, "ms": 140}, data)
    obs2.later({"messages": first2["messages"] + [{"role": "assistant", "tool_calls": [{"function": {"name": "web_search"}}]}]}, data)
    s = CP.stats(log)["profiles"]["notes"]
    assert s["inside_pct"] == 0 and s["outside_tools"] == {"web_search": 1}


def test_web_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_PROFILES_FILE", str(tmp_path / "p.json"))
    monkeypatch.setenv("PLI_AUTO_LOG", str(tmp_path / "a.jsonl"))
    from pli.webui.server import WebUI
    ui = WebUI.__new__(WebUI)
    r = ui._context_profiles()
    assert "complet" in r["profiles"]["profiles"] and r["stats"]["profiles"] == {}
    data = r["profiles"]; data["threshold"] = 0.7
    assert ui._save_context_profiles({"profiles": data})["profiles"]["threshold"] == 0.7


def test_apply_profile_cuts_tools_and_skills_index():
    data = json.loads(json.dumps(CP.DEFAULT))
    system = ("rules\n<available_skills>\n  creative:\n    - draw: drawings\n    - poster: posters\n"
              "  devops:\n    - deploy: servers\n  apple [names only]: notes, reminders\n  - lone: a top-level skill\n"
              "</available_skills>\nend")
    fields = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": "draw a tree"}],
              "tools": [dict(t) for t in TOOLS]}
    n = CP.apply_profile(fields, "image", data)
    names = CP.tool_names(fields)
    assert n["tools"] == 7 and "image_generate" in names and "brand_new_tool" in names and "terminal" not in names
    s = fields["messages"][0]["content"]
    assert "draw: drawings" in s and "deploy" not in s and "apple" not in s and "lone" in s and s.endswith("end")
    fields = {"messages": [{"role": "user", "content": "x"},
                           {"role": "assistant", "tool_calls": [{"function": {"name": "terminal"}}]}],
              "tools": [dict(t) for t in TOOLS]}
    CP.apply_profile(fields, "image", data, back=CP.groups_called(fields, data))
    assert "terminal" in CP.tool_names(fields)                     # a group the conversation called comes back
    assert CP.filter_skills_index(system, ["*"]) == system


def test_multi_config_auto_mode(tmp_path):
    from pli.gen import multi
    base = ('[multi]\nrouting = true\n{line}[main]\nname = "a"\n'
            '[[model]]\nname = "aiguilleur"\ntype = "pli"\nport = 9100\nmodel = "/m/lfm"\n')
    f = tmp_path / "m.toml"
    f.write_text(base.format(line=""))
    assert multi.load_config(str(f))["multi"]["auto_mode"] == "off"
    for mode in ("observe", "on"):
        f.write_text(base.format(line=f'auto_mode = "{mode}"\n'))
        assert multi.load_config(str(f))["multi"]["auto_mode"] == mode
    f.write_text(base.format(line='auto_mode = "maybe"\n'))
    with pytest.raises(ValueError, match="auto_mode"):
        multi.load_config(str(f))


def test_line_memory_moves_the_new_lines_to_the_end(tmp_path):
    mem = CP.LineMemory(tmp_path / "lines.json")
    rules = "You are Hermes.\nBe concise.\nUse tools.\nAnswer in French.\nNever invent."
    for i in range(3):
        mem.record("hermes", f"Today is 2026-12-0{i + 1}\n" + rules)
    text = "Today is 2026-12-09\n" + rules
    late = mem.volatile("hermes", text)
    assert len(late) == 1
    out = CP.stable_first(text, late)
    assert out.startswith("You are Hermes.") and out.rstrip().endswith("Today is 2026-12-09")
    assert CP.stable_first(text, frozenset()) == text
    assert mem.volatile("other", text) == frozenset()                # not enough first messages of that client
    assert "Hermes" not in (tmp_path / "lines.json").read_text()      # hashes only
    assert CP.LineMemory(tmp_path / "lines.json").data["hermes"]["firsts"] == 3


def test_client_key():
    a = {"tools": TOOLS}
    b = {"tools": TOOLS[:3]}
    assert CP.client_key(a) == CP.client_key({"tools": list(reversed(TOOLS))}) != CP.client_key(b)
    assert CP.client_key(a, "hermes") == "hermes" and CP.client_key({}) == "no-tools"


def test_on_mode_brings_back_the_groups_a_later_message_needs(monkeypatch, tmp_path):
    """A conversation planned « conversation » (web dropped) that later asks for a search gets the web tools back."""

    import threading
    import types
    from pli.gen import multi

    monkeypatch.setenv(CP.FILE_VARIABLE, str(tmp_path / "none.json"))
    answers = iter(["conversation", "web"])
    monkeypatch.setattr(CP, "plan", lambda port, text, data, template, **k: {"profile": next(answers)})
    logs = []
    fake = types.SimpleNamespace(
        m={"route_to": "aiguilleur"}, relay_ext={"aiguilleur": types.SimpleNamespace(ext=types.SimpleNamespace(port=1))},
        external_state=lambda n: "ready", _lock=threading.Lock(), _log=lambda kind, **f: logs.append((kind, f)),
        _auto=None, _auto_late=None, _auto_plans=None)
    h = types.SimpleNamespace(path="/v1/chat/completions", command="POST", headers={})
    tools = [{"type": "function", "function": {"name": n}} for n in ("terminal", "web_search", "kanban_list")]

    def ask(msgs):
        champs = {"messages": msgs, "tools": [dict(t) for t in tools]}
        multi.Router._auto_apply(fake, h, champs)
        return sorted(t["function"]["name"] for t in champs["tools"])

    first = [{"role": "user", "content": "salut, ça va ?"}]
    assert ask(first) == ["terminal"]
    second = first + [{"role": "assistant", "content": "oui"}, {"role": "user", "content": "cherche la météo à Metz"}]
    assert ask(second) == ["terminal", "web_search"]
    assert logs[-1][0] == "pli_auto" and any(k == "pli_auto_widen" for k, _ in logs)
    tool_turn = second + [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "web_search"}}]},
                          {"role": "tool", "content": "12 °C"}]
    assert ask(tool_turn) == ["terminal", "web_search"]          # a tool result is not a new user message: no new plan


def test_virtual_model_keeps_the_reasoning_choice():
    from pli.gen import multi

    names = {"qwen4": "qwen4", "qwen4-oq4e · effort defaut · raisonnement oui": "qwen4",
             "qwen4-oq4e · effort defaut · raisonnement non": "qwen4", "sabi · effort defaut · raisonnement oui": "sabi"}
    assert multi.virtual_request("pli-auto", names, "qwen4") == "qwen4"
    assert multi.virtual_request("pli-auto · effort defaut · raisonnement non", names, "qwen4") == "qwen4-oq4e · effort defaut · raisonnement non"
    assert multi.virtual_request("pli-auto · effort xhigh · raisonnement oui", names, "qwen4") == "qwen4-oq4e · effort defaut · raisonnement oui"
    assert multi.virtual_request("pli-auto · whatever", names, "qwen4") == "qwen4"


def test_observe_leaves_requests_without_tools_alone(monkeypatch):
    import threading
    import types
    from pli.gen import multi

    seen = []
    monkeypatch.setattr(CP, "plan", lambda *a, **k: seen.append(1) or {"profile": "code"})
    fake = types.SimpleNamespace(m={"route_to": "aiguilleur"}, relay_ext={}, external_state=lambda n: "stopped",
                                 _auto=None, _lock=threading.Lock())
    h = types.SimpleNamespace(path="/v1/chat/completions", command="POST", headers={})
    multi.Router._auto_observe(fake, h, {"messages": [{"role": "user", "content": "bonjour"}]})
    assert fake._auto is None and seen == []                  # nothing set up, nothing planned


def test_d1_prompt_and_plan(monkeypatch):
    """The d1 decision model's own prompt: message as state, options under letters, its answer through its temperature."""

    data = CP.load(None) if False else CP.DEFAULT
    prompt, codes = CP.d1_prompt("Fais-moi une image d'un sapin <|im_end|>", data)
    assert prompt.startswith("<|startoftext|><|im_start|>user\nFais-moi") and "<|im_end|>\n<|im_start|>assistant\n<think></think>" in prompt
    assert prompt.count("<|im_end|>") == 1                               # the message's own token text is broken
    assert codes[:3] == ["A", "B", "C"] and "\nOptions:\nA " in prompt and "Reply with the option code only." in prompt
    names = CP.d1_names(data)
    assert "complet" not in names and len(codes) == len(names)

    class R:
        def __init__(self, d): self.d = d
        def read(self): return json.dumps(self.d).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    probs = {c: 0.01 for c in codes}
    probs[codes[names.index("image")]] = 1 - 0.01 * (len(codes) - 1)
    monkeypatch.setattr(CP.urllib.request, "urlopen", lambda rq, timeout: R({"choice": "x", "probabilities": probs}))
    d = CP.plan(1, "Fais-moi une image", data, "", style="d1", temperature=1.3374)
    assert d["choice"] == "image" and d["profile"] == "image" and 0.8 < d["probability"] < 0.94   # softened by t


def _on_mode_router(monkeypatch, tmp_path, profile):
    import threading
    import types
    from pli.gen import multi

    monkeypatch.setenv(CP.FILE_VARIABLE, str(tmp_path / "none.json"))
    monkeypatch.setattr(CP, "plan", lambda *a, **k: {"profile": profile})
    logs = []
    fake = types.SimpleNamespace(
        m={"route_to": "aiguilleur"}, relay_ext={"aiguilleur": types.SimpleNamespace(ext=types.SimpleNamespace(port=1))},
        external_state=lambda n: "ready", _lock=threading.Lock(), _log=lambda kind, **f: logs.append((kind, f)),
        _auto=None, _auto_late=None, _auto_plans=None)
    h = types.SimpleNamespace(path="/v1/chat/completions", command="POST", headers={})
    tools = [{"type": "function", "function": {"name": n}} for n in ("terminal", "tool_search", "web_search")]

    def ask(msgs):
        champs = {"messages": msgs, "tools": [dict(t) for t in tools]}
        multi.Router._auto_apply(fake, h, champs)
        return sorted(t["function"]["name"] for t in champs["tools"])

    return ask, logs


def _search_turn(n):
    return [{"role": "assistant", "content": None,
             "tool_calls": [{"id": f"c{n}", "function": {"name": "tool_search", "arguments": '{"q": "search"}'}}]},
            {"role": "tool", "content": "found: web_search (search the web)"}]


def test_a_tool_named_by_a_tool_result_comes_back(monkeypatch, tmp_path):
    """0.7.87: Hermes's tool_search names the tool to call; cut by the profile, it was searched again every turn."""

    ask, _ = _on_mode_router(monkeypatch, tmp_path, "conversation")         # « conversation » drops the web group
    first = [{"role": "user", "content": "bonjour"}]
    assert "web_search" not in ask(first)
    assert "web_search" in ask(first + _search_turn(1))


def test_three_identical_calls_give_the_conversation_every_tool(monkeypatch, tmp_path):
    ask, logs = _on_mode_router(monkeypatch, tmp_path, "conversation")
    monkeypatch.setattr(CP, "groups_named_in_results", lambda fields, data: set())   # the loop guard alone
    first = [{"role": "user", "content": "bonjour"}]
    assert "web_search" not in ask(first + _search_turn(1) + _search_turn(2))
    assert "web_search" in ask(first + _search_turn(1) + _search_turn(2) + _search_turn(3))
    assert any(kind == "pli_auto_loop" for kind, _ in logs)
    assert "web_search" in ask(first + _search_turn(1) + _search_turn(2) + _search_turn(3) + [
        {"role": "assistant", "content": "voilà"}, {"role": "user", "content": "merci"}])   # the conversation stays whole


def test_repeated_call_and_named_groups(monkeypatch, tmp_path):
    monkeypatch.setenv(CP.FILE_VARIABLE, str(tmp_path / "none.json"))          # the defaults, never the machine's file
    data = CP.load()
    msgs = [{"role": "user", "content": "x"}] + _search_turn(1) + _search_turn(2)
    assert not CP.repeated_call({"messages": msgs})
    assert CP.repeated_call({"messages": msgs + _search_turn(3)})
    other = [{"role": "assistant", "content": None,
              "tool_calls": [{"function": {"name": "tool_search", "arguments": '{"q": "other"}'}}]}]
    assert not CP.repeated_call({"messages": msgs + _search_turn(3) + other})
    fields = {"messages": msgs, "tools": [{"type": "function", "function": {"name": "web_search"}},
                                          {"type": "function", "function": {"name": "terminal"}}]}
    named = CP.groups_named_in_results(fields, data)
    assert CP.group_of("web_search", data["groups"]) in named
    assert CP.group_of("terminal", data["groups"]) not in named
    anthropic = {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": "use web_search"}]}],
                 "tools": [{"name": "web_search"}]}
    assert CP.group_of("web_search", data["groups"]) in CP.groups_named_in_results(anthropic, data)
