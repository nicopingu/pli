"""PLI 6.1.4: the router answers Hermes's simple turns (gen/routing.py, gen/multi.py Routeur._aiguiller)."""

from types import SimpleNamespace

from pli.gen import routing, multi


def test_last_message_takes_the_last_user_text():
    champs = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "premier"},
                           {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
                           {"role": "tool", "content": "résultat"}, {"role": "user", "content": [{"type": "text", "text": "h3image chat"}]}]}
    assert routing.last_message(champs) == "h3image chat"
    # an OpenAI tool loop: the last user message decides every step of the turn
    champs["messages"].append({"role": "tool", "content": "image faite"})
    assert routing.last_message(champs) == "h3image chat"


def test_last_message_skips_images_and_anthropic_tool_results():
    assert routing.last_message({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "décris"}, {"type": "image_url", "image_url": {"url": "data:"}}]}]}) == ""
    champs = {"messages": [{"role": "user", "content": "bonjour"},
                           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "ok"}]}]}
    assert routing.last_message(champs) == "bonjour"


class _H:
    command = "POST"
    path = "/v1/chat/completions"


def _router(decision, state="ready"):
    r = multi.Router.__new__(multi.Router)
    import collections, threading
    r.m = {"routing": True, "route_to": "aiguilleur", "routing_threshold": 0.3, "routing_max_bytes": 10_000}
    r.main_name = "qwen"
    r.relay_ext = {"aiguilleur": SimpleNamespace(ext=SimpleNamespace(port=1))}
    r.external_state = lambda name: state
    r._lock = threading.Lock()
    r._aiguillages = collections.OrderedDict()
    r.aiguilles = 0
    r.log = []
    r._log = lambda ev, **c: r.log.append(c)
    appels = []

    def decider(port, text, threshold):
        appels.append(text)
        return decision
    return r, appels, decider


def test_route_sends_simple_turns_to_the_router_once_per_message(monkeypatch):
    r, appels, decider = _router({"route": "image", "task": 0.0, "small": True, "ms": 50})
    monkeypatch.setattr(routing, "decider", decider)
    champs = {"messages": [{"role": "user", "content": "h3image chat"}]}
    assert r._route(_H(), champs, b"{}") == ("aiguilleur", "image")
    assert r._route(_H(), champs, b"{}") == ("aiguilleur", "image")
    assert appels == ["h3image chat"] and r.aiguilles == 2 and r.log[1]["cache"] is True


def test_route_keeps_the_main_model_for_work_failures_and_big_requests(monkeypatch):
    r, _, decider = _router({"route": "task", "task": 0.98, "small": False, "ms": 50})
    monkeypatch.setattr(routing, "decider", decider)
    assert r._route(_H(), {"messages": [{"role": "user", "content": "corrige le bug"}]}, b"{}") == (None, None)
    r, _, decider = _router(None)
    monkeypatch.setattr(routing, "decider", decider)
    assert r._route(_H(), {"messages": [{"role": "user", "content": "x"}]}, b"{}") == (None, None)
    r, _, decider = _router({"route": "image", "task": 0.0, "small": True, "ms": 1})
    monkeypatch.setattr(routing, "decider", decider)
    assert r._route(_H(), {"messages": [{"role": "user", "content": "x"}]}, b"x" * 20_000) == (None, None)
    r, _, decider = _router({"route": "image", "task": 0.0, "small": True, "ms": 1}, state="starting")
    monkeypatch.setattr(routing, "decider", decider)
    assert r._route(_H(), {"messages": [{"role": "user", "content": "x"}]}, b"{}") == (None, None)


def test_classer_mode_lets_the_main_model_answer_and_warms_the_engine(monkeypatch):
    """PLI 6.2: « classer » decides in the background; an image route starts the image child, the turn stays on the 27B."""
    import threading
    r, appels, decider = _router({"route": "image", "task": 0.0, "small": True, "ms": 50})
    monkeypatch.setattr(routing, "decider", decider)
    r.m["routing_mode"] = "classer"
    r.prechauffes = 0
    done_items = []
    r.p = SimpleNamespace(sup=SimpleNamespace(prewarm=lambda fam: done_items.append(fam) or True))
    finished = threading.Event()
    true = threading.Thread

    class Fil(true):
        def run(self):
            try:
                super().run()
            finally:
                finished.set()
    monkeypatch.setattr(multi.threading, "Thread", Fil)
    r._classer_en_fond(_H(), {"messages": [{"role": "user", "content": "h3image chat"}]}, b"{}")
    assert finished.wait(5)
    assert done_items == ["image"] and r.prechauffes == 1 and appels == ["h3image chat"]
    assert r.log[0]["mode"] == "classer" and r.log[0]["vers"] == "qwen"
    # a work turn warms nothing
    r2, _, decider2 = _router({"route": "task", "task": 0.9, "small": False, "ms": 50})
    monkeypatch.setattr(routing, "decider", decider2)
    r2.m["routing_mode"] = "classer"
    r2.prechauffes = 0
    r2.p = SimpleNamespace(sup=SimpleNamespace(prewarm=lambda fam: done_items.append(fam) or True))
    finished.clear()
    r2._classer_en_fond(_H(), {"messages": [{"role": "user", "content": "corrige le bug"}]}, b"{}")
    assert finished.wait(5) and done_items == ["image"] and r2.prechauffes == 0


def test_load_config_checks_the_routing_mode(tmp_path):
    import pytest
    base = ('[multi]\naiguillage = true\naiguillage_mode = "{mode}"\n[principal]\nnom = "a"\n'
            '[[modele]]\nnom = "aiguilleur"\ntype = "pli"\nport = 9100\nmodele = "/m/lfm"\n')
    f = tmp_path / "m.toml"
    f.write_text(base.format(mode="classer"))
    assert multi.load_config(str(f))["multi"]["routing_mode"] == "classer"
    f.write_text(base.replace('aiguillage_mode = "{mode}"\n', ""))
    assert multi.load_config(str(f))["multi"]["routing_mode"] == "classer"      # the default
    f.write_text(base.format(mode="nimporte"))
    with pytest.raises(ValueError, match="aiguillage_mode"):
        multi.load_config(str(f))


def test_family_next_reads_the_previous_generation_call():
    """PLI 7.0.1: a short follow-up of an image call is an image turn, whatever the router says of the message alone."""
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {
        "name": "terminal", "arguments": '{"command": "/home/hermes/bin/image-c3po --modele h3image \\"a lighthouse\\""}'}}]}
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "dessine un phare"}, call,
            {"role": "tool", "content": "image faite"}, {"role": "assistant", "content": "Voici le phare."}]
    assert routing.family_next({"messages": base + [{"role": "user", "content": "plus de côté"}]}) == "image"
    long = "x" * (routing.LENGTH_SUITE + 1)
    assert routing.family_next({"messages": base + [{"role": "user", "content": long}]}) is None
    video = dict(call, tool_calls=[{"id": "2", "function": {"name": "pli-video", "arguments": "{}"}}])
    assert routing.family_next({"messages": [{"role": "user", "content": "a"}, video,
                                                  {"role": "user", "content": "plus lent"}]}) == "video"
    # the latest call was not a generation: nothing
    other = dict(call, tool_calls=[{"id": "3", "function": {"name": "terminal", "arguments": "ls"}}])
    assert routing.family_next({"messages": base + [other, {"role": "user", "content": "et alors"}]}) is None
    # no call at all, or the user's first message
    assert routing.family_next({"messages": [{"role": "user", "content": "salut"}]}) is None
    # Anthropic tool_use parts
    anth = {"role": "assistant", "content": [{"type": "tool_use", "name": "generer_son", "input": {"d": "piano"}}]}
    assert routing.family_next({"messages": [{"role": "user", "content": "a"}, anth,
                                                  {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
                                                  {"role": "user", "content": "plus doux"}]}) == "sound"


def test_classer_mode_warms_the_family_of_a_follow_up(monkeypatch):
    import threading
    r, _, decider = _router({"route": "task", "task": 0.9, "small": False, "ms": 50})
    monkeypatch.setattr(routing, "decider", decider)
    r.m["routing_mode"] = "classer"
    r.prechauffes = 0
    done_items = []
    r.p = SimpleNamespace(sup=SimpleNamespace(prewarm=lambda fam: done_items.append(fam) or True))
    finished = threading.Event()
    true = threading.Thread

    class Fil(true):
        def run(self):
            try:
                super().run()
            finally:
                finished.set()
    monkeypatch.setattr(multi.threading, "Thread", Fil)
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {
        "name": "terminal", "arguments": "image-c3po chat"}}]}
    r._classer_en_fond(_H(), {"messages": [{"role": "user", "content": "un chat"}, call,
                                           {"role": "tool", "content": "ok"}, {"role": "user", "content": "plus roux"}]}, b"{}")
    assert finished.wait(5) and done_items == ["image"] and r.prechauffes == 1
    assert [e for e in r.log if e.get("family")][0]["suite"] is True
