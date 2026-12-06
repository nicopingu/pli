"""PLI 6 lot 1: the web page served by the parent of --multi / --supervise (webui/parent_ui.py)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from pli.gen import distant, parent, gate
from pli.server import priority
from pli.webui import file, token, launcher, restart
from pli.webui.server import WebUI
from tests.test_gen_multi import KEY, factory  # noqa: F401 - the fixture
from tests.test_gen_parent import call, wait, read

WORD = "un-mot-de-passe-de-test"


@pytest.fixture(autouse=True)
def _priorites_propres():
    before = dict(priority.CLIENTS)
    yield
    priority.CLIENTS = before


def page(p, with_word=True):
    f = p.directory / "pli.toml"
    state_file = file.empty()
    if with_word:
        state_file["ui"]["token_hash"] = token.hacher(WORD)
    file.write(f, state_file, "test")
    args = SimpleNamespace(web=True, settings_file=str(f), line_dests=set(), web_token_file=str(p.directory / "web-token"),
                           host="127.0.0.1", port=p.port, model="qwen", name=None, alias=[])
    ui = parent.start_page(p, args)
    assert p.app.webui is ui
    return ui, f


def bearer(extra=None):
    return {"Authorization": f"Bearer {WORD}", "Host": "127.0.0.1", **(extra or {})}


def ui_events(p):
    return [e for e in read(p.log) if e.get("event") == "ui"]


def test_parent_page_before_api_key(factory):
    p = factory(key=KEY)
    page(p)
    code, headers, body = call(p.port, "/ui", method="GET", headers={"Host": "127.0.0.1"})
    assert code == 200 and b"<html" in body.lower() and "default-src 'none'" in headers["content-security-policy"]
    code, _, _ = call(p.port, "/v1/models", method="GET")
    assert code == 401                                            # the API itself still needs the key


def test_parent_state_models_gate_and_child(factory, monkeypatch):
    from pli.server import origin
    monkeypatch.setattr(origin, "_registry", type(origin._registry)())   # generation requests noted by earlier tests
    p = factory()
    page(p)
    code, _, body = call(p.port, "/ui/api/state", method="GET", headers={"Host": "127.0.0.1"})
    s = json.loads(body)
    assert code == 200 and s["supervised"] is True and s["child_answers"] is True
    models = {m["model"]: m for m in s["models"]}
    assert models["qwen"]["main"] and models["qwen"]["state"] == "ready" and models["aiguilleur"]["state"] == "ready"
    assert s["supervise"]["state"] == gate.LOADED and s["model"]["context_window"] == 4096
    assert s["history"][0]["extrait"] == "mots de la personne"      # this machine sees the excerpts
    token_expected = distant.token(p.c["token_file"])
    assert ui_events(p) and all(e["token"] == token_expected for e in ui_events(p))


def test_hot_setting_writes_file_then_child_rereads_it(factory):
    p = factory()
    ui, f = page(p)
    n0 = len(ui_events(p))
    code, _, body = call(p.port, "/ui/api/settings", {"set": {"modele.temperature": 0.4}}, headers=bearer())
    r = json.loads(body)
    assert code == 200, body
    assert file.load(f)["keys"]["modele.temperature"] == 0.4
    assert file.lister(f), "a backup is made before the write"
    assert "modele.temperature" in r["applied_live"]
    new = ui_events(p)[n0:]
    assert any(e["path"].endswith("/ui-reapply") for e in new)
    code, _, body = call(p.port, "/ui/api/settings", method="GET", headers={"Host": "127.0.0.1"})
    assert json.loads(body)["effective"]["max_tokens"] == 77      # read from the child


def test_priority_applied_in_parent(factory):
    p = factory()
    page(p)
    code, _, body = call(p.port, "/ui/api/priority", {"clients": {"Hermes": 3}}, headers=bearer())
    assert code == 200, body
    assert priority.CLIENTS.get("hermes") == 3


def test_write_refused_without_password(factory):
    p = factory()
    page(p)
    code, _, _ = call(p.port, "/ui/api/settings", {"set": {"modele.temperature": 0.4}}, headers={"Host": "127.0.0.1"})
    assert code == 401


def test_page_still_there_when_child_is_set_aside(factory):
    p = factory()
    page(p)
    assert p.child.set_aside()
    wait(lambda: p.gate.state == gate.DE_COTE, message="set aside")
    code, _, body = call(p.port, "/ui/api/state", method="GET", headers={"Host": "127.0.0.1"})
    s = json.loads(body)
    assert code == 200 and s["child_answers"] is False and s["supervise"]["state"] == gate.DE_COTE


def test_child_gets_neither_web_nor_token_file():
    argv = parent.child_argv(["serve", "m", "--web", "--web-token-file", "/x/t", "--config", "/x/pli.toml",
                               "--supervise", "--web-token-file=/y"], 12002)
    assert "--web" not in argv and "/x/t" not in argv and not any(a.startswith("--web-token-file") for a in argv)
    assert argv[argv.index("--config") + 1] == "/x/pli.toml"


def test_child_side_rereads_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEN_PARENT_PID", raising=False)
    f = tmp_path / "pli.toml"
    state_file = file.empty()
    state_file["keys"]["modele.temperature"] = 0.25
    state_file["runtime"]["priority"] = {"clients": {"dsh": 1}}
    file.write(f, state_file, "test")
    app = SimpleNamespace(default_sampling=None, default_max_tokens=512, scheduler=None, auth=None, gen=None)
    ui = WebUI(app, SimpleNamespace(settings_file=str(f), line_dests=set()), {"temperature": 0.7, "top_p": 0.9},
               with_page=False)
    r = ui.internal("ui-reapply")
    assert app.default_sampling == {"temperature": 0.25, "top_p": 0.9} and priority.CLIENTS == {"dsh": 1}
    assert r["effective"]["max_tokens"] == 512
    assert set(ui.internal("ui-state")) >= {"effective", "caches", "history", "context_window"}
    with pytest.raises(KeyError):
        ui.internal("autre")


def test_web_password_then_taken_by_running_page(factory, tmp_path):
    p = factory()
    ui, f = page(p, with_word=False)
    assert not ui.tokens.has_hash
    output = []
    code = launcher.password(SimpleNamespace(config=str(f)), demander=lambda _: WORD, output=output.append)
    assert code == 0 and file.load(f)["ui"]["token_hash"].startswith("pbkdf2_sha256$")
    assert WORD not in " ".join(output)
    code, _, _ = call(p.port, "/ui/api/settings", {"set": {"modele.temperature": 0.4}}, headers=bearer())
    assert code == 200 and ui.tokens.has_hash


def test_password_too_short_refused(tmp_path):
    f = tmp_path / "pli.toml"
    code = launcher.password(SimpleNamespace(config=str(f)), demander=lambda _: "court", output=lambda *a: None)
    assert code == 1 and not f.exists()


def test_restart_uses_environment_of_first_launch(monkeypatch):
    vu = {}
    monkeypatch.setattr(restart, "LAUNCH_ENV", {"A": "1"})
    monkeypatch.setattr(os, "execve", lambda a0, argv, env: vu.update(argv=argv, env=env))
    restart.executer(["/bin/true", "x"])
    assert vu["env"] == {"A": "1"} and vu["argv"] == ["/bin/true", "x"]


def test_novice_or_expert_level_kept_in_toml(factory):
    p = factory()
    ui, f = page(p)
    code, _, body = call(p.port, "/ui/api/session", method="GET", headers={"Host": "127.0.0.1"})
    assert json.loads(body)["level"] == "novice"                     # the default: the essentials only
    assert call(p.port, "/ui/api/level", {"level": "expert"}, headers={"Host": "127.0.0.1"})[0] == 401
    code, _, body = call(p.port, "/ui/api/level", {"level": "expert"}, headers=bearer())
    assert code == 200 and file.load(f)["ui"]["level"] == "expert"
    code, _, body = call(p.port, "/ui/api/session", method="GET", headers={"Host": "127.0.0.1"})
    assert json.loads(body)["level"] == "expert"
    assert call(p.port, "/ui/api/level", {"level": "autre"}, headers=bearer())[0] == 400
