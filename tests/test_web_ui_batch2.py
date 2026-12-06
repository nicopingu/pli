"""PLI 6, batch 2 of the web page: first-launch password and API key, `pli web`, the model choice from the machine's memory,
the guided reload, the profiles tab and the --supervise hook. No model is loaded and nothing is really restarted."""

from __future__ import annotations

import json
import os
import stat
import threading
from types import SimpleNamespace

import pytest

from pli import webui
from pli.config import settings as R
from pli.webui import state, file, token as ui_token, launcher, models, restart
from pli.webui.server import WebUI

from tests.test_web_ui import FakeConn, allow_host, bearer, choose, get, post, token, ui  # noqa: F401


# ------------------------------------------------------------------------------------------ first launch: password, API key
def launch(tmp_path, argv=None, environ=None, **kw):
    cfg_file = tmp_path / "cfg" / "pli.toml"
    output: list[str] = []
    argv = argv if argv is not None else ["serve", "M", "--web", "--config", str(cfg_file)]
    new = webui.prepare_launch(argv, environ if environ is not None else {}, output=output.append, **kw)
    return cfg_file, new, output


def test_first_launch_at_a_terminal_asks_the_password_twice_and_generates_the_api_key(tmp_path):
    replies = iter(["a-long-password-1", "a-long-password-1"])
    asked: list[str] = []
    cfg, argv, output = launch(tmp_path, interactive=True, demander=lambda q: asked.append(q) or next(replies))
    assert len(asked) == 2
    state_file = file.load(cfg)
    assert ui_token.check_hash("a-long-password-1", state_file["ui"]["token_hash"]) and "a-long-password-1" not in cfg.read_text()
    key = state_file["keys"]["reseau.api_key"][0]
    assert len(key) >= 40 and state_file["ui"]["api_key_auto"] is True
    assert any(key in line for line in output)                                     # shown once, in the terminal
    assert all("a-long-password-1" not in line for line in output)
    # the key is in the file the server loads, and the wizard still sees a first launch
    assert R.read_toml(cfg)["reseau.api_key"] == [key]
    assert webui.first_launch(state_file) is True
    # a second launch changes nothing and asks nothing
    antes = cfg.read_text()
    cfg2, _, sortie2 = launch(tmp_path, interactive=True, demander=lambda q: pytest.fail("asked again"))
    assert cfg.read_text() == antes and sortie2 == []


def test_the_generated_key_is_not_printed_when_there_is_no_terminal_and_the_page_asks_the_password(tmp_path):
    cfg, argv, output = launch(tmp_path, interactive=False)
    key = file.load(cfg)["keys"]["reseau.api_key"][0]
    assert all(key not in line for line in output) and any("Connection tab" in line for line in output)
    assert "token_hash" not in file.load(cfg)["ui"]                           # no password: the page's assistant asks it


def test_a_key_given_by_option_variable_or_file_is_kept_and_nothing_is_generated(tmp_path):
    for argv_extra, env in ((["--api-key", "k1"], {}), (["--api-key=k1"], {}), (["--api-key-file", "x"], {}),
                            ([], {"PLI_API_KEY": "k"}), ([], {"PLI_RESEAU_API_KEY": "k"}), ([], {"PLI_API_KEY": "k"})):
        cfg = tmp_path / f"c{len(argv_extra)}{len(env)}{abs(hash(str(argv_extra)))}" / "pli.toml"
        webui.prepare_launch(["serve", "M", "--web", "--config", str(cfg), *argv_extra], env, interactive=False)
        assert not cfg.exists() or "reseau.api_key" not in file.load(cfg)["keys"], (argv_extra, env)
    cfg = tmp_path / "prod" / "pli.toml"
    cfg.parent.mkdir()
    cfg.write_text('# production\n[reseau]\napi_key = ["from-file"]\n')
    before = cfg.read_text()
    webui.prepare_launch(["serve", "M", "--web", "--config", str(cfg)], {}, interactive=False)
    assert cfg.read_text() == before                                                  # not even rewritten (comments kept)
    # an existing configuration is not a first launch: no key is added to it
    cfg2 = tmp_path / "prod2" / "pli.toml"
    cfg2.parent.mkdir()
    cfg2.write_text("[modele]\ntop_k = 5\n")
    webui.prepare_launch(["serve", "M", "--web", "--config", str(cfg2)], {}, interactive=False)
    assert "reseau.api_key" not in file.load(cfg2)["keys"]


def test_without_web_nothing_changes(tmp_path):
    argv = ["serve", "M", "--config", str(tmp_path / "x.toml")]
    assert webui.prepare_launch(argv, {}, interactive=True, demander=lambda q: pytest.fail("asked")) == argv
    assert not (tmp_path / "x.toml").exists()


def test_a_default_file_created_at_launch_is_added_to_the_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(file, "DEFAULT", tmp_path / "d" / "pli.toml")
    argv = webui.prepare_launch(["serve", "M", "--web"], {}, interactive=False)
    assert argv == ["serve", "M", "--web", "--config", str(tmp_path / "d" / "pli.toml")]
    assert (tmp_path / "d" / "pli.toml").is_file()
    assert webui.prepare_launch(["serve", "M", "--web"], {"PLI_CONFIG": str(tmp_path / "y.toml")}, interactive=False) == ["serve", "M", "--web"]


def test_password_input_checks_length_confirmation_and_can_be_skipped():
    output: list[str] = []
    listing = iter(["short", "a-long-password-1", "other-password-12", "a-long-password-1", "a-long-password-1"])
    assert webui.prompt_password(lambda q: next(listing), output.append) == "a-long-password-1"
    assert webui.prompt_password(lambda q: "", output.append) is None
    assert webui.prompt_password(lambda q: "short", output.append) is None                      # three tries, then it gives up


def test_the_generated_key_is_seen_in_the_connection_tab_only_after_signing_in(ui):
    state_file = file.load(ui.file)
    state_file["keys"]["reseau.api_key"] = ["generated-key-0123456789-abcdefghijkl"]
    state_file["ui"]["api_key_auto"] = True
    file.write(ui.file, state_file, "first-launch")
    ui.app.auth = SimpleNamespace(enabled=True)
    assert get(ui, "/ui/api/connection").status == 401
    d = get(ui, "/ui/api/connection", headers=bearer(ui)).json
    assert d["key"] == "generated-key-0123456789-abcdefghijkl" and d["key_source"] == "file"
    assert all(d["placeholder"] in s["text"] and "generated-key" not in s["text"] for s in d["snippets"])
    for path in ("/ui/api/settings", "/ui/api/state", "/ui/api/backups", "/ui/api/schema", "/ui/api/session", "/ui/api/profiles"):
        assert b"generated-key-0123" not in get(ui, path).wfile.getvalue(), path
    assert get(ui, "/ui/api/settings").json["values"]["reseau.api_key"] == "***"
    # a key stored on the page itself wins over the file's
    assert post(ui, "/ui/api/connection", {"key": "sk-mine"}, bearer(ui)).status == 200
    assert get(ui, "/ui/api/connection", headers=bearer(ui)).json["key_source"] == "stored"
    ui.app.auth = None


def test_a_generated_key_alone_does_not_hide_the_first_start_assistant(ui):
    state_file = file.load(ui.file)
    state_file["keys"]["reseau.api_key"] = ["generated-key-0123456789-abcdefghijkl"]
    state_file["ui"]["api_key_auto"] = True
    file.write(ui.file, state_file, "first-launch")
    assert get(ui, "/ui/api/settings").json["first_run"] is True
    assert choose(ui).status == 200
    kept = file.load(ui.file)
    assert kept["keys"]["reseau.api_key"] == ["generated-key-0123456789-abcdefghijkl"] and kept["ui"]["api_key_auto"] is True
    assert get(ui, "/ui/api/settings").json["first_run"] is False


def test_backups_holding_the_key_stay_private(ui):
    state_file = file.load(ui.file)
    state_file["keys"]["reseau.api_key"] = ["generated-key-0123456789-abcdefghijkl"]
    file.write(ui.file, state_file, "first-launch")
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 2}}, bearer(ui))
    directory = ui.file.parent / "pli-backups"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    sauvegardes = list(directory.iterdir())
    assert sauvegardes and all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in sauvegardes)
    assert stat.S_IMODE(ui.file.stat().st_mode) == 0o600


def test_profiles_never_hold_a_key_and_activating_one_keeps_the_files_key(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5, "reseau.api_key": ["secret-key-abcdefghijkl"]}}, bearer(ui))
    assert post(ui, "/ui/api/profile", {"action": "save", "name": "p"}, bearer(ui)).status == 200
    assert "secret-key-abcdefghijkl" not in ui.file.read_text().split("[profils")[1]
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 9}}, bearer(ui))
    assert post(ui, "/ui/api/profile", {"action": "activate", "name": "p"}, bearer(ui)).status == 200
    keys = file.load(ui.file)["keys"]
    assert keys["modele.top_k"] == 5 and keys["reseau.api_key"] == ["secret-key-abcdefghijkl"]


# ------------------------------------------------------------------------------------------ profiles tab
def test_profiles_listing_shows_what_activating_would_changed_without_secrets(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.thinking": True, "cache.context": 4096, "modele.temperature": 0.2}}, bearer(ui))
    post(ui, "/ui/api/profile", {"action": "save", "name": "quick"}, bearer(ui))
    d = get(ui, "/ui/api/profiles").json
    assert d["profiles"]["quick"]["active"] is True and d["profiles"]["quick"]["keys"] == 3 and d["profiles"]["quick"]["changes"] == []
    post(ui, "/ui/api/settings", {"set": {"modele.thinking": False, "cache.context": None, "modele.temperature": 0.9}}, bearer(ui))
    p = get(ui, "/ui/api/profiles").json["profiles"]["quick"]
    assert p["active"] is False and {c["key"] for c in p["changes"]} == {"modele.thinking", "cache.context", "modele.temperature"}
    assert "modele.temperature" in p["hot"] and set(p["needs_restart"]) == {"modele.thinking", "cache.context"}
    assert "m1-ultra" in get(ui, "/ui/api/profiles").json["machine_profiles"]


# ------------------------------------------------------------------------------------------ memory and model choice
def fake_machine(monkeypatch, ram_gib=64, chip="Apple M1 Ultra"):
    monkeypatch.setattr(models.memory_budget, "physical_memory_bytes", lambda: ram_gib * 1024**3)
    monkeypatch.setattr(models, "puce", lambda: chip)


def fake_model(directory, gb, name="m", type_="qwen3_5"):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({"model_type": type_}))
    with open(directory / "model.safetensors", "wb") as f:
        f.truncate(int(gb * 1024**3))
    return directory


def test_machine_memory_budget_and_profile_come_from_what_pli_knows(monkeypatch):
    fake_machine(monkeypatch, 64)
    m = models.machine({})
    assert m["ram_gib"] == 64 and m["budget_gib"] == round(0.70 * 64, 1) and m["process_gib"] == 3.0
    assert m["profile_suggested"] == "m1-ultra" and "m1-ultra" in m["profiles"]
    assert models.machine({memory_budget_env(): "40"})["budget_gib"] == 40.0 and models.machine({memory_budget_env(): "40"})["budget_explicit"]
    fake_machine(monkeypatch, 32, "Apple M2 Pro")
    assert models.machine({})["profile_suggested"] == ""
    fake_machine(monkeypatch, 32, "Apple M1 Ultra")                          # an Ultra under 64 GB: PLI gives it no profile either
    assert models.machine({})["profile_suggested"] == ""


def memory_budget_env():
    return models.memory_budget.LIMIT_ENV


def test_verdict_fits_tight_or_too_big():
    assert models.verdict(20 * 1024**3, 44.8)["state"] == "fits"
    assert models.verdict(36 * 1024**3, 44.8) == {"state": "tight", "headroom_gib": 5.8}
    assert models.verdict(43 * 1024**3, 44.8)["state"] == "no" and models.verdict(None, 44.8)["state"] == "unknown"


def test_models_on_disk_are_listed_with_a_verdict_and_nothing_is_downloaded(ui, monkeypatch, tmp_path):
    fake_machine(monkeypatch, 64)
    cache = tmp_path / "hf" / "models--acme--small" / "snapshots" / "abc"
    fake_model(cache, 10)
    fake_model(tmp_path / "mine" / "huge", 50)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    allow_ui = file.load(ui.file)
    allow_ui["ui"]["model_dirs"] = [str(tmp_path / "mine")]
    file.write(ui.file, allow_ui, "dirs")
    d = get(ui, "/ui/api/models").json
    por_id = {c["id"]: c for c in d["candidates"]}
    assert por_id["acme/small"]["state"] == "fits" and por_id["acme/small"]["weights_gib"] == 10.0
    grand = [c for c in d["candidates"] if c["id"].endswith("huge")][0]
    assert grand["state"] == "no" and d["no_model"] is False and d["machine"]["budget_gib"] == 44.8
    assert isinstance(d["known"], list)
    # choosing: the token is needed, an unknown repo is refused with the pull command, nothing is downloaded
    assert post(ui, "/ui/api/model", {"model": "acme/small"}).status == 401
    c = post(ui, "/ui/api/model", {"model": "acme/other"}, bearer(ui))
    assert c.status == 400 and "pli pull acme/other" in c.json["error"]["message"]
    c = post(ui, "/ui/api/model", {"model": "acme/small", "apply_profile": True}, bearer(ui))
    assert c.status == 200 and c.json["evaluation"]["state"] == "fits"
    saved = file.load(ui.file)
    assert saved["ui"]["model"] == "acme/small" and saved["keys"]["modele.profile"] == "m1-ultra"
    assert get(ui, "/ui/api/models").json["chosen"] == "acme/small"


def test_an_incomplete_download_has_no_weight_estimate(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model-00001-of-00002.safetensors").write_bytes(b"x" * 10)
    assert models.weight_bytes(d) is None


# ------------------------------------------------------------------------------------------ guided reload
@pytest.fixture
def relances(monkeypatch):
    vus: list[list[str]] = []
    monkeypatch.setattr(restart, "plan", lambda app, argv: vus.append(argv))
    monkeypatch.setattr(restart, "argv_courant", lambda: ["/py", "-m", "pli", "serve", "fake-27b", "--web", "--port", "8080"])
    return vus


def test_reload_plan_lists_the_saved_changes_the_launch_has_not_read(ui, relances):
    ui.args.model = "fake-27b"
    d = get(ui, "/ui/api/reload").json
    assert d["can_reload"] is True and d["pending"] == [] and d["in_flight"] == 0 and d["no_model"] is False
    assert "brouillons.drafter" in d["groups"]["draft"] and "cache.context" in d["groups"]["context"] and "ane.ffn" in d["groups"]["ane"]
    post(ui, "/ui/api/settings", {"set": {"cache.context": 4096, "ane.ffn": True, "modele.thinking": True, "modele.top_k": 3}}, bearer(ui))
    d = get(ui, "/ui/api/reload").json
    assert {(p["key"], p["group"]) for p in d["pending"]} == {("cache.context", "context"), ("ane.ffn", "ane"), ("modele.thinking", "other")}                          # top_k is applied live: no reload needed
    assert d["backup_folder"].endswith("pli-backups") and d["command"][-1] == "8080"


def test_reload_needs_confirmation_the_token_and_makes_a_backup_first(ui, relances):
    ui.args.model = "fake-27b"
    post(ui, "/ui/api/settings", {"set": {"cache.context": 4096}}, bearer(ui))
    assert post(ui, "/ui/api/reload", {"confirm": True}).status == 401
    assert post(ui, "/ui/api/reload", {}, bearer(ui)).status == 400 and relances == []
    before = len(file.lister(ui.file))
    c = post(ui, "/ui/api/reload", {"confirm": True}, bearer(ui))
    assert c.status == 200 and c.json["restarting"] is True and c.json["backup"].endswith("before-reload.toml")
    assert len(file.lister(ui.file)) == before + 1 and relances == [["/py", "-m", "pli", "serve", "fake-27b", "--web", "--port", "8080"]]


def test_reload_refuses_while_requests_run_unless_forced(ui, relances, monkeypatch):
    ui.args.model = "fake-27b"
    monkeypatch.setattr(ui, "_requests_in_progress", lambda: 2)
    c = post(ui, "/ui/api/reload", {"confirm": True}, bearer(ui))
    assert c.status == 409 and c.json["error"]["code"] == "busy" and relances == []
    assert get(ui, "/ui/api/reload").json["in_flight"] == 2
    assert post(ui, "/ui/api/reload", {"confirm": True, "force": True}, bearer(ui)).json["cut_requests"] == 2 and len(relances) == 1


def test_reload_to_another_model_replaces_the_model_argument_and_checks_the_memory(ui, relances, monkeypatch, tmp_path):
    fake_machine(monkeypatch, 64)
    ui.args.model = "fake-27b"
    fake_model(tmp_path / "ok", 10)
    fake_model(tmp_path / "big", 50)
    c = post(ui, "/ui/api/reload", {"confirm": True, "model": str(tmp_path / "big")}, bearer(ui))
    assert c.status == 409 and c.json["error"]["code"] == "too_big" and relances == []
    c = post(ui, "/ui/api/reload", {"confirm": True, "model": str(tmp_path / "ok")}, bearer(ui))
    assert c.status == 200 and relances[-1][4] == str(tmp_path / "ok") and "fake-27b" not in relances[-1]
    assert file.load(ui.file)["ui"]["model"] == str(tmp_path / "ok")
    c = post(ui, "/ui/api/reload", {"confirm": True, "model": str(tmp_path / "big"), "override": True}, bearer(ui))
    assert c.status == 200


def test_reload_says_when_the_command_line_is_unknown(ui, monkeypatch):
    ui.args.model = "fake-27b"
    monkeypatch.setattr(restart, "argv_courant", lambda: None)
    assert get(ui, "/ui/api/reload").json["can_reload"] is False
    assert post(ui, "/ui/api/reload", {"confirm": True}, bearer(ui)).status == 501


def test_command_shown_hides_secret_options():
    assert restart.masquer(["/py", "serve", "M", "--api-key", "abc", "--api-key=def", "--api-key-file", "/k", "--port", "1"]) == \
        ["/py", "serve", "M", "--api-key", "***", "--api-key=***", "--api-key-file", "/k", "--port", "1"]
    assert restart.with_model(["a", "serve", "M", "--web"], "M", "N") == ["a", "serve", "N", "--web"]
    assert restart.with_model(["a", "serve", "M", "M"], "M", "N") is None and restart.with_model(["a"], "M", "M") == ["a"]


def test_plan_asks_the_host_to_stop_then_the_start_hook_runs_the_command(monkeypatch):
    app = SimpleNamespace(stop_requested=None)
    arrets = threading.Event()
    app.stop_requested = arrets.set
    monkeypatch.setattr(restart, "DELAY_S", 0.01)
    restart.plan(app, ["/py", "x"])
    assert arrets.wait(2) and app.restart == ["/py", "x"]
    lances = []
    monkeypatch.setattr(restart, "executer", lances.append)
    webui.restart_if_requested(app)
    assert lances == [["/py", "x"]]
    webui.restart_if_requested(SimpleNamespace())                                   # an app that never asked: nothing
    assert lances == [["/py", "x"]]


# ------------------------------------------------------------------------------------------ pli web (the page alone)
@pytest.fixture
def alone(tmp_path, relances):
    app = launcher.AppWithoutModel()
    args = SimpleNamespace(host="127.0.0.1", port=0, web=True, web_token_file=None, settings_file=None, line_dests=set(), model=None)
    page = WebUI(app, args, None, settings_file=tmp_path / "cfg" / "pli.toml", token_file=tmp_path / "tok" / "web-token")
    app.webui = page
    page.tmp = tmp_path
    return page


def test_the_page_alone_has_no_model_and_says_so(alone):
    s = get(alone, "/ui/api/state").json
    assert s["no_model"] is True and s["model"]["name"] is None and s["memory"] == {} and s["machine"]["ram_gib"] > 0
    assert get(alone, "/ui/api/session").json["no_model"] is True
    m = get(alone, "/ui/api/models").json
    assert m["no_model"] is True and m["current"] is None
    assert get(alone, "/ui/api/caches").status == 200 and get(alone, "/ui/api/guards").status == 200
    assert get(alone, "/ui/api/reload").json["no_model"] is True


def test_loading_from_the_page_alone_starts_pli_serve_with_the_settings_file(alone, relances, monkeypatch, tmp_path):
    fake_machine(monkeypatch, 64)
    fake_model(tmp_path / "ok", 10)
    alone.args.port = 8123
    c = post(alone, "/ui/api/reload", {"confirm": True}, bearer(alone))
    assert c.status == 400 and "choose a model" in c.json["error"]["message"]
    assert post(alone, "/ui/api/model", {"model": str(tmp_path / "ok")}, bearer(alone)).status == 200
    c = post(alone, "/ui/api/reload", {"confirm": True}, bearer(alone))
    assert c.status == 200
    argv = relances[-1]
    assert argv[1:5] == ["-m", "pli", "serve", str(tmp_path / "ok")] and "--web" in argv
    assert argv[argv.index("--config") + 1] == str(alone.file) and argv[argv.index("--port") + 1] == "8123"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"


def test_the_page_alone_serves_the_page_and_no_api(tmp_path, monkeypatch):
    app = launcher.AppWithoutModel()
    args = SimpleNamespace(host="127.0.0.1", port=0, web=True, web_token_file=None, settings_file=None, line_dests=set(), model=None)
    app.webui = WebUI(app, args, None, settings_file=tmp_path / "pli.toml", token_file=tmp_path / "t" / "tok")
    server = launcher.make_server("127.0.0.1", 0, app)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    import http.client

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        c.request(method, path, body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    try:
        assert call("GET", "/ui")[0] == 200 and json.loads(call("GET", "/ui/api/state")[1])["no_model"] is True
        assert call("GET", "/")[0] == 302
        assert json.loads(call("GET", "/health")[1]) == {"status": "ok", "model": None, "web_only": True}
        assert call("GET", "/v1/models")[0] == 404 and call("POST", "/v1/chat/completions", b"{}")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_pli_web_is_a_command_and_reads_host_and_port_from_the_file(tmp_path, monkeypatch):
    from pli import cli

    assert "web" in cli.COMMANDS
    args = cli.build_parser().parse_args(["web", "--host", "0.0.0.0", "--port", "9000", "--config", "x.toml"])
    assert (args.host, args.port, args.config) == ("0.0.0.0", 9000, "x.toml") and args.func is cli.cmd_web
    cfg = tmp_path / "pli.toml"
    cfg.write_text('[reseau]\nhost = "127.0.0.1"\nport = 8099\n')
    seen = {}

    class Fake:
        server_address = ("127.0.0.1", 8099)

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    monkeypatch.setattr(launcher, "make_server", lambda h, p, a: seen.update(h=h, p=p) or Fake())
    monkeypatch.setattr(launcher.signal, "signal", lambda *a: None)
    assert launcher.run(SimpleNamespace(host=None, port=None, config=str(cfg), web_token_file=str(tmp_path / "tk")),
                       {"HOME": str(tmp_path)}) == 0
    assert seen == {"h": "127.0.0.1", "p": 8099}


# ------------------------------------------------------------------------------------------ --supervise hook
def test_state_carries_the_supervisors_view_when_the_child_has_a_parent(ui, monkeypatch):
    assert get(ui, "/ui/api/state").json["supervised"] is False and "supervise" not in get(ui, "/ui/api/state").json
    monkeypatch.setenv("GEN_PARENT_URL", "http://127.0.0.1:1")
    general = {"state": "de_cote", "since": 1.0, "running": 0, "pending": 3, "set_asides": 2, "resumes": 1,
               "file": [{"level": 1, "wait_s": 4.0, "origin": "shyrka"}], "pid": 5, "port": 9}
    monkeypatch.setattr(state, "parent_state", lambda url, timeout=1.5: general)
    s = get(ui, "/ui/api/state").json
    assert s["supervised"] is True and s["supervise"] == general
    monkeypatch.setattr(state, "parent_state", lambda url, timeout=1.5: None)
    assert get(ui, "/ui/api/state").json["supervise"] is None                          # the parent not answering is not an error
    assert state.parent_state("http://example.com:80") is None                           # only this machine is asked


def test_extra_state_of_a_branch_is_read_like_the_others(ui):
    ui.app.webui_extra = {"lora": lambda: {"n": 3}, "broken": lambda: 1 / 0}
    s = get(ui, "/ui/api/state").json
    assert s["extra"]["lora"] == {"n": 3} and s["extra"]["broken"] is None


def test_the_parent_answers_the_page_apart_from_the_gate(tmp_path):
    """gen/parent.py: /ui/api/supervise is the parent's own, the queue with origins goes to this machine only."""

    from pli.gen import gate as gate_mod
    from pli.gen.parent import Relay

    gate = gate_mod.Gate(state=gate_mod.DE_COTE)
    relay = Relay({"child": {"max_wait_s": 1, "get_wait_s": 1}}, gate, SimpleNamespace(pid=lambda: 7, port=9, url=lambda: None),
                    SimpleNamespace(general_state=lambda: {}))
    envoyes = []
    for ip in ("127.0.0.1", "192.168.1.20"):
        h = SimpleNamespace(client_address=(ip, 1), _send_json=lambda loaded, status=200: envoyes.append(loaded))
        relay.supervision(h)
    assert envoyes[0]["general_state"]["state"] == "de_cote" and "file" in envoyes[0]["general_state"] and envoyes[0]["general_state"]["pid"] == 7
    assert "file" not in envoyes[1]["general_state"] and envoyes[1]["general_state"]["state"] == "de_cote"
