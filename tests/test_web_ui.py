"""PLI 6: the settings and monitoring page (pli/webui, docs/web-ui.md). No model is loaded: the app is the fake
engine of tests/test_lane_server.py, the routes are called with a fake connection, and a few tests use a real server."""

from __future__ import annotations

import http.client
import json
import os
import threading
from email.message import Message
from pathlib import Path
from io import BytesIO
from types import SimpleNamespace

import pytest

from pli.config import settings as R
from pli.server import origin, priority
from pli.server.http import Server, make_handler
from pli.webui import default_config, state, file, token as ui_token
from pli.webui.server import MASK, WebUI, is_secret

from tests.test_lane_server import make_app


class FakeConn:
    """What the page's routes read from a handler and write to it."""

    def __init__(self, path, body=None, headers=None, ip="127.0.0.1", raw=None):
        self.headers = Message()
        for k, v in {"Host": "127.0.0.1:8080", **(headers or {})}.items():
            self.headers[k] = v
        payload = raw if raw is not None else (json.dumps(body).encode() if body is not None else b"")
        if "Content-Length" not in self.headers:
            self.headers["Content-Length"] = str(len(payload))
        self.rfile, self.wfile = BytesIO(payload), BytesIO()
        self.client_address, self.close_connection = (ip, 5000), False
        self.status, self.sent, self.path = None, {}, path

    def send_response(self, code, message=None):
        self.status = code

    def send_header(self, k, v):
        self.sent[k] = v

    def end_headers(self):
        pass

    @property
    def json(self):
        return json.loads(self.wfile.getvalue() or b"{}")


@pytest.fixture
def ui(tmp_path):
    app = make_app()
    app.auth = None
    args = SimpleNamespace(host="127.0.0.1", port=0, line_dests=set(), settings_file=None, web_token_file=None)
    page = WebUI(app, args, {"temperature": 0.7, "top_p": 0.8}, settings_file=tmp_path / "cfg" / "pli.toml",
                 token_file=tmp_path / "tok" / "web-token")
    app.webui = page
    page.tmp = tmp_path
    yield page
    app.close()
    priority.CLIENTS.clear()


def allow_host(ui, *names):
    state_file = file.load(ui.file)
    state_file["ui"]["hosts"] = list(names)
    file.write(ui.file, state_file, "hosts")


def token(ui):
    return ui.tokens.path.read_text().strip()


def get(ui, path, **kw):
    c = FakeConn(path, **kw)
    ui.get(c, path)
    return c


def post(ui, path, body, headers=None, **kw):
    c = FakeConn(path, body=body, headers={"Content-Type": "application/json", **(headers or {})}, **kw)
    ui.post(c, path)
    return c


def bearer(ui):
    return {"Authorization": f"Bearer {token(ui)}"}


def session(ui):
    c = post(ui, "/ui/api/login", {"token": token(ui)})
    assert c.status == 200
    cookie = c.sent["Set-Cookie"].split(";")[0]
    return {"Cookie": cookie, "X-PLI-CSRF": c.json["csrf"]}


# ------------------------------------------------------------------------------------------ page and reading
def test_page_and_static_files_with_security_headers(ui):
    c = get(ui, "/ui")
    assert c.status == 200 and c.sent["Content-Type"].startswith("text/html")
    assert "default-src 'none'" in c.sent["Content-Security-Policy"] and c.sent["X-Frame-Options"] == "DENY"
    assert c.sent["X-Content-Type-Options"] == "nosniff" and c.sent["Cache-Control"] == "no-store"
    assert b"/ui/static/app.js" in c.wfile.getvalue()
    assert get(ui, "/ui/static/app.js").status == 200 and get(ui, "/ui/static/style.css").status == 200
    for bad in ("/ui/static/../file.py", "/ui/static/%2e%2e/token.py", "/ui/static/nothing.js", "/ui/api/nothing"):
        assert get(ui, bad).status == 404


def test_the_page_is_off_without_the_web_option():
    app = make_app()
    app.auth = None
    server = Server(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        client.request("GET", "/ui")
        assert client.getresponse().status == 404
    finally:
        server.shutdown()
        server.server_close()
        app.close()


def test_real_server_serves_the_page_beside_health_and_refuses_unauthenticated_writes(ui):
    server = Server(("127.0.0.1", 0), make_handler(ui.app))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        def call(method, path, body=None, headers=None):
            client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            client.request(method, path, body=json.dumps(body) if body is not None else None,
                           headers={"Content-Type": "application/json", **(headers or {})})
            r = client.getresponse()
            return r.status, r.read()

        assert call("GET", "/ui")[0] == 200
        assert json.loads(call("GET", "/health")[1])["status"] == "ok"
        status, body = call("GET", "/ui/api/state")
        assert status == 200 and json.loads(body)["model"]["name"] == "fake-27b"
        assert call("POST", "/ui/api/settings", {"set": {"modele.temperature": 0.1}})[0] == 401
        status, _ = call("POST", "/ui/api/settings", {"set": {"modele.temperature": 0.1}}, bearer(ui))
        assert status == 200 and ui.app.default_sampling["temperature"] == 0.1
        assert call("POST", "/v1/nothing", {})[0] == 404          # the other routes are as before
    finally:
        server.shutdown()
        server.server_close()


def test_reading_is_free_on_the_machine_and_needs_the_password_from_the_network(ui):
    assert get(ui, "/ui/api/state").status == 200
    assert get(ui, "/ui/api/settings", ip="::1").status == 200
    origin.noter("req-aaaaaaaaaaaa", [{"role": "user", "content": "private words"}])
    lan = "192.168.1.20"
    # decision of 18/11/2026: no password set, nothing at all from the network (page, reads, login, writes)
    for path in ("/ui", "/ui/static/app.js", "/ui/api/state", "/ui/api/session", "/ui/api/settings"):
        c = get(ui, path, ip=lan)
        assert c.status == 403 and c.json["error"]["code"] == "password_not_set", path
    assert post(ui, "/ui/api/login", {"token": token(ui)}, ip=lan).status == 403         # the first-start file token is local only
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 1}}, bearer(ui), ip=lan).status == 403
    assert file.load(ui.file)["keys"] == {}
    assert b"private words" in get(ui, "/ui/api/state").wfile.getvalue()                    # the machine itself is unchanged
    assert choose(ui).status == 200                                                          # the password is set (here, on the machine)
    new = {"Authorization": "Bearer a-chosen-token-1"}
    assert get(ui, "/ui", ip=lan).status == 200 and get(ui, "/ui/static/app.js", ip=lan).status == 200      # the login page is served
    sess = get(ui, "/ui/api/session", ip=lan)
    assert sess.status == 200 and sess.json["can_read"] is False and sess.json["can_write"] is False and sess.json["password_set"] is True
    for path in ("/ui/api/state", "/ui/api/settings", "/ui/api/schema", "/ui/api/backups", "/ui/api/caches", "/ui/api/guards",
                   "/ui/api/models", "/ui/api/reload", "/ui/api/profiles"):
        assert get(ui, path, ip=lan).status == 401, path
    for i, path in enumerate(("/ui/api/state", "/ui/api/settings", "/ui/api/models")):       # one wrong token per client: no lock
        assert get(ui, path, ip=f"10.0.0.{i}", headers={"Authorization": "Bearer nope"}).status == 401
    assert b"private words" in get(ui, "/ui/api/state", ip=lan, headers=new).wfile.getvalue()
    assert get(ui, "/ui/api/session", ip=lan, headers=new).json["can_read"] is True
    c = post(ui, "/ui/api/login", {"token": "a-chosen-token-1"}, ip=lan)
    assert c.status == 200
    cookie = {"Cookie": c.sent["Set-Cookie"].split(";")[0]}
    assert get(ui, "/ui/api/settings", ip=lan, headers=cookie).status == 200
    assert get(ui, "/ui/api/session", ip=lan, headers=cookie).json["can_read"] is True


def test_state_has_the_model_memory_queue_and_the_requests_seen(ui):
    origin.noter("req-0123456789ab", [{"role": "user", "content": "hello   there"}], model="m")
    s = state.snapshot(ui.app, SimpleNamespace(host="127.0.0.1", port=1))
    assert s["model"]["name"] == "fake-27b" and "alias-a" in s["model"]["ids"]
    assert s["queue"]["by_state"] == {"decoding": 0, "prefilling": 0, "waiting": 0}
    assert any(e["id"] == "req-0123456789ab" and e["extrait"] == "hello there" for e in s["history"])
    assert s["machine"]["ram_gib"] > 0 and "live" in s and s["listen"]["api_keys"] is False
    json.dumps(s)


# ------------------------------------------------------------------------------------------ token, session, CSRF
def test_the_token_file_is_private_and_never_in_an_answer(ui):
    assert oct(ui.tokens.path.stat().st_mode & 0o777) == "0o600" and ui.tokens.created
    every = [get(ui, p).wfile.getvalue() for p in ("/ui", "/ui/static/app.js", "/ui/api/session", "/ui/api/state",
                                                   "/ui/api/settings", "/ui/api/schema", "/ui/api/backups", "/ui/api/guards")]
    assert all(token(ui).encode() not in blob for blob in every)


def test_token_file_checks(tmp_path):
    loose = tmp_path / "loose"
    loose.write_text("a" * 30 + "\n")
    os.chmod(loose, 0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        ui_token.Guardian(loose)
    short = tmp_path / "short"
    short.write_text("abc\n")
    os.chmod(short, 0o600)
    with pytest.raises(ValueError, match="token of"):
        ui_token.Guardian(short)


def test_login_cookie_flags_and_wrong_token(ui):
    c = post(ui, "/ui/api/login", {"token": token(ui)})
    cookie = c.sent["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/;" in cookie and token(ui) not in cookie
    bad = post(ui, "/ui/api/login", {"token": "wrong"})
    assert bad.status == 401 and bad.json["error"]["code"] == "token_wrong"


def test_too_many_wrong_tokens_lock_the_client_even_for_the_right_one(ui):
    for _ in range(ui_token.FAILS):
        assert post(ui, "/ui/api/login", {"token": "wrong"}).status == 401
    locked = post(ui, "/ui/api/login", {"token": token(ui)})
    assert locked.status == 429 and int(locked.sent["Retry-After"]) >= 1
    assert post(ui, "/ui/api/login", {"token": token(ui)}, ip="127.0.0.2").status == 200      # another client is not
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5}}, {"Authorization": "Bearer wrong"}).status == 429


def test_writes_need_the_token_the_csrf_value_a_same_origin_and_json(ui):
    body = {"set": {"modele.top_k": 5}}
    assert post(ui, "/ui/api/settings", body).status == 401                                  # nothing
    assert post(ui, "/ui/api/settings", body, {"Authorization": "Bearer wrong"}).status == 401
    s = session(ui)
    assert post(ui, "/ui/api/settings", body, {"Cookie": s["Cookie"]}).json["error"]["code"] == "csrf"
    assert post(ui, "/ui/api/settings", body, {"Cookie": s["Cookie"], "X-PLI-CSRF": "x"}).status == 403
    cross = post(ui, "/ui/api/settings", body, {**s, "Origin": "http://evil.example"})
    assert cross.status == 403 and cross.json["error"]["code"] == "origin"
    same = post(ui, "/ui/api/settings", body, {**s, "Origin": "http://127.0.0.1:8080"})
    assert same.status == 200
    form = FakeConn("/ui/api/settings", body=body, headers={**s, "Content-Type": "application/x-www-form-urlencoded"})
    ui.post(form, "/ui/api/settings")
    assert form.status == 415
    assert not ui.file.is_file() or ui.file.read_text().count("top_k") == 1
    # a local read does not give a local write
    assert post(ui, "/ui/api/settings", body, ip="127.0.0.1").status == 401


def test_every_early_exit_reads_the_body_so_the_next_request_on_the_connection_is_clean(ui):
    server = Server(("127.0.0.1", 0), make_handler(ui.app))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)      # one connection, kept open
        for method, path, body, ctype in (("POST", "/ui/api/logout", {"x": 1}, "application/json"),
                                           ("POST", "/ui/api/login", {"token": "a"}, "text/plain"),
                                           ("POST", "/ui/api/nothing", {"x": 1}, "application/json"),
                                           ("POST", "/ui/api/settings", {"set": {}}, "application/json"),
                                           ("POST", "/ui/api/guards", {"minors": False}, "application/json")):
            client.request(method, path, body=json.dumps(body), headers={"Content-Type": ctype})
            client.getresponse().read()
            client.request("GET", "/ui/api/session")
            r = client.getresponse()
            assert r.status == 200 and json.loads(r.read())["can_read"] is True, path
    finally:
        server.shutdown()
        server.server_close()


def test_a_bad_body_is_a_400_not_a_crash(ui):
    c = FakeConn("/ui/api/settings", raw=b"{nope", headers={"Content-Type": "application/json", **bearer(ui)})
    ui.post(c, "/ui/api/settings")
    assert c.status == 400
    assert post(ui, "/ui/api/settings", ["a list"], bearer(ui)).status == 400
    assert post(ui, "/ui/api/nothing", {}, bearer(ui)).status == 404


# ------------------------------------------------------------------------------------------ settings, hot, file
def test_a_hot_setting_changes_the_running_server_and_is_saved(ui):
    r = post(ui, "/ui/api/settings", {"set": {"modele.temperature": 0.3, "modele.max_tokens": 77}}, bearer(ui))
    assert r.status == 200 and r.json["applied_live"] == ["modele.max_tokens", "modele.temperature"]
    assert r.json["needs_restart"] == []
    assert ui.app.default_sampling == {"temperature": 0.3, "top_p": 0.8} and ui.app.default_max_tokens == 77
    saved = file.load(ui.file)["keys"]
    assert saved == {"modele.temperature": 0.3, "modele.max_tokens": 77}
    r = post(ui, "/ui/api/settings", {"set": {"modele.temperature": None, "modele.max_tokens": None}}, bearer(ui))
    assert r.status == 200 and r.json["backup"]
    assert ui.app.default_sampling == {"temperature": 0.7, "top_p": 0.8} and ui.app.default_max_tokens == 12   # launch values
    assert file.load(ui.file)["keys"] == {}


def test_the_new_default_reaches_a_request(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.temperature": 0.0}}, bearer(ui))
    assert ui.app._resolve_sampling({}, 0.0, [1, 2]) is None                      # greedy
    post(ui, "/ui/api/settings", {"set": {"modele.temperature": 1.5, "modele.top_k": 7}}, bearer(ui))
    s = ui.app._resolve_sampling({}, 0.0, [1, 2])
    assert s.temperature == 1.5 and s.top_k == 7
    assert ui.app._resolve_sampling({"temperature": 0.2}, 0.0, [1, 2]).temperature == 0.2        # the request still wins


def test_refused_values_leave_the_file_alone(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5}}, bearer(ui))
    before = ui.file.read_text()
    for bad in ({"modele.temperature": "hot"}, {"modele.temperature": 9}, {"modele.top_p": 1.5}, {"modele.top_k": 2.5},
                {"modele.max_tokens": 0}, {"no.such_key": 1}, {"modele.top_k": {"a": 1}}, {"modele.thinking": "maybe"}):
        r = post(ui, "/ui/api/settings", {"set": bad}, bearer(ui))
        assert r.status == 400, bad
    assert ui.file.read_text() == before and ui.app.default_sampling["temperature"] == 0.7


def test_restart_launch_override_and_checkpoint_key_are_said(ui):
    ui.line_dests = {"context"}
    r = post(ui, "/ui/api/settings", {"set": {"cache.context": 4096}}, bearer(ui))
    assert r.json["needs_restart"] == ["cache.context"] and r.json["launch_argument_wins"] == ["cache.context"]
    in_key = next(x["key"] for x in R.settings() if x["source"] == "variable" and x["variable"] == "PLI_ATTM_SHORT"
                  or x["source"] == "variable" and x["variable"] == "PLI_ATTENTION_PER_ROW")
    out_key = R.by_variable("PLI_CHECKPOINT_BITS")["key"]
    r = post(ui, "/ui/api/settings", {"set": {in_key: 1, out_key: 8}}, bearer(ui))
    assert r.status == 200 and r.json["changes_checkpoint_key"] == [in_key]
    schema = {s["key"]: s for s in get(ui, "/ui/api/schema").json["settings"]}
    assert schema[in_key]["checkpoint_key"] is True and schema[out_key]["checkpoint_key"] is False
    assert schema["modele.temperature"]["hot"] is True and schema["cache.context"]["hot"] is False


def test_secrets_are_masked_and_a_masked_value_changes_nothing(ui):
    key = next(s["key"] for s in R.settings() if is_secret(s["key"]) and s["type"] == "texte" and s["source"] == "variable")
    post(ui, "/ui/api/settings", {"set": {key: "s3cret-value"}}, bearer(ui))
    shown = get(ui, "/ui/api/settings")
    assert shown.json["values"][key] == MASK and b"s3cret-value" not in shown.wfile.getvalue()
    post(ui, "/ui/api/settings", {"set": {key: MASK}}, bearer(ui))
    assert file.load(ui.file)["keys"][key] == "s3cret-value"
    assert not is_secret("reseau.api_key_file") and is_secret("reseau.bench_api_key")


def test_the_file_written_by_the_page_still_starts_the_server(ui):
    post(ui, "/ui/api/settings", {"set": {"cache.context": 4096, "modele.temperature": 0.4}}, bearer(ui))
    post(ui, "/ui/api/priority", {"clients": {"hermes": 3}, "level1_max": 2}, bearer(ui))
    post(ui, "/ui/api/profile", {"action": "save", "name": "quick"}, bearer(ui))
    prep = R.preparer(["serve", "M", "--config", str(ui.file)], environ={})
    assert prep.defaults["context"] == "4096" and prep.of_file == 2        # [runtime] and [profils] are not settings
    assert R.unknown_keys(R.read_toml(ui.file)) == []


# ------------------------------------------------------------------------------------------ priorities
def test_priority_by_client_applies_live_and_is_saved(ui):
    r = post(ui, "/ui/api/priority", {"clients": {"Hermes": 3, "Claude Code": 2, "shyrka": 1}, "level1_max": 3}, bearer(ui))
    assert r.status == 200 and ui.app.scheduler.level1_max == 3
    assert priority.CLIENTS == {"hermes": 3, "claude code": 2, "shyrka": 1}
    state = file.load(ui.file)["runtime"]["priority"]
    assert state == {"level1_max": 3, "clients": {"hermes": 3, "claude code": 2, "shyrka": 1}}
    priority.from_headers(None)
    origin._local.origin = "Hermes"
    assert priority.level({}, False) == 3                                       # by client
    assert priority.level({"priority": 1}, False) == 1                          # the request's own level wins
    origin._local.origin = "curl"
    assert priority.level({}, False) == priority.DEFAULT
    shown = get(ui, "/ui/api/settings").json["priority"]
    assert shown["level1_max"] == 3 and shown["clients"]["hermes"] == 3
    assert post(ui, "/ui/api/priority", {"clients": {}}, bearer(ui)).status == 200 and priority.CLIENTS == {}
    origin._local.origin = None


def test_a_header_level_beats_the_client_table(ui):
    post(ui, "/ui/api/priority", {"clients": {"shyrka m10": 3}}, bearer(ui))
    origin._local.origin = "Shyrka M10"
    priority.from_headers(SimpleNamespace(get=lambda k, d=None: {"X-PLI-Source": "Shyrka M10"}.get(k, d)))
    assert priority.level({}, False) == 1
    priority.from_headers(None)
    origin._local.origin = None


def test_priority_values_are_checked(ui):
    for bad in ({"clients": {"a": 5}}, {"clients": {"a": True}}, {"clients": {"": 2}}, {"clients": {"x" * 61: 2}},
                {"clients": ["a"]}, {"level1_max": 0}, {"level1_max": 99}, {"level1_max": "2"}, {"level1_max": True}):
        assert post(ui, "/ui/api/priority", bad, bearer(ui)).status == 400, bad
    assert file.load(ui.file)["runtime"] == {} and priority.CLIENTS == {}


def test_the_runtime_table_is_applied_at_start_without_the_page(tmp_path):
    app = make_app()
    cfg = tmp_path / "pli.toml"
    cfg.write_text('[runtime.priority]\nlevel1_max = 4\n[runtime.priority.clients]\nhermes = 3\n')
    try:
        from pli import webui

        webui.start(app, SimpleNamespace(web=False, settings_file=cfg, line_dests=set()), {})
        assert app.scheduler.level1_max == 4 and priority.CLIENTS == {"hermes": 3} and not hasattr(app, "webui")
    finally:
        priority.CLIENTS.clear()
        app.close()


# ------------------------------------------------------------------------------------------ backups, restore, profiles
def test_every_changed_is_backed_up_and_can_be_restored(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5}}, bearer(ui))
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 6, "modele.temperature": 0.2}}, bearer(ui))
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 7}}, bearer(ui))
    listed = get(ui, "/ui/api/backups").json["backups"]
    assert len(listed) == 3 and listed[0]["name"] > listed[1]["name"]          # newest first; the file the page created is the oldest
    names = [b["name"] for b in listed]
    assert all(n.startswith("pli-") and n.endswith("-settings.toml") for n in names)
    oldest = listed[1]["name"]                                    # the file as it was before the second change: top_k 5
    assert file.load(ui.file)["keys"]["modele.top_k"] == 7
    r = post(ui, "/ui/api/restore", {"name": oldest}, bearer(ui))
    assert r.status == 200 and file.load(ui.file)["keys"] == {"modele.top_k": 5}
    assert ui.app.default_sampling == {"temperature": 0.7, "top_p": 0.8, "top_k": 5}      # the hot values went back too
    assert len(get(ui, "/ui/api/backups").json["backups"]) == 4                    # the restore backed the file up first
    assert any(b["reason"] == "before-restore" for b in get(ui, "/ui/api/backups").json["backups"])


def test_restore_takes_only_a_listed_backup(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5}}, bearer(ui))
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 6}}, bearer(ui))
    for name in ("../pli.toml", "../../etc/passwd", "pli-20200101-000000-000-x.toml", "", None, 5):
        r = post(ui, "/ui/api/restore", {"name": name}, bearer(ui))
        assert r.status in (400, 404), name
    assert file.load(ui.file)["keys"]["modele.top_k"] == 6


def test_backups_are_pruned_and_private(ui, monkeypatch):
    monkeypatch.setattr(file, "KEEP", 3)
    for i in range(7):
        post(ui, "/ui/api/settings", {"set": {"modele.top_k": i}}, bearer(ui))
    kept = file.lister(ui.file)
    assert len(kept) == 3
    folder = ui.file.parent / "pli-backups"
    assert oct(folder.stat().st_mode & 0o777) == "0o700"
    assert all(oct((folder / b["name"]).stat().st_mode & 0o777) == "0o600" for b in kept)
    assert oct(ui.file.stat().st_mode & 0o777) == "0o600"
    assert file.load(ui.file)["keys"]["modele.top_k"] == 6 and not list(ui.file.parent.glob(".*.tmp"))


def test_two_writes_in_the_same_millisecond_keep_two_backups(tmp_path):
    f = tmp_path / "pli.toml"
    f.write_text("[modele]\ntop_k = 1\n")
    names = {file.save(f, "same") for _ in range(5)}
    assert len(names) == 5 and len(file.lister(f)) == 5


def test_file_round_trip_keeps_every_table(tmp_path):
    f = tmp_path / "pli.toml"
    state_file = {"keys": {"modele.top_k": 5, "cache.context": 4096, "modele.alias": ["a", "b"]},
              "runtime": {"priority": {"level1_max": 2, "clients": {"claude code": 2, "a.b": 3}}},
              "profils": {"quick": {"modele": {"top_k": 1}}}, "ui": {"setup_done": True, "lang": "en"}}
    file.write(f, state_file, "t")
    assert file.load(f) == state_file
    # a file with an unknown key is refused before it replaces anything
    with pytest.raises(ValueError, match="unknown key"):
        file.write_text(f, "[modele]\nnot_a_key = 1\n", "t")
    assert file.load(f) == state_file


def test_profiles_save_activate_delete(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5, "cache.context": 4096}}, bearer(ui))
    assert post(ui, "/ui/api/profile", {"action": "save", "name": "quick"}, bearer(ui)).status == 200
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 9, "cache.context": None, "modele.temperature": 0.1}}, bearer(ui))
    r = post(ui, "/ui/api/profile", {"action": "activate", "name": "quick"}, bearer(ui))
    assert r.status == 200 and file.load(ui.file)["keys"] == {"modele.top_k": 5, "cache.context": 4096}
    assert ui.app.default_sampling["temperature"] == 0.7 and "cache.context" in r.json["needs_restart"]
    assert get(ui, "/ui/api/settings").json["profiles"] == ["quick"]
    assert post(ui, "/ui/api/profile", {"action": "delete", "name": "quick"}, bearer(ui)).status == 200
    assert post(ui, "/ui/api/profile", {"action": "activate", "name": "quick"}, bearer(ui)).status == 404
    for bad in ({"action": "save", "name": "../x"}, {"action": "save", "name": ""}, {"action": "run", "name": "a"}):
        assert post(ui, "/ui/api/profile", bad, bearer(ui)).status == 400


# ------------------------------------------------------------------------------------------ first launch
def test_first_launch_is_detected_and_the_wizard_writes_the_file(ui):
    s = get(ui, "/ui/api/settings").json
    assert s["first_run"] is True and s["exists"] is True and s["machine"]["ram_gib"] > 0     # the file is always created
    assert get(ui, "/ui/api/session").json["token_set"] is False
    assert post(ui, "/ui/api/wizard", {"generation": True, "lang": "en", "new_token": "a-chosen-token-1"}).status == 401
    assert post(ui, "/ui/api/wizard", {"generation": True, "lang": "en"}, bearer(ui)).status == 400      # a token is chosen here
    r = post(ui, "/ui/api/wizard", {"generation": True, "lang": "en", "new_token": "a-chosen-token-1"}, bearer(ui))
    assert r.status == 200 and r.json["loaded_next_start"] is True and r.json["relogin"] is True
    saved = file.load(ui.file)["ui"]
    assert {k: v for k, v in saved.items() if k != "token_hash"} == {"setup_done": True, "lang": "en", "generation_wanted": True}
    assert saved["token_hash"].startswith("pbkdf2_sha256$") and "a-chosen-token-1" not in ui.file.read_text()
    assert get(ui, "/ui/api/settings").json["first_run"] is False
    assert get(ui, "/ui/api/session").json["lang"] == "en"
    assert post(ui, "/ui/api/wizard", {}, {"Authorization": "Bearer a-chosen-token-1"}).status == 409


def test_a_named_file_with_settings_is_not_a_first_launch(ui):
    ui.named = True
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5}}, bearer(ui))
    assert get(ui, "/ui/api/settings").json["first_run"] is False


def test_web_alone_loads_the_default_file_when_it_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(file, "DEFAULT", tmp_path / "pli.toml")
    argv = ["serve", "M", "--web"]
    # PLI 6: no file yet, it is created (empty), so that a child of --supervise / --multi reads the same one
    assert default_config(argv, {}) == [*argv, "--config", str(tmp_path / "pli.toml")]
    assert (tmp_path / "pli.toml").is_file()
    assert default_config(argv, {}) == [*argv, "--config", str(tmp_path / "pli.toml")]
    assert default_config(argv, {"GEN_PARENT_PID": "1"}) == argv                   # the child: its parent did it
    assert default_config(["serve", "M"], {}) == ["serve", "M"]                   # no --web: nothing changes
    assert default_config([*argv, "--config", "x.toml"], {}) == [*argv, "--config", "x.toml"]
    assert default_config(argv, {"PLI_CONFIG": "y.toml"}) == argv


# ------------------------------------------------------------------------------------------ the minors guard
def test_the_minors_guard_cannot_be_touched_from_the_page(ui):
    g = get(ui, "/ui/api/guards").json
    assert g["minors"] == {"state": "always_on", "changeable": False} and g["persons"]["state"] == "on"
    assert post(ui, "/ui/api/guards", {"minors": False}).status == 401
    r = post(ui, "/ui/api/guards", {"minors": False}, bearer(ui))
    assert r.status == 403 and r.json["error"]["code"] == "guard_fixed"
    assert post(ui, "/ui/api/guards", {"enabled": {"minors": 0}}, bearer(ui)).status == 400
    assert post(ui, "/ui/api/guards", {"mineurs": False}, bearer(ui)).status == 403
    for key in ("gen.garde_mineurs", "gen.minors_guard", "runtime.guard.minors", "gen.Garde_Minor"):
        r = post(ui, "/ui/api/settings", {"set": {key: False}}, bearer(ui))
        assert r.status == 400 and "minors guard" in r.json["error"]["message"], key
    assert post(ui, "/ui/api/priority", {"clients": {"minors": 1}}, bearer(ui)).status == 400
    assert post(ui, "/ui/api/profile", {"action": "save", "name": "minors"}, bearer(ui)).status == 400
    assert not ui.file.is_file() or "minor" not in ui.file.read_text().lower()
    assert not any(("minor" in s["key"].lower() or "mineur" in s["key"].lower()) for s in get(ui, "/ui/api/schema").json["settings"])


def test_no_setting_of_the_table_names_the_minors_guard():
    assert not [r["key"] for r in R.settings() if "mineur" in r["key"].lower() or "minor" in r["key"].lower()]


# ------------------------------------------------------------------------------------------ admin token, connection, caches
def choose(ui, new="a-chosen-token-1"):
    return post(ui, "/ui/api/wizard", {"new_token": new}, bearer(ui))


def test_the_chosen_token_replaces_the_first_start_one_and_is_kept_hashed(ui):
    first = token(ui)
    assert choose(ui).status == 200
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 1}}, {"Authorization": f"Bearer {first}"}).status == 401
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 1}}, {"Authorization": "Bearer a-chosen-token-1"}).status == 200
    shown = get(ui, "/ui/api/settings")
    assert "token_hash" not in shown.json["ui"] and b"pbkdf2" not in shown.wfile.getvalue()
    assert get(ui, "/ui/api/session").json["token_set"] is True
    for backup in (ui.file.parent / "pli-backups").iterdir():
        assert "a-chosen-token-1" not in backup.read_text()
    # a restart reads the hash from the file: the page starts with it, no first-start file needed
    again = WebUI(ui.app, SimpleNamespace(host="h", port=1, line_dests=set(), settings_file=None), {},
                  settings_file=ui.file, token_file=ui.tokens.path.with_name("other-token"))
    assert again.tokens.has_hash and not (ui.tokens.path.with_name("other-token")).exists()
    assert again.tokens.check("a-chosen-token-1") and not again.tokens.check(first)


def test_changing_the_token_asks_for_the_old_one_and_ends_the_sessions(ui):
    choose(ui)
    new = {"Authorization": "Bearer a-chosen-token-1"}
    s = session_with(ui, "a-chosen-token-1")
    assert post(ui, "/ui/api/token", {"old": "a-chosen-token-1", "new": "another-token-22"}).status == 401      # not signed in
    assert post(ui, "/ui/api/token", {"old": "wrong", "new": "another-token-22"}, new).json["error"]["code"] == "token_wrong"
    assert post(ui, "/ui/api/token", {"old": "a-chosen-token-1", "new": "short"}, new).status == 400
    assert post(ui, "/ui/api/token", {"old": "a-chosen-token-1", "new": "has a space in it"}, new).status == 400
    ok = post(ui, "/ui/api/token", {"old": "a-chosen-token-1", "new": "another-token-22"}, s)       # a session also needs the old token
    assert ok.status == 200 and ok.json["relogin"] is True
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 2}}, s).status == 401                # the session ended
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 2}}, new).status == 401              # the old token too
    assert post(ui, "/ui/api/settings", {"set": {"modele.top_k": 2}}, {"Authorization": "Bearer another-token-22"}).status == 200


def session_with(ui, tok):
    c = post(ui, "/ui/api/login", {"token": tok})
    assert c.status == 200
    return {"Cookie": c.sent["Set-Cookie"].split(";")[0], "X-PLI-CSRF": c.json["csrf"]}


def test_wrong_old_tokens_are_counted_and_lock_the_changed(ui):
    choose(ui)
    new = {"Authorization": "Bearer a-chosen-token-1"}
    for _ in range(ui_token.FAILS):
        assert post(ui, "/ui/api/token", {"old": "wrong", "new": "another-token-22"}, new).status == 401
    assert post(ui, "/ui/api/token", {"old": "a-chosen-token-1", "new": "another-token-22"}, new).status == 429


def test_the_connection_block_is_for_signed_in_clients_only_and_holds_no_secret_by_default(ui):
    assert get(ui, "/ui/api/connection").status == 401                            # even from the machine itself
    assert get(ui, "/ui/api/connection", ip="192.168.1.20").status == 403             # no password yet: closed to the network
    allow_host(ui, "c3po.local")
    c = get(ui, "/ui/api/connection", headers={**bearer(ui), "Host": "c3po.local:8080"})
    d = c.json
    assert c.status == 200 and d["base"] == "http://c3po.local:8080" and d["model"] == "fake-27b"
    assert d["key_required"] is False and d["key"] == "pli"
    text = {s["id"]: s["text"] for s in d["snippets"]}
    assert set(text) == {"claude-code", "hermes", "dsh", "openai"}
    assert "ANTHROPIC_BASE_URL=http://c3po.local:8080\n" in text["claude-code"] and d["placeholder"] in text["claude-code"]
    assert "base_url: http://c3po.local:8080/v1" in text["hermes"] and "api_mode: chat_completions" in text["hermes"]
    assert "base_url = http://c3po.local:8080/v1" in text["openai"] and "model    = fake-27b" in text["openai"]
    assert all(d["placeholder"] in s["text"] and "sk-" not in s["text"] for s in d["snippets"])     # snippets never carry the key
    assert {s["id"]: s["confirmed"] for s in d["snippets"]}["dsh"] is False


def test_with_api_keys_the_key_shown_is_the_one_stored_here(ui):
    ui.app.auth = SimpleNamespace(enabled=True)
    d = get(ui, "/ui/api/connection", headers=bearer(ui)).json
    assert d["key_required"] is True and d["key"] is None
    assert post(ui, "/ui/api/connection", {"key": "sk-pli-abc"}).status == 401
    assert post(ui, "/ui/api/connection", {"key": "has space"}, bearer(ui)).status == 400
    assert post(ui, "/ui/api/connection", {"key": "sk-pli-abc"}, bearer(ui)).status == 200
    assert get(ui, "/ui/api/connection", headers=bearer(ui)).json["key"] == "sk-pli-abc"
    for path in ("/ui/api/settings", "/ui/api/state", "/ui/api/backups", "/ui/api/schema", "/ui/api/session"):
        assert b"sk-pli-abc" not in get(ui, path).wfile.getvalue()
    assert post(ui, "/ui/api/connection", {"key": None}, bearer(ui)).status == 200
    assert get(ui, "/ui/api/connection", headers=bearer(ui)).json["key"] is None
    ui.app.auth = None


def test_caches_show_limit_use_and_setting(ui, tmp_path):
    rows = {r["id"]: r for r in get(ui, "/ui/api/caches").json["caches"]}
    mem = rows["prompt-memory"]
    assert mem["setting"] == "cache.prompt_cache_gib" and mem["limit_bytes"] == ui.app.checkpoints.budget_bytes
    assert isinstance(mem["used_bytes"], int) and rows["mlx-cache"]["setting"] == "memoire.mlx_cache_gib"
    assert rows["spill"]["setting"] == "cache.spill_gib" and rows["snapshots"]["setting"] == "cache.snapshot_dir"
    assert all(R.by_key(r["setting"]) for r in rows.values() if r["setting"])       # every setting named exists in the table
    folder = tmp_path / "c"
    folder.mkdir()
    (folder / "a").write_bytes(b"x" * 1000)
    assert caches_mod().dir_bytes(folder) == 1000 and caches_mod().dir_bytes(tmp_path / "none") == 0
    ui.app.cache_reporters = [lambda app: [{"id": "lora-lib", "label": "LoRA", "kind": "disk", "setting": None,
                                            "limit_bytes": 30 * 1024**3, "used_bytes": 5, "path": None, "note": ""}]]
    assert "lora-lib" in {r["id"] for r in get(ui, "/ui/api/caches").json["caches"]}
    ui.app.cache_reporters = [lambda app: 1 / 0]                                      # a reporter that fails changes nothing
    assert get(ui, "/ui/api/caches").status == 200


def caches_mod():
    from pli.webui import caches

    return caches


def test_the_page_keeps_no_prompt_and_tries_the_existing_routes():
    js = (Path(__file__).parent.parent / "src" / "pli" / "webui" / "static" / "app.js").read_text()
    for needle in ("/v1/chat/completions", "/v1/images/generations", "/v1/audio/speech", "X-PLI-Priority"):
        assert needle in js
    uses = [l for l in js.splitlines() if "localStorage" in l]
    # the language and (PLI 6) the novice or expert view, nothing else
    assert uses and all("'pli-lang'" in l or "'pli-level'" in l for l in uses) and "indexedDB" not in js
    assert "sessionStorage" in js and "sessionStorage.setItem('pli-skip-wizard'" in js


def test_a_restore_keeps_the_current_token(ui):
    """A backup holds the token of its day: restoring it must not bring a retired token back after a restart."""
    assert post(ui, "/ui/api/wizard", {"lang": "en", "new_token": "FirstToken1234"}, {"Authorization": f"Bearer {token(ui)}"}).status == 200
    assert post(ui, "/ui/api/token", {"old": "FirstToken1234", "new": "SecondToken5678"},
                {"Authorization": f"Bearer {"FirstToken1234"}"}).status == 200
    tb = next(b["name"] for b in get(ui, "/ui/api/backups").json["backups"] if b["name"].endswith("-token.toml"))
    assert post(ui, "/ui/api/restore", {"name": tb}, {"Authorization": f"Bearer {"SecondToken5678"}"}).status == 200
    restarted = WebUI(ui.app, SimpleNamespace(host="127.0.0.1", port=0, line_dests=set(), settings_file=None,
                                              web_token_file=None), settings_file=ui.file, token_file=ui.tokens.path)
    assert not restarted.tokens.check("FirstToken1234")
    assert restarted.tokens.check("SecondToken5678")


def test_a_non_ascii_csrf_value_is_a_refusal_not_a_crash(ui):
    session, _ = ui.tokens.login("127.0.0.1", token(ui))
    c = post(ui, "/ui/api/settings", {"set": {"modele.top_k": 40}}, {"Cookie": f"pli_ui={session['id']}",
                                                                      "X-PLI-CSRF": "\u00e9"})
    assert c.status == 403 and c.json["error"]["code"] == "csrf"


# ------------------------------------------------------------------------------------------ review fixes
def test_a_restored_backup_is_validated_like_a_normal_write(ui):
    post(ui, "/ui/api/settings", {"set": {"modele.top_k": 5}}, bearer(ui))
    bad = ui.file.parent / "pli-backups" / "pli-20200101-000000-000-evil.toml"
    bad.write_text("[modele]\ntemperature = 99\n")
    before = ui.file.read_text()
    nb = len(file.lister(ui.file))
    r = post(ui, "/ui/api/restore", {"name": bad.name}, bearer(ui))
    assert r.status == 400
    assert ui.file.read_text() == before and len(file.lister(ui.file)) == nb      # nothing written
    assert (ui.app.default_sampling or {}).get("temperature") != 99                 # nothing applied
    unknown = ui.file.parent / "pli-backups" / "pli-20200101-000000-001-evil.toml"
    unknown.write_text("[modele]\nnope = 1\n")
    assert post(ui, "/ui/api/restore", {"name": unknown.name}, bearer(ui)).status == 400


def test_a_foreign_host_name_is_refused_on_the_page(ui):
    for host in ("evil.example.com", "evil.example.com:8080", "c3po.home:8080"):
        c = get(ui, "/ui/api/state", headers={"Host": host})
        assert c.status == 421 and "[ui] hosts" in c.json["error"]["message"], host
        assert get(ui, "/ui", headers={"Host": host}).status == 421
        assert get(ui, "/ui/api/session", headers={"Host": host}).status == 421
    for host in ("127.0.0.1", "127.0.0.1:8080", "localhost", "LOCALHOST:9", "[::1]:8080", "[::1]", "::1",
                 "192.168.1.84:8080", "[2a01:e0a:898:dcf1::1]:8080"):
        assert get(ui, "/ui/api/state", headers={"Host": host}).status == 200, host
    assert get(ui, "/ui/api/state", headers={"Host": ""}).status == 421
    allow_host(ui, "c3po.home")
    assert get(ui, "/ui/api/state", headers={"Host": "c3po.home:8080"}).status == 200
    assert get(ui, "/ui/api/state", headers={"Host": "C3PO.home"}).status == 200
    assert get(ui, "/ui/api/state", headers={"Host": "evil.example.com"}).status == 421


def test_write_text_uses_an_exclusive_private_temporary_file_and_syncs(tmp_path, monkeypatch):
    f = tmp_path / "pli.toml"
    f.write_text("[modele]\ntop_k = 1\n")
    opened, synced = [], []
    true_open, true_fsync = os.open, os.fsync
    monkeypatch.setattr(os, "open", lambda p, fl, mode=0o777, **kw: (opened.append((str(p), fl, mode)),
                                                                     true_open(p, fl, mode, **kw))[1])
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), true_fsync(fd))[1])
    file.write_text(f, "[modele]\ntop_k = 2\n", "test")
    tmp_opens = [o for o in opened if o[0].endswith(".tmp")]
    assert len(tmp_opens) == 1
    _, fl, mode = tmp_opens[0]
    assert fl & os.O_EXCL and fl & os.O_CREAT and fl & os.O_WRONLY and mode == 0o600
    assert len(synced) >= 2                                              # the file, then its folder
    assert file.load(f)["keys"]["modele.top_k"] == 2 and not list(tmp_path.glob(".*.tmp"))


def test_the_backup_is_born_private(tmp_path, monkeypatch):
    f = tmp_path / "pli.toml"
    f.write_text("[modele]\ntop_k = 1\n")
    modes = []
    true_open = os.open
    monkeypatch.setattr(os, "open", lambda p, fl, mode=0o777, **kw: (modes.append((str(p), fl, mode)),
                                                                     true_open(p, fl, mode, **kw))[1])
    monkeypatch.setattr(os, "chmod", lambda *a, **k: (_ for _ in ()).throw(AssertionError("chmod after copy")))
    monkeypatch.setattr("shutil.copy2", lambda *a, **k: (_ for _ in ()).throw(AssertionError("copy2")))
    name = file.save(f, "x")
    copy = tmp_path / "pli-backups" / name
    assert [m for m in modes if m[0] == str(copy) and m[2] == 0o600 and m[1] & os.O_EXCL]
    assert copy.read_text() == f.read_text()


def test_pbkdf2_runs_outside_the_global_lock_and_ipv6_locks_by_64(tmp_path, monkeypatch):
    g = ui_token.Guardian(tmp_path / "t", token_hash=ui_token.hacher("a-chosen-token-1"))
    held = []
    true = ui_token.check_hash
    monkeypatch.setattr(ui_token, "check_hash", lambda t, s: (held.append(g._lock.locked()), true(t, s))[1])
    assert g.verify("10.0.0.1", "a-chosen-token-1") == (True, 0)
    assert held == [False]
    for i in range(ui_token.FAILS):
        assert g.verify(f"2a01:e0a:898:dcf1::{i + 1}", "bad") == (False, 0)
    ok, wait = g.verify("2a01:e0a:898:dcf1:ffff:1:2:3", "a-chosen-token-1")          # same /64: locked
    assert not ok and wait >= 1
    assert g.verify("2a01:e0a:898:dcf2::1", "a-chosen-token-1") == (True, 0)         # another /64
    for _ in range(ui_token.FAILS):
        g.verify("10.0.0.2", "bad")
    assert g.verify("10.0.0.2", "a-chosen-token-1")[0] is False
    assert g.verify("10.0.0.3", "a-chosen-token-1") == (True, 0)                     # IPv4: per address


def test_a_toml_without_the_priority_table_changes_nothing(tmp_path):
    app = make_app()
    cfg = tmp_path / "pli.toml"
    cfg.write_text("[modele]\ntop_k = 5\n")
    try:
        from pli import webui

        before = app.scheduler.level1_max
        priority.CLIENTS.clear()
        priority.CLIENTS["keep"] = 2
        webui.start(app, SimpleNamespace(web=False, settings_file=cfg, line_dests=set()), {})
        assert app.scheduler.level1_max == before
    finally:
        priority.CLIENTS.clear()
        app.close()


# ------------------------------------------------------------------------------------------ inference view (PLI 6)
def test_inference_view_reads_the_event_log_and_pico_is_served(ui, tmp_path, monkeypatch):
    assert get(ui, "/ui/static/pico.min.css").status == 200
    assert get(ui, "/ui/api/activity").json == {"events_on": False, "requests": [], "running": 0, "movements": []}
    f = tmp_path / "ev.jsonl"
    f.write_text(json.dumps({"t": 1.0, "a": "arrival", "m": "x", "req": "r1", "prompt": 10}) + "\n")
    monkeypatch.setenv("PLI_EVENTS", str(f))
    v = get(ui, "/ui/api/activity").json
    assert v["events_on"] is True and v["movements"] == []


def test_cancel_needs_the_session_and_generation(ui):
    assert post(ui, "/ui/api/cancel", {"family": "video"}).status == 401
    s = session(ui)
    c = post(ui, "/ui/api/cancel", {"family": "video"}, s)
    assert c.status == 404 and c.json["error"]["code"] == "no_generation"
