"""PLI 6: ``pli serve MODEL ... --multi CONFIG.toml`` (gen/multi.py, gen/external.py, gen/filters.py).

No model: the 27B is the fake of tests/gen_fake_general.py (a child of the parent as in production), the router model is the
fake OpenAI server of tests/gen_fake_openai.py run as an external server. Nothing is left running.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pli.gen import distant, external, filters, multi, gate
from pli.server.authentication import KeyStore
from tests.test_gen_parent import FAKE, GB, call, wait, read, free_port

FAKE_OPENAI = str(Path(__file__).with_name("gen_fake_openai.py"))
KEY = "cle-de-test-pli6"


def toml_text(directory: Path, journal_ext: Path, port_ext: int, extra_ext: str = "", extra_main: str = "",
               command_ext: list[str] | None = None) -> str:
    cmd = command_ext or [sys.executable, FAKE_OPENAI, "--port", "{port}", "--journal", str(journal_ext)]
    return f"""
[multi]
dossier_etat = {json.dumps(str(directory / "etat"))}
rappel_fichier = {json.dumps(str(directory / "rappel.actif"))}
decharge_attente_s = 5

[principal]
nom = "qwen"
alias = ["expert", "pense", "code"]
titre = "le 27B"
{extra_main}
[principal.parametres.expert]
"chat_template_kwargs.enable_thinking" = false
[principal.parametres.pense]
"chat_template_kwargs.enable_thinking" = true
"reasoning_effort?" = "low"
"temperature?" = 0.5

[[modele]]
nom = "aiguilleur"
alias = ["petit"]
port = {port_ext}
commande = {json.dumps(cmd)}
nom_amont = "default_model"
arret_s = 5
attente_pret_s = 20
intervalle_s = 0.05
pause_echec_s = 0.05
{extra_ext}
"""


@pytest.fixture
def factory(tmp_path, monkeypatch):
    crees: list[multi.ParentMulti] = []
    n = [0]

    def make(*, key=None, extra_ext="", extra_main="", child_extra=None, start=True, command_ext=None,
              wait_ext=True):
        n[0] += 1
        directory = tmp_path / f"m{n[0]}"
        directory.mkdir()
        port_e, port_x = free_port(), free_port()
        log, journal_x = directory / "principal.jsonl", directory / "externe.jsonl"
        cfg_gen = {"families": {"image": {"argv": ["{python}", "-m", "pli.gen.child_sim", "--port", "{port}"],
                                          "port": free_port(), "memory_gb": 8}},
                   "service": {"child": {"port": port_e, "requests_wait_s": 3, "ready_wait_s": 20, "stop_s": 5,
                                          "interval_s": 0.05, "failure_pause_s": 0.05, "get_wait_s": 0.5,
                                          **(child_extra or {})}}}
        path = directory / "pli-gen.json"
        path.write_text(json.dumps(cfg_gen))
        monkeypatch.setenv("PLI_GEN", "1")
        monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
        monkeypatch.setenv("PLI_GEN_PIDS", str(directory / "pids"))
        monkeypatch.setenv("PLI_GEN_RESERVE_GO", "1")
        c = distant.config_service(cfg_gen, str(path))
        file = directory / "multi.toml"
        file.write_text(toml_text(directory, journal_x, port_x, extra_ext, extra_main, command_ext))
        cfg = multi.load_config(str(file))
        argv = [sys.executable, FAKE, "--port", str(port_e), "--journal", str(log)]
        p = multi.ParentMulti(c, cfg, argv, "127.0.0.1", 0, auth=KeyStore([key]) if key else None, inactivity_s=None)
        threading.Thread(target=p.server.serve_forever, daemon=True).start()
        if start:
            p.start()
            wait(lambda: p.gate.state == gate.LOADED, message="27B")
            if wait_ext:
                wait(lambda: p.externes["aiguilleur"].state == external.READY, message="router model")
        crees.append(p)
        p.log, p.journal_x, p.directory = log, journal_x, directory
        return p

    yield make
    for p in crees:
        threading.Thread(target=p.server.shutdown, daemon=True).start()
        p.end()


def pid_ext(p) -> int:
    return p.externes["aiguilleur"].pid()


def request_list(log: Path) -> list[dict]:
    return [e for e in read(log) if e["event"] == "requete"]


def json_of(response) -> dict:
    return json.loads(response[2])


# routing ----------------------------------------------------------------------------------------------------------


def test_routing_by_name_and_alias(factory):
    p = factory()
    pid27 = p.child.pid()
    for name in ("qwen", "expert", "pense", "code"):
        d = json_of(call(p.port, "/v1/chat/completions", {"model": name, "etiquette": name}))
        assert d["pid"] == pid27 and d["etiquette"] == name
    for name in ("aiguilleur", "petit"):
        d = json_of(call(p.port, "/v1/chat/completions", {"model": name, "etiquette": name}))
        assert d["pid"] == pid_ext(p) != pid27
        assert d["recu"]["model"] == "default_model"          # nom_amont: what mlx_lm.server wants (useModelName)
    # a route that is not /v1/... carries the model name too
    assert json_of(call(p.port, "/completion", {"model": "petit"}))["pid"] == pid_ext(p)
    # no model name: the 27B, as the single model of the address before
    assert json_of(call(p.port, "/v1/chat/completions", {"etiquette": "sans"}))["pid"] == pid27


def test_unknown_model_refused_without_sending_anything(factory):
    p = factory()
    code, _, body = call(p.port, "/v1/chat/completions", {"model": "inconnu"})
    assert code == 400 and "inconnu" in json.loads(body)["error"]["message"]
    assert request_list(p.log) == [] and request_list(p.journal_x) == []


# API key ----------------------------------------------------------------------------------------------------------


def test_key_refused_and_accepted_on_all_routes(factory):
    p = factory(key=KEY)
    pid27, pid_x = p.child.pid(), pid_ext(p)
    for method, path, body in [("POST", "/v1/chat/completions", {"model": "expert"}), ("GET", "/running", None),
                                   ("GET", "/unload", None), ("POST", "/api/models/unload", None),
                                   ("POST", "/api/models/unload/petit", None), ("GET", "/upstream/petit/health", None),
                                   ("GET", "/v1/models", None), ("GET", "/health", None), ("GET", "/inconnu", None)]:
        for headers in ({}, {"Authorization": "Bearer mauvaise"}, {"x-api-key": "mauvaise"}, {"Authorization": KEY}):
            code, en, d = call(p.port, path, body, headers, method=method)
            assert code == 401, (path, headers, code)
            assert json.loads(d)["error"]["code"] in ("unauthorized", "invalid_api_key")
    assert p.child.pid() == pid27 and pid_ext(p) == pid_x      # the unloads were not done
    assert request_list(p.log) == [] and request_list(p.journal_x) == []
    for headers in ({"Authorization": f"Bearer {KEY}"}, {"x-api-key": KEY}):
        assert call(p.port, "/running", None, headers, method="GET")[0] == 200
        assert json_of(call(p.port, "/v1/chat/completions", {"model": "petit"}, headers))["pid"] == pid_x
    assert call(p.port, "/health", None, {"x-api-key": KEY}, method="GET")[2] == b"OK"


def test_without_configured_key_everything_is_open(factory):
    p = factory()
    assert call(p.port, "/running", method="GET")[0] == 200


# the routes the scripts read ---------------------------------------------------------------------------------------


def test_running_shape_of_llama_swap(factory):
    p = factory()
    code, en, raw = call(p.port, "/running", method="GET")
    assert code == 200 and en["content-type"] == "application/json"
    assert b'"state":"ready"' in raw and b": " not in raw and b", " not in raw     # compact: the grep of commun-pli.sh
    d = json.loads(raw)
    assert [r["model"] for r in d["running"]] == ["aiguilleur", "qwen"]            # sorted, as llama-swap
    for r in d["running"]:
        assert set(r) == {"model", "state", "cmd", "proxy", "ttl", "name", "description"} and r["state"] == "ready"
        assert r["ttl"] == 0
    assert d["running"][1]["name"] == "le 27B" and d["running"][1]["proxy"] == f"http://localhost:{p.child.port}"
    assert d["running"][0]["proxy"] == f"http://localhost:{p.externes['aiguilleur'].port}"


def test_health_text_ok(factory):
    p = factory()
    code, en, d = call(p.port, "/health", method="GET")
    assert (code, d) == (200, b"OK") and en["content-type"].startswith("text/plain")


def test_models_with_aliases(factory):
    p = factory()
    d = json_of(call(p.port, "/v1/models", method="GET"))["data"]
    assert [m["id"] for m in d] == sorted(["qwen", "expert", "pense", "code", "aiguilleur", "petit"])
    par_id = {m["id"]: m for m in d}
    assert par_id["expert"]["meta"]["pli"] == {"modelID": "qwen", "type": "alias"}
    assert par_id["qwen"]["meta"]["pli"]["type"] == "model" and par_id["petit"]["status"] == {"value": "loaded"}


def test_upstream_health_slots_and_paths(factory):
    p = factory()
    # the 27B: the parent's own /health (what commun-pli.sh reads: live, gen, general_etat)
    code, _, d = call(p.port, "/upstream/qwen/health", method="GET")
    d = json.loads(d)
    assert code == 200 and d["model"] == "faux" and d["general_state"]["state"] == "charge" and "image" in d["gen"]
    assert json.loads(call(p.port, "/upstream/expert/health", method="GET")[2])["general_state"]["state"] == "charge"
    # the router model: its /health as it answers it, and its 404 for /slots (a model with no slots counts as idle)
    assert json_of(call(p.port, "/upstream/aiguilleur/health", method="GET")) == {"status": "ok"}
    assert call(p.port, "/upstream/aiguilleur/slots", method="GET")[0] == 404
    assert call(p.port, "/upstream/inconnu/health", method="GET")[0] == 404
    # a path with a query, and a POST to the model through /upstream/
    assert json_of(call(p.port, "/upstream/petit/v1/chat/completions", {"etiquette": "u"}))["etiquette"] == "u"
    assert any(e["path"] == "/health" for e in read(p.journal_x) if e["event"] == "get")


# streams ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["expert", "petit"])
def test_sse_stream_relayed_unbuffered(factory, model):
    p = factory()
    flux = {"model": model, "etiquette": "s", "stream": True, "chunks": 4, "pause": 0.3}
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=30)
    c.request("POST", "/v1/chat/completions", body=json.dumps(flux), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    r = c.getresponse()
    first = r.fp.readline()
    t_first = time.monotonic() - start
    rest = r.read()
    t_end = time.monotonic() - start
    c.close()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
    assert first.startswith(b"data: ") and rest.rstrip().endswith(b"data: [DONE]")
    assert t_first < 0.6 < 1.0 < t_end                 # the first chunk long before the end


# the other server's life -------------------------------------------------------------------------------------------


def test_external_killed_then_restarted(factory):
    p = factory()
    x = p.externes["aiguilleur"]
    pid0 = pid_ext(p)
    os.kill(pid0, signal.SIGKILL)
    wait(lambda: x.pid() not in (None, pid0) and x.state == external.READY, message="started again")
    assert x.deaths == 1 and x.starts == 2
    assert p.child.pid() is not None and p.gate.state == gate.LOADED         # the 27B did not notice
    assert json_of(call(p.port, "/v1/chat/completions", {"model": "petit"}))["pid"] == x.pid() != pid0


def test_external_dies_during_a_request_then_restarts(factory):
    p = factory()
    x = p.externes["aiguilleur"]
    pid0 = pid_ext(p)
    code, _, _ = call(p.port, "/v1/chat/completions", {"model": "petit", "mourir": True})
    assert code == 502                                    # a POST is never sent twice
    assert len(request_list(p.journal_x)) == 1
    wait(lambda: x.pid() not in (None, pid0) and x.state == external.READY, message="started again")
    assert json_of(call(p.port, "/v1/chat/completions", {"model": "petit"}))["pid"] == x.pid()


def test_request_during_startup_waits(factory):
    p = factory(command_ext=[sys.executable, FAKE_OPENAI, "--port", "{port}", "--journal",
                                                           "/dev/null", "--attente", "1.0"], wait_ext=False)
    assert p.externes["aiguilleur"].state in (external.STARTING, external.READY)
    d = json_of(call(p.port, "/v1/chat/completions", {"model": "petit"}))
    assert d["pid"] == pid_ext(p)


def test_external_that_fails_to_start_gives_up_without_stopping_parent(factory):
    p = factory(command_ext=[sys.executable, FAKE_OPENAI, "--port", "{port}", "--journal", "/dev/null", "--sortie", "3"],
                 wait_ext=False)
    x = p.externes["aiguilleur"]
    wait(lambda: x.state == external.FAILURE, message="given up")
    assert p.code == 0 and p.gate.state == gate.LOADED
    code, en, _ = call(p.port, "/v1/chat/completions", {"model": "petit"})
    assert code == 503                                    # not available, said so
    assert json_of(call(p.port, "/v1/chat/completions", {"model": "expert"}))["pid"] == p.child.pid()
    r = json_of(call(p.port, "/running", method="GET"))["running"]
    assert [x["model"] for x in r] == ["qwen"]


def test_external_minimal_environment(factory, monkeypatch):
    monkeypatch.setenv("PLI_ADMISSION_PETITES", "0")
    monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "500")
    p = factory(extra_ext='[modele.env]\nPLI_VOULU = "1"\n')
    starting = [e for e in read(p.journal_x) if e["event"] == "demarrage"][0]
    assert starting["env"] == ["PLI_VOULU"]               # only what the config names


def test_orphan_of_a_killed_parent_is_stopped(factory, tmp_path):
    p = factory(start=False)
    x = p.externes["aiguilleur"]
    os.makedirs(os.path.dirname(x.c["pid_file"]), exist_ok=True)
    orphan = subprocess.Popen([sys.executable, FAKE_OPENAI, "--port", str(x.port), "--journal", str(p.directory / "orphelin.jsonl")],
                                start_new_session=True)
    wait(lambda: (p.directory / "orphelin.jsonl").exists(), message="orphan up")
    distant.write_json(x.c["pid_file"], fiche_pid(orphan, x.port))
    p.start()
    wait(lambda: x.state == external.READY, message="own start")
    assert orphan.wait(5) is not None and x.pid() != orphan.pid


def fiche_pid(proc, port, **replaces) -> dict:
    """What the parent writes in the pid file: pid, port, start time and exact argv of the process."""

    e = external.fingerprint(proc.pid)
    assert e, "ps does not answer for the test process"
    d = {"pid": proc.pid, "port": port, "lstart": e["lstart"], "argv": e["command"].split(" ")}
    d.update(replaces)
    return d


def orphan_fake(p, x, name="orphelin"):
    log = p.directory / f"{name}.jsonl"
    os.makedirs(os.path.dirname(x.c["pid_file"]), exist_ok=True)
    proc = subprocess.Popen([sys.executable, FAKE_OPENAI, "--port", str(x.port), "--journal", str(log)],
                            start_new_session=True)
    wait(lambda: log.exists(), message="orphan up")
    return proc


def test_reused_pid_not_killed_different_start_time(factory):
    # same command line and port (the old substring test says "ours"), but another start time: a reused pid
    p = factory(start=False)
    x = p.externes["aiguilleur"]
    other = orphan_fake(p, x, "autre")
    try:
        distant.write_json(x.c["pid_file"], fiche_pid(other, x.port, lstart="Mon Jan  1 00:00:00 2001"))
        x.clean_orphan()
        assert distant.alive(other.pid) and other.poll() is None
        assert not os.path.exists(x.c["pid_file"])
    finally:
        other.kill()
        other.wait()


def test_reused_pid_not_killed_different_command(factory):
    p = factory(start=False)
    x = p.externes["aiguilleur"]
    other = orphan_fake(p, x, "autre2")
    try:
        distant.write_json(x.c["pid_file"], fiche_pid(other, x.port, argv=[sys.executable, "-m", "autre", "--port", str(x.port)]))
        x.clean_orphan()
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_old_pid_file_without_time_is_not_trusted(factory):
    p = factory(start=False)
    x = p.externes["aiguilleur"]
    other = orphan_fake(p, x, "autre3")
    try:
        distant.write_json(x.c["pid_file"], {"pid": other.pid, "port": x.port})
        x.clean_orphan()
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_pid_written_at_launch_carries_time_and_argv(factory):
    p = factory()
    x = p.externes["aiguilleur"]
    d = distant.read_json(x.c["pid_file"])
    e = external.fingerprint(x.pid())
    assert d["pid"] == x.pid() and d["lstart"] == e["lstart"] and d["argv"] == x.argv


def test_orphan_stopped_with_its_whole_group(factory):
    # the orphan is a shell that starts the server as a child: only the group kill frees the port
    p = factory(start=False)
    x = p.externes["aiguilleur"]
    os.makedirs(os.path.dirname(x.c["pid_file"]), exist_ok=True)
    log = p.directory / "fils.jsonl"
    sh = subprocess.Popen(["/bin/sh", "-c", f'"{sys.executable}" "{FAKE_OPENAI}" --port {x.port} --journal "{log}" & wait'],
                          start_new_session=True)
    wait(lambda: log.exists() and any(e["event"] == "demarrage" for e in read(log)), message="child up")
    gen_child = [e for e in read(log) if e["event"] == "demarrage"][0]["pid"]
    assert gen_child != sh.pid and distant.alive(gen_child)
    distant.write_json(x.c["pid_file"], fiche_pid(sh, x.port))
    x.clean_orphan()
    sh.wait(5)
    wait(lambda: not distant.alive(gen_child), delay=5, message="the child of the orphan is gone")


# the 27B set aside, the other server stays -------------------------------------------------------------------------


def test_27b_set_aside_does_not_touch_external(factory):
    p = factory()
    pid_x = pid_ext(p)
    assert p.general.set_aside(2 * GB) == 30 * GB
    assert p.gate.state == gate.DE_COTE and pid_ext(p) == pid_x
    # while the 27B is away: the router model answers at once, a 27B request waits in the gate
    assert json_of(call(p.port, "/v1/chat/completions", {"model": "petit", "etiquette": "pendant"}))["pid"] == pid_x
    response: list = []
    t = threading.Thread(target=lambda: response.append(call(p.port, "/v1/chat/completions", {"model": "expert", "etiquette": "attend"})))
    t.start()
    wait(lambda: p.gate.snapshot()["pending"] == 1)
    assert not response
    # the scripts see it: the 27B is still « ready » (the parent answers), the gate says what it holds
    running = {r["model"]: r["state"] for r in json_of(call(p.port, "/running", method="GET"))["running"]}
    assert running == {"aiguilleur": "ready", "qwen": "ready"}
    g = json_of(call(p.port, "/upstream/qwen/health", method="GET"))["general_state"]
    assert g["state"] == "de_cote" and g["pending"] == 1
    p.general.give_back()
    t.join(30)
    assert response and response[0][0] == 200 and pid_ext(p) == pid_x
    assert p.externes["aiguilleur"].starts == 1 and p.externes["aiguilleur"].deaths == 0


def test_with_main_the_external_follows_the_27b(factory):
    p = factory(extra_ext="avec_principal = true")
    pid_x = pid_ext(p)
    assert p.general.set_aside(GB) > 0
    wait(lambda: p.externes["aiguilleur"].state == external.STOPPED, message="companion stopped")
    p.general.give_back()
    wait(lambda: p.gate.state == gate.LOADED and p.externes["aiguilleur"].state == external.READY, message="both back")
    assert pid_ext(p) != pid_x


# unload on request -------------------------------------------------------------------------------------------------


def test_unload_unloads_all_then_loads_on_demand(factory):
    p = factory()
    pid27, pid_x = p.child.pid(), pid_ext(p)
    code, _, body = call(p.port, "/unload", method="GET")
    assert (code, body) == (200, b"OK")
    assert not distant.alive(pid27) and not distant.alive(pid_x)
    assert json_of(call(p.port, "/running", method="GET")) == {"running": []}
    assert [e["event"] for e in read(p.log) if e["event"] in ("demarrage", "arret")] == ["demarrage", "arret"]
    # llama-swap loads on demand: the next request brings the model back
    assert json_of(call(p.port, "/v1/chat/completions", {"model": "petit"}))["pid"] not in (None, pid_x)
    d = json_of(call(p.port, "/v1/chat/completions", {"model": "expert", "etiquette": "retour"}))
    assert d["etiquette"] == "retour" and d["pid"] != pid27 and p.gate.state == gate.LOADED
    assert {r["state"] for r in json_of(call(p.port, "/running", method="GET"))["running"]} == {"ready"}


def test_unload_of_a_single_model_by_its_alias(factory):
    p = factory()
    pid27, pid_x = p.child.pid(), pid_ext(p)
    assert call(p.port, "/api/models/unload/petit", method="POST")[0] == 200
    assert not distant.alive(pid_x) and p.child.pid() == pid27
    assert [r["model"] for r in json_of(call(p.port, "/running", method="GET"))["running"]] == ["qwen"]
    assert call(p.port, "/api/models/unload/inconnu", method="POST")[0] == 404
    code, _, body = call(p.port, "/api/models/unload", method="POST")
    assert code == 200 and json.loads(body) == {"msg": "ok"} and p.gate.state == gate.DE_COTE


def test_unload_waits_for_running_requests(factory):
    p = factory()
    response: list = []
    t = threading.Thread(target=lambda: response.append(call(p.port, "/v1/chat/completions", {"model": "expert", "etiquette": "longue", "lent": 1.0})))
    t.start()
    wait(lambda: any(e.get("etiquette") == "longue" for e in request_list(p.log)))
    start = time.monotonic()
    assert call(p.port, "/unload", method="GET")[0] == 200
    assert time.monotonic() - start >= 0.4
    t.join(5)
    assert response and response[0][0] == 200            # not cut


# rewrites ---------------------------------------------------------------------------------------------------------


def test_params_by_alias_like_set_params_by_id(factory):
    p = factory()
    received = lambda name, **plus: json_of(call(p.port, "/v1/chat/completions", {"model": name, **plus}))["recu"]   # noqa: E731
    assert received("expert")["chat_template_kwargs"] == {"enable_thinking": False}
    assert received("expert", chat_template_kwargs={"enable_thinking": True})["chat_template_kwargs"] == {"enable_thinking": False}   # forced
    r = received("pense")
    assert r["chat_template_kwargs"] == {"enable_thinking": True} and r["reasoning_effort"] == "low" and r["temperature"] == 0.5
    r = received("pense", reasoning_effort="xhigh", temperature=0)
    assert r["reasoning_effort"] == "xhigh" and r["temperature"] == 0                  # « ? »: the client wins, even with 0
    assert r["model"] == "pense"                                                      # the name is never touched
    assert "chat_template_kwargs" not in received("qwen") and "chat_template_kwargs" not in received("code")   # no setting: as it came


def test_merge_system_and_reminder_for_the_27b(factory):
    p = factory()
    messages = [{"role": "user", "content": "bonjour"}, {"role": "assistant", "content": "salut"},
                {"role": "system", "content": "rappel du harnais"}, {"role": "user", "content": "et ceci ?"}]
    r = json_of(call(p.port, "/v1/messages", {"model": "expert", "messages": messages}))["recu"]["messages"]
    assert [m["role"] for m in r] == ["user", "assistant", "user", "user"]      # after an assistant turn: a user turn of its own
    assert "<system-reminder>" in json.dumps(r[2]) and r[3]["content"] == "et ceci ?"
    assert filters.REMINDER not in json.dumps(r, ensure_ascii=False)                                          # no marker file: no rappel
    (p.directory / "rappel.actif").write_text("")
    r = json_of(call(p.port, "/v1/messages", {"model": "expert", "messages": messages}))["recu"]["messages"]
    assert filters.REMINDER in json.dumps(r[-1], ensure_ascii=False)
    # the router model gets no system folding: its body is not touched but for the model name
    d = json_of(call(p.port, "/v1/messages", {"model": "petit", "messages": messages}))["recu"]
    assert d["messages"] == messages and d["model"] == "default_model"


# the filters on their own -----------------------------------------------------------------------------------------


def test_filters_paths_and_question_mark():
    c = {"model": "m", "a": {"x": 1}, "z": 0}
    assert filters.apply_params(c, {"a.y": 2, "b.c.d": 3, "z?": 9, "w?": 4, "model": "autre", "model?": "x"})
    assert c == {"model": "m", "a": {"x": 1, "y": 2}, "b": {"c": {"d": 3}}, "z": 0, "w": 4}
    c = {"n": None, "f": False}
    assert not filters.apply_params(c, {"n?": 1, "f?": True})                     # null and false count as defined
    c = {}
    filters.apply_params(c, {"k": 1, "k?": 2})
    assert c == {"k": 1}                                                              # a hard key wins over its « ? » twin
    assert filters.apply_params({}, {}) is False


def test_filters_merge_system_keeps_order_and_blocks():
    c = {"messages": [{"role": "system", "content": "tete"}, {"role": "user", "content": [{"type": "text", "text": "q"}]},
                      {"role": "system", "content": [{"type": "text", "text": "milieu"}]}, {"role": "user", "content": "q2"}]}
    assert filters.merge_system(c) == 2
    assert [m["role"] for m in c["messages"]] == ["user", "user", "user"]
    assert c["messages"][1]["content"][-1]["text"] == "<system-reminder>\nmilieu\n</system-reminder>"
    assert filters.merge_system({"messages": "pas une liste"}) == 0


# configuration, and nothing changes without the option ------------------------------------------------------------------


def _write(tmp_path, text):
    f = tmp_path / "c.toml"
    f.write_text(text)
    return str(f)


def test_config_clear_errors(tmp_path):
    base = '[principal]\nnom = "a"\n'
    for text, pattern in [("", "nom"), (base + '[[modele]]\nnom = "b"\ncommande = "x"\n', "port"),
                         (base + '[[modele]]\nnom = "b"\nport = 1\n', "commande"),
                         (base + '[[modele]]\nnom = "a"\nport = 1\ncommande = "x"\n', "used by"),
                         (base + 'alias = ["b"]\n[[modele]]\nnom = "b"\nport = 1\ncommande = "x"\n', "used by"),
                         (base + '[[modele]]\nnom = "b"\nport = 1\ncommande = "x"\n[[modele]]\nnom = "c"\nport = 1\ncommande = "x"\n', "port"),
                         (base + '[[modele]]\nnom = "b"\ntype = "autre"\nport = 1\n', "type"),
                         (base + '[[modele]]\nnom = "b"\ntype = "pli"\nport = 1\n', "modele"),
                         ("[principal\n", "c.toml")]:
        with pytest.raises(ValueError, match=pattern):
            multi.load_config(_write(tmp_path, text))


def test_config_pli_type_builds_command_line(tmp_path):
    cfg = multi.load_config(_write(tmp_path, '[principal]\nnom = "a"\n[[modele]]\nnom = "lfm"\ntype = "pli"\nport = 9100\n'
                                                  'modele = "/m/lfm"\nargs = ["--context", "8192"]\n'))
    argv = cfg["models"][1]["argv"]
    assert argv[1:5] == ["-m", "pli", "serve", "/m/lfm"] and argv[-5:] == ["--host", "127.0.0.1", "--port", "9100", "--no-update-check"]
    assert "--context" in argv and cfg["models"][1]["merge_system"] is False and cfg["models"][0]["merge_system"] is True


def test_27b_command_line_without_multi_or_keys():
    argv = ["serve", "/m/27b", "--name", "q", "--multi", "/c/multi.toml", "--api-key-file", "/k", "--api-key=zzz", "--multi=/autre",
            "--context", "100", "--supervise"]
    output = multi.child_serve_argv(argv)
    assert output == ["serve", "/m/27b", "--name", "q", "--context", "100", "--supervise"]
    from pli.gen import parent
    assert "--supervise" not in parent.child_argv(output, 9999) and "--multi" not in parent.child_argv(output, 9999)


def test_without_multi_nothing_changes():
    from pli import cli
    from pli.gen import parent, service

    args = cli.build_parser().parse_args(["serve", "/m/27b"])
    assert args.multi is None and args.supervise is False
    assert args.multi is None and cli.build_parser().parse_args(["serve", "/m/27b", "--multi", "/c.toml"]).multi == "/c.toml"
    assert parent.Parent.class_general is parent.GeneralChild
    assert not hasattr(parent.Relay, "before")                 # the supervised parent has no routes of its own
    assert service.make_server.__defaults__ is not None


def test_prepare_gives_service_config_and_child_line(tmp_path, monkeypatch):
    import argparse
    from pli.gen import parent

    path = tmp_path / "gen.json"
    path.write_text(json.dumps({"families": {}, "service": True}))
    monkeypatch.setenv("PLI_GEN", "1")
    monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
    args = argparse.Namespace(serve_argv=["serve", "/m", "--multi", "/c.toml", "--supervise"], port=8080)
    c, argv = parent.preparer(args, "--multi")
    assert c["child"]["port"] == 9080 and argv[-4:] == ["--host", "127.0.0.1", "--port", "9080"]
    monkeypatch.delenv("PLI_GEN")
    with pytest.raises(ValueError, match="--multi needs PLI_GEN=1"):
        parent.preparer(args, "--multi")


def test_full_process_key_in_file_and_clean_stop_on_sigterm(tmp_path, monkeypatch):
    """``multi.run`` as launchd runs it: the whole parent in its own process, a key file, then SIGTERM."""

    port_p, port_e, port_x = free_port(), free_port(), free_port()
    log, journal_x = tmp_path / "p.jsonl", tmp_path / "x.jsonl"
    gen = tmp_path / "gen.json"
    gen.write_text(json.dumps({"families": {"image": {"argv": ["{python}", "-m", "pli.gen.child_sim", "--port", "{port}"],
                                                       "port": free_port(), "memory_gb": 8}},
                                "service": {"child": {"port": port_e, "ready_wait_s": 20, "stop_s": 5,
                                                                         "interval_s": 0.05}}}))
    toml = tmp_path / "multi.toml"
    toml.write_text(toml_text(tmp_path, journal_x, port_x))
    key = tmp_path / "cle"
    key.write_text("cle-du-fichier\n")
    key.chmod(0o600)
    script = tmp_path / "lance.py"
    script.write_text(f"""
import argparse, sys
sys.path.insert(0, {str(Path(FAKE).parent.parent / "src")!r})
from pli.gen import multi, parent
from pli.server.authentication import KeyStore
parent.child_argv = lambda a, p: [sys.executable, {FAKE!r}, "--port", str(p), "--journal", {str(log)!r}]
args = argparse.Namespace(multi={str(toml)!r}, port={port_p}, host="127.0.0.1", auth=KeyStore(key_file={str(key)!r}),
                          host_guard=None, supervise_idle_timeout=0,
                          serve_argv=["serve", "/m/x", "--multi", {str(toml)!r}, "--api-key-file", {str(key)!r}])
sys.exit(multi.run(args))
""")
    env = {**os.environ, "PLI_GEN": "1", "PLI_GEN_CONFIG": str(gen), "PLI_GEN_PIDS": str(tmp_path / "pids"), "GEN_PARENT_PID": ""}
    env.pop("GEN_PARENT_PID")
    proc = subprocess.Popen([sys.executable, "-I", str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        def monte() -> bool:
            if proc.poll() is not None:
                raise AssertionError(proc.stdout.read())
            try:
                return call(port_p, "/running", None, {"Authorization": "Bearer cle-du-fichier"}, "GET")[0] == 200
            except OSError:
                return False

        wait(monte, delay=30, message="up")
        wait(lambda: len(json_of(call(port_p, "/running", None, {"x-api-key": "cle-du-fichier"}, "GET"))["running"]) == 2,
                 message="both ready")
        assert call(port_p, "/running", method="GET")[0] == 401
        assert json_of(call(port_p, "/v1/chat/completions", {"model": "petit"}, {"Authorization": "Bearer cle-du-fichier"}))["pid"]
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    events = [(e["event"], e["pid"]) for e in read(log) + read(journal_x) if e["event"] in ("demarrage", "arret")]
    assert sorted(e for e, _ in events) == ["arret", "arret", "demarrage", "demarrage"]    # both stopped by the one SIGTERM
    for _, pid in events:
        assert not distant.alive(pid)


def test_repo_example_config_loads():
    cfg = multi.load_config(str(Path(__file__).parent.parent / "docs" / "multi.exemple.toml"))
    assert [m["name"] for m in cfg["models"]] == ["qwen3.8-27b", "aiguilleur"]
    assert set(cfg["models"][0]["parameters"]) == set(cfg["models"][0]["alias"])
    assert cfg["models"][1]["argv"][-2:] == ["10001", "8bit"] and cfg["models"][1]["upstream_name"] == "default_model"


def test_filters_merge_system_non_list_content_does_not_crash():
    from pli.gen import filters

    for c in (5, None, {"type": "text"}):
        body = {"messages": [{"role": "user", "content": "bonjour"}, {"role": "system", "content": c},
                              {"role": "user", "content": "suite"}]}
        assert filters.merge_system(body) == 1


def test_multi_unload_main_does_not_wait_in_a_tight_loop():
    import threading
    from types import SimpleNamespace

    from pli.gen import multi

    class Child:
        appels = 0

        def set_aside(self):
            Child.appels += 1
            return 0

    r = multi.Router.__new__(multi.Router)
    r.m = {"unload_wait_s": 0.6}
    r.p = SimpleNamespace(child=Child())
    r._lock = threading.Lock()
    assert r._unload_main() is False
    assert Child.appels < 20


def test_external_relay_does_not_forward_api_key():
    from pli.gen import multi, parent

    assert {"authorization", "x-api-key"} <= set(multi.ExternalRelay.sauts)
    assert "authorization" not in parent.SAUTES      # sans --multi l'enfant garde ses propres clés : inchangé
