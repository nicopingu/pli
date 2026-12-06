"""PLI 5.8: the general model set aside and brought back by PLI itself (gen/gate.py, child.py, parent.py).

No model: the child is a small HTTP server run as a subprocess (tests/gen_fake_general.py), the generation child is
gen/child_sim.py.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pli.gen import distant, child, parent, gate

FAKE = str(Path(__file__).with_name("gen_fake_general.py"))
GB = 1024**3


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait(condition, delay: float = 20.0, message: str = "condition") -> None:
    end = time.monotonic() + delay
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError(f"timeout: {message}")


def read(log: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in log.read_text().splitlines() if line]
    except FileNotFoundError:
        return []


def call(port: int, path: str, body: dict | None = None, headers: dict | None = None, method: str = "POST",
            delay: float = 30.0) -> tuple[int, dict, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=delay)
    try:
        h = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        c.close()


# the gate ---------------------------------------------------------------------------------------------------------


def test_gate_priority_order():
    po = gate.Gate(gate.DE_COTE)
    output: list[str] = []

    def client(level: int, name: str) -> None:
        b = po.enter(level)
        output.append(name)
        po.sent(b)
        po.leave(b)

    gen_child = []
    for i, (level, name) in enumerate([(3, "3a"), (2, "2a"), (1, "1a"), (2, "2b")]):
        t = threading.Thread(target=client, args=(level, name))
        t.start()
        gen_child.append(t)
        wait(lambda i=i: po.snapshot()["pending"] == i + 1)
    assert [x["level"] for x in po.snapshot()["file"]] == [1, 2, 2, 3]
    po.open_gate()
    for t in gen_child:
        t.join(5)
    assert output == ["1a", "2a", "2b", "3a"]


def test_gate_a_request_leaves_after_the_previous_one_is_sent():
    po = gate.Gate(gate.LOADED)
    a = po.enter(2)
    suite: list[gate.Billet] = []
    t = threading.Thread(target=lambda: suite.append(po.enter(1)))
    t.start()
    time.sleep(0.2)
    assert not suite                       # the first one is not sent yet: the second waits
    po.sent(a)
    t.join(5)
    assert suite and suite[0].granted


def test_gate_close_waits_for_running_requests():
    po = gate.Gate(gate.LOADED)
    b = po.enter(2)
    result: list[bool] = []
    t = threading.Thread(target=lambda: result.append(po.close(gate.DE_COTE, 5)))
    t.start()
    time.sleep(0.3)
    assert not result and po.state == gate.DE_COTE
    po.leave(b)
    t.join(5)
    assert result == [True] and po.set_asides == 1


def test_gate_close_returns_after_timeout():
    po = gate.Gate(gate.LOADED)
    b = po.enter(2)
    assert po.close(gate.DE_COTE, 0.3) is False
    assert po.state == gate.LOADED and po.set_asides == 0      # nothing was cut, the gate is open again
    po.leave(b)
    assert po.enter(2, delay_s=1) is not None


def test_gate_timeout_and_client_gone():
    po = gate.Gate(gate.DE_COTE)
    assert po.enter(2, delay_s=0.2) is None
    assert po.enter(2, gone=lambda: True) is None
    assert po.snapshot()["pending"] == 0
    po.open_gate()
    assert po.enter(2, delay_s=1) is not None


# the parent -------------------------------------------------------------------------------------------------------


@pytest.fixture
def factory(tmp_path, monkeypatch):
    crees: list[parent.Parent] = []
    n = [0]

    def make(*, child_extra=None, argv_extra=(), available_memory=None, auth=None, start=True,
              inactivity_s=None, families=None):
        n[0] += 1
        directory = tmp_path / f"p{n[0]}"
        directory.mkdir()
        port_e = free_port()
        log = directory / "journal.jsonl"
        cfg = {"families": families or {"image": {"argv": ["{python}", "-m", "pli.gen.child_sim", "--port", "{port}"],
                                                   "port": free_port(), "memory_gb": 8}},
               "service": {"child": {"port": port_e, "requests_wait_s": 3, "ready_wait_s": 20, "stop_s": 5,
                                      "interval_s": 0.05, "failure_pause_s": 0.05, "get_wait_s": 0.5,
                                      **(child_extra or {})}}}
        path = directory / "pli-gen.json"
        path.write_text(json.dumps(cfg))
        monkeypatch.setenv("PLI_GEN", "1")
        monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
        monkeypatch.setenv("PLI_GEN_PIDS", str(directory / "pids"))
        monkeypatch.setenv("PLI_GEN_RESERVE_GO", "1")
        c = distant.config_service(cfg, str(path))
        argv = [sys.executable, FAKE, "--port", str(port_e), "--journal", str(log), *argv_extra]
        extra = {} if available_memory is None else {"available_memory": available_memory}
        if inactivity_s is not None:
            extra["inactivity_s"] = inactivity_s
        p = parent.Parent(c, argv, "127.0.0.1", 0, auth=auth, **extra)
        threading.Thread(target=p.server.serve_forever, daemon=True).start()
        if start:
            p.start()
            wait(lambda: p.gate.state == gate.LOADED, message="first load")
        crees.append(p)
        return p, log

    yield make
    for p in crees:
        threading.Thread(target=p.server.shutdown, daemon=True).start()
        p.end()


def etiquettes(log: Path) -> list[str]:
    return [e["etiquette"] for e in read(log) if e["event"] == "requete"]


def test_text_and_stream_pass_through_identically(factory):
    p, log = factory()
    body = {"etiquette": "a", "echo": "é" * 1000}
    for path in ("/v1/chat/completions", "/v1/messages"):
        direct = call(p.child.port, path, body)
        via = call(p.port, path, body)
        assert via[0] == direct[0] == 200 and via[2] == direct[2]
        assert via[1]["content-type"] == direct[1]["content-type"] and via[1]["content-length"] == direct[1]["content-length"]
    assert call(p.port, "/v1/models", method="GET")[0] == 200
    # SSE: same bytes, and the first chunk is there long before the end (no buffering)
    flux = {"etiquette": "s", "stream": True, "chunks": 4, "pause": 0.3}
    raw_direct = call(p.child.port, "/v1/chat/completions", flux)[2]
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
    assert first + rest == raw_direct and b"[DONE]" in rest
    assert t_first < 0.6 < 1.0 < t_end


def test_request_with_chunked_body(factory):
    p, log = factory()
    s = socket.create_connection(("127.0.0.1", p.port), timeout=10)
    body = json.dumps({"etiquette": "chunked"}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
              + f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")
    data = b""
    while True:
        m = s.recv(65536)
        if not m:
            break
        data += m
    s.close()
    assert data.startswith(b"HTTP/1.1 200") and b'"etiquette": "chunked"' in data
    assert etiquettes(log) == ["chunked"]


def test_health_shows_general_state(factory):
    p, log = factory()
    code, _, d = call(p.port, "/health", method="GET")
    d = json.loads(d)
    assert code == 200 and d["model"] == "faux" and "image" in d["gen"]
    e = d["general_state"]
    assert e["state"] == "charge" and e["pid"] == p.child.pid() and e["pending"] == 0 and e["resumes"] == 0
    assert e["port"] == p.child.port


def test_set_aside_then_resume_without_llama_swap(factory):
    p, log = factory()
    pid0 = p.child.pid()
    assert p.general.set_aside(2 * GB) == 30 * GB            # its footprint, read before it stopped
    assert not distant.alive(pid0) and p.child.pid() is None
    assert p.gate.state == gate.DE_COTE and distant.address(p.c["general_json"]) is None
    assert p.general._de_cote and p.general.set_asides == 1
    code, _, d = call(p.port, "/health", method="GET")
    assert code == 200 and json.loads(d)["general_state"]["state"] == "de_cote" and json.loads(d)["general_state"]["pid"] is None
    assert [e["event"] for e in read(log) if e["event"] in ("demarrage", "arret")] == ["demarrage", "arret"]
    # a text route other than a generation does not wait long and says so
    code, en_tetes, _ = call(p.port, "/v1/models", method="GET")
    assert code == 503 and en_tetes["retry-after"] == "5"
    p.general.give_back()                                            # no generation needs the memory any more
    wait(lambda: p.gate.state == gate.LOADED, message="resume")
    pid1 = p.child.pid()
    assert pid1 and pid1 != pid0 and not p.general._de_cote
    assert call(p.port, "/v1/chat/completions", {"etiquette": "apres"})[0] == 200
    e = json.loads(call(p.port, "/health", method="GET")[2])["general_state"]
    assert e["state"] == "charge" and e["resumes"] == 1 and e["set_asides"] == 1


def test_requests_during_set_aside_served_afterwards_in_order(factory):
    p, log = factory()
    p.general.set_aside(GB)
    replies: dict[str, tuple] = {}

    def poster(name: str, headers: dict) -> None:
        replies[name] = call(p.port, "/v1/chat/completions", {"etiquette": name}, headers)

    gen_child = []
    for i, (name, headers) in enumerate([("fond", {"X-PLI-Priorite": "3"}), ("personne", {}), ("shyrka", {"X-Shyrka": "1"})]):
        t = threading.Thread(target=poster, args=(name, headers))
        t.start()
        gen_child.append(t)
        wait(lambda i=i: json.loads(call(p.port, "/health", method="GET")[2])["general_state"]["pending"] == i + 1)
    e = json.loads(call(p.port, "/health", method="GET")[2])["general_state"]
    assert [x["level"] for x in e["file"]] == [1, 2, 3] and e["file"][0]["origin"] == "Shyrka"
    assert not replies                                           # nothing refused, nothing answered yet
    p.general.give_back()
    for t in gen_child:
        t.join(30)
    assert {n: r[0] for n, r in replies.items()} == {"fond": 200, "personne": 200, "shyrka": 200}
    assert etiquettes(log) == ["shyrka", "personne", "fond"]  # level 1 first at the resume
    assert json.loads(replies["shyrka"][2])["etiquette"] == "shyrka"


def test_set_aside_waits_for_running_requests_to_end(factory):
    p, log = factory(child_extra={"requests_wait_s": 10})
    response: list = []
    t = threading.Thread(target=lambda: response.append(call(p.port, "/v1/chat/completions", {"etiquette": "longue", "lent": 1.0})))
    t.start()
    wait(lambda: etiquettes(log) == ["longue"])
    start = time.monotonic()
    assert p.general.set_aside(GB) >= GB
    assert time.monotonic() - start >= 0.5                        # it waited for the request
    t.join(5)
    assert response and response[0][0] == 200 and json.loads(response[0][2])["etiquette"] == "longue"   # not cut


def test_set_aside_refused_if_a_request_lasts_too_long(factory):
    p, log = factory(child_extra={"requests_wait_s": 0.4})
    pid0 = p.child.pid()
    response: list = []
    t = threading.Thread(target=lambda: response.append(call(p.port, "/v1/chat/completions", {"etiquette": "x", "lent": 1.5})))
    t.start()
    wait(lambda: etiquettes(log) == ["x"])
    assert p.general.set_aside(GB) == 0                      # refused, as a generation lacking memory was before
    assert p.child.pid() == pid0 and p.gate.state == gate.LOADED and not p.general._de_cote
    t.join(10)
    assert response[0][0] == 200
    assert call(p.port, "/v1/chat/completions", {"etiquette": "y"})[0] == 200


def test_resume_interrupted_by_a_new_set_aside(factory):
    p, log = factory(argv_extra=("--attente", "1.0"))
    p.general.set_aside(GB)
    p.general.give_back()
    wait(lambda: p.gate.state == gate.RESUME and p.child.pid() is not None)
    assert p.general.set_aside(GB) >= GB                     # the load that was starting is given up
    assert p.gate.state == gate.DE_COTE and p.child.pid() is None
    time.sleep(1.5)
    assert p.gate.state == gate.DE_COTE                          # nothing came back by itself
    p.general.give_back()
    wait(lambda: p.gate.state == gate.LOADED, message="resume")


def test_client_gone_during_stream_cuts_request(factory):
    p, log = factory()
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"etiquette": "parti", "stream": True, "chunks": 100, "pause": 0.1}),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    r.fp.readline()
    r.close()                      # the response holds the socket too
    c.close()
    wait(lambda: any(e["event"] == "coupure" for e in read(log)), 10, "child told of the departure")
    wait(lambda: json.loads(call(p.port, "/health", method="GET")[2])["general_state"]["running"] == 0)


def test_a_dying_child_is_restarted(factory):
    p, log = factory()
    pid0 = p.child.pid()
    os.kill(pid0, signal.SIGKILL)
    wait(lambda: p.child.pid() not in (None, pid0) and p.gate.state == gate.LOADED, message="restart")
    assert call(p.port, "/v1/chat/completions", {"etiquette": "relance"})[0] == 200
    assert len([e for e in read(log) if e["event"] == "demarrage"]) == 2


def test_a_child_that_fails_to_start_stops_the_parent(factory):
    p, log = factory(argv_extra=("--sortie", "3"), child_extra={"max_failures": 2}, start=False)
    p.start()
    wait(lambda: p.code == 1, 15, "parent stops after the failed starts")
    assert p.child.failures == 2 and not p.gate.load_once


def test_health_503_during_first_loading(factory):
    p, log = factory(argv_extra=("--attente", "1.5"), start=False)
    p.start()
    code, _, d = call(p.port, "/health", method="GET")
    assert code == 503 and json.loads(d)["general_state"]["state"] == "demarrage"
    wait(lambda: p.gate.state == gate.LOADED)
    assert call(p.port, "/health", method="GET")[0] == 200


def test_a_generation_sets_general_aside_then_gives_it_back(factory):
    """The supervisor's own decision, with the real generation child (gen/child_sim.py): no llama-swap anywhere."""

    held: list[parent.Parent] = []

    def available() -> int:
        return 40 * GB if held and held[0].gate.state == gate.DE_COTE else 4 * GB

    p, log = factory(available_memory=available)
    held.append(p)
    code, _, d = call(p.port, "/v1/images/generations", {"prompt": "x"}, delay=60)
    assert code == 200 and json.loads(d)["data"][0]["b64_json"]
    assert p.gate.state == gate.DE_COTE and p.sup.set_asides == 1 and p.general.set_asides == 1
    assert json.loads(call(p.port, "/health", method="GET")[2])["general_state"]["state"] == "de_cote"
    p.sup.stop()                                               # the image child goes: nothing needs the memory
    wait(lambda: p.gate.state == gate.LOADED, message="the general model comes back")
    assert call(p.port, "/v1/chat/completions", {"etiquette": "apres-image"})[0] == 200


def test_api_keys_kept_by_parent(factory):
    from pli.server import authentication

    auth = authentication.configure(argparse.Namespace(api_key=["secret"], api_key_file=None, metrics_open=False,
                                                       host="127.0.0.1"))
    p, log = factory(auth=auth)
    assert call(p.port, "/v1/chat/completions", {"etiquette": "sans"})[0] == 401
    assert call(p.port, "/v1/images/generations", {"prompt": "x"})[0] == 401
    assert call(p.port, "/v1/chat/completions", {"etiquette": "avec"}, {"Authorization": "Bearer secret"})[0] == 200
    assert [e["key"] for e in read(log) if e["event"] == "requete"] == ["Bearer secret"]    # forwarded
    assert call(p.port, "/health", method="GET")[0] == 200


# the command ------------------------------------------------------------------------------------------------------


def test_child_argv_command():
    a = parent.child_argv(["serve", "/m", "--port", "9000", "--supervise", "--host", "0.0.0.0", "--name", "x"], 10000)
    assert a[1:3] == ["-m", "pli"] and "--supervise" not in a
    assert a[-4:] == ["--host", "127.0.0.1", "--port", "10000"] and a[3:5] == ["serve", "/m"]


def test_supervised_option_and_without_it_nothing_changes():
    from pli import cli

    assert cli.build_parser().parse_args(["serve", "/m", "--supervise"]).supervise is True
    assert cli.build_parser().parse_args(["serve", "/m"]).supervise is False
    r = subprocess.run([sys.executable, "-c", "import sys, pli.cli, pli.gen.service; "
                        "sys.exit(any(m in sys.modules for m in ('pli.gen.parent', 'pli.gen.child', 'pli.gen.gate')))"],
                       env=os.environ, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_supervised_asks_for_configuration(monkeypatch, tmp_path):
    a = argparse.Namespace(port=8080, host="127.0.0.1", serve_argv=["serve", "/m", "--supervise"])
    monkeypatch.delenv("PLI_GEN", raising=False)
    with pytest.raises(ValueError, match="PLI_GEN"):
        parent.run(a)
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"families": {}}))
    monkeypatch.setenv("PLI_GEN", "1")
    monkeypatch.setenv("PLI_GEN_CONFIG", str(path))
    with pytest.raises(ValueError, match="service"):
        parent.run(a)


def test_child_never_becomes_parent(monkeypatch):
    from pli import cli

    env = parent.child_env({"PLI_RESEAU_SUPERVISE": "1", "PLI_X": "y", "PATH": "/bin"})
    assert "PLI_RESEAU_SUPERVISE" not in env and env["PLI_X"] == "y" and env["GEN_PARENT_PID"] == str(os.getpid())
    appels = []
    monkeypatch.setattr(parent, "run", lambda args: appels.append(args) or 0)
    args = cli.build_parser().parse_args(["serve", "/m", "--supervise"])
    monkeypatch.delenv("GEN_PARENT_PID", raising=False)
    assert cli.cmd_serve(args) == 0 and len(appels) == 1                 # the parent
    monkeypatch.setenv("GEN_PARENT_PID", "1")
    with pytest.raises(Exception):                                       # the child: goes on to load the model (none here)
        cli.cmd_serve(cli.build_parser().parse_args(["serve", "/nulle/part", "--supervise"]))
    assert len(appels) == 1


def test_connection_kept_open_for_known_length_responses(factory):
    p, log = factory()
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=10)
    for name in ("un", "deux", "trois"):
        c.request("POST", "/v1/chat/completions", body=json.dumps({"etiquette": name}), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200 and json.loads(r.read())["etiquette"] == name
    c.close()
    assert etiquettes(log) == ["un", "deux", "trois"]


def _test_child(tmp_path, port, argv):
    c = {"child": {"port": port, "stop_s": 1.0, "ready_wait_s": 1.0, "interval_s": 0.05,
                    "failure_pause_s": 0.05, "max_failures": 3},
         "general_json": str(tmp_path / "general.json")}
    return child.Child(c, argv, gate.Gate(gate.RESUME), env=dict(os.environ))


def test_port_already_taken_general_not_launched(tmp_path):
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    try:
        e = _test_child(tmp_path, busy.getsockname()[1], [sys.executable, "-c", "import time; time.sleep(30)"])
        e._launch()
        assert e.proc is None and e.pid() is None
        assert e._wait_ready(None, e._epoch) is False
    finally:
        busy.close()


def test_a_reused_pid_is_not_killed(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        distant.write_json(str(tmp_path / "general.json"), {"url": "http://127.0.0.1:1", "pid": other.pid})
        e = _test_child(tmp_path, free_port(), [])
        e.clean_orphan()
        assert other.poll() is None
        assert not (tmp_path / "general.json").exists()
    finally:
        other.kill()
        other.wait()


def test_orphan_child_found_and_stopped(tmp_path):
    port = free_port()
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "pli", "--port", str(port)])
    try:
        distant.write_json(str(tmp_path / "general.json"), {"url": f"http://127.0.0.1:{port}", "pid": orphan.pid})
        e = _test_child(tmp_path, port, [])
        e.clean_orphan()
        assert orphan.wait(timeout=5) is not None
    finally:
        orphan.kill()
        orphan.wait()


# 5.8 review fixes ------------------------------------------------------------------------------------------------


def test_post_never_replayed_if_child_dies_after_send(factory):
    p, log = factory()
    code, _, body = call(p.port, "/v1/chat/completions", {"etiquette": "une-seule-fois", "mourir": True})
    assert code == 502
    error = json.loads(body)["error"]
    assert error["type"] == "server_error" and error["message"]
    time.sleep(0.5)
    assert etiquettes(log).count("une-seule-fois") == 1       # the new child never saw it
    wait(lambda: p.gate.state == gate.LOADED, message="child back")
    assert call(p.port, "/v1/chat/completions", {"etiquette": "apres"})[0] == 200


def test_get_replayed_if_child_dies_before_first_byte(factory):
    p, log = factory(child_extra={"get_wait_s": 15})
    code, _, _ = call(p.port, "/v1/mourir-une-fois", method="GET")
    assert code == 200
    assert len([e for e in read(log) if e["event"] == "demarrage"]) == 2


def test_stuck_child_idle_timeout_releases_ticket(factory):
    p, log = factory(inactivity_s=1.0)
    start = time.monotonic()
    code, _, body = call(p.port, "/v1/chat/completions", {"etiquette": "bloque", "lent": 30}, delay=15)
    assert code == 504 and json.loads(body)["error"]["type"] == "server_error"
    assert time.monotonic() - start < 8
    wait(lambda: json.loads(call(p.port, "/health", method="GET")[2])["general_state"]["running"] == 0,
             message="ticket given back")
    assert p.gate.close(gate.DE_COTE, 2.0)                     # closing the gate works again
    p.gate.open_gate()


def test_silent_stream_is_cut_but_live_stream_continues(factory):
    p, _ = factory(inactivity_s=1.0)
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=15)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"etiquette": "vivant", "stream": True, "chunks": 20,
                                                                "pause": 0.3}), headers={"Content-Type": "application/json"})
    assert c.getresponse().read().endswith(b"data: [DONE]\n\n")    # 6 s in all, never silent for 1 s
    c.close()
    c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=15)
    c.request("POST", "/v1/chat/completions", body=json.dumps({"etiquette": "muet", "stream": True, "chunks": 3,
                                                                "pause": 5}), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    r = c.getresponse().read()
    assert time.monotonic() - start < 4 and not r.endswith(b"data: [DONE]\n\n")
    c.close()


def test_client_closing_its_write_side_still_gets_response(factory, monkeypatch):
    monkeypatch.setenv("PLI_HALF_CLOSE_KEEPS", "1")         # PLI 7.6: the 5.8 rule, now behind this setting
    p, log = factory()
    body = json.dumps({"etiquette": "demi", "lent": 1.0}).encode()
    s = socket.create_connection(("127.0.0.1", p.port), timeout=15)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
    s.shutdown(socket.SHUT_WR)
    received = b""
    while (m := s.recv(65536)):
        received += m
    s.close()
    assert received.startswith(b"HTTP/1.1 200") and b'"etiquette": "demi"' in received


def test_client_gone_is_not_end_of_read(monkeypatch):
    monkeypatch.setenv("PLI_HALF_CLOSE_KEEPS", "1")
    a, b = socket.socketpair()
    h = argparse.Namespace(connection=a)
    b.shutdown(socket.SHUT_WR)
    assert parent._client_gone(h) is False
    b.close()
    a.close()


def test_supervised_mode_idle_timeout_option():
    from pli import cli

    assert cli.build_parser().parse_args(["serve", "/m", "--supervise"]).supervise_idle_timeout == 1800.0
    assert cli.build_parser().parse_args(["serve", "/m", "--supervise-idle-timeout", "42"]).supervise_idle_timeout == 42.0
    for forme in (["--supervise-idle-timeout", "42"], ["--supervise-idle-timeout=42"]):
        a = parent.child_argv(["serve", "/m", "--supervise", *forme, "--name", "x"], 10000)
        assert not any("idle-timeout" in x or x == "42" for x in a) and "--name" in a


def test_supervised_without_serve_argv_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("PLI_GEN", "1")
    a = argparse.Namespace(port=8080, host="127.0.0.1")
    with pytest.raises(ValueError, match="serve_argv"):
        parent.run(a)


def test_gate_cancelled_tickets_removed_from_heap():
    po = gate.Gate(gate.DE_COTE)
    assert po.enter(2, 0.1) is None
    assert po.enter(2, gone=lambda: True) is None
    assert po._file == []


# PLI 5.8: return of the general model after a generation, and a video that waits for the set-aside ----------------

SRC = str(Path(__file__).resolve().parent.parent / "src")


def _voice(delay: float) -> dict:
    return {"audio": {"argv": ["{python}", "-m", "pli.gen.child_audio", "--port", "{port}", "--simuler"],
                      "port": free_port(), "memory_gb": 8, "unload_delay_s": delay, "sante_delai_s": 20}}


def _available_if_aside(held: list):
    return lambda: 40 * GB if held and held[0].gate.state == gate.DE_COTE else 4 * GB


def _speak(p, delay: float = 60.0) -> int:
    return call(p.port, "/v1/audio/speech", {"input": "bonjour"}, delay=delay)[0]


def test_voice_finished_and_text_waiting_general_returns_without_waiting_for_delay(factory, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    held: list = []
    p, log = factory(families=_voice(600), available_memory=_available_if_aside(held))
    held.append(p)
    assert _speak(p) == 200
    assert p.gate.state == gate.DE_COTE and p.sup.child_state("audio")["alive"]    # the voice child stays (delay 600 s)
    response: list = []
    t = threading.Thread(target=lambda: response.append(call(p.port, "/v1/chat/completions", {"etiquette": "texte"})[0]))
    start = time.monotonic()
    t.start()
    t.join(30)
    assert response == [200], "the text request waited for the voice child's delay"
    assert time.monotonic() - start < 20 and p.gate.state == gate.LOADED
    assert not p.sup.child_state("audio")["alive"]


def test_voice_finished_without_text_general_returns_at_end_of_delay(factory, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    held: list = []
    p, log = factory(families=_voice(3), available_memory=_available_if_aside(held))
    held.append(p)
    assert _speak(p) == 200
    end_voice = time.monotonic()
    time.sleep(1.0)
    assert p.gate.state == gate.DE_COTE and p.sup.child_state("audio")["alive"]    # the normal delay applies
    wait(lambda: p.gate.state == gate.LOADED, delay=20, message="the general model returns at the end of the delay")
    assert time.monotonic() - end_voice >= 2.5 and not p.sup.child_state("audio")["alive"]


def test_text_arriving_during_delay_brings_general_back(factory, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    held: list = []
    p, log = factory(families=_voice(600), available_memory=_available_if_aside(held))
    held.append(p)
    assert _speak(p) == 200
    time.sleep(2.5)                                   # well inside the delay, nothing waits: the general stays aside
    assert p.gate.state == gate.DE_COTE
    assert call(p.port, "/v1/chat/completions", {"etiquette": "tard"})[0] == 200
    assert p.gate.state == gate.LOADED


def test_level_1_text_goes_before_next_generation(factory, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    held: list = []
    p, log = factory(families=_voice(600), available_memory=_available_if_aside(held))
    held.append(p)
    assert _speak(p) == 200                           # general aside, the voice child idle and alive
    fins: dict[str, float] = {}

    def text() -> None:
        call(p.port, "/v1/chat/completions", {"etiquette": "shyrka"}, headers={"X-PLI-Priorite": "1"})
        fins["text"] = time.monotonic()

    def voice() -> None:
        _speak(p)
        fins["voice"] = time.monotonic()

    t1 = threading.Thread(target=text)
    t1.start()
    wait(lambda: p.gate.snapshot()["pending"] == 1 or "text" in fins, delay=5, message="text waiting")
    t2 = threading.Thread(target=voice)                 # the next generation, behind the level 1 text
    t2.start()
    t1.join(60)
    t2.join(60)
    assert "text" in fins and "voice" in fins
    assert fins["text"] < fins["voice"], "the generation went before the level 1 text"
    assert p.sup.set_asides == 2 and p.gate.state == gate.DE_COTE   # it asked for the room again, after the text


def _video(without_streaming: bool) -> dict:
    argv = ["{python}", "-m", "pli.gen.child_video", "--port", "{port}", "--simuler", "--sorties", "{sorties}"]
    if without_streaming:
        argv += ["--ssd-streaming", "non"]
    return {"video": {"argv": argv, "port": free_port(), "memory_gb": 8, "sante_delai_s": 20}}


@pytest.mark.parametrize("always_available", [False, True])
def test_video_without_streaming_waits_for_set_aside_instead_of_being_refused(factory, monkeypatch, tmp_path,
                                                                           always_available):
    monkeypatch.setenv("PYTHONPATH", SRC)
    fam = _video(True)
    fam["video"]["argv"] = [a.replace("{sorties}", str(tmp_path / "sorties")) for a in fam["video"]["argv"]]
    held: list = []
    available = (lambda: 40 * GB) if always_available else _available_if_aside(held)
    p, log = factory(families=fam, available_memory=available)
    held.append(p)
    code, _, d = call(p.port, "/v1/videos", {"prompt": "x"}, delay=60)
    assert code == 202, d                             # before: 503 general_charge, the header set before the set-aside
    assert p.gate.state == gate.DE_COTE and p.sup.set_asides == 1


def test_video_in_progress_tracking_answers_fast_and_general_waits_for_end(factory, monkeypatch, tmp_path):
    """A level 1 text waits during an admitted video: the follow-up GETs answer at once (no yield to texts), the
    general model is not brought back before the video ends, then the level 1 text is served first."""
    monkeypatch.setenv("PYTHONPATH", SRC)
    monkeypatch.setenv("FAUX_H3_PAS_S", "0.6")           # about 8 s of job
    fam = _video(True)
    fam["video"]["argv"] = [a.replace("{sorties}", str(tmp_path / "sorties")) for a in fam["video"]["argv"]]
    held: list = []
    p, log = factory(families=fam, available_memory=_available_if_aside(held))
    held.append(p)
    code, _, d = call(p.port, "/v1/videos", {"prompt": "x"}, delay=60)
    assert code == 202, d
    id_ = json.loads(d)["id"]
    assert p.gate.state == gate.DE_COTE
    end: dict[str, float] = {}
    retour: list[float] = []

    def text() -> None:
        call(p.port, "/v1/chat/completions", {"etiquette": "shyrka"}, headers={"X-PLI-Priorite": "1"}, delay=120)
        end["text"] = time.monotonic()

    t = threading.Thread(target=text)
    t.start()
    wait(lambda: p.gate.snapshot()["pending"] == 1, delay=5, message="level 1 text waiting")
    lents, state = [], ""
    while state not in ("completed", "failed"):
        start = time.monotonic()
        c, _, body = call(p.port, f"/v1/videos/{id_}", method="GET", delay=30)
        lents.append(time.monotonic() - start)
        assert c == 200, body
        state = json.loads(body)["status"]
        if state not in ("completed", "failed") and p.gate.state == gate.LOADED:
            retour.append(time.monotonic())               # the general model came back during the video
        time.sleep(0.3)
    end["video"] = time.monotonic()
    assert state == "completed"
    assert max(lents) < 1.0, f"a follow-up GET waited {max(lents):.1f} s"
    assert not retour, "the general model came back before the end of the video"
    t.join(60)
    assert "text" in end and end["text"] >= end["video"] - 0.5
    assert p.gate.state == gate.LOADED


def test_parent_answers_web_page_outside_gate_and_gives_its_address_to_child(factory):
    """PLI 6 (--web with --supervise): the child's page asks the parent for the state of the general model."""

    p, log = factory(start=False)
    assert p.child.env["GEN_PARENT_URL"] == p.url and "PLI_RESEAU_SUPERVISE" not in p.child.env
    code, _, body = call(p.port, "/ui/api/supervise", method="GET")        # the gate is closed (first load): still answered
    d = json.loads(body)["general_state"]
    assert code == 200 and d["state"] == "demarrage" and d["pending"] == 0 and d["set_asides"] == 0


# ------------------------------------------------------------------------------- PLI 6: first launch asked by the parent
class _Terminal:
    """A stdin/stdout that says it is a terminal and keeps what is written to it."""

    def __init__(self, tty: bool = True):
        self.tty, self.text = tty, []

    def isatty(self) -> bool:
        return self.tty

    def write(self, s: str) -> int:
        self.text.append(s)
        return len(s)

    def flush(self) -> None:
        pass

    def readline(self) -> str:
        return ""

    def content(self) -> str:
        return "".join(self.text)


@pytest.fixture
def terminal(monkeypatch, tmp_path):
    """``lancer_parent(argv, reponses, tty=True)``: ``pli`` run as the parent (parent.run replaced by a recorder that
    starts a Parent with the fake child), then as the child (GEN_PARENT_PID, the same terminal flags, a password prompt
    that fails the test). Returns the scenario."""

    import getpass

    from pli import cli

    for v in ("GEN_PARENT_PID", "PLI_API_KEY", "PLI_API_KEY", "PLI_RESEAU_API_KEY", "PLI_RESEAU_API_KEY_FILE",
              "PLI_RESEAU_WEB", "PLI_RESEAU_SUPERVISE", "PLI_CONFIG"):
        monkeypatch.delenv(v, raising=False)

    def launch(argv, replies=(), tty=True, env=None):
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
        output = _Terminal(tty)
        monkeypatch.setattr(sys, "stdin", _Terminal(tty))
        monkeypatch.setattr(sys, "stdout", output)
        suite = iter(replies)
        questions: list[str] = []
        monkeypatch.setattr(getpass, "getpass", lambda q="": questions.append(q) or next(suite))
        vus: dict = {}

        def fake_run(args):
            vus["args"] = args
            vus["fichier_au_demarrage"] = None
            vus["questions_avant"] = list(questions)
            return 0

        monkeypatch.setattr(parent, "run", fake_run)
        assert cli.main(list(argv)) == 0
        args = vus["args"]
        assert args.serve_argv is not None
        # the child: what the parent gives it, run from the same terminal flags but with GEN_PARENT_PID
        child_argv = parent.child_argv(list(args.serve_argv), 18080)[3:]
        monkeypatch.setenv("GEN_PARENT_PID", str(os.getpid()))
        output_child = _Terminal(tty)
        monkeypatch.setattr(sys, "stdout", output_child)
        monkeypatch.setattr(getpass, "getpass", lambda q="": pytest.fail("the child asked a password"))
        monkeypatch.setattr(cli, "cmd_serve", lambda a: 0)
        cfg_before = Path(args.settings_file).read_bytes() if args.settings_file else None
        assert cli.main(child_argv) == 0
        monkeypatch.delenv("GEN_PARENT_PID")
        cfg_after = Path(args.settings_file).read_bytes() if args.settings_file else None
        return SimpleNamespace(parent=output.content(), child=output_child.content(), questions=questions,
                               args=args, serve_argv=args.serve_argv, child_argv=child_argv,
                               file_changed_by_the_child=cfg_before != cfg_after)

    return launch


from types import SimpleNamespace  # noqa: E402


def _silent(text: str) -> bool:
    """The child says nothing about the password or the key (it may still announce the settings file it reads)."""

    return not any(m in text for m in ("web page", "assword", "API key"))


def _cfg(tmp_path) -> Path:
    return tmp_path / "cfg" / "pli.toml"


def test_parent_at_terminal_asks_secret_and_writes_hash_child_does_not_ask_again(terminal, tmp_path):
    from pli.webui import file, token

    cfg = _cfg(tmp_path)
    r = terminal(["serve", "M", "--supervise", "--web", "--config", str(cfg)], ["un-mot-de-passe-12", "un-mot-de-passe-12"])
    assert len(r.questions) == 2                                         # asked twice, by the parent only
    state_file = file.load(cfg)
    assert token.check_hash("un-mot-de-passe-12", state_file["ui"]["token_hash"])        # same [ui] token_hash
    assert "un-mot-de-passe-12" not in cfg.read_text() and "un-mot-de-passe-12" not in r.parent + r.child
    assert (cfg.parent / "pli-backups").exists() is False                # first write: no earlier file to back up
    assert not r.file_changed_by_the_child and _silent(r.child)
    assert "--supervise" not in r.child_argv and "--web" not in r.child_argv and str(cfg) in r.child_argv  # PLI 6: page in the parent
    assert oct(cfg.stat().st_mode & 0o777) == "0o600"


def test_hash_written_before_child_starts_and_file_is_saved(terminal, tmp_path, factory, monkeypatch):
    from pli.webui import file

    cfg = _cfg(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text("[modele]\ntop_k = 5\n")                              # an existing file: backed up before the write
    r = terminal(["serve", "M", "--supervise", "--web", "--config", str(cfg)], ["un-mot-de-passe-12", "un-mot-de-passe-12"])
    assert "token_hash" in file.load(cfg)["ui"] and len(list((cfg.parent / "pli-backups").iterdir())) >= 1
    # the fake child starts only now: the file it reads already holds the hash
    p, log = factory(start=False)
    read_from = {}
    origin = child.Child.start
    monkeypatch.setattr(child.Child, "start", lambda self: read_from.setdefault("before", cfg.read_text()) and origin(self))
    p.start()
    wait(lambda: p.gate.state == gate.LOADED, message="fake child")
    assert "token_hash" in read_from["before"]


def test_parent_without_terminal_current_behavior_web_assistant_asks_secret(terminal, tmp_path):
    from pli.webui import file

    cfg = _cfg(tmp_path)
    r = terminal(["serve", "M", "--supervise", "--web", "--config", str(cfg)], tty=False)
    state_file = file.load(cfg)
    assert "token_hash" not in state_file["ui"] and r.questions == []
    key = state_file["keys"]["reseau.api_key"][0]
    assert key not in r.parent and key not in r.child and "Connection tab" in r.parent       # file only, never printed


def test_empty_secret_reported_parent_asks_only_once(terminal, tmp_path):
    from pli.webui import file

    cfg = _cfg(tmp_path)
    r = terminal(["serve", "M", "--supervise", "--web", "--config", str(cfg)], [""])
    assert len(r.questions) == 1 and "token_hash" not in file.load(cfg)["ui"]
    assert file.load(cfg)["keys"]["reseau.api_key"][0] in r.parent                 # the key is still shown
    assert _silent(r.child)                                                               # the child asks nothing


def test_api_key_shown_only_once_by_parent(terminal, tmp_path):
    from pli.webui import file

    cfg = _cfg(tmp_path)
    r = terminal(["serve", "M", "--supervise", "--web", "--config", str(cfg)], ["un-mot-de-passe-12", "un-mot-de-passe-12"])
    key = file.load(cfg)["keys"]["reseau.api_key"][0]
    assert r.parent.count(key) == 1 and key not in r.child and _silent(r.child)
    assert "un-mot-de-passe-12" not in r.parent


def test_web_and_supervised_from_settings_file_parent_asks_too(terminal, tmp_path):
    from pli.webui import file

    cfg = _cfg(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text("[reseau]\nweb = true\nsupervise = true\n")
    r = terminal(["serve", "M", "--config", str(cfg)], ["un-mot-de-passe-12", "un-mot-de-passe-12"])
    assert "token_hash" in file.load(cfg)["ui"] and len(r.questions) == 2 and _silent(r.child)
    assert r.args.supervise is True and r.args.web is True


def test_without_supervised_nothing_changes_web_from_a_variable_asks_no_question(tmp_path):
    cfg = _cfg(tmp_path)
    from pli import webui

    cfg.parent.mkdir()
    cfg.write_text("[reseau]\nweb = true\n")                              # --web from the file, no --supervise: as before
    before = cfg.read_text()
    webui.prepare_launch(["serve", "M", "--config", str(cfg)], {}, interactive=True,
                             demander=lambda q: pytest.fail("asked"), output=lambda *a, **k: pytest.fail("printed"))
    assert cfg.read_text() == before


def test_end_of_stream_counts_as_disconnect_by_default(monkeypatch):
    monkeypatch.delenv("PLI_HALF_CLOSE_KEEPS", raising=False)
    a, b = socket.socketpair()
    h = argparse.Namespace(connection=a)
    b.close()
    assert parent._client_gone(h) is True
    a.close()


def test_closing_client_cancels_request(factory, monkeypatch):
    # Hermes interrupted: it closes the connection of a non-streaming call; the child stops instead of answering
    monkeypatch.delenv("PLI_HALF_CLOSE_KEEPS", raising=False)
    p, log = factory()
    body = json.dumps({"etiquette": "coupee", "lent": 3.0}).encode()
    s = socket.create_connection(("127.0.0.1", p.port), timeout=15)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    time.sleep(0.5)
    s.close()
    start = time.monotonic()
    wait(lambda: p.gate.snapshot()["running"] == 0, delay=10, message="request released")
    assert time.monotonic() - start < 2.5                    # well before the 3 s the child would have taken
