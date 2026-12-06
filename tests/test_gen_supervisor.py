"""Supervisor of generation child processes (PLI 5, step 1): simulated children, no model."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

import pli
from pli.gen.config import families_from
from pli.gen.supervisor import (GB, MB, Family, Supervisor, analyser_swapusage, analyser_vm_stat)

SRC = str(Path(pli.__file__).resolve().parent.parent)
SAIN = lambda: 64 * GB          # noqa: E731 - comfortable available memory
JSON = {"Content-Type": "application/json"}

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     4494.
Pages active:                                1585511.
Pages inactive:                              1582398.
Pages speculative:                              1080.
Pages throttled:                                   0.
Pages wired down:                             538175.
Pages purgeable:                                  90.
"Translation faults":                     4194906116.
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def family(name="audio", *options, **kw) -> Family:
    port = free_port()
    argv = [sys.executable, "-m", "pli.gen.child_sim", "--port", "{port}", *map(str, options)]
    return Family(name=name, argv=argv, port=port, health_delay_s=20, **kw)


@pytest.fixture
def factory():
    done_items: list[Supervisor] = []

    def make(families, **kw):
        kw.setdefault("available_memory", SAIN)
        kw.setdefault("swap_bytes", lambda: 0)
        kw.setdefault("reserve_bytes", 0)
        kw.setdefault("delay_kill_s", 3.0)
        kw.setdefault("env", {"PYTHONPATH": SRC})
        sup = Supervisor({f.name: f for f in families}, **kw)
        done_items.append(sup)
        return sup

    yield make
    for sup in done_items:
        sup.stop()


def call(sup, name, path):
    return sup.relay(name, "POST", path, JSON, b"{}")


def wait(condition, delay=10.0):
    end = time.monotonic() + delay
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_child_starts_on_first_call_only(factory):
    sup = factory([family("audio")])
    assert not sup.child_state("audio")["alive"]
    code, en_tetes, body = call(sup, "audio", "/v1/audio/transcriptions")
    assert code == 200 and json.loads(body) == {"text": "simulated text"}
    assert sup.child_state("audio")["alive"]
    code, en_tetes, body = call(sup, "audio", "/v1/audio/speech")
    assert code == 200 and en_tetes["Content-Type"] == "audio/wav" and body.startswith(b"RIFF")


def test_unknown_family(factory):
    sup = factory([family("audio")])
    assert call(sup, "video", "/v1/videos")[0] == 404


def test_unloads_after_timeout(factory):
    sup = factory([family("audio", unload_delay_s=0.4)], interval_s=0.05)
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200
    proc = sup._states["audio"].gen_child.proc
    assert sup.child_state("audio")["alive"]
    assert wait(lambda: proc.poll() is not None)
    assert not sup.child_state("audio")["alive"]
    # a following request restarts the child
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200
    assert sup.child_state("audio")["pid"] != proc.pid


def test_refusal_503_when_memory_is_missing_without_launching(factory):
    fam = family("image", memory_bytes=10 * GB)
    sup = factory([fam], available_memory=lambda: 12 * GB, reserve_bytes=6 * GB)
    code, _, body = call(sup, "image", "/v1/images/generations")
    error = json.loads(body)["error"]
    assert code == 503 and error["type"] == "memoire"
    assert error["available_bytes"] == 12 * GB and error["required_bytes"] == 16 * GB
    assert sup._states["image"].gen_child is None                   # no process started
    with socket.socket() as s:                                  # and nothing is listening on the port
        assert s.connect_ex(("127.0.0.1", fam.port)) != 0


def test_sufficient_memory_allows_launch(factory):
    sup = factory([family("image", memory_bytes=10 * GB)], available_memory=lambda: 16 * GB,
                   reserve_bytes=6 * GB)
    assert call(sup, "image", "/v1/images/generations")[0] == 200


def _available_per_audio(state):
    def available():
        sup = state.get("sup")
        f = sup._states["audio"].gen_child if sup is not None else None
        return 10 * GB if f is not None and f.proc.poll() is None else 30 * GB
    return available


def test_an_idle_family_is_stopped_to_make_room(factory):
    state = {}
    sup = factory([family("audio", memory_bytes=4 * GB), family("image", memory_bytes=20 * GB)],
                   available_memory=_available_per_audio(state), reserve_bytes=4 * GB)
    state["sup"] = sup
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200
    proc = sup._states["audio"].gen_child.proc
    code, _, body = call(sup, "image", "/v1/images/generations")
    assert code == 200, body
    assert sup._states["audio"].gen_child is None and wait(lambda: proc.poll() is not None)


def test_a_busy_family_is_not_stopped(factory):
    state = {}
    sup = factory([family("audio", memory_bytes=4 * GB), family("image", memory_bytes=20 * GB)],
                   available_memory=_available_per_audio(state), reserve_bytes=4 * GB)
    state["sup"] = sup
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200
    sup._states["audio"].running = 1                            # a voice request in progress
    code, _, body = call(sup, "image", "/v1/images/generations")
    assert code == 503 and json.loads(body)["error"]["type"] == "memoire"
    assert sup._states["audio"].gen_child is not None and sup._states["audio"].gen_child.proc.poll() is None
    sup._states["audio"].running = 0


def test_child_crash_502_then_restart(factory):
    sup = factory([family("audio", "--planter-apres", 1)])
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200
    sup._states["audio"].gen_child.proc.wait(10)                      # the child killed itself after its first response
    code, _, body = call(sup, "audio", "/v1/audio/transcriptions")
    error = json.loads(body)["error"]
    assert code == 502 and error["message"] == "child process stopped" and error["code_sortie"] == 3
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200       # restarted


def test_preemption_between_steps_by_flag(factory):
    sup = factory([family("image", "--etapes", 3, "--duree-etape", 0.05)])
    sup.general_start()
    assert os.path.exists(sup.flag)
    result = []
    worker = threading.Thread(target=lambda: result.append(call(sup, "image", "/v1/images/generations")))
    worker.start()
    time.sleep(1.0)
    assert result == []                                      # as long as the flag exists, no response
    sup.general_end()
    assert not os.path.exists(sup.flag)
    worker.join(10)
    code, _, body = result[0]
    assert code == 200 and json.loads(body)["simulated"]["waits"] > 0


def test_flag_holds_while_a_general_request_lasts(factory):
    sup = factory([family("image")])
    sup.general_start()
    sup.general_start()
    sup.general_end()
    assert os.path.exists(sup.flag)
    sup.general_end()
    assert not os.path.exists(sup.flag)
    sup.general_end()                                          # an extra end does not break anything
    assert not os.path.exists(sup.flag)


def test_swap_rise_stops_image_child(factory):
    swap = [0]
    sup = factory([family("image", "--etapes", 100, "--duree-etape", 0.1)], swap_bytes=lambda: swap[0],
                   interval_s=0.05, swap_threshold_bytes=100 * MB)
    result = []
    worker = threading.Thread(target=lambda: result.append(call(sup, "image", "/v1/images/generations")))
    start = time.monotonic()
    worker.start()
    assert wait(lambda: sup.child_state("image")["running"] == 1)
    proc = sup._states["image"].gen_child.proc
    swap[0] = 500 * MB
    worker.join(8)
    code, _, body = result[0]
    error = json.loads(body)["error"]
    assert code == 502 and error["type"] == "echange" and "swap" in error["message"]
    assert time.monotonic() - start < 8 and proc.poll() is not None
    assert not sup.child_state("image")["alive"]


def test_swap_rise_also_stops_audio_child(factory):
    swap = [0]
    sup = factory([family("audio", "--etapes", 100, "--duree-etape", 0.1)], swap_bytes=lambda: swap[0],
                   interval_s=0.05, swap_threshold_bytes=100 * MB)
    result = []
    worker = threading.Thread(target=lambda: result.append(call(sup, "audio", "/v1/images/generations")))
    worker.start()
    assert wait(lambda: sup.child_state("audio")["running"] == 1)
    swap[0] = 500 * MB
    worker.join(8)
    code, _, body = result[0]
    assert code == 502 and json.loads(body)["error"]["type"] == "echange"
    assert not sup.child_state("audio")["alive"]


def test_swap_with_available_memory_does_not_kill(factory):
    swap, available = [0], [30 * GB]
    sup = factory([family("audio", "--etapes", 40, "--duree-etape", 0.05)], swap_bytes=lambda: swap[0],
                   available_memory=lambda: available[0], interval_s=0.05, swap_threshold_bytes=100 * MB,
                   swap_available_min_bytes=4 * GB)
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("r", call(sup, "audio", "/v1/images/generations")))
    t.start()
    assert wait(lambda: sup._states["audio"].running == 1)
    swap[0] = 5 * GB                                   # load spike, memory still available
    t.join(20)
    assert res["r"][0] == 200


def test_swap_and_low_memory_kills(factory):
    swap, available = [0], [30 * GB]
    sup = factory([family("audio", "--etapes", 100, "--duree-etape", 0.1)], swap_bytes=lambda: swap[0],
                   available_memory=lambda: available[0], interval_s=0.05, swap_threshold_bytes=100 * MB,
                   swap_available_min_bytes=4 * GB)
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("r", call(sup, "audio", "/v1/images/generations")))
    t.start()
    assert wait(lambda: sup._states["audio"].running == 1)
    swap[0], available[0] = 5 * GB, 2 * GB
    t.join(20)
    assert res["r"][0] == 502 and json.loads(res["r"][2])["error"]["type"] == "echange"


def test_watch_swap_false_lets_child_live(factory):
    swap = [0]
    sup = factory([family("audio", "--etapes", 20, "--duree-etape", 0.05, watch_swap=False)],
                   swap_bytes=lambda: swap[0], swap_threshold_bytes=MB)
    result = []
    worker = threading.Thread(target=lambda: result.append(call(sup, "audio", "/v1/images/generations")))
    worker.start()
    assert wait(lambda: sup.child_state("audio")["running"] == 1)
    swap[0] = 10 * GB
    sup.sweep()
    worker.join(10)
    assert result[0][0] == 200


def test_reserve_specific_to_family(factory):
    # 10 Go available: the global reserve of 6 Go refuses (8 + 6 = 14), the family's 1 Go reserve accepts (8 + 1 = 9)
    sup = factory([family("audio", memory_bytes=8 * GB)], available_memory=lambda: 10 * GB, reserve_bytes=6 * GB)
    code, _, body = call(sup, "audio", "/v1/audio/transcriptions")
    assert code == 503 and json.loads(body)["error"]["type"] == "memoire"
    sup = factory([family("audio", memory_bytes=8 * GB, reserve_bytes=1 * GB)],
                   available_memory=lambda: 10 * GB, reserve_bytes=6 * GB)
    assert call(sup, "audio", "/v1/audio/transcriptions")[0] == 200


def test_vm_stat_and_swapusage_parsing():
    expected = (4494 + 1582398 + 1080 + 90) * 16384
    assert analyser_vm_stat(VM_STAT) == expected
    assert analyser_swapusage("vm.swapusage: total = 2048.00M  used = 522.94M  free = 1525.06M  (encrypted)") == \
        int(522.94 * MB)
    assert analyser_swapusage("vm.swapusage: total = 2048,00M  used = 1,5G  free = 1525,06M  (encrypted)") == \
        int(1.5 * GB)
    with pytest.raises(ValueError):
        analyser_vm_stat("rien")


def test_families_configuration():
    families = families_from({"families": {
        "image": {"argv": ["{python}", "-m", "x", "--port", "{port}"], "port": 18101, "memory_gb": 8,
                  "unload_delay_s": 120}}})
    image = families["image"]
    assert image.argv[0] == sys.executable and image.memory_bytes == 8 * GB and image.unload_delay_s == 120
    with pytest.raises(ValueError):
        families_from({"families": {"musique": {"argv": ["x"], "port": 1}}})


def test_client_gone_calls_cancel_on_child(tmp_path):
    """The client closes its connection during the relay: the child receives POST /annuler (client_parti probe)."""

    marque = tmp_path / "annule"
    script = tmp_path / "faux_fils.py"
    script.write_text(
        "import sys, time, pathlib\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def _rep(self, c, b=b'{}'):\n"
        "        self.send_response(c); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
        "    def do_GET(self): self._rep(200)\n"
        "    def do_POST(self):\n"
        "        n = int(self.headers.get('Content-Length') or 0); self.rfile.read(n)\n"
        f"        if self.path == '/annuler': pathlib.Path({str(marque)!r}).write_text('oui'); self._rep(200); return\n"
        "        time.sleep(2); self._rep(200)\n"
        "ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n")
    port = free_port()
    fam = Family(name="audio", argv=[sys.executable, str(script), "{port}"], port=port, health_delay_s=20)
    sup = Supervisor({"audio": fam}, available_memory=SAIN, swap_bytes=lambda: 0, reserve_bytes=0,
                      delay_kill_s=3.0)
    start = time.monotonic()
    try:
        sup.relay("audio", "POST", "/v1/audio/speech", JSON, b"{}",
                    client_gone=lambda: time.monotonic() - start > 0.7)
        assert marque.exists()
    finally:
        sup.stop()


def test_timeout_calls_cancel_on_child(tmp_path):
    """The relay gives up (504): the child receives POST /annuler. Fake child: slow, it logs the received call."""

    marque = tmp_path / "annule"
    script = tmp_path / "faux_fils.py"
    script.write_text(
        "import sys, time, pathlib\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def _rep(self, c, b=b'{}'):\n"
        "        self.send_response(c); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
        "    def do_GET(self): self._rep(200)\n"
        "    def do_POST(self):\n"
        "        n = int(self.headers.get('Content-Length') or 0); self.rfile.read(n)\n"
        f"        if self.path == '/annuler': pathlib.Path({str(marque)!r}).write_text('oui'); self._rep(200); return\n"
        "        time.sleep(3); self._rep(200)\n"
        "ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n")
    port = free_port()
    fam = Family(name="audio", argv=[sys.executable, str(script), "{port}"], port=port, health_delay_s=20, relay_delay_s=0.4)
    sup = Supervisor({"audio": fam}, available_memory=SAIN, swap_bytes=lambda: 0, reserve_bytes=0,
                      delay_kill_s=3.0)
    try:
        code, _, body = sup.relay("audio", "POST", "/v1/audio/speech", JSON, b"{}")
        assert code == 504 and json.loads(body)["error"]["type"] == "delai"
        assert wait(marque.exists, 3.0)
    finally:
        sup.stop()


# ------------------------------------------------------------------------- PLI 5.6.4: room asked, general model set aside

def test_room_asked_from_queue_then_child_launches(factory, tmp_path):
    """Short of memory: the request file is written, the supervisor waits; memory comes back (the queue paused a
    passage), the child starts and the file stays while it lives, then goes."""

    file = tmp_path / "besoin-place.json"
    available = [12 * GB]
    vu = {}

    def memory():
        if file.exists() and "read_from" not in vu:
            vu["read_from"] = json.loads(file.read_text())
            available[0] = 20 * GB                                    # the queue made room
        return available[0]

    fam = family("image", memory_bytes=10 * GB, unload_delay_s=0.5)
    sup = factory([fam], available_memory=memory, reserve_bytes=6 * GB, interval_s=0.05,
                   room_file=str(file), room_wait_s=10)
    assert call(sup, "image", "/v1/images/generations")[0] == 200
    assert vu["read_from"]["family"] == "image" and vu["read_from"]["missing_bytes"] == 4 * GB and vu["read_from"]["required_bytes"] == 16 * GB
    assert file.exists() and sup.places_demandees == 1           # kept while the child lives
    assert vu["read_from"]["waiting"] is True and json.loads(file.read_text())["waiting"] is False   # memory obtained
    proc = sup._states["image"].gen_child.proc
    assert wait(lambda: proc.poll() is not None)               # unloaded after 0.5 s idle
    assert wait(lambda: not file.exists())


def test_without_room_at_timeout_refusal_and_file_removed(factory, tmp_path):
    file = tmp_path / "besoin-place.json"
    sup = factory([family("image", memory_bytes=10 * GB)], available_memory=lambda: 12 * GB,
                   reserve_bytes=6 * GB, room_file=str(file), room_wait_s=1.5)
    code, _, body = call(sup, "image", "/v1/images/generations")
    assert code == 503 and json.loads(body)["error"]["type"] == "memoire"
    assert not file.exists() and sup._states["image"].gen_child is None


def test_general_set_aside_when_queue_is_not_enough_then_given_back(factory, tmp_path):
    """Order: room from the queue first, then the general model set aside; it comes back once the child is gone."""

    file = tmp_path / "besoin-place.json"
    available, appels = [12 * GB], []

    def set_aside(nbytes):
        appels.append(("cote", nbytes, file.exists()))
        available[0] = 30 * GB
        return 18 * GB

    fam = family("image", memory_bytes=10 * GB, unload_delay_s=0.5)
    sup = factory([fam], available_memory=lambda: available[0], reserve_bytes=6 * GB, interval_s=0.05,
                   room_file=str(file), room_wait_s=1.0, set_aside=set_aside,
                   give_back=lambda: appels.append(("rendu",)))
    assert call(sup, "image", "/v1/images/generations")[0] == 200
    assert appels[0] == ("cote", 4 * GB, True) and sup.set_asides == 1      # asked of the queue before
    proc = sup._states["image"].gen_child.proc
    assert wait(lambda: proc.poll() is not None)
    assert wait(lambda: ("rendu",) in appels)


def test_room_wait_ends_when_memory_does_not_come_back(factory, tmp_path, monkeypatch):
    """PLI 7.8.0: no memory back for ROOM_STALL_S ends the wait long before room_wait_s (empty queue at night)."""

    from pli.gen import supervisor as module

    monkeypatch.setattr(module, "ROOM_STALL_S", 1.0)
    file = tmp_path / "room.json"
    sup = factory([family("image", memory_bytes=10 * GB)], available_memory=lambda: 12 * GB,
                   reserve_bytes=6 * GB, room_file=str(file), room_wait_s=60)
    start = time.monotonic()
    code, _, body = call(sup, "image", "/v1/images/generations")
    assert time.monotonic() - start < 10
    assert code == 503 and not file.exists()


def test_without_room_file_nothing_changes(factory, tmp_path):
    sup = factory([family("image", memory_bytes=10 * GB)], available_memory=lambda: 12 * GB,
                   reserve_bytes=6 * GB)
    assert call(sup, "image", "/v1/images/generations")[0] == 503 and sup.places_demandees == 0


def test_a_file_left_by_a_stopped_server_is_removed(factory, tmp_path):
    file = tmp_path / "besoin-place.json"
    file.write_text("{}")
    factory([family("image")], room_file=str(file))
    assert not file.exists()


def test_room_configuration(tmp_path, monkeypatch):
    from pli.gen import config

    f = tmp_path / "gen.json"
    f.write_text(json.dumps({"room_file": str(tmp_path / "p.json"), "room_wait_s": 30,
                             "families": {"image": {"argv": ["x"], "port": 1, "memory_gb": 1}}}))
    monkeypatch.setenv("PLI_GEN_CONFIG", str(f))
    sup = config.supervisor_from_env()
    try:
        assert sup.room_file == str(tmp_path / "p.json") and sup.room_wait_s == 30
    finally:
        sup.stop()


def test_health_gives_model_served_by_child(factory):
    sup = factory([family("image")])
    assert sup.general_state()["image"]["model"] is None
    assert sup.relay("image", "POST", "/v1/images/generations", JSON, b'{"model": "qwen21", "prompt": "x"}')[0] == 200
    g = sup.general_state()["image"]
    assert g["state"] == "pret" and g["model"] == "qwen21" and g["running"] == 0


def test_prewarm_starts_an_idle_child_only_if_it_fits_as_is(factory):
    """PLI 6.2: the router's warm-up never makes room; a second call leaves a running child alone."""
    sup = factory([family("image", memory_bytes=10 * GB)], available_memory=lambda: 12 * GB, reserve_bytes=6 * GB)
    assert sup.prewarm("image") is False and sup._states["image"].gen_child is None
    sup = factory([family("image", memory_bytes=10 * GB)], available_memory=lambda: 32 * GB, reserve_bytes=6 * GB)
    assert sup.prewarm("image") is True and sup._states["image"].gen_child is not None
    pid = sup._states["image"].gen_child.proc.pid
    assert sup.prewarm("image") is False and sup._states["image"].gen_child.proc.pid == pid
    assert call(sup, "image", "/v1/images/generations")[0] == 200           # the request finds the child ready
    assert sup.prewarm("inconnue") is False


def test_flexible_parts_are_asked_first_before_stopping_anyone(factory):
    """PLI 7: under a memory shortfall, the other children shrink their flexible part; nothing stopped when it suffices."""
    render = {"free": 8 * GB}
    audio = family("audio", "--souple-mo", "6144", memory_bytes=1 * GB)
    image = family("image", memory_bytes=12 * GB)
    sup = factory([audio, image], available_memory=lambda: render["free"], reserve_bytes=0)
    assert call(sup, "audio", "/v1/audio/speech")[0] == 200
    pid = sup._states["audio"].gen_child.proc.pid
    assert sup.memoires()["audio"]["soft_bytes"] == 6 * GB
    true_petit = sup._small_json

    def small(f, method, path, body=None, delay_s=3.0):
        d = true_petit(f, method, path, body, delay_s)
        if path == "/reduire" and d:
            render["free"] += d["released_bytes"]          # the system sees the memory come back
        return d
    sup._small_json = small
    assert call(sup, "image", "/v1/images/generations")[0] == 200
    assert sup.reductions_souples == 1
    assert sup._states["audio"].gen_child is not None and sup._states["audio"].gen_child.proc.pid == pid     # not stopped
    assert sup.memoires()["audio"]["soft_bytes"] == 0
