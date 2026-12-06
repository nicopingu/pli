"""PLI 7.6: pli ant-serve, the gateway of the ant: TLS, paired keys, the model started on demand and stopped when idle."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from pli import ant_serve, pairing
from pli.gen import distant, external

FAKE = str(Path(__file__).with_name("gen_fake_openai.py"))


@pytest.fixture
def ant(tmp_path, monkeypatch):
    monkeypatch.setenv("PLI_PAIRING_DIR", str(tmp_path / "pair"))
    reel = ant_serve.model_config

    def fake(directory, name, idle_s, plus, state):
        c = reel(directory, name, idle_s, plus, state)
        c["argv"] = [sys.executable, FAKE, "--port", str(c["port"]), "--journal", str(tmp_path / "faux.jsonl")]
        c["interval_s"], c["stop_s"] = 0.05, 5.0
        return c

    monkeypatch.setattr(ant_serve, "model_config", fake)
    a = argparse.Namespace(model=str(tmp_path), name="lfm", host="127.0.0.1", port=0, api_key_file=str(tmp_path / "cles"),
                           idle=1.0, state=str(tmp_path / "etat"), serve_args=[])
    (tmp_path / "cles").write_text("")
    (tmp_path / "cles").chmod(0o600)
    s = ant_serve.make_server(a)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    fp = pairing.fingerprint(pairing.certificate()[0].read_text())
    yield f"https://127.0.0.1:{s.server_address[1]}", fp, s, tmp_path
    s.shutdown()
    s.external.stop(final=True)


def test_pairing_then_model_on_demand(ant):
    url, fp, s, tmp = ant
    assert distant.call(url, "GET", "/health", delay_s=5, fingerprint=fp)[0] == 401        # no key: nothing
    r = pairing.pair_ant(url, pairing.new_pin(), "c3po", fp, str(tmp / "ant.key"))
    key = (tmp / "ant.key").read_text().strip()
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    code, _, d = distant.call(url, "GET", "/health", en_tetes=h, delay_s=5, fingerprint=fp)
    assert code == 200 and json.loads(d)["model"] == external.STOPPED                       # nothing loaded yet
    body = json.dumps({"model": "lfm", "messages": [{"role": "user", "content": "x"}]}).encode()
    code, _, d = distant.call(url, "POST", "/v1/chat/completions", body, h, delay_s=30, fingerprint=fp)
    assert code == 200 and s.external.state == external.READY
    end = time.monotonic() + 10
    while s.external.state != external.STOPPED and time.monotonic() < end:                     # idle stop (1 s)
        time.sleep(0.2)
    assert s.external.state == external.STOPPED and "type = \"reseau\"" in r["block"]


def test_child_env_says_where_pli_is(tmp_path):
    import os, pli
    from pli import ant_serve
    c = ant_serve.model_config(str(tmp_path), "m", 300, [], str(tmp_path))
    assert c["env"]["PYTHONPATH"] == os.path.dirname(os.path.dirname(os.path.abspath(pli.__file__)))
