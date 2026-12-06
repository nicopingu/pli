"""PLI 7.8.0: the Model tab's card « Models for this Mac » (pli recommend on the page) and its downloads."""

from __future__ import annotations

import time

from pli.install import adaptive_download, recommend
from tests.test_web_ui import bearer, get, post, ui  # noqa: F401


def test_the_page_proposes_models_for_this_mac_and_downloads_with_the_token(ui, monkeypatch):
    monkeypatch.setattr(recommend, "probe_machine", lambda measure_disk=True: recommend.Machine("Apple M9", 64.0, 3000.0, 400.0))
    d = get(ui, "/ui/api/recommend?use=workstation").json
    assert d["use"] == "workstation" and d["budget_gb"] == 32.0
    assert {c["category"] for c in d["choices"]} >= {"text", "image"}
    text = next(c for c in d["choices"] if c["category"] == "text")
    assert text["model"] == "qwen4-35b-a3b" and text["variant"] == "low_memory" and text["download"] is None
    assert get(ui, "/ui/api/recommend?use=nonsense").json["use"] == "server"

    got = []
    monkeypatch.setattr(adaptive_download, "download", lambda repo, on_progress=None, **kw: (got.append(repo), on_progress and on_progress(5, 10, 3)))
    monkeypatch.setattr(adaptive_download, "copy_tokenizer", lambda a, b: got.append("tok:" + a))
    assert post(ui, "/ui/api/download", {"model": "kokoro"}).status == 401            # the admin token is needed
    assert post(ui, "/ui/api/download", {"model": "nothing-like-this"}, bearer(ui)).status == 400
    assert post(ui, "/ui/api/download", {"model": "qwen4-35b-a3b"}, bearer(ui)).status == 200
    for _ in range(50):
        jobs = get(ui, "/ui/api/downloads").json["downloads"]
        if jobs and jobs[0]["state"] != "running":
            break
        time.sleep(0.02)
    assert jobs[0]["state"] == "done" and jobs[0]["workers"] == 3
    assert got == ["mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "tok:Qwen/Qwen4-35B-A3B"]
    assert next(c for c in get(ui, "/ui/api/recommend").json["choices"] if c["model"] == "qwen4-35b-a3b")["download"]["state"] == "done"
