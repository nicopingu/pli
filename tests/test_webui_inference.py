"""Inference view (PLI 6): requests step by step and model movements, from the event log."""

from __future__ import annotations

import json

from pli.webui import inference


def ev(t, a, **kw):
    return {"t": t, "a": a, **kw}


def test_text_from_start_to_end():
    evs = [ev(10.0, "arrival", m="qwen3.8-27b", req="r1", prompt=19351, history=19000, max=4000, src="hermes"),
           ev(10.1, "prefill_start", m="qwen3.8-27b", req="r1", prompt=19351),
           ev(10.4, "prefill_end", m="qwen3.8-27b", req="r1", prompt=19351, cache=19344, duration=0.3),
           ev(17.5, "done", m="qwen3.8-27b", req="r1", prompt=19351, cache=19344, output=412, tok_s=58.0, wait=0.31,
              prefill=0.3)]
    v = inference.view(evs[:3], 11.0)
    assert v["requests"][0]["stage"] == "write" and v["running"] == 1
    d = inference.view(evs, 18.0)["requests"][0]
    assert (d["stage"], d["kind"], d["cached"], d["written"], d["write_tok_s"]) == ("done", "text", 19344, 412, 58.0)
    assert d["read_tok_s"] == round(7 / 0.3, 1) and d["first_token_s"] == 0.31 and d["wall_s"] == 7.5


def test_image_with_steps_and_stats():
    base = dict(req="g1", family="image", task="image", real_model="flux3klein", lora=[{"name": "pixel", "force": 1}])
    evs = [ev(1.0, "gen_arrival", m="flux3klein", req="g1", family="image", task="image", requested_model="flux3klein"),
           ev(1.1, "gen_load_start", **base), ev(3.1, "gen_load_end", duration=2.0, **base),
           ev(4.0, "gen_step", step={"name": "diffusion", "done": 8, "total": 16}, **base)]
    d = inference.view(evs, 4.5)["requests"][0]
    assert (d["stage"], d["kind"], d["model"], d["lora"], d["step"]["done"]) == ("compute", "image", "flux3klein",
                                                                                ["pixel"], 8)
    evs.append(ev(9.0, "gen_done", duration=8.0, nbytes=1, width=512, hauteur=512, steps=16, **base))
    d = inference.view(evs, 9.5)["requests"][0]
    assert (d["outcome"], d["width"], d["s_per_step"]) == ("done", 512, 0.5)


def test_movements_and_snapshots_grouped():
    evs = [ev(1.0, "model_move", model="gen:video", event="chargement", genre="video"),
           ev(2.0, "model_move", model="gen:video", event="charge", genre="video", duration_s=1.0),
           ev(3.0, "checkpoint_kept", m="qwen3.8-27b", tokens=500, gib=0.177),
           ev(4.0, "checkpoint_kept", m="qwen3.8-27b", tokens=900, gib=0.2),
           ev(5.0, "spill", m="qwen3.8-27b", tokens=900, gib=0.2, duration=0.11)]
    m = inference.view(evs, 6.0)["movements"]
    assert [x["event"] for x in m] == ["snapshot_disk", "snapshot", "loaded", "loading"]
    assert m[1]["tokens"] == 900 and m[2]["model"] == "video" and m[2]["icon"] == "load"


def test_request_started_before_end_read_ignored_and_old_one_forgotten():
    evs = [ev(1.0, "done", m="x", req="vieux", prompt=1, output=1), ev(2.0, "arrival", m="x", req="r", prompt=1)]
    assert [d["id"] for d in inference.view(evs, 3.0)["requests"]] == ["r"]
    assert inference.view(evs, 5000.0)["requests"] == []


def test_log_tail_cuts_the_first_line(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text("".join(json.dumps(ev(i, "arrival", req=f"r{i}", m="x")) + "\n" for i in range(200)) + "pas du json\n")
    tokens_read = inference.log_tail(f, nbytes=500)
    assert tokens_read and tokens_read[-1]["req"] == "r199" and all("req" in e for e in tokens_read)
    assert inference.read(None, 0.0)["events_on"] is False


def test_queued_request_without_end_forgotten_when_next_one_started():
    evs = [ev(1.0, "gen_arrival", m="kokoro", req="mort", family="audio", task="synthese"),
           ev(2.0, "gen_arrival", m="kokoro", req="ok", family="audio", task="synthese"),
           ev(2.1, "gen_start", m="kokoro", req="ok", family="audio", task="synthese", real_model="kokoro"),
           ev(3.0, "gen_arrival", m="h3", req="v2", family="video", task="video")]
    assert [d["id"] for d in inference.view(evs, 4.0)["requests"]] == ["ok", "v2"]


def test_vision_part_is_a_step_of_the_reading():
    evs = [ev(10.0, "arrival", m="qwen3.8-27b", req="v1", prompt=1201, max=60),
           ev(10.1, "prefill_start", m="qwen3.8-27b", req="v1", prompt=1201),
           ev(10.1, "vision_start", m="qwen3.8-27b", req="v1", images=1, visual_tokens=1100)]
    d = inference.view(evs, 12.0)["requests"][0]
    assert (d["stage"], d["step"], d["vision_tokens"], d["vision_start"]) == (
        "read", {"name": "vision", "done": 0, "total": 1}, 1100, 10.1)
    evs += [ev(14.3, "vision_end", m="qwen3.8-27b", req="v1", images=1, visual_tokens=1100, duration=4.2),
            ev(15.9, "prefill_end", m="qwen3.8-27b", req="v1", prompt=1201, cache=0, duration=5.8)]
    d = inference.view(evs, 16.0)["requests"][0]
    assert d["stage"] == "write" and "step" not in d and d["vision_s"] == 4.2


def test_refused_for_memory_waits_then_served_or_given_up():
    base = dict(req="g1", family="image", task="image", real_model="qwen21")
    evs = [ev(1.0, "gen_arrival", m="qwen21", req="g1", family="image", task="image", requested_model="qwen21"),
           ev(1.1, "gen_refused", type="memoire", duration=0.01, **base)]
    d = inference.view(evs, 5.0)["requests"][0]
    assert (d["stage"], d["waiting_reason"], d["refused"]) == ("queue", "memory", 1)
    d = inference.view(evs, 200.0, window_s=900)["requests"][0]
    assert (d["stage"], d["outcome"]) == ("done", "refused")
    evs += [ev(23.0, "gen_load_start", **base), ev(24.0, "gen_step", step={"name": "diffusion", "done": 0, "total": 4},
                                                    **base)]
    d = inference.view(evs, 25.0)["requests"][0]
    assert (d["stage"], d["refused"]) == ("compute", 1)
