"""PLI 7.6: prefill, KV, TTFT and TPOT by model in the Inference view."""

from pli.webui import inference


def test_metrics_by_model_and_all():
    ev = [{"t": 1.0, "a": "arrival", "req": "a", "m": "m1", "prompt": 1000},
          {"t": 2.0, "a": "done", "req": "a", "prompt": 1000, "cache": 800, "prefill": 0.5, "output": 10, "tok_s": 20.0, "wait": 0.7},
          {"t": 3.0, "a": "arrival", "req": "b", "m": "m2", "prompt": 100},
          {"t": 4.0, "a": "done", "req": "b", "prompt": 100, "cache": 0, "prefill": 1.0, "output": 5, "tok_s": 50.0, "wait": 1.2}]
    v = inference.view(ev, 5.0)
    m = v["metrics"]
    assert m["models"]["m1"]["kv_ratio"] == 0.8 and m["models"]["m1"]["prefill_tok_s"] == 400.0
    assert m["models"]["m1"]["tpot_ms"] == 50.0 and m["models"]["m1"]["ttft_s"] == 0.7
    assert m["all"]["n"] == 2 and m["all"]["prompt_tokens"] == 1100 and m["all"]["cached_tokens"] == 800



def test_a_request_seen_from_its_reading_is_closed_when_the_engine_lost_it():
    ev = [{"t": 1.0, "a": "prefill_start", "req": "x", "prompt": 100}, {"t": 1.5, "a": "lecture", "req": "x", "tokens_read": 10, "total": 100, "speed": 14.0}]
    v = inference.view(ev, 2.0)
    assert v["requests"][0]["kind"] == "text"
    v = inference.without_missing(v, set(), 100.0)
    assert v["requests"][0]["stage"] == "done" and v["requests"][0]["outcome"] == "lost" and v["running"] == 0
