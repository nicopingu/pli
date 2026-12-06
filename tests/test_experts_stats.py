"""PLI 7.6: the counts of Inkling 2's routed experts (PLI_EXPERT_STATS)."""

import json

import mlx.core as mx
import mlx.nn as nn
import pytest

from pli.families.inkling2 import experts_stats


def test_counts_split_decoding_and_prompt(tmp_path, monkeypatch):
    c = experts_stats.Counter(str(tmp_path / "e.json"), 8)
    c.noter("layers.0.mlp", mx.array([[1, 2], [2, 3]]), 2)            # decoding: 2 rows
    c.noter("layers.0.mlp", mx.array([[2, 7]]), 1)
    c.noter("layers.0.mlp", mx.array([[0, 1]] * 20), 20)              # a prompt chunk
    c.noter("layers.1.mlp", mx.array([[5, 6]]), 1)
    v = c.view()
    assert v["layers"]["layers.0.mlp"]["decoding"] == [0, 1, 3, 1, 0, 0, 0, 1]
    assert v["layers"]["layers.0.mlp"]["prompt"] == [20, 20, 0, 0, 0, 0, 0, 0]
    assert v["layers"]["layers.1.mlp"]["prompt"] is None
    assert v["calls"] == {"decodage": 3, "lecture": 1} and v["rows"] == {"decodage": 4, "lecture": 20}
    c.write()
    assert json.loads((tmp_path / "e.json").read_text())["experts"] == 8


def test_no_moe_layer_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="no routed-expert"):
        experts_stats.installer(nn.Linear(2, 2), str(tmp_path / "e.json"))


def _small_inkling(monkeypatch):
    from pli.families.inkling2.omlx import model as om
    monkeypatch.setattr(om.Inkling2MoE, "route", om.Inkling2MoE.route)            # restored after the test
    monkeypatch.setattr(om.Inkling2Layer, "__call__", om.Inkling2Layer.__call__)
    a = om.TextArgs(hidden_size=256, num_hidden_layers=2, vocab_size=512, unpadded_vocab_size=512, num_attention_heads=2,
                    num_key_value_heads=1, head_dim=128, swa_num_attention_heads=2, swa_num_key_value_heads=1,
                    swa_head_dim=128, sliding_window_size=64, n_routed_experts=8, num_experts_per_tok=2,
                    intermediate_size=128, expert_formats=["affine", "affine"])
    m = om.Inkling2TextModel(a, {"group_size": 64, "bits": 4, "mode": "affine"})
    mx.random.seed(0)
    for layer in m.layers:
        layer.mlp.router_weight = mx.random.normal(layer.mlp.router_weight.shape)
        layer.mlp_input.query = mx.random.normal(layer.mlp_input.query.shape)
    mx.eval(m.parameters())
    return m


def test_compiled_decode_steps_are_counted_and_unchanged(tmp_path, monkeypatch):
    """28/11 12 h 29: counting stopped Inkling (async_eval inside its compiled stages). Decode rows (compiled) and a
    prompt chunk (eager) are counted, the outputs are those of the model without counting, and the compiled counts
    equal the counts of the same steps run without compilation."""
    m = _small_inkling(monkeypatch)
    pas = [mx.array([[t]]) for t in (3, 17, 99)]
    long = mx.array([list(range(20))])
    before = [m(x, None, None, {}) for x in pas] + [m(long, None, None, {})]
    mx.eval(before)
    c = experts_stats.installer(m, str(tmp_path / "e.json"))
    after = [m(x, None, None, {}) for x in pas] + [m(long, None, None, {})]
    mx.eval(after)
    for x, y in zip(before, after):
        assert mx.array_equal(x, y).item()
    v = c.view()
    for name in ("layers.0.mlp", "layers.1.mlp"):
        assert sum(v["layers"][name]["decoding"]) == 3 * 2          # 3 steps, 1 row, top 2
        assert sum(v["layers"][name]["prompt"]) == 20 * 2
    assert v["calls"]["decodage"] == 3 and v["rows"]["decodage"] == 3
    compile_ = v["layers"]["layers.1.mlp"]["decoding"]
    mx.disable_compile()
    try:
        # same steps, eager: the counts come from the same routing
        for e in c.states.values():
            e[0] = mx.zeros_like(e[0])
        [mx.eval(m(x, None, None, {})) for x in pas]
        assert c.view()["layers"]["layers.1.mlp"]["decoding"] == compile_
    finally:
        mx.enable_compile()
    c.write()
    assert json.loads((tmp_path / "e.json").read_text())["layers"]["layers.0.mlp"]["prompt"] is not None


def test_exit_writes_the_last_view_without_reading_arrays(tmp_path, monkeypatch):
    """29/11 ink-stats: at exit the counters were read on another thread (no GPU stream there): the process stopped."""
    c = experts_stats.Counter(str(tmp_path / "e.json"), 4)
    c.noter("layers.0.mlp", mx.array([[1, 2]]), 1)               # the first call writes (engine thread)
    assert json.loads((tmp_path / "e.json").read_text())["layers"]["layers.0.mlp"]["decoding"] == [0, 1, 1, 0]
    monkeypatch.setattr(c, "view", lambda: (_ for _ in ()).throw(AssertionError("arrays read at exit")))
    (tmp_path / "e.json").unlink()
    c.write_end()
    assert json.loads((tmp_path / "e.json").read_text())["experts"] == 4
