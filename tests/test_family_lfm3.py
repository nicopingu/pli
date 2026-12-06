"""PLI 7.6.6: the LFM3 port (families/lfm3) on a small random model: the plain forward, one row at a time, the sliding
window, the lane engine and its rollback. (Against transformers' own modeling_lfm3.py: tools/probes/lfm3_vs_torch.py.)"""

from __future__ import annotations

import mlx.core as mx
import pytest

from pli.families import families

KINDS = ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"]


def small():
    from pli.families.lfm3 import model as M

    args = M.ModelArgs(hidden_size=64, num_hidden_layers=len(KINDS), num_attention_heads=4, num_key_value_heads=2,
                       head_dim=16, intermediate_size=96, vocab_size=300, sliding_window=5, layer_types=KINDS,
                       rope_parameters={"full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1e6, "rope_type": "default"},
                                        "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}})
    mx.random.seed(5)
    m = M.Model(args)
    mx.eval(m.parameters())
    return m


IDS = [5, 17, 42, 7, 99, 3, 250, 11, 13, 200, 8, 77, 31, 64]


def test_found():
    assert "lfm3" in families()


def test_partial_rope_keeps_the_full_heads_progression():
    from pli.families.lfm3.model import inv_freq

    m = small()
    f = inv_freq(m.args, "full_attention")
    assert f.shape == (8,) and float(f[4:].abs().max()) == 0.0           # head 16, factor 0.5: 4 rotated pairs
    assert abs(float(f[1]) / 1e6 ** (-2 / 16) - 1) < 1e-6                   # the full head's progression


def test_one_row_at_a_time_matches_the_prompt():
    m = small()
    full = m(mx.array([IDS]), m.make_cache())[0]
    c = m.make_cache()
    rows = mx.stack([m(mx.array([[i]]), c)[0, -1] for i in IDS])
    assert bool(mx.allclose(full, rows, atol=1e-5).item())


def test_the_window_forgets_old_tokens():
    m = small()
    a = m(mx.array([[1, 2, 3] + IDS]), m.make_cache())[0, -1]
    b = m(mx.array([[9, 9, 9] + IDS]), m.make_cache())[0, -1]
    assert not bool(mx.allclose(a, b, atol=1e-6).item())                # full attention and convolutions still see them


def test_lane_engine_and_rollback():
    from pli.families.lfm3.model import Lfm3

    m = small()
    lane = Lfm3(m, check=True)
    want = m(mx.array([IDS]), m.make_cache())
    got = lane.head(lane.prefill(mx.array([IDS]), lane.make_cache()))
    assert bool(mx.allclose(want, got, atol=1e-5).item())
    a, b = lane.make_cache(), lane.make_cache()
    lane.prefill(mx.array([IDS]), a)
    lane.prefill(mx.array([IDS]), b)
    lane.hidden(mx.array([[20, 21, 22]], dtype=mx.uint32), a)
    lane.keep_rows(a, 3, 1)
    lane.hidden(mx.array([[20]], dtype=mx.uint32), b)
    x = lane.head(lane.hidden(mx.array([[30]], dtype=mx.uint32), a))
    y = lane.head(lane.hidden(mx.array([[30]], dtype=mx.uint32), b))
    assert bool(mx.allclose(x, y, atol=1e-5).item())


def test_a_non_default_rope_is_refused(tmp_path):
    import json

    from pli.families import lfm3
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "lfm3", "layer_types": ["conv", "full_attention"],
                                                      "rope_parameters": {"full_attention": {"rope_type": "yarn"}}}))
    with pytest.raises(ValueError, match="default RoPE"):
        lfm3.check(tmp_path)
