"""PLI 7.6.6: the llama family on the lane engine, on a small random model (Baguettotron's shape, fewer layers)."""

from __future__ import annotations

import mlx.core as mx
import pytest

from pli.families import families


def small(tied=True):
    from mlx_lm.models import llama

    args = llama.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=3, intermediate_size=96,
                           num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=320, num_key_value_heads=2,
                           head_dim=16, rope_theta=10000.0, tie_word_embeddings=tied)
    mx.random.seed(3)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m


def test_the_family_is_found_for_llama():
    assert "llama" in families()


@pytest.mark.parametrize("tied", [True, False])
def test_windows_streams_and_rollback_are_exact(tied):
    from pli.families.llama.model import Llama

    lane = Llama(small(tied), check=True)
    assert lane.exact_width >= 1 and lane.window_costs
    # mlx_lm's own forward and the lane forward give the same logits on a prompt
    ids = mx.array([[5, 17, 42, 7, 99, 3, 250, 11]], dtype=mx.uint32)
    from mlx_lm.models.cache import make_prompt_cache
    want = lane.model(ids, cache=make_prompt_cache(lane.model))
    got = lane.head(lane.prefill(ids, lane.make_cache()))
    assert bool(mx.allclose(want, got, atol=1e-4).item())
    # a window kept to its first rows continues as if only those rows had been read
    a, b = lane.make_cache(), lane.make_cache()
    lane.prefill(ids, a); lane.prefill(ids, b)
    lane.hidden(mx.array([[20, 21, 22]], dtype=mx.uint32), a)
    lane.keep_rows(a, 3, 1)
    lane.hidden(mx.array([[20]], dtype=mx.uint32), b)
    x = lane.head(lane.hidden(mx.array([[30]], dtype=mx.uint32), a))
    y = lane.head(lane.hidden(mx.array([[30]], dtype=mx.uint32), b))
    # bit for bit only within the checked width; past it the window rounds differently
    same = mx.array_equal if lane.exact_width >= 3 else (lambda u, v: mx.allclose(u, v, atol=1e-5))
    assert bool(same(x, y).item())


def test_sliding_window_is_refused(tmp_path):
    import json

    from pli.families import llama
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 2, "sliding_window": 128}))
    with pytest.raises(ValueError, match="full attention only"):
        llama.check(tmp_path)
