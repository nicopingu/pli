"""Qwen4 images (PLI 7.8, 05/12/2026): the reference's 3-axis rotation in the qwen4_exp family, read from the
attention caches. Tiny random model on the CPU: equal axes give the plain rotation, a text-like position table gives
the text path, and an image grid gives the same logits whole or token by token (sparse indexer included)."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from pli.families.qwen4_exp import model as q4  # noqa: E402
from pli.families.qwen4_exp.model_layers import mrope, rope_positions  # noqa: E402
from tests.test_qwen4_exp_family import TEXT, tiny  # noqa: E402

SECTIONS = tuple(TEXT["rope_parameters"]["mrope_section"])


@pytest.fixture(autouse=True)
def _cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _vision_cache(model, positions, delta):
    cache = model.make_cache()
    for layer, c in zip(model.layers, cache):
        if not layer.is_linear:
            c.vpos, c.vdelta, c.vsections = mx.array(positions, dtype=mx.int32), int(delta), SECTIONS
            c.vindexer = layer.self_attn.indexer
    return cache


def test_equal_axes_are_the_plain_rotation():
    mx.random.seed(3)
    x = mx.random.normal((1, 2, 5, 32))
    rows = mx.arange(3, 8, dtype=mx.int32)
    plain = mx.fast.rope(x, 8, traditional=False, base=10000.0, scale=1.0, offset=3)
    multi = mrope(x, mx.broadcast_to(rows[None], (3, 5)), 8, 10000.0, SECTIONS)
    assert np.allclose(np.array(plain), np.array(multi), atol=1e-5)


def test_positions_after_the_table_are_shifted():
    class C:
        vpos, vdelta = mx.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]], dtype=mx.int32), -5
    got = np.array(rope_positions(C(), mx.arange(1, 6, dtype=mx.int32)))
    assert got.tolist() == [[1, 2, -2, -1, 0]] * 3
    assert rope_positions(object(), mx.arange(3, dtype=mx.int32)) is None


def test_text_like_table_matches_the_text_path():
    model = tiny()
    rng = np.random.default_rng(1)
    tokens = np.array([[int(t) for t in rng.integers(6, 97, size=23)]])       # 23 keys: the sparse path
    plain = model.head(model.hidden(tokens, model.make_cache()))[0, -1]
    table = np.broadcast_to(np.arange(23), (3, 23))
    cache = _vision_cache(model, table, 0)
    embeds = model.model.embed_tokens(mx.array(tokens.astype(np.int32)))
    multi = model.head(model.hidden(tokens, cache, embeddings=embeds))[0, -1]
    assert np.allclose(np.array(plain), np.array(multi), atol=2e-4), float(mx.abs(plain - multi).max())


def _grid_positions():
    """4 text rows, a 2x3 image (t=4, h 4-5, w 4-6), then text from 7: the reference's get_rope_index layout."""
    t, h, w = list(range(4)), list(range(4)), list(range(4))
    for i in range(2):
        for j in range(3):
            t.append(4), h.append(4 + i), w.append(4 + j)
    for k in range(7, 7 + 14):
        t.append(k), h.append(k), w.append(k)
    return np.array([t, h, w]), 7 + 14 - 24          # 24 rows; the text after them continues at 21


def test_image_grid_whole_prompt_matches_token_by_token():
    model = tiny()
    rng = np.random.default_rng(2)
    tokens = [int(t) for t in rng.integers(6, 97, size=24)] + [11, 12]     # the prompt, then two decoded tokens
    positions, delta = _grid_positions()
    embeds = model.model.embed_tokens(mx.array([tokens], dtype=mx.int32))
    whole = _vision_cache(model, positions, delta)
    model.hidden(np.array([tokens[:24]]), whole, embeddings=embeds[:, :24])
    a = model.head(model.hidden(np.array([tokens[24:]]), whole))[0, -1]
    steps = _vision_cache(model, positions, delta)
    for k in range(24):
        model.hidden(np.array([[tokens[k]]]), steps, embeddings=embeds[:, k:k + 1])
    model.hidden(np.array([[tokens[24]]]), steps)
    b = model.head(model.hidden(np.array([[tokens[25]]]), steps))[0, -1]
    assert np.allclose(np.array(a), np.array(b), atol=3e-4), float(mx.abs(a - b).max())
    assert whole[3].pooled is not None and whole[3].pooled.shape[1] == 6      # 26 keys: 6 blocks > 2, sparse


def test_the_image_grid_changes_the_result():
    model = tiny()
    rng = np.random.default_rng(2)
    tokens = np.array([[int(t) for t in rng.integers(6, 97, size=24)]])
    embeds = model.model.embed_tokens(mx.array(tokens.astype(np.int32)))
    positions, delta = _grid_positions()
    grid = model.head(model.hidden(tokens, _vision_cache(model, positions, delta), embeddings=embeds))[0, -1]
    text = model.head(model.hidden(tokens, model.make_cache()))[0, -1]
    assert float(mx.abs(grid - text).max()) > 1e-3


def test_an_emptied_cache_forgets_the_image_positions():
    model = tiny()
    positions, delta = _grid_positions()
    cache = _vision_cache(model, positions, delta)
    tokens = np.array([[7] * 24])
    model.hidden(tokens, cache, embeddings=model.model.embed_tokens(mx.array(tokens.astype(np.int32))))
    c = cache[3]
    c.trim(c.offset)
    assert c.vpos is None and c.vdelta == 0 and rope_positions(c, mx.arange(3, dtype=mx.int32)) is None


def test_mtp_confidence_floor_cuts_before_the_first_unsure_trailing_draft():
    from pli.families.qwen4_exp.mtp_chain import cut_by_confidence
    assert cut_by_confidence([1, 2, 3, 4], [0.9, 0.2, 0.8], 0.5) == [1, 2]        # d3 under the floor: d1, d2 kept
    assert cut_by_confidence([1, 2, 3], [0.1, 0.9], 0.5) == [1]                    # d2 unsure: d1 alone (never cut)
    assert cut_by_confidence([1, 2, 3], [0.6, 0.7], 0.5) == [1, 2, 3]
    assert cut_by_confidence([1, 2], [0.1], 0.0) == [1, 2]                         # tau 0: off
