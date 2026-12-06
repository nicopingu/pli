"""PLI 7.6 (lot 6): the MLX video DiT read from the disk block by block gives the same output as the resident one."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from pli.gen.h3mlx import flux_ssd
from pli.gen.h3mlx.adaln import ModulationCache, drop_adaln_weights
from pli.gen.h3mlx.dit import MiniMaxH3DiT
from tests.test_gen_h3mlx_smoke import build_packed_layout, tiny_config


def _entries(cfg):
    mx.random.seed(1)
    n_text, n_video, n_audio = 5, 9, 3
    text_i, video_i, audio_i, tags, ts_i, pos = build_packed_layout(n_text, n_video, n_audio)
    video = mx.random.normal((1, n_video, cfg.video_patch_dim))
    audio = mx.random.normal((1, n_audio, cfg.audio_latents_dim))
    text = mx.random.normal((1, n_text, cfg.text_dim))
    return (video, audio, text, mx.array([0.0, 0.7]), ts_i, tags, pos, video_i, audio_i, text_i)


def _model(tmp_path, seed=0):
    cfg = tiny_config()
    mx.random.seed(seed)
    dit = MiniMaxH3DiT(cfg)
    mx.eval(dit.parameters())
    poids = dict(tree_flatten(dit.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), poids)
    return cfg, dit, poids


def _stream_from(tmp_path, cfg, poids):
    """A DiT whose small parts come from `poids` and whose blocks are read from tmp_path."""
    mx.random.seed(99)                                   # other weights: only the file can make it right
    d = MiniMaxH3DiT(cfg)
    petits = [(k, v) for k, v in poids.items() if not k.startswith("blocks.")]
    from mlx.utils import tree_unflatten
    d.update(tree_unflatten(petits))
    return d


def test_streamed_blocks_give_the_resident_output(tmp_path):
    cfg, dit, poids = _model(tmp_path)
    args = _entries(cfg)
    cache = ModulationCache.build(dit, args[3], dtype=mx.float32)
    expected = dit(*args, modulation_cache=cache)
    mx.eval(expected)

    d = _stream_from(tmp_path, cfg, poids)
    r = flux_ssd.enable(d, tmp_path)
    assert r["blocks"] == cfg.num_layers and r["gib_per_step"] >= 0
    cache2 = ModulationCache.build(d, args[3], dtype=mx.float32)       # AdaLN read once from the disk
    for a, b in zip(cache.tables if hasattr(cache, "tables") else [], cache2.tables if hasattr(cache2, "tables") else []):
        assert all(float(mx.max(mx.abs(x - y)).item()) == 0.0 for x, y in zip(a, b))
    freed = drop_adaln_weights(d)
    assert freed >= 0
    for _ in range(2):                                   # two steps: the blocks are read again (cyclic read-ahead)
        output = d(*args, modulation_cache=cache2)
        mx.eval(output)
        for x, y in zip(expected, output):
            assert float(mx.max(mx.abs(x - y)).item()) == 0.0
    assert flux_ssd.read_gib(d) >= 0
    flux_ssd.close(d)
    # no block weight stays: every streamed parameter is back to its 1-element stand-in
    for b in d.blocks:
        assert all(a.size == 1 for _, a in tree_flatten(b.block.parameters()) if a.ndim == 1 and a.shape == (1,)) 
        assert sum(a.size for _, a in tree_flatten(b.block.parameters())) <= len(tree_flatten(b.block.parameters()))


def test_without_cache_the_adaln_is_read_at_each_call(tmp_path):
    cfg, dit, poids = _model(tmp_path, seed=3)
    args = _entries(cfg)
    expected = dit(*args)
    mx.eval(expected)
    d = _stream_from(tmp_path, cfg, poids)
    flux_ssd.enable(d, tmp_path)
    output = d(*args)
    mx.eval(output)
    for x, y in zip(expected, output):
        assert float(mx.max(mx.abs(x - y)).item()) == 0.0
    flux_ssd.close(d)


def test_a_lora_wrapper_is_seen_through(tmp_path):
    cfg, dit, poids = _model(tmp_path, seed=5)

    class Envelope(nn.Module):                          # h3mlx_cli.appliquer_lora's shape: .base, deltas aside
        def __init__(self, base):
            super().__init__()
            self.base = base

        def __call__(self, x):
            return self.base(x)

    d = _stream_from(tmp_path, cfg, poids)
    b0 = d.blocks[0]
    names = [n for n, m in b0.named_modules() if isinstance(m, nn.Linear) and not n.startswith("adaln_proj")]
    assert names
    parent_name, _, feuille = names[0].rpartition(".")
    parent = b0 if not parent_name else dict(b0.named_modules())[parent_name]
    setattr(parent, feuille, Envelope(getattr(parent, feuille)))
    flux_ssd.enable(d, tmp_path)                        # would raise KeyError if « base » were looked up
    args = _entries(cfg)
    expected = dit(*args)
    output = d(*args)
    mx.eval(expected, output)
    for x, y in zip(expected, output):
        assert float(mx.max(mx.abs(x - y)).item()) == 0.0
    flux_ssd.close(d)


def test_a_missing_block_tensor_is_refused(tmp_path):
    cfg, dit, poids = _model(tmp_path, seed=7)
    no_model = {k: v for k, v in poids.items() if k != next(k for k in poids if k.startswith("blocks.1."))}
    (tmp_path / "model.safetensors").unlink()
    mx.save_safetensors(str(tmp_path / "model.safetensors"), no_model)
    d = _stream_from(tmp_path, cfg, poids)
    with pytest.raises(KeyError):
        flux_ssd.enable(d, tmp_path)



def test_by_stages_the_first_blocks_stay(tmp_path):
    cfg, dit, poids = _model(tmp_path, seed=11)
    args = _entries(cfg)
    cache = ModulationCache.build(dit, args[3], dtype=mx.float32)
    expected = dit(*args, modulation_cache=cache)
    mx.eval(expected)
    d = _stream_from(tmp_path, cfg, poids)
    r = flux_ssd.enable(d, tmp_path, residents=1)
    assert r["resident_blocks"] == 1 and r["gib_resident"] >= 0
    cache2 = ModulationCache.build(d, args[3], dtype=mx.float32)
    tokens_read = []
    for _ in range(3):
        output = d(*args, modulation_cache=cache2)
        mx.eval(output)
        for x, y in zip(expected, output):
            assert float(mx.max(mx.abs(x - y)).item()) == 0.0
        tokens_read.append(sum(f.tokens_read for f in d._flux_ssd[:2]))
    # the resident block is read at the first step only: then each step reads the same amount (the streamed block)
    assert tokens_read[1] - tokens_read[0] == tokens_read[2] - tokens_read[1] and tokens_read[0] > tokens_read[1] - tokens_read[0]
    assert d.blocks[0].loaded and not d.blocks[1].loaded
    flux_ssd.close(d)


def test_residents_for_a_memory_budget():
    assert flux_ssd.residents_for(3.0, [10**9] * 5, margin_gb=1.0) == 2
    assert flux_ssd.residents_for(0.5, [10**9] * 5) == 0



def test_blocks_from_a_copy_adaln_from_the_checkpoint(tmp_path):
    cfg, dit, poids = _model(tmp_path, seed=13)
    fast = tmp_path / "rapide"
    fast.mkdir()
    mx.save_safetensors(str(fast / "blocks.safetensors"),
                        {k: v for k, v in poids.items() if k.startswith("blocks.") and ".adaln_proj." not in k})
    args = _entries(cfg)
    cache = ModulationCache.build(dit, args[3], dtype=mx.float32)
    expected = dit(*args, modulation_cache=cache)
    mx.eval(expected)
    d = _stream_from(tmp_path, cfg, poids)
    flux_ssd.enable(d, tmp_path, blocks_dir=fast)
    cache2 = ModulationCache.build(d, args[3], dtype=mx.float32)
    output = d(*args, modulation_cache=cache2)
    mx.eval(output)
    for x, y in zip(expected, output):
        assert float(mx.max(mx.abs(x - y)).item()) == 0.0
    flux_ssd.close(d)
