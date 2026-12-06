"""PLI 7.6.7: h3.c's --layers (blocks skipped by AdaLN gate) and --core-reuse (block stack every N steps) in h3mlx."""

from __future__ import annotations

import mlx.core as mx
import pytest

from pli.gen.h3mlx import layers, flux_ssd
from pli.gen.h3mlx.adaln import ModulationCache
from pli.gen.h3mlx.dit import MiniMaxH3DiT
from tests.test_h3mlx_flux_ssd import _entries, _stream_from, _model


class _Table:
    def __init__(self, gates):
        z = mx.zeros((3, 4))
        self.tables = [(z, z, mx.full((3, 4), g), z, z, mx.full((3, 4), g)) for g in gates]


def test_uniform_choice_is_h3cs():
    assert set(range(50)) - layers.uniformes(50, 45) == {5, 15, 25, 35, 45}
    assert 0 in layers.uniformes(50, 10) and 49 in layers.uniformes(50, 10)


def test_gate_ranking_keeps_the_first_two_and_the_last():
    gates = [0.01, 0.02, 0.5, 0.1, 0.9, 0.3, 0.05, 0.001]       # blocks 0, 1 and 7 are the smallest: kept anyway
    running = layers.by_gates(_Table(gates), 5)
    assert running == {0, 1, 2, 4, 7}                             # 6 (0.05) and 3 (0.1) skipped
    assert layers.choose(_Table(gates), 8) is None
    with pytest.raises(ValueError):
        layers.choose(_Table(gates), 2)


def test_skipped_block_equals_a_block_with_closed_gates(tmp_path):
    cfg, dit, _ = _model(tmp_path, seed=5)
    args = _entries(cfg)
    cache = ModulationCache.build(dit, args[3], dtype=mx.float32)
    t = list(cache.tables[1])
    t[2], t[5] = mx.zeros_like(t[2]), mx.zeros_like(t[5])        # gates of block 1 closed: it adds nothing
    ferme = ModulationCache([cache.tables[0], tuple(t)], cache.timesteps)
    expected = dit(*args, modulation_cache=ferme)
    object.__setattr__(dit, "_pli_actifs", {0})
    output = dit(*args, modulation_cache=cache)
    mx.eval(expected, output)
    for a, b in zip(expected, output):
        assert mx.allclose(a, b, atol=1e-6).item()


def test_core_reuse_runs_the_stack_every_n_calls_and_at_the_last(tmp_path):
    cfg, dit, _ = _model(tmp_path, seed=6)
    args = _entries(cfg)
    cache = ModulationCache.build(dit, args[3], dtype=mx.float32)
    full = dit(*args, modulation_cache=cache)
    appels = []

    class Counter:
        def __init__(self, b):
            self.b = b

        def __call__(self, *a, **k):
            appels.append(1)
            return self.b(*a, **k)
    vrais = list(dit.blocks)
    dit.blocks = [Counter(b) for b in vrais]
    core = {"interval": 3, "res": None, "n": 0, "last": False}
    object.__setattr__(dit, "_pli_core", core)
    sorties = []
    for i in range(5):
        core["last"] = i == 4
        sorties.append(dit(*args, modulation_cache=cache))
        mx.eval(sorties[-1])
    # stack run at calls 0, 3 and 4 (the last): 3 runs of the 2 blocks
    assert len(appels) == 3 * len(vrais)
    for s in sorties:                                          # same input: adding the kept effect gives the full output
        for a, b in zip(full, s):
            assert mx.allclose(a, b, atol=1e-5).item()


def test_streamed_blocks_skip_what_is_not_run(tmp_path):
    cfg, dit, poids = _model(tmp_path, seed=7)
    args = _entries(cfg)
    cache = ModulationCache.build(dit, args[3], dtype=mx.float32)
    object.__setattr__(dit, "_pli_actifs", {0})
    expected = dit(*args, modulation_cache=cache)
    mx.eval(expected)
    d = _stream_from(tmp_path, cfg, poids)
    flux_ssd.enable(d, tmp_path)
    cache2 = ModulationCache.build(d, args[3], dtype=mx.float32)
    before = flux_ssd.read_gib(d)
    r = flux_ssd.keep(d, {0})
    assert r["blocks"] == 1
    object.__setattr__(d, "_pli_actifs", {0})
    for _ in range(2):
        output = d(*args, modulation_cache=cache2)
        mx.eval(output)
        for a, b in zip(expected, output):
            assert float(mx.max(mx.abs(a - b)).item()) == 0.0
    tokens_read = d._flux_ssd[0].tokens_read + d._flux_ssd[1].tokens_read
    assert before == 0 and tokens_read == 2 * d.blocks[0].body.nbytes()     # block 1 never read
    flux_ssd.close(d)


def test_resident_skipped_blocks_are_dropped(tmp_path):
    cfg, dit, _ = _model(tmp_path, seed=8)
    from mlx.utils import tree_flatten
    freed = layers.alleger(dit, {0})
    assert freed > 0
    assert all(a.size == 1 for _, a in tree_flatten(dit.blocks[1].parameters()))
    assert any(a.size > 1 for _, a in tree_flatten(dit.blocks[0].parameters()))
