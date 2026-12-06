"""Streaming of the FLUX 3 Klein weights from the SSD (gen/image_flux_stream.py) on a toy model, and the catalogue keys."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

import pli
from pli.gen import child_image

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
np = pytest.importorskip("numpy")

PATH = Path(pli.__file__).resolve().parent / "gen" / "image_flux_stream.py"
spec = importlib.util.spec_from_file_location("image_flux_stream_test", PATH)
S = importlib.util.module_from_spec(spec)
sys.modules["image_flux_stream_test"] = S           # before the execution: the dataclasses look their module up
spec.loader.exec_module(S)


class Attention(nn.Module):
    def __init__(self, lora=False):
        super().__init__()
        self.to_q = Lora() if lora else nn.Linear(8, 8, bias=False)
        self.to_out = nn.Linear(8, 8, bias=False)

    def __call__(self, x):
        return self.to_out(self.to_q(x))


class Lora(nn.Module):
    """Same shape as mflux LoRALinear: the base Linear is called « linear », the adapter is small."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8, bias=False)
        self.lora_A = mx.ones((8, 2)) * 0.01
        self.lora_B = mx.ones((2, 8)) * 0.02

    def __call__(self, x):
        return self.linear(x) + x @ self.lora_A @ self.lora_B


class Block(nn.Module):
    def __init__(self, lora=False):
        super().__init__()
        self.attn = Attention(lora)
        self.ff = nn.Linear(8, 8, bias=False)

    def __call__(self, x):
        return x + self.attn(x) + self.ff(x)


def _weights(block, i):
    """Random bfloat16 weights, saved under the diffusers names (to_out.0)."""
    return {f"blk.{i}.attn.to_q.weight": mx.random.normal((8, 8)).astype(mx.bfloat16),
            f"blk.{i}.attn.to_out.0.weight": mx.random.normal((8, 8)).astype(mx.bfloat16),
            f"blk.{i}.ff.weight": mx.random.normal((8, 8)).astype(mx.bfloat16)}


def _load(block, poids, i):
    block.update({"attn": {"to_q": {"weight": poids[f"blk.{i}.attn.to_q.weight"]} if not hasattr(block.attn.to_q, "linear")
                          else {"linear": {"weight": poids[f"blk.{i}.attn.to_q.weight"]}},
                          "to_out": {"weight": poids[f"blk.{i}.attn.to_out.0.weight"]}},
                 "ff": {"weight": poids[f"blk.{i}.ff.weight"]}})


@pytest.fixture
def directory(tmp_path):
    mx.random.seed(1)
    poids = {}
    for i in range(3):
        poids.update(_weights(None, i))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), poids)
    return tmp_path, poids


def test_index_and_bfloat16_read(directory):
    d, poids = directory
    index = S.Index(str(d))
    assert set(index.tenseurs) == set(poids)
    t = index.tenseurs["blk.1.ff.weight"]
    read_from = S.to_mlx(S.read_tensor(t), t[3])
    assert read_from.dtype == mx.bfloat16 and bool(mx.array_equal(read_from, poids["blk.1.ff.weight"]))


@pytest.mark.parametrize("lora", [False, True])
def test_block_same_output_and_weights_released(directory, lora):
    d, poids = directory
    index = S.Index(str(d))
    x = mx.random.normal((1, 4, 8)).astype(mx.bfloat16)
    ref = [Block(lora) for _ in range(3)]
    for i, b in enumerate(ref):
        _load(b, poids, i)
    expected = x
    for b in ref:
        expected = b(expected)
    mx.eval(expected)

    vrais = [Block(lora) for _ in range(3)]
    for i, b in enumerate(vrais):
        _load(b, poids, i)
    prep = [S._preparer(b, f"blk.{i}.", index) for i, b in enumerate(vrais)]
    # every large parameter found in the checkpoint; only the adapter stays (no tensor for it)
    assert all(len(p[0]) == 3 for p in prep)
    assert all((p[2] > 0) == lora for p in prep)
    flux = S.Flux([p[1] for p in prep], depth=2, cyclic=True)
    envelopes = [S.Block(b, flux, i, p[0], p[1]) for i, (b, p) in enumerate(zip(vrais, prep))]
    for cycle in range(2):                                   # two denoising steps: the first block follows the last
        output = x
        for e in envelopes:
            output = e(output)
        assert bool(mx.array_equal(output, expected))
    for b in vrais:                                          # weights released between two calls
        assert b.ff.weight.shape == (1,)
    assert flux.tokens_read == 2 * sum(t[2] for p in prep for t in p[1])
    flux.end()
    assert not flux._futurs and flux._pool is None


def test_end_clears_the_read_ahead(directory):
    d, _ = directory
    index = S.Index(str(d))
    chunks = [[index.tenseurs[f"blk.{i}.ff.weight"]] for i in range(3)]
    flux = S.Flux(chunks, depth=2, cyclic=False)
    flux.take(0)
    assert set(flux._futurs) <= {1, 2}
    flux.end()
    assert not flux._futurs
    flux.take(2)                                          # usable again after fin(), no cycle at the end
    assert not flux._futurs
    flux.end()


def test_parameter_without_tensor_stays_in_memory(directory):
    d, poids = directory
    index = S.Index(str(d))
    b = Block(False)
    _load(b, poids, 0)
    b.ff.weight = mx.zeros((8, 7), dtype=mx.bfloat16)        # shape the checkpoint does not know: stays resident
    paths, tenseurs, restes = S._preparer(b, "blk.0.", index)
    assert "ff.weight" not in paths and restes == 8 * 7 * 2 and len(paths) == 2


def test_catalog_disk_stream():
    base = {"class": "flux3klein", "path": "/x"}
    ok = child_image.validate_catalog({"models": {"k": {**base, "stream_disk": True, "stream_depth": 3}}})
    assert ok["models"]["k"]["stream_disk"] is True
    assert "stream_disk" not in child_image.validate_catalog({"models": {"k": dict(base)}})["models"]["k"]
    for mauvais in ({"stream_disk": 1}, {"stream_disk": True, "low_ram": True}, {"stream_disk": True, "quantize": 8},
                    {"stream_disk": True, "stream_depth": 0}, {"stream_depth": True}):
        with pytest.raises(ValueError):
            child_image.validate_catalog({"models": {"k": {**base, **mauvais}}})
    with pytest.raises(ValueError):
        child_image.validate_catalog({"models": {"q": {"class": "qwen21", "path": "/x", "stream_disk": True}}})
