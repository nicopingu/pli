"""PLI 7.6.12: text LoRA served without fusion (additions/lora_text.py): module calls and the row kernels' projections
add the same low-rank term as mlx-lm's LoRALinear."""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from pli.additions import lora_text  # noqa: E402
from pli.kernels.qwen.dense.v1 import row_matmul  # noqa: E402


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.QuantizedLinear(256, 128, bias=False, group_size=64, bits=4)
        self.k_proj = nn.QuantizedLinear(256, 64, bias=False, group_size=64, bits=4)


class _Core(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_Block(), _Block()]


def _adapter(tmp_path, rank=4, scale=2.0):
    mx.random.seed(0)
    w = {"language_model.model.layers.1.self_attn.q_proj.lora_a": mx.random.normal((256, rank)) * 0.1,
         "language_model.model.layers.1.self_attn.q_proj.lora_b": mx.random.normal((rank, 128)) * 0.1}
    mx.save_safetensors(str(tmp_path / "adapters.safetensors"), w)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": rank, "scale": scale}}))
    return w


def test_attach_matches_layers_by_their_suffix_and_adds_scale_times_xab(tmp_path):
    core = _Core()
    core.layers[1].self_attn = _Block()                    # the adapter names layers.1.self_attn.q_proj
    w = _adapter(tmp_path)
    x = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    q = core.layers[1].self_attn.q_proj
    base = q(x)
    done = lora_text.attach(core, tmp_path)
    assert done["adapted"] == 1 and done["missing"] == [] and done["scale"] == 2.0
    a = w["language_model.model.layers.1.self_attn.q_proj.lora_a"].astype(mx.bfloat16)
    b = w["language_model.model.layers.1.self_attn.q_proj.lora_b"].astype(mx.bfloat16)
    want = base + 2.0 * ((x @ a) @ b)
    got = q(x)
    assert isinstance(q, nn.QuantizedLinear)               # stacks and kernels still see a quantized linear
    assert mx.allclose(got.astype(mx.float32), want.astype(mx.float32), atol=2e-2).item()


def test_row_projection_adds_the_same_term_as_the_module_call(tmp_path, monkeypatch):
    monkeypatch.setattr(row_matmul, "BACKEND", lambda x, w, s, b, g, n: mx.quantized_matmul(
        x, w, s, b, transpose=True, group_size=g, bits=n))
    core = _Core()
    core.layers[1].self_attn = _Block()
    _adapter(tmp_path)
    lora_text.attach(core, tmp_path)
    q = core.layers[1].self_attn.q_proj
    x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    row = row_matmul.project(q, x)
    call = q(x)
    assert mx.allclose(row.astype(mx.float32), call.astype(mx.float32), atol=5e-2).item()


def test_a_stack_adds_each_member_its_term_and_zeros_for_the_others(tmp_path):
    core = _Core()
    core.layers[1].self_attn = _Block()
    _adapter(tmp_path)
    lora_text.attach(core, tmp_path)
    blk = core.layers[1].self_attn
    x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    d = lora_text.delta_stack([blk.q_proj, blk.k_proj], x, (128, 64))
    assert d.shape == (1, 2, 192)
    assert mx.all(d[..., 128:] == 0).item()
    assert mx.allclose(d[..., :128], lora_text.delta(blk.q_proj, x)).item()
    assert lora_text.delta_stack([blk.k_proj], x, (64,)) is None


def test_a_layer_behind_a_plain_hook_is_still_adapted(tmp_path):
    class _Hook:                                           # DFlash's _LayerHook: a plain object holding the layer
        def __init__(self, layer):
            self._layer = layer

        def __getattr__(self, name):
            return getattr(self._layer, name)

    core = _Core()
    core.layers[1].self_attn = _Block()
    core.layers[1] = _Hook(core.layers[1])
    _adapter(tmp_path)
    done = lora_text.attach(core, tmp_path)
    assert done["adapted"] == 1 and done["missing"] == []
