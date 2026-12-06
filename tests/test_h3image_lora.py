"""PLI 7.6: LoRA for MiniMax-H3-Image run beside the 4-bit linears (gen/h3image_lora.py)."""

from __future__ import annotations

import types

import pytest

mx = pytest.importorskip("mlx.core")

from pli.gen import h3image_lora as L  # noqa: E402


def _file(tmp_path, keys):
    p = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(p), keys)
    return str(p)


def test_kohya_qkv_is_split_in_three(tmp_path):
    r, d, n = 2, 8, 6
    a = mx.ones((r, d)); b = mx.arange(3 * n * r, dtype=mx.float32).reshape(3 * n, r)
    p = _file(tmp_path, {"lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": a,
                            "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight": b,
                            "lora_unet_blocks_0_attn_qkv_proj.alpha": mx.array(4.0),
                            "lora_unet_blocks_1_mlp_fc2.lora_down.weight": a,
                            "lora_unet_blocks_1_mlp_fc2.lora_up.weight": b[:n]})
    j = L.read(p, mx)
    assert set(j) == {(0, "attn.to_q"), (0, "attn.to_k"), (0, "attn.to_v"), (1, "ff.net.2")}
    assert j[(0, "attn.to_k")][1].shape == (n, r) and j[(0, "attn.to_q")][2] == 2.0 and j[(1, "ff.net.2")][2] == 1.0
    assert mx.array_equal(j[(0, "attn.to_v")][1].astype(mx.float32), b[2 * n:]).item()


def test_peft_and_attached_then_removed(tmp_path):
    r, d = 2, 4
    p = _file(tmp_path, {"transformer.transformer_blocks.3.attn.to_out.0.lora_A.weight": mx.ones((r, d)),
                            "transformer.transformer_blocks.3.attn.to_out.0.lora_B.weight": mx.ones((d, r))})

    def base(x, layer):
        return x @ layer["weight"].T

    class DiT:
        def _load_block(self, i):
            return {name: {"weight": mx.eye(d, dtype=mx.bfloat16)} for name in L.LINEARS}

    module = types.SimpleNamespace(qlinear=base, DiT=DiT)
    x = mx.ones((1, d), dtype=mx.bfloat16)
    with L.attacher(module, [(p, 0.5)], mx):
        w = DiT()._load_block(3)
        y = module.qlinear(x, w["attn.to_out.0"])
        assert "lora" not in DiT()._load_block(2)["attn.to_out.0"]
    assert y.tolist() == [[5.0] * d]                 # x + 0.5 * (B (A x)) = 1 + 0.5 * 8
    assert "lora" not in DiT()._load_block(3)["attn.to_out.0"]      # taken off after the generation


def test_a_file_without_h3_key_is_refused(tmp_path):
    p = _file(tmp_path, {"lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": mx.ones((2, 2))})
    with pytest.raises(ValueError, match="no MiniMax-H3-Image LoRA key"):
        L.read(p, mx)
