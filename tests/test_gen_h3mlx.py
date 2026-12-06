"""PLI 7: the MLX video engine behind h3.c's command line (gen/h3mlx_cli.py): LoRA beside the matmuls, progress."""

import sys

import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn                                    # noqa: E402
from mlx.utils import tree_flatten                    # noqa: E402

from pli.gen import h3mlx_cli as cli                  # noqa: E402
from pli.gen.h3mlx.config import DiTConfig            # noqa: E402
from pli.gen.h3mlx.dit import MiniMaxH3DiT            # noqa: E402


def tiny():
    hidden = 64
    return MiniMaxH3DiT(DiTConfig(hidden_size=hidden, num_layers=2, token_refiner_num_layers=2, num_attention_heads=4,
                                  attention_head_dim=16, ffn_hidden_size=32, latents_dim=4, audio_latents_dim=8,
                                  patch_size=(1, 2, 2), text_dim=32, timestep_input_dim=16, time_embed_hidden_size=hidden,
                                  time_embed_dim=32, adaln_out_features=6 * 3 * hidden, final_adaln_out_features=2 * hidden,
                                  rope_inv_freq_len=2))


def first_linear(model):
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.QuantizedLinear)) and name.startswith("blocks."):
            return name, m
    raise AssertionError("no linear")


def test_lora_beside_a_matmul_adds_force_up_down(tmp_path):
    model = tiny()
    mx.eval(model.parameters())
    name, lin = first_linear(model)
    output_dim, input_dim = lin.weight.shape
    up = mx.random.normal((output_dim, 2)).astype(mx.bfloat16)
    down_t = mx.random.normal((input_dim, 2)).astype(mx.bfloat16)
    f = tmp_path / "l.safetensors"
    mx.save_safetensors(str(f), {f"{name}.weight.lora_up": up, f"{name}.weight.lora_down_t": down_t,
                                 "inconnu.weight.lora_up": up, "inconnu.weight.lora_down_t": down_t})
    x = mx.random.normal((3, input_dim))
    before = lin(x)
    assert cli.apply_lora(model, [(str(f), 0.5)]) == 1
    parent, attr = cli._module(model, name)
    envelope = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
    expected = before + 0.5 * ((x @ down_t.astype(x.dtype)) @ up.T.astype(x.dtype))
    assert mx.allclose(envelope(x), expected, atol=1e-2).item()
    # two LoRA files on the same target add up
    modele2 = tiny()
    mx.eval(modele2.parameters())
    assert cli.apply_lora(modele2, [(str(f), 1.0), (str(f), 1.0)]) == 1


def test_progress_counts_each_forward(capsys):
    class Fake(nn.Module):
        def __call__(self, x):
            return x * 2
    m = Fake()
    cli.follow_steps(m, 3)
    m(mx.array([1.0]))
    m(mx.array([1.0]))
    err = capsys.readouterr().err
    assert "denoise 1/3" in err and "denoise 2/3" in err and isinstance(m, Fake)


def test_h3_command_line_is_accepted():
    a = cli.parser().parse_args(["-d", "/x", "-p", "chat", "-o", "/t.mp4", "--width", "512", "--height", "512",
                                  "--frames", "22", "--steps", "8", "--seed", "3", "--lora", "/l.st@0.7", "--lora", "/m.st",
                                  "--ssd-streaming", "--te-bits", "4"])
    assert a.frames == 22 and a.te_bits == 4 and a.lora == ["/l.st@0.7", "/m.st"]
    assert cli.read_lora("/l.st@0.7") == ("/l.st", 0.7) and cli.read_lora("/m.st") == ("/m.st", 1.0)


def test_d_takes_the_root_or_the_fl2va_folder(tmp_path):
    (tmp_path / "FL2VA" / "text_encoder").mkdir(parents=True)
    assert cli.fl2va_dir(str(tmp_path)) == tmp_path / "FL2VA"
    assert cli.fl2va_dir(str(tmp_path / "FL2VA")) == tmp_path / "FL2VA"
