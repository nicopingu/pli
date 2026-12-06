"""Tests for tools/pli-lora-image on tiny fake LoRAs (numpy only, no model)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "pli-lora-image"


def write(path: Path, tenseurs: dict, meta: dict | None = None, dtype: str = "F32") -> None:
    header, body, pos = {}, b"", 0
    for name, t in tenseurs.items():
        t = np.asarray(t, np.float32)
        if dtype == "BF16" and not name.endswith(".alpha"):
            b = (t.view(np.uint32) >> 16).astype("<u2").tobytes()       # valeurs choisies exactes en bf16
            dt = "BF16"
        else:
            b, dt = t.astype("<f4").tobytes(), "F32"
        header[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [pos, pos + len(b)]}
        body += b
        pos += len(b)
    if meta:
        header["__metadata__"] = meta
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)


def read(path: Path) -> dict:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    assert "__metadata__" not in header
    output = {}
    for k, v in header.items():
        b = raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]
        x = (np.frombuffer(b, "<f4") if v["dtype"] == "F32"
             else (np.frombuffer(b, "<u2").astype(np.uint32) << 16).view(np.float32))
        output[k] = (v["dtype"], x.reshape(v["shape"]))
    return output


def launch(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, check=False)


A = np.array([[1.0, 2.0, 0.5, -1.0], [0.25, -2.0, 4.0, 1.0]], np.float32)          # rank 2, input 4
B = np.array([[1.0, -1.0], [2.0, 0.5], [0.0, 3.0]], np.float32)                   # sortie 3


def test_down_up_with_alpha_folded_into_lora_b(tmp_path):
    entry, output = tmp_path / "a.safetensors", tmp_path / "out" / "b.safetensors"
    write(entry, {"transformer_blocks.0.attn.to_q.lora.down.weight": A,
                    "transformer_blocks.0.attn.to_q.lora.up.weight": B,
                    "transformer_blocks.0.attn.to_q.alpha": np.array(1.0, np.float32)})
    r = launch(entry, output)
    assert r.returncode == 0, r.stderr
    t = read(output)
    assert set(t) == {"transformer_blocks.0.attn.to_q.lora_A.weight", "transformer_blocks.0.attn.to_q.lora_B.weight"}
    np.testing.assert_array_equal(t["transformer_blocks.0.attn.to_q.lora_A.weight"][1], A)
    np.testing.assert_array_equal(t["transformer_blocks.0.attn.to_q.lora_B.weight"][1], B * 0.5)    # alpha 1 / rang 2


def test_peft_alpha_from_metadata_and_bf16_kept(tmp_path):
    entry, output = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    meta = {"lora_adapter_metadata": json.dumps({"transformer.lora_alpha": 8})}
    write(entry, {"x.lora_A.weight": A, "x.lora_B.weight": B}, meta, dtype="BF16")
    r = launch(entry, output)
    assert r.returncode == 0, r.stderr
    t = read(output)
    assert t["x.lora_B.weight"][0] == "BF16"
    np.testing.assert_array_equal(t["x.lora_B.weight"][1], B * 4.0)                  # alpha 8 / rang 2


def test_without_alpha_scale_one_and_trial_writes_nothing(tmp_path):
    entry, output = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    write(entry, {"x.lora_down.weight": A, "x.lora_up.weight": B})
    r = launch(entry, output, "--essai")
    assert r.returncode == 0 and "--essai" in r.stdout and not output.exists()
    assert launch(entry, output).returncode == 0
    np.testing.assert_array_equal(read(output)["x.lora_B.weight"][1], B)


@pytest.mark.parametrize("tenseurs, meta, pattern", [
    ({"x.lora_A.weight": A, "x.lora_B.weight": B, "x.autre.weight": A}, None, "unexpected"),
    ({"x.lora_A.weight": A}, None, "incomplete pairs"),
    ({"x.lora_A.weight": A, "x.lora_B.weight": B},
     {"lora_adapter_metadata": json.dumps({"transformer.use_rslora": True})}, "rslora"),
])
def test_refusal_without_writing_anything(tmp_path, tenseurs, meta, pattern):
    entry, output = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    write(entry, tenseurs, meta)
    r = launch(entry, output)
    assert r.returncode == 2 and pattern in r.stderr and not output.exists()


def test_existing_output_refused(tmp_path):
    entry, output = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    write(entry, {"x.lora_A.weight": A, "x.lora_B.weight": B})
    output.write_bytes(b"x")
    r = launch(entry, output)
    assert r.returncode == 2 and "already exists" in r.stderr
