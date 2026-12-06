"""Tests for tools/pli-lora-fusion on a fake tiny model (no real model, numpy only).

    python -m pytest -q tests/test_pli_lora_fusion.py      ou      python -m unittest tests.test_pli_lora_fusion
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools" / "pli-lora-fusion"


def write_safetensors(path: Path, tenseurs: dict[str, np.ndarray], meta: dict | None = None) -> None:
    header, data, pos = {}, b"", 0
    for name, t in tenseurs.items():
        b = np.ascontiguousarray(t, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [pos, pos + len(b)]}
        data += b
        pos += len(b)
    if meta:
        header["__metadata__"] = meta
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    header.pop("__metadata__", None)
    return {k: np.frombuffer(raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]], "<f4").reshape(v["shape"])
            for k, v in header.items()}


class Merge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.model = self.d / "modele"
        tdir = self.model / "FL2VA" / "transformer"
        tdir.mkdir(parents=True)
        (tdir / "config.json").write_text("{}")
        (self.model / "model_index.json").write_text("{}")
        self.W = {"blocks.0.attn.qkv_proj.weight": rng.standard_normal((768, 8)).astype(np.float32),   # 2 heads of 128
                  "blocks.0.attn.out_proj.weight": rng.standard_normal((8, 8)).astype(np.float32)}
        write_safetensors(tdir / "a.safetensors", self.W)
        self.other = {"blocks.1.mlp.fc2.weight": rng.standard_normal((8, 8)).astype(np.float32)}
        write_safetensors(tdir / "b.safetensors", self.other)
        self.rng = rng

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def launch(self, output: Path, *lora: str, trial: bool = False):
        cmd = [sys.executable, str(TOOL), str(self.model), str(output)]
        for x in lora:
            cmd += ["--lora", x]
        if trial:
            cmd.append("--essai")
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    def test_native_lora_with_alpha(self) -> None:
        A = self.rng.standard_normal((2, 8)).astype(np.float32)
        B = self.rng.standard_normal((8, 2)).astype(np.float32)
        lora = self.d / "natif.safetensors"
        write_safetensors(lora, {"blocks.0.attn.out_proj.lora_A.weight": A, "blocks.0.attn.out_proj.lora_B.weight": B,
                                  "blocks.0.attn.out_proj.alpha": np.array(4.0, np.float32)})
        output = self.d / "sortie"
        r = self.launch(output, f"{lora}@0.5")
        self.assertEqual(r.returncode, 0, r.stderr)
        t = output / "FL2VA" / "transformer"
        merge = read_safetensors(t / "a.safetensors")
        expected = self.W["blocks.0.attn.out_proj.weight"] + 0.5 * (4.0 / 2) * (B @ A)
        np.testing.assert_allclose(merge["blocks.0.attn.out_proj.weight"], expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(merge["blocks.0.attn.qkv_proj.weight"], self.W["blocks.0.attn.qkv_proj.weight"])
        self.assertTrue((t / "b.safetensors").is_symlink(), "an untouched file remains a symlink")
        self.assertTrue((output / "model_index.json").is_symlink())
        meta = json.loads((output / "fusion_lora_h3.json").read_text())
        self.assertEqual(meta["transformer"], "FL2VA/transformer")
        self.assertEqual(meta["loras"], [{"file": str(lora), "force": 0.5}])

    def test_qkv_comfy_permute(self) -> None:
        """Comfy LoRA stores qkv contiguously (p*256 + h*128 + d); native interleaves by head (h*384 + p*128 + d)."""

        A = self.rng.standard_normal((2, 8)).astype(np.float32)
        B = self.rng.standard_normal((768, 2)).astype(np.float32)
        lora = self.d / "comfy.safetensors"
        write_safetensors(lora, {"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": A,
                                  "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": B})
        output = self.d / "sortie"
        r = self.launch(output, str(lora))
        self.assertEqual(r.returncode, 0, r.stderr)
        merge = read_safetensors(output / "FL2VA" / "transformer" / "a.safetensors")["blocks.0.attn.qkv_proj.weight"]
        delta = B @ A                                          # alpha absent: alpha = rank, scale 1
        n = np.arange(768)
        h, rest = n // 384, n % 384
        p, d = rest // 128, rest % 128
        expected = self.W["blocks.0.attn.qkv_proj.weight"] + delta[p * 256 + h * 128 + d]
        np.testing.assert_allclose(merge, expected, rtol=1e-5, atol=1e-5)

    def test_trial_writes_nothing(self) -> None:
        lora = self.d / "natif.safetensors"
        write_safetensors(lora, {"blocks.0.attn.out_proj.lora_A.weight": np.ones((1, 8), np.float32),
                                  "blocks.0.attn.out_proj.lora_B.weight": np.ones((8, 1), np.float32)})
        output = self.d / "sortie"
        r = self.launch(output, str(lora), trial=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--essai", r.stdout)
        self.assertFalse(output.exists())

    def test_unknown_key_refused(self) -> None:
        lora = self.d / "faux.safetensors"
        write_safetensors(lora, {"blocks.0.attn.absent.lora_A.weight": np.ones((1, 8), np.float32),
                                  "blocks.0.attn.absent.lora_B.weight": np.ones((8, 1), np.float32)})
        output = self.d / "sortie"
        r = self.launch(output, str(lora))
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUS", r.stderr)
        self.assertFalse(output.exists())

    def test_non_empty_output_refused(self) -> None:
        lora = self.d / "natif.safetensors"
        write_safetensors(lora, {"blocks.0.attn.out_proj.lora_A.weight": np.ones((1, 8), np.float32),
                                  "blocks.0.attn.out_proj.lora_B.weight": np.ones((8, 1), np.float32)})
        output = self.d / "sortie"
        output.mkdir()
        (output / "x").write_text("")
        r = self.launch(output, str(lora))
        self.assertEqual(r.returncode, 2)
        self.assertIn("sortie non vide", r.stderr)


if __name__ == "__main__":
    unittest.main()
