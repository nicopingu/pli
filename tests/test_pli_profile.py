"""Tests for the tools/pli-profil launcher, without a model or actual PLI launch (standard library only).

    python3 -m pytest -q tests/test_pli_profile.py        ou        python3 -m unittest tests/test_pli_profile.py

Each test gives the launcher a temporary personal folder, a machine.env pointing to that folder, a memory,
a disk space and a simulated chip. The launch test replaces the pli command with a fake script that writes its
arguments and environment.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

DEPOT = Path(__file__).resolve().parents[1]
PROFILS = DEPOT / "templates" / "launch-profiles"
LAUNCHER = DEPOT / "tools" / "pli-profil"
NAMES = ("assistant-vocal", "code", "creation", "creation-lora", "petite-machine", "tout-inclus")


class Bench(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.machine = self.home / "machine.env"
        v = {
            "PLI_DONNEES": self.home / "pli",
            "PLI_BIN": self.home / "pli/venv/bin/pli",
            "PLI_TETE_MTP": self.home / "pli/models/mtp-head-4bit.safetensors",
            "PLI_CARTE_A1": self.home / "pli/models/qwen38_27b_d2048.npz",
            "PLI_VENV_AUDIO": self.home / "venvs/mlx-audio",
            "PLI_VENV_IMAGE": self.home / "venvs/mflux",
            "PLI_MODELE_IMAGE": self.home / "modeles/qwen21",
            "PLI_H3": self.home / "h3.c/h3",
            "PLI_MODELE_VIDEO": self.home / "modeles/h3",
            "PLI_LORA_IMAGE": self.home / "lora/image.safetensors",
            "PLI_LORA_VIDEO": self.home / "lora/video.safetensors",
            "PLI_FUSION_PYTHON": self.home / "venvs/fusion/bin/python",
            "PLI_FUSION_SCRIPT": self.home / "outils/fusion_lora_h3.py",
        }
        self.v = {k: str(p) for k, p in v.items()}
        self.machine.write_text("".join(f"{k}={p}\n" for k, p in self.v.items()))
        self.env = {k: x for k, x in os.environ.items() if not k.startswith(("PLI_", "HF_"))}
        self.env.update(HOME=str(self.home), HF_HUB_CACHE=str(self.home / "hf"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def create(self, *keys: str) -> None:
        """Creates the files named by these variables (and for a venv, its bin/python)."""

        for key in keys:
            p = Path(self.v[key])
            if key.startswith("PLI_VENV_"):
                p = p / "bin" / "python"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("")

    def create_all(self) -> None:
        self.create("PLI_VENV_AUDIO", "PLI_VENV_IMAGE", "PLI_MODELE_IMAGE", "PLI_H3", "PLI_MODELE_VIDEO",
                   "PLI_LORA_IMAGE", "PLI_LORA_VIDEO", "PLI_FUSION_PYTHON", "PLI_FUSION_SCRIPT")

    def launch(self, *args: str, ram: float = 64, disk: float = 1000, puce: str = "Apple M1 Ultra"):
        cmd = [sys.executable, str(LAUNCHER), *args[:1], "--machine", str(self.machine),
               "--simuler-ram-go", str(ram), "--simuler-disque-go", str(disk), "--simuler-puce", puce, *args[1:]]
        return subprocess.run(cmd, capture_output=True, text=True, env=self.env, check=False)

    def plan(self, name: str, *plus: str, **k) -> tuple[int, dict]:
        r = self.launch(name, "--plan-json", *plus, **k)
        self.assertIn(r.returncode, (0, 2), r.stderr)
        return r.returncode, json.loads(r.stdout)

    # ------------------------------------------------------------ list and --dry-run

    def test_list(self) -> None:
        r = subprocess.run([sys.executable, str(LAUNCHER), "--machine", str(self.machine)], capture_output=True,
                           text=True, env=self.env, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        for name in NAMES:
            self.assertIn(name, r.stdout)

    def test_dry_run_of_each_profile(self) -> None:
        self.create_all()
        for name in NAMES:
            with self.subTest(name=name):
                r = self.launch(name, "--dry-run")
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("nothing is launched", r.stdout)
                self.assertIn(" serve ", r.stdout)
        self.assertFalse((self.home / "pli" / "profils").exists(), "--dry-run must not write anything")

    def test_unknown_profile(self) -> None:
        r = self.launch("inexistant", "--dry-run")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown profile", r.stderr)

    # ------------------------------------------------------------ refus

    def test_memory_refusal(self) -> None:
        r = self.launch("code", "--dry-run", ram=32)
        self.assertEqual(r.returncode, 2)
        self.assertIn("memory: this profile requires 48 GB", r.stderr)
        self.assertIn("petite-machine", r.stderr)

    def test_memory_refusal_all_included_on_48(self) -> None:
        self.create_all()
        r = self.launch("tout-inclus", "--dry-run", ram=48)
        self.assertEqual(r.returncode, 2)
        self.assertIn("64 GB", r.stderr)

    def test_disk_refusal(self) -> None:
        r = self.launch("code", "--dry-run", disk=10)
        self.assertEqual(r.returncode, 2)
        self.assertIn("disk: ", r.stderr)

    def test_present_file_not_counted(self) -> None:
        _, before = self.plan("code")
        self.create("PLI_TETE_MTP")
        _, after = self.plan("code")
        self.assertAlmostEqual(before["besoin_disque_go"] - after["besoin_disque_go"], 1.1, places=3)

    def test_required_file_refusal(self) -> None:
        r = self.launch("creation", "--dry-run")              # no image model, no h3, no video model
        self.assertEqual(r.returncode, 2)
        self.assertIn("fichier requis absent", r.stderr)
        self.assertIn("introuvable", r.stderr)                # environnement mflux absent

    def test_forcer(self) -> None:
        code, plan = self.plan("code", "--forcer", ram=16)
        self.assertEqual(code, 0)
        self.assertTrue(plan["refus"])

    # ------------------------------------------------------------ settings chosen according to the machine

    def test_ultra_and_other_chip(self) -> None:
        _, ultra = self.plan("code")
        self.assertIn("m1-ultra", ultra["command"])
        self.assertIn("229376", ultra["command"])
        self.assertEqual(ultra["environnement"]["MLX_MAX_MB_PER_BUFFER"], "500")
        _, other = self.plan("code", puce="Apple M4 Max")
        self.assertNotIn("--profile", other["command"])
        self.assertNotIn("--context", other["command"])
        self.assertNotIn("MLX_MAX_MB_PER_BUFFER", other["environnement"])

    def test_machine_profile_auto_and_chosen(self) -> None:
        _, ultra = self.plan("code", puce="Apple M2 Ultra", ram=128)
        self.assertEqual(ultra["profil_machine"], "m1-ultra")
        _, small = self.plan("code", puce="Apple M1 Ultra", ram=48)      # Ultra under 64 GB: none (pli setup rule)
        self.assertEqual(small["profil_machine"], "")
        directory = self.home / "profils"
        directory.mkdir()
        p = json.loads((PROFILS / "code.json").read_text(encoding="utf-8"))
        p["machine_profile"] = "m1-ultra"
        (directory / "force.json").write_text(json.dumps(p), encoding="utf-8")
        p["machine_profile"] = "none"
        (directory / "sans.json").write_text(json.dumps(p), encoding="utf-8")
        p["machine_profile"] = "inexistant"
        (directory / "faux.json").write_text(json.dumps(p), encoding="utf-8")
        _, force = self.plan("force", "--dossier", str(directory), puce="Apple M4 Max")
        self.assertIn("m1-ultra", force["command"])
        self.assertIn("229376", force["command"])                      # the condition follows the machine profile
        _, no_model = self.plan("sans", "--dossier", str(directory))
        self.assertNotIn("--profile", no_model["command"])
        r = self.launch("faux", "--dry-run", "--dossier", str(directory))
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown machine profile", r.stderr)

    def test_each_profile_names_its_machine_profile(self) -> None:
        for path in PROFILS.glob("*.json"):
            self.assertIn("machine_profile", json.loads(path.read_text(encoding="utf-8")), path.name)

    def test_hybrid_draft_if_mtp_head(self) -> None:
        _, no_model = self.plan("code")
        self.assertNotIn("PLI_HYBRID", no_model["environnement"])
        self.create("PLI_TETE_MTP")
        _, with_ = self.plan("code")
        self.assertEqual(with_["environnement"]["PLI_HYBRID"], "1")
        self.assertEqual(with_["environnement"]["PLI_MTP_HEAD"], self.v["PLI_TETE_MTP"])

    def test_a1_only_on_ultra(self) -> None:
        self.create("PLI_CARTE_A1")
        _, ultra = self.plan("code")
        self.assertEqual(ultra["environnement"]["PLI_S3B_THRESHOLD"], "16384")
        _, other = self.plan("code", puce="Apple M4 Max")
        self.assertNotIn("PLI_A1_LSA_MAP", other["environnement"])

    def test_small_machine(self) -> None:
        code16, _ = self.plan("petite-machine", ram=16)
        self.assertEqual(code16, 2)
        _, p24 = self.plan("petite-machine", ram=24, puce="Apple M2 Pro")
        c = p24["command"]
        self.assertEqual(c[len(c) - 1 - c[::-1].index("--drafter") + 1], "none")
        _, p32 = self.plan("petite-machine", ram=32, puce="Apple M2 Max")
        c = p32["command"]
        self.assertEqual(c[len(c) - 1 - c[::-1].index("--drafter") + 1], "auto")    # the last value wins

    def test_options_appended_at_end(self) -> None:
        r = self.launch("code", "--plan-json", "--", "--port", "8081")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["command"][-2:], ["--port", "8081"])

    def test_environment_l_emporte(self) -> None:
        self.env["PLI_PORT"] = "9090"
        _, plan = self.plan("code")
        self.assertEqual(plan["command"][-2:], ["--port", "9090"])

    # ------------------------------------------------------------ generation configurations

    def test_catalogs_and_config_valid(self) -> None:
        """The written files pass the PLI validators (fils_image, fils_video, gen.config)."""

        self.create_all()
        mods = {}
        for name in ("fils_image", "fils_video"):
            spec = importlib.util.spec_from_file_location(f"_essai_{name}", DEPOT / "src/pli/gen" / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[f"_essai_{name}"] = mods[name]          # dataclass reads the class module
            spec.loader.exec_module(mods[name])
        sys.path.insert(0, str(DEPOT / "src"))
        try:
            from pli.gen.config import families_from
        finally:
            sys.path.pop(0)
        for name in ("assistant-vocal", "creation", "creation-lora", "tout-inclus"):
            with self.subTest(name=name):
                code, plan = self.plan(name)
                self.assertEqual(code, 0, plan["refus"])
                gen = plan["environnement"]["PLI_GEN_CONFIG"]
                self.assertEqual(plan["environnement"]["PLI_GEN"], "1")
                families = families_from(plan["files"][gen])
                for path, content in plan["files"].items():
                    base = os.path.basename(path)
                    if base.startswith("image"):
                        mods["fils_image"].validate_catalog(json.loads(json.dumps(content)))
                    elif base.startswith("video"):
                        mods["fils_video"].validate_catalog(json.loads(json.dumps(content)))
                    self.assertNotIn("${", json.dumps(content), "unreplaced variable")
                self.assertTrue(set(families) <= {"audio", "image", "video"})

    # ------------------------------------------------------------ lancement (faux pli)

    def test_launch_with_fake_pli(self) -> None:
        self.create_all()
        output = self.home / "argv.json"
        fake = Path(self.v["PLI_BIN"])
        fake.parent.mkdir(parents=True, exist_ok=True)
        fake.write_text("#!/bin/sh\n" + f'"{sys.executable}" -c \'import json,os,sys; json.dump({{"argv": sys.argv[1:], '
                        f'"env": dict(os.environ)}}, open("{output}", "w"))\' "$@"\n')
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        plus = () if platform.system() == "Darwin" else ("--forcer",)
        r = self.launch("tout-inclus", *plus)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        vu = json.loads(output.read_text())
        self.assertEqual(vu["argv"][:2], ["serve", "mlx-community/Qwen3.8-27B-4bit"])
        config = Path(vu["env"]["PLI_GEN_CONFIG"])
        self.assertTrue(config.is_file())
        self.assertEqual(set(json.loads(config.read_text())["families"]), {"audio", "image", "video"})
        self.assertTrue((self.home / "pli" / "sorties" / "videos").is_dir())


if __name__ == "__main__":
    unittest.main()
