"""Family settings (docs/reglages.md): table, pli.toml, --family.setting, priorities, config:* commands.

Key test: the production configuration (.env files read like the launcher, config.yaml options) and the pli.toml
derived from ``pli config:import-env`` yield the same PLI_* environment variable by variable and the same arguments.
Cleaned copies from tests/fixtures/reglages are used everywhere; ``REGLAGES_PROD=<servers directory>`` reruns the test
on the real machine files (read-only). No model is loaded.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shlex
from pathlib import Path

import pytest

from pli import cli
from pli.config import commands, settings as R
from pli.additions import env_names

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures" / "reglages"


def _script():
    path = ROOT / "tools" / "pli-reglages-inventaire"
    loader = importlib.machinery.SourceFileLoader("pli_reglages_inventaire", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------------------------ the table
def test_table_follows_code():
    """table.json is the one produced by the script today (otherwise: rerun tools/pli-reglages-inventaire)."""

    expected = _script().build_table()
    assert json.loads(R.TABLE.read_text()) == json.loads(json.dumps(expected))


def test_unique_keys_and_names():
    regs = R.settings()
    keys = [r["key"] for r in regs]
    assert len(keys) == len(set(keys))
    assert all(r["family"] in R.families() and r["key"].startswith(r["family"] + ".") for r in regs)
    names = [r["variable"] for r in regs if r["source"] == "variable"]
    names += [r["alias"] for r in regs if r.get("alias")]
    names += [r["variable"] for r in regs if r["source"] == "option" and r["variable"]]
    assert len(names) == len(set(names))
    # no name derived from a key is the old name of another variable
    for r in regs:
        a = r.get("alias") if r["source"] == "variable" else r.get("variable")
        if a in env_names.NEW_NAME:
            assert R.by_variable(env_names.NEW_NAME[a]) is r


def test_each_variable_read_and_each_old_name_has_a_key():
    for old, nine in env_names.RENAMED:
        assert R.by_variable(nine) is not None, nine


def test_new_code_stays_out_of_checkpoint_key():
    from pli.additions import code_key

    hashes = {p.relative_to(code_key.ROOT).as_posix() for p in code_key.files()}
    assert not any(h.startswith("config/") for h in hashes)
    assert "cli.py" not in hashes and "cli_args.py" not in hashes


def test_m1_ultra_profile_values_valid():
    from pli.additions import profiles

    for family in (None, "qwen3_5", "qwen3_5_moe"):
        env: dict[str, str] = {}
        profiles.apply("m1-ultra", family, environ=env)
        errors, avert = commands.check_all({}, env)
        assert errors == [] and avert == []


# ------------------------------------------------------------------------------------------------ equivalence
BASE = {"HOME": "/home/exemple", "PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "PLI_NO_UPDATE_CHECK": "1",
        "PYTHONUNBUFFERED": "1"}


def _like_launcher(files: list[Path]) -> dict[str, str]:
    """pli.sh: exported base, ``set -a; . pli.env; . pli-NOM.env``, then the pli import (old names)."""

    env = dict(BASE)
    env.update(R.read_shell_env(files))
    env_names.apply(env)
    return env


def _options(path: Path) -> tuple[str, list[str]]:
    tokens = shlex.split(path.read_text())
    return tokens[0], tokens[1:]


def _parse(argv: list[str], defaults: dict | None = None):
    parser = cli.build_parser()
    if defaults:
        cli.serve_parser(parser).set_defaults(**defaults)
    ns = vars(parser.parse_args(argv))
    ns.pop("func")
    return ns


def _prove(files: list[Path], options: list[str], model: str, tmp_path: Path) -> dict:
    """Production against pli.toml: same environment and same arguments. Returns the report."""

    from pli.additions import code_key

    before = _like_launcher(files)
    argv_before = ["serve", model, *options, "--host", "127.0.0.1", "--port", "9080", "--no-update-check"]
    args_before = _parse(argv_before)

    # the pli.toml derived by config:import-env from the same files and same options
    toml = tmp_path / "pli.toml"
    ns = cli.build_parser().parse_args(["config:import-env", *map(str, files), "--options", shlex.join(options),
                                        "-o", str(toml)])
    assert ns.func(ns) == 0
    after = dict(BASE)
    after["PLI_CONFIG"] = str(toml)
    env_names.apply(after)
    prep = R.preparer(["serve", model, "--host", "127.0.0.1", "--port", "9080", "--no-update-check"], after)
    args_after = _parse(prep.argv, prep.defaults)

    # 1. each variable read by the code: same value (or absent on both sides)
    lues = [r["variable"] for r in R.settings() if r["source"] == "variable"]
    diff = {v: (before.get(v), after.get(v)) for v in lues if before.get(v) != after.get(v)}
    assert diff == {}
    # 2. the only extra variables before are the old names (not read by the code); nothing extra after
    assert set(before) - set(after) <= set(env_names.NEW_NAME)
    assert set(after) - set(before) == set()
    for k in set(before) & set(after):
        assert before[k] == after[k], k
    # 3. same PLI_* settings seen by the checkpoint key, same fingerprint
    assert env_names.pli_settings(before) == env_names.pli_settings(after)
    assert code_key.settings_fingerprint(before) == code_key.settings_fingerprint(after)
    # 4. same pli serve arguments
    assert args_before == args_after
    return {"variables": len([v for v in lues if v in before]), "old": sorted(set(before) - set(after)),
            "options": sum(1 for k in args_before if args_before[k] != _parse(["serve", model])[k])}


@pytest.mark.parametrize("service", ["27b", "35b"])
def test_cleaned_production_and_pli_toml_give_the_same_environment(service, tmp_path):
    model, options = _options(FIX / f"options-{service}.txt")
    count = _prove([FIX / "commun.env", FIX / f"{service}.env"], options, model, tmp_path)
    assert count["variables"] >= (60 if service == "27b" else 18)


@pytest.mark.skipif(not os.environ.get("REGLAGES_PROD"), reason="REGLAGES_PROD=<servers directory> for real production")
@pytest.mark.parametrize("service", ["27b", "35b"])
def test_true_production(service, tmp_path):
    root = Path(os.environ["REGLAGES_PROD"]).expanduser()
    lines = (root / "protocole" / "config.yaml").read_text().splitlines()
    i = next(i for i, l in enumerate(lines) if l.strip() == "${proto}/pli.sh " + service + " ${PORT}")
    removal = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    pris = []
    for l in lines[i + 1:]:
        if not l.startswith(removal) or not l.strip():
            break
        pris.append(l.strip())
    tokens = shlex.split(" ".join(pris))
    files = [root / "pli" / "pli.env", root / "pli" / f"pli-{service}.env"]
    count = _prove([f for f in files if f.is_file()], tokens[1:], tokens[0], tmp_path)
    print(f"\n[{service}] {count['variables']} variables lues identiques, {count['options']} options identiques, "
          f"old names only before: {len(count['old'])}")


def test_without_anything_environment_and_arguments_do_not_changed():
    env = _like_launcher([FIX / "commun.env", FIX / "27b.env"])
    copy = dict(env)
    model, options = _options(FIX / "options-27b.txt")
    argv = ["serve", model, *options]
    prep = R.preparer(argv, env)
    assert prep.argv == argv and prep.defaults == {} and env == copy
    assert prep.of_file == prep.of_the_line == prep.aliases == 0
    assert ("PLI_ARBITRE", "PLI_ARBITER") in prep.old


def test_old_names_warning_single_line():
    env = {"PLI_ARBITRE": "1", "PLI_ARBITER": "1"}
    prep = R.preparer(["serve", "/m"], env)
    lines: list[str] = []
    prep.announce(lines.append)
    assert len(lines) == 1
    assert "PLI_ARBITRE (-> PLI_ARBITER, parallele.arbiter)" in lines[0]


# ------------------------------------------------------------------------------------------------ priorities
def test_order_option_variable_file_profile_default(tmp_path):
    toml = tmp_path / "pli.toml"
    toml.write_text("[arbres]\ndeltanet = 2\n[ane]\nblocks = 1\n[cache]\ncontext = 1000\nspill_gib = 4\n")
    # pli.toml only
    env = {"PLI_CONFIG": str(toml)}
    prep = R.preparer(["serve", "/m"], env)
    assert env == {"PLI_TREE_DELTANET": "2", "PLI_ANE_BLOCKS": "1"}           # PLI_CONFIG removed
    args = _parse(prep.argv, prep.defaults)
    assert args["context"] == 1000 and args["spill_gib"] == 4.0
    # the variable wins over the file (code name, old name, name derived from key, option variable)
    env = {"PLI_CONFIG": str(toml), "PLI_TREE_DELTANET": "3", "PLI_ARBRE_DN": "3", "PLI_ANE_BLOCKS": "2",
           "PLI_CACHE_CONTEXT": "2000"}
    prep = R.preparer(["serve", "/m"], env)
    assert env["PLI_TREE_DELTANET"] == "3" and env["PLI_ANE_BLOCKS"] == "2" and "PLI_CACHE_CONTEXT" not in env
    assert _parse(prep.argv, prep.defaults)["context"] == 2000
    # the option wins over everything
    env = {"PLI_CONFIG": str(toml), "PLI_TREE_DELTANET": "3", "PLI_CACHE_CONTEXT": "2000"}
    prep = R.preparer(["serve", "/m", "--arbres.deltanet", "1", "--context", "3000"], env)
    assert env["PLI_TREE_DELTANET"] == "1"
    assert _parse(prep.argv, prep.defaults)["context"] == 3000
    # the profile comes after the file (it only does setdefault)
    from pli.additions import profiles

    env = {"PLI_CONFIG": str(toml)}
    R.preparer(["serve", "/m"], env)
    profiles.apply("m1-ultra", "qwen3_5", environ=env)
    assert env["PLI_ANE_BLOCKS"] == "1" and env["PLI_ANE_FFN"] == "1"


def test_name_taken_from_key_sets_code_name_then_goes_away():
    env = {"PLI_ARBRES_DELTANET": "3", "PLI_BROUILLONS_MTP_HEAD_DRAFTS": "5"}
    prep = R.preparer(["serve", "/m"], env)
    assert env == {"PLI_TREE_DELTANET": "3", "PLI_MTP_DRAFTS": "5"} and prep.aliases == 2


def test_options_a_points():
    env: dict[str, str] = {}
    prep = R.preparer(["serve", "/m", "--ane.ffn", "--attention.reduced=10", "--cache.context", "4096",
                       "--modele.thinking", "false", "--brouillons.no_drafts", "--modele.alias", "a,b"], env)
    assert env == {"PLI_ANE_FFN": "1", "PLI_ATTENTION_REDUCED": "10"}
    args = _parse(prep.argv, prep.defaults)
    assert args["context"] == 4096 and args["thinking"] is False and args["no_drafts"] is True
    assert args["alias"] == ["a", "b"]


def test_line_alias_replaces_file_list(tmp_path):
    toml = tmp_path / "pli.toml"
    toml.write_text('[modele]\nalias = ["x", "y"]\n')
    prep = R.preparer(["serve", "/m", "--config", str(toml), "--alias", "z"], {})
    assert _parse(prep.argv, prep.defaults)["alias"] == ["z"]
    prep = R.preparer(["serve", "/m", "--config", str(toml)], {})
    assert _parse(prep.argv, prep.defaults)["alias"] == ["x", "y"]


def test_clear_refusal(tmp_path):
    toml = tmp_path / "pli.toml"
    toml.write_text("[ane]\nfffn = 1\n")
    with pytest.raises(ValueError, match="ane.ffn"):
        R.preparer(["serve", "/m", "--config", str(toml)], {})
    with pytest.raises(ValueError, match="unknown setting"):
        R.preparer(["serve", "/m", "--ane.fnn", "1"], {})
    toml.write_text("[cache]\ncheckpoint_bits = \"quatre\"\n")
    with pytest.raises(ValueError, match="integer"):
        R.preparer(["serve", "/m", "--config", str(toml)], {})
    toml.write_text("[modele]\nreasoning_effort = \"max\"\n")
    with pytest.raises(ValueError, match="among"):
        R.preparer(["serve", "/m", "--config", str(toml)], {})
    with pytest.raises(FileNotFoundError):
        R.preparer(["serve", "/m", "--config", str(tmp_path / "absent.toml")], {})


def test_main_refuses_without_loading_a_model(tmp_path, capsys):
    toml = tmp_path / "pli.toml"
    toml.write_text("[ane]\nfffn = 1\n")
    assert cli.main(["serve", "/m", "--config", str(toml)]) == 1
    assert "unknown key" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ valeurs
@pytest.mark.parametrize("text", ["1", "0", "15000", "4.5", "0.25", "256:14,512:16,1536:18", "f16", "", "015", "1e3",
                                   "120.0"])
def test_values_round_trip(text):
    for key in ("ane.ffn", "attention.per_row", "arbres.token_threshold", "ane.steps"):
        r = R.by_key(key)
        assert R.to_text(r, R.from_text(r, text)) == text


# ------------------------------------------------------------------------------------------------ commandes
def _launch(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    output = capsys.readouterr()
    return code, output.out, output.err


def test_set_get_explain_check(tmp_path, capsys, monkeypatch):
    for name in [n for n in os.environ if n.startswith(("PLI_", "MLX_"))]:
        monkeypatch.delenv(name)
    f = tmp_path / "pli.toml"
    f.write_text("# my setting\n[ane]\nffn = true  # kept\n")
    assert _launch(capsys, "config:set", "arbres.deltanet", "3", "-f", str(f))[0] == 0
    assert _launch(capsys, "config:set", "ane.blocks", "2", "-f", str(f))[0] == 0
    assert _launch(capsys, "config:set", "cache.context", "229376", "-f", str(f))[0] == 0
    assert _launch(capsys, "config:set", "modele.thinking", "false", "-f", str(f))[0] == 0
    text = f.read_text()
    assert "# my setting" in text and "[arbres]\ndeltanet = 3" in text and "blocks = 2" in text
    assert R.read_toml(f) == {"ane.ffn": True, "ane.blocks": 2, "arbres.deltanet": 3, "cache.context": 229376,
                              "modele.thinking": False}
    code, out, _ = _launch(capsys, "config:get", "arbres.deltanet", "-f", str(f))
    assert code == 0 and out == "3\n"
    code, out, _ = _launch(capsys, "config:get", "PLI_ARBRE_DN", "-f", str(f))     # an old name finds its key
    assert out == "3\n"
    monkeypatch.setenv("PLI_TREE_DELTANET", "1")
    code, out, _ = _launch(capsys, "config:explain", "arbres.deltanet", "-f", str(f))
    assert "valeur     1  (variable PLI_TREE_DELTANET)" in out and "PLI_ARBRE_DN" in out
    monkeypatch.delenv("PLI_TREE_DELTANET")
    code, out, _ = _launch(capsys, "config:list", "arbres", "--poses", "-f", str(f))
    assert out.split() == ["arbres.deltanet", "recommande", "3", "pli.toml", str(f)]
    assert _launch(capsys, "config:set", "arbres.deltanet", "--retirer", "-f", str(f))[0] == 0
    assert "arbres.deltanet" not in R.read_toml(f)
    assert _launch(capsys, "config:set", "cache.checkpoint_bits", "quatre", "-f", str(f))[0] == 1
    assert _launch(capsys, "config:set", "ane.fffn", "1", "-f", str(f))[0] == 1
    code, out, _ = _launch(capsys, "config:check", "-f", str(f))
    assert code == 0 and "0 error(s)" in out
    monkeypatch.setenv("PLI_POINTS_BITS", "4")
    monkeypatch.setenv("PLI_TREE_DELTANNET", "1")
    code, out, _ = _launch(capsys, "config:check", "-f", str(f))
    assert code == 1 and "PLI_TREE_DELTANNET : unknown to PLI" in out and "PLI_TREE_DELTANET" in out
    assert "old name for PLI_CHECKPOINT_BITS (key cache.checkpoint_bits)" in out


def test_import_env_writes_a_readable_toml(tmp_path, capsys):
    code, out, _ = _launch(capsys, "config:import-env", str(FIX / "commun.env"), str(FIX / "27b.env"),
                           "--options", "--context 229376 --parallel 4 --no-thinking")
    assert code == 0
    assert "[ane]\n" in out and "ffn = true" in out and "[cache]\n" in out and "context = 229376" in out
    assert "thinking = false" in out and 'parallel = "4"' in out
    assert "non repris : MLX" not in out


def test_mlx_not_imported_before_preparation(tmp_path):
    """H1 (docs/reglages.md 2.6): pli.toml acts as the shell, including MLX_MAX_*, because nothing imports MLX before
    cli.main; the preparation itself does not import it either."""

    import subprocess
    import sys

    toml = tmp_path / "pli.toml"
    toml.write_text("[memoire]\nmlx_max_mb_per_buffer = 500\n")
    code = ("import sys, os\nfrom pli import cli\nfrom pli.config import settings\n"
            f"settings.preparer(['serve', '/m', '--config', {str(toml)!r}])\n"
            "print('mlx' in sys.modules, os.environ.get('MLX_MAX_MB_PER_BUFFER'))")
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            env={**{k: v for k, v in os.environ.items() if not k.startswith("MLX_MAX_")},   # a family imported
                                 "PYTHONPATH": str(ROOT / "src")}).stdout.split()               # by another test sets them
    assert output == ["False", "500"]


# ------------------------------------------------------------------------------------------------ statuts
def test_statuses():
    assert {r["status"] for r in R.settings()} == set(R.statuses())
    variables, options = _script().production_reference()
    for r in R.settings():
        en_prod = (r["source"] == "variable" and r["variable"] in variables) or \
                  (r["source"] == "option" and options & set(r["options"]))
        if en_prod and r["key"] not in _script().STATUTS_FORCES:
            assert r["status"] == "recommande", r["key"]
    assert R.by_key("modele.backend")["status"] == "obsolete"
    assert R.by_key("arbres.noise")["status"] == "experimental"


def test_list_by_status_and_check_warns(tmp_path, capsys, monkeypatch):
    for name in [n for n in os.environ if n.startswith(("PLI_", "MLX_"))]:
        monkeypatch.delenv(name)
    code, out, _ = _launch(capsys, "config:list", "arbres", "--statut", "recommande", "-f", str(tmp_path / "x.toml"))
    assert code == 0 and all(l.split()[1] == "recommande" for l in out.splitlines())
    monkeypatch.setenv("PLI_TREE_NOISE", "0.1")
    code, out, _ = _launch(capsys, "config:check", "-f", str(tmp_path / "x.toml"))
    assert code == 0 and "experimental setting deployed" in out
    code, out, _ = _launch(capsys, "config:explain", "arbres.noise", "-f", str(tmp_path / "x.toml"))
    assert "statut     experimental" in out


# ------------------------------------------------------------------------------------------------ PER_ROW en deux
def test_per_row_always_equals_old_1():
    env = {"PLI_ATTENTION_PER_ROW_ALWAYS": "1"}
    R.preparer(["serve", "/m"], env)
    assert env == {"PLI_ATTENTION_PER_ROW": "1"}               # exactly what the old "1" deployed
    env = {}
    R.preparer(["serve", "/m", "--attention.per_row_always"], env)
    assert env == {"PLI_ATTENTION_PER_ROW": "1"}
    env = {"PLI_ATTENTION_PER_ROW_ALWAYS": "0", "PLI_ATTENTION_PER_ROW": "15000"}
    R.preparer(["serve", "/m"], env)
    assert env == {"PLI_ATTENTION_PER_ROW": "15000"}            # the production threshold, intact


def test_per_row_always_vs_a_threshold(tmp_path):
    with pytest.raises(ValueError, match="choose"):
        R.preparer(["serve", "/m"], {"PLI_ATTENTION_PER_ROW_ALWAYS": "1", "PLI_ATTENTION_PER_ROW": "15000"})
    toml = tmp_path / "pli.toml"
    toml.write_text("[attention]\nper_row_always = true\n")
    env = {"PLI_ATTENTION_PER_ROW": "15000"}
    R.preparer(["serve", "/m", "--config", str(toml)], env)     # the variable wins over the file
    assert env == {"PLI_ATTENTION_PER_ROW": "15000"}
    env = {}
    R.preparer(["serve", "/m", "--config", str(toml)], env)
    assert env == {"PLI_ATTENTION_PER_ROW": "1"}


def test_per_row_in_kernel_same_read():
    """The kernel reads the same text: what the old "1" and the new flag deploy yield the same constants."""

    import ast

    source = (ROOT / "src/pli/kernels/qwen/dense/v1/exact_attention.py").read_text()
    lines = [l for l in source.splitlines() if "PLI_ATTENTION_PER_ROW" in l and "environ" in l]
    assert len(lines) == 2                                      # kernel unchanged: two reads of the same name
    for value in ("1", "15000", "0"):
        space = {"os": type("os", (), {"environ": {"PLI_ATTENTION_PER_ROW": value}})}
        code = "\n".join(l for l in source.splitlines()[:40] if l.startswith(("GROUP_QUERIES", "try:", "    PER_ROW",
                                                                                "except", "if PER_ROW", "    GROUP")))
        exec(compile(ast.parse(code), "exact_attention", "exec"), space)
        if value == "1":
            assert space["GROUP_QUERIES"] is False
        if value == "15000":
            assert space["GROUP_QUERIES"] is True and space["PER_ROW_THRESHOLD"] == 15000
