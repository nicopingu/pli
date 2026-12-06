"""Commands ``pli config:list``, ``config:get``, ``config:set``, ``config:check``, ``config:explain``, ``config:import-env``.

They load no model and do not import MLX. Target file: ``--fichier``, otherwise ``PLI_CONFIG``, otherwise
``./pli.toml``.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
import tomllib
from pathlib import Path
from typing import Any

from pli.config import settings as R

NAMES = ("config:list", "config:get", "config:set", "config:check", "config:explain", "config:import-env",
         "config:save", "config:saved", "config:use")


def _file(args: argparse.Namespace) -> Path:
    return Path(args.file or os.environ.get(R.FILE_VARIABLE) or R.DEFAULT_FILE).expanduser()


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return R.read_toml(path)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} : {exc}") from None


def _profile(args: argparse.Namespace) -> tuple[dict[str, str], str]:
    name = getattr(args, "profile", None) or os.environ.get("PLI_PROFILE", "")
    if not name:
        return {}, ""
    from pli.additions import profiles

    values: dict[str, str] = {}
    tokens_read = profiles.apply(name, getattr(args, "famille_modele", None), environ=values)
    return values, "+".join(tokens_read)


def _context(args: argparse.Namespace) -> tuple[Path, dict[str, Any], dict[str, str], str]:
    path = _file(args)
    profile, profile_name = _profile(args)
    return path, _read(path), profile, profile_name


def _show(v: Any) -> str:
    if v is None:
        return "(not deployed)"
    if v == "":
        return '""'
    if isinstance(v, list):
        return " ".join(str(x) for x in v) or "[]"
    return str(v)


def cmd_list(args: argparse.Namespace) -> int:
    path, file, profile, profile_name = _context(args)
    if args.family and args.family not in R.families():
        raise ValueError(f"famille inconnue : {args.family} (familles : {', '.join(R.families())})")
    if args.job_status and args.job_status not in R.statuses():
        raise ValueError(f"statut inconnu : {args.job_status} (statuts : {', '.join(R.statuses())})")
    lines = []
    for r in R.settings():
        if args.family and r["family"] != args.family and not r["family"].startswith(args.family + "."):
            continue
        if args.job_status and r["status"] != args.job_status:
            continue
        value, source = R.origin(r, os.environ, file, str(path), profile, profile_name)
        if args.poses and source.startswith("default"):
            continue
        lines.append((r["key"], r["status"], _show(value), source))
    if not lines:
        print("no setting deployed" if args.poses else "no setting")
        return 0
    large = max(len(c) for c, _, _, _ in lines)
    largv = min(40, max(len(v) for _, _, v, _ in lines))
    for c, s, v, src in lines:
        print(f"{c:<{large}}  {s:<12}  {v:<{largv}}  {src}")
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    r = R.find(args.key)
    if r is None:
        print(f"unknown key: {args.key}{R.proposer(args.key)}", file=sys.stderr)
        return 1
    path, file, profile, profile_name = _context(args)
    value, _ = R.origin(r, os.environ, file, str(path), profile, profile_name)
    print("" if value is None else _show(value) if isinstance(value, list) else value)
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    r = R.by_key(args.key)
    if r is None:
        print(f"unknown key: {args.key}{R.proposer(args.key)}", file=sys.stderr)
        return 1
    path = _file(args)
    if args.remove:
        R.write_key(path, r["key"], None)
        print(f"{r['key']} removed from {path}")
        return 0
    if args.value is None:
        print("config:set: a value is expected (or --retirer)", file=sys.stderr)
        return 1
    raw = args.value
    value: Any
    if r["source"] == "option":
        value = R.option_value(r, raw)
        if r.get("action") not in ("_StoreTrueAction", "BooleanOptionalAction", "_AppendAction"):
            value = R.from_text(r, value)
    else:
        if r["type"] == "drapeau" and raw.lower() in R.TRUE | R.FAKE:
            raw = "1" if raw.lower() in R.TRUE else "0"
        errors, avert = R.check(r, raw)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        for a in avert:
            print("attention : " + a, file=sys.stderr)
        value = R.from_text(r, raw)
    R.write_key(path, r["key"], value)
    print(f"{r['key']} = {R.toml_value(value)} written to {path}")
    name = r["variable"] if r["source"] == "variable" else ""
    if name and name in os.environ:
        print(f"warning: {name} is set in the environment ({os.environ[name]!r}) and takes precedence over {path}",
              file=sys.stderr)
    return 0


def check_all(file: dict[str, Any], environ: dict[str, str] | os._Environ,
                  file_name: str = "pli.toml") -> tuple[list[str], list[str]]:
    """(errors, warnings) from a read pli.toml and an environment."""

    errors: list[str] = []
    avert: list[str] = []
    for key, v in file.items():
        r = R.by_key(key)
        if r is None:
            errors.append(f"{file_name}: unknown key {key}{R.proposer(key)}")
            continue
        avert += _status(r, f"{file_name} : {key}")
        try:
            if r["source"] == "option":
                R.option_value(r, v)
                continue
            e, a = R.check(r, R.to_text(r, v))
        except ValueError as exc:
            errors.append(f"{file_name} : {exc}")
            continue
        errors += [f"{file_name} : {x}" for x in e]
        avert += [f"{file_name} : {x}" for x in a]
    old = R.old_names()
    for name in sorted(environ):
        if name == R.FILE_VARIABLE:
            continue
        r = R.by_variable(name) or R.by_alias(name) or R.by_derived(name)
        if name in old:
            nine = R.by_variable(old[name])
            avert.append(f"variable {name}: old name for {old[name]}" + (f" (key {nine['key']})" if nine else ""))
            continue
        if r is None:
            if name.startswith("PLI_"):
                errors.append(f"variable {name} : unknown to PLI{R.proposer(name)}")
            continue
        avert += _status(r, f"variable {name} ({r['key']})")
        if r["source"] == "option":
            try:
                R.option_value(r, environ[name])
            except ValueError as exc:
                errors.append(f"variable {name} : {exc}")
            continue
        e, a = R.check(r, environ[name])
        errors += [f"variable {name} : {x}" for x in e]
        avert += [f"variable {name} : {x}" for x in a]
        if name == "PLI_ATTENTION_PER_ROW" and environ[name].strip() == "1":
            avert.append("variable PLI_ATTENTION_PER_ROW=1: one call per line from the first key; "
                         "attention.per_row_always says it as a flag")
    return errors, avert


def _status(r: dict, ou: str) -> list[str]:
    if r["status"] == "experimental":
        return [f"{ou}: experimental setting deployed (effect not guaranteed; {r['status_reason']})"]
    if r["status"] == "obsolete":
        return [f"{ou}: obsolete setting deployed ({r['status_reason']})"]
    return []


def cmd_check(args: argparse.Namespace) -> int:
    path = _file(args)
    try:
        file = _read(path)
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    environ = {} if args.without_env else dict(os.environ)
    errors, avert = check_all(file, environ, str(path))
    for e in errors:
        print("error: " + e)
    for a in avert:
        print("warning: " + a)
    vus = f"{len(file)} keys from {path}" if path.is_file() else f"no file {path}"
    print(f"{vus}, {sum(1 for n in environ if n.startswith('PLI_') or n.startswith('MLX_'))} variables: "
          f"{len(errors)} error(s), {len(avert)} warning(s)")
    return 1 if errors else 0


def cmd_explain(args: argparse.Namespace) -> int:
    r = R.find(args.key)
    if r is None:
        print(f"unknown key: {args.key}{R.proposer(args.key)}", file=sys.stderr)
        return 1
    path, file, profile, profile_name = _context(args)
    value, source = R.origin(r, os.environ, file, str(path), profile, profile_name)
    fam, name = R.family_and_name(r)
    print(r["key"])
    if r.get("aide"):
        print(f"  aide       {r['aide']}")
    print(f"  statut     {r['status']} ({r['status_reason']})")
    if r.get("doubt"):
        print(f"  to decide {r['doubt']}")
    if r.get("note"):
        print(f"  note       {r['note']}")
    typ = r["type"] + (f" ({', '.join(r['choices'])})" if r.get("choices") else "")
    print(f"  type       {typ}")
    print(f"  default   {_show(r['default'])}")
    print(f"  read from {', '.join(r['read_from'][:3])}" + (f" (+{len(r['read_from']) - 3})" if len(r["read_from"]) > 3 else ""))
    print(f"  pli.toml   [{fam}] {name} = ...")
    if r["source"] == "derive":
        print(f"  option     --{r['key']}")
        print(f"  variable   {r['variable']} (pose " + ", ".join(f"{k}={v}" for k, v in r["pose"].items()) + ")")
    elif r["source"] == "option":
        print(f"  option     {', '.join(r['options'])}, --{r['key']}")
        if r.get("variable"):
            print(f"  variable   {r['variable']}")
    else:
        print(f"  option     --{r['key']}")
        names = [r["variable"]] + ([r["alias"]] if r.get("alias") else [])
        print(f"  variable   {' or '.join(names)}" +
              (f" (anciens noms : {', '.join(r['old'])})" if r.get("old") else ""))
    for a in r.get("alerts") or []:
        print(f"  to check  {a}")
    print(f"  valeur     {_show(value)}  ({source})")
    print("  priority  option > variable > pli.toml > machine profile > default")
    return 0


def cmd_import_env(args: argparse.Namespace) -> int:
    env = R.read_shell_env(args.files) if args.files else {}
    values, ignores = R.env_to_keys(env)
    if args.options:
        values.update(R.options_to_keys(shlex.split(args.options)))
    header = ("pli.toml produced by pli config:import-env from: " + ", ".join(str(f) for f in args.files)
              + (" and options" if args.options else ""))
    for name, reason in ignores:
        header += f"\nnon repris : {name} ({reason})"
    text = R.to_toml_text(values, header)
    if args.output == "-":
        sys.stdout.write(text)
    else:
        output = Path(args.output).expanduser()
        if output.exists() and not args.replace:
            print(f"{output} exists: --remplacer to overwrite it, or -o - to write it to the screen", file=sys.stderr)
            return 1
        output.write_text(text)
        print(f"{len(values)} settings written to {output}" + (f", {len(ignores)} not taken back" if ignores else ""))
    return 0


SAVED_DIR = Path("~/.config/pli/configs")       # PLI 7.8.0: named configurations


def _saved_dir() -> Path:
    return Path(os.environ.get("PLI_CONFIGS_DIR") or SAVED_DIR).expanduser()


def _name_ok(name: str) -> str:
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name or ""):
        raise ValueError("a configuration name: letters, digits, dot, dash or underscore (64 at most)")
    return name


def saved() -> list[dict[str, Any]]:
    """The saved configurations, newest first (name, path, time)."""

    d = _saved_dir()
    rows = sorted(d.glob("*.toml"), key=lambda f: f.stat().st_mtime, reverse=True) if d.is_dir() else []
    return [{"name": f.stem, "path": str(f), "mtime": f.stat().st_mtime} for f in rows]


def save(src: Path, name: str, replace: bool = False) -> Path:
    """PLI 7.8.0 (Nicolas, 05/12: « pouvoir relancer une configuration »): the settings file kept under a name."""

    import shutil
    if not src.is_file():
        raise ValueError(f"{src}: no settings file to save")
    _read(src)                                   # a broken file is not saved
    d = _saved_dir(); d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{_name_ok(name)}.toml"
    if dst.exists() and not replace:
        raise ValueError(f"« {name} » exists: replace it explicitly")
    shutil.copyfile(src, dst)
    return dst


def use(name: str, dst: Path) -> dict[str, Any]:
    """The saved configuration becomes the settings file (the current one kept first); PLI applies it at restart."""

    import shutil, time
    src = _saved_dir() / f"{_name_ok(name)}.toml"
    if not src.is_file():
        raise ValueError(f"no configuration « {name} » (pli config:saved lists them)")
    _read(src)
    kept = None
    if dst.is_file():
        kept = _saved_dir() / f"before-{name}-{time.strftime('%Y%m%d-%H%M%S')}.toml"
        shutil.copyfile(dst, kept)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return {"name": name, "file": str(dst), "kept": kept.stem if kept else None}


def cmd_save(args: argparse.Namespace) -> int:
    src = _file(args)
    dst = save(src, args.name, args.replace)
    print(f"saved {src} as « {args.name} » ({dst})")
    return 0


def cmd_saved(args: argparse.Namespace) -> int:
    import time
    rows = saved()
    if not rows:
        print(f"no saved configuration ({_saved_dir()}); pli config:save NAME keeps the current one")
    for r in rows:
        print(f"{r['name']:24} {time.strftime('%Y-%m-%d %H:%M', time.localtime(r['mtime']))}  {r['path']}")
    return 0


def cmd_use(args: argparse.Namespace) -> int:
    r = use(args.name, _file(args))
    if r["kept"]:
        print(f"current settings kept as « {r['kept']} »")
    print(f"« {args.name} » is now {r['file']}; restart PLI to apply it (pli restart, or Reload in the web page)")
    return 0


def register(commands: argparse._SubParsersAction) -> None:
    def common(p: argparse.ArgumentParser, profile: bool = True) -> None:
        p.add_argument("--file", "--fichier", "-f", dest='file', default=None, metavar="FILE",
                       help=f"pli.toml to read or write (default: ${R.FILE_VARIABLE}, else ./{R.DEFAULT_FILE})")
        if profile:
            p.add_argument("--profile", default=None, metavar="NAME", help="count a machine profile (e.g. m1-ultra)")
            p.add_argument("--model-family", "--famille-modele", default=None, metavar="MODEL_TYPE",
                           help="the model family of the profile (e.g. qwen3_5)", dest='famille_modele')

    p = commands.add_parser("config:list", help="list the settings of a family (or all) with value and source")
    p.add_argument("family", nargs="?", default=None, help="a family: " + ", ".join(R.families()))
    p.add_argument("--deploys", "--poses", action="store_true", help="only the settings that are set", dest='poses')
    p.add_argument("--status", "--statut", dest='job_status', default=None, help="only this status: recommande, experimental, obsolete")
    common(p)
    p.set_defaults(func=cmd_list)
    p = commands.add_parser("config:get", help="print the value of a setting (key famille.reglage)")
    p.add_argument("key")
    common(p)
    p.set_defaults(func=cmd_get)
    p = commands.add_parser("config:set", help="write a setting into pli.toml (checked first)")
    p.add_argument("key")
    p.add_argument("value", nargs="?", default=None)
    p.add_argument("--remove", "--retirer", dest='remove', action="store_true", help="remove the setting from the file")
    common(p, profile=False)
    p.set_defaults(func=cmd_set)
    p = commands.add_parser("config:check", help="check types and values of pli.toml and of the environment")
    p.add_argument("--no-env", "--sans-env", dest='without_env', action="store_true", help="check the file only")
    common(p, profile=False)
    p.set_defaults(func=cmd_check)
    p = commands.add_parser("config:explain", help="help, default, where it is read, and where its value comes from")
    p.add_argument("key", help="a key, a variable (old names too) or an option")
    common(p)
    p.set_defaults(func=cmd_explain)
    p = commands.add_parser("config:import-env", help="turn .env files (and serve options) into a pli.toml")
    p.add_argument("files", nargs="*", help=".env files, read in order as `set -a; . FILE` (the last one wins)")
    p.add_argument("--options", default="", help="pli serve options to carry over, as one string (without the model)")
    p.add_argument("-o", "--output", "--sortie", dest='output', default="-", help="file to write (default: -, the screen)")
    p.add_argument("--replace", "--remplacer", action="store_true", help="overwrite the output file", dest='replace')
    p.set_defaults(func=cmd_import_env)
    p = commands.add_parser("config:save", help="keep the settings file under a name (pli config:use NAME brings it back)")
    p.add_argument("name")
    p.add_argument("--replace", action="store_true", help="overwrite a saved configuration of that name")
    common(p, profile=False)
    p.set_defaults(func=cmd_save)
    p = commands.add_parser("config:saved", help="list the saved configurations")
    p.set_defaults(func=cmd_saved)
    p = commands.add_parser("config:use", help="make a saved configuration the settings file (the current one kept first)")
    p.add_argument("name")
    common(p, profile=False)
    p.set_defaults(func=cmd_use)
