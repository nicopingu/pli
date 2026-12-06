"""Settings table, conversions, reading and writing of ``pli.toml``, and preparation of ``pli serve``.

The table (``table.json``) is produced by ``tools/pli-reglages-inventaire``. A ``family.setting`` key in it names either
a ``pli serve`` option (``cache.context`` : ``--context``) or a variable read by the code
(``cache.checkpoint_bits`` : ``PLI_CHECKPOINT_BITS``). This module only translates to those names: the code that reads
the settings does not change.

Priority order: option > variable > pli.toml > machine profile > code default (docs/reglages.md, 2.4).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, MutableMapping
from pli import compat_keys

TABLE = Path(__file__).with_name("table.json")
FILE_VARIABLE = "PLI_CONFIG"
RESERVEES = ("runtime", "profils", "ui")   # tables of pli.toml that are not settings (the web page's, docs/web-ui.md)
DEFAULT_FILE = "pli.toml"           # for config:* commands only; pli serve only reads a named file


# ---------------------------------------------------------------------------------------------------- table
@lru_cache(maxsize=1)
def table() -> dict:
    return compat_keys.english(json.loads(TABLE.read_text()), warn=False)


def settings() -> list[dict]:
    return table()["settings"]


def families() -> list[str]:
    return table()["families"]


@lru_cache(maxsize=1)
def _index() -> tuple[dict, dict, dict, dict, dict]:
    keys = {r["key"]: r for r in settings()}
    derives = {r["variable"]: r for r in settings() if r["source"] == "derive"}
    variables = {r["variable"]: r for r in settings() if r["source"] == "variable"}
    alias: dict[str, dict] = {}
    for r in settings():
        name = r.get("alias") if r["source"] == "variable" else r.get("variable")
        if name:
            alias[name] = r
    options = {o: r for r in settings() if r["source"] == "option" for o in r["options"]}
    return keys, variables, alias, options, derives


def by_derived(name: str) -> dict | None:
    """A setting that the code does not read under its name (attention.per_row_always), by its variable."""

    return _index()[4].get(name)


def derives() -> list[dict]:
    return list(_index()[4].values())


def statuses() -> tuple[str, ...]:
    return ("recommande", "experimental", "obsolete")


def by_key(key: str) -> dict | None:
    return _index()[0].get(key)


def by_variable(name: str) -> dict | None:
    return _index()[1].get(name)


def by_alias(name: str) -> dict | None:
    return _index()[2].get(name)


def old_names() -> dict[str, str]:
    from pli.additions import env_names

    return env_names.NEW_NAME


def find(name: str) -> dict | None:
    """A setting by its key, its variable (code name, name derived from the key or old name) or its option."""

    r = by_key(name) or by_variable(name) or by_alias(name) or _index()[3].get(name) or by_derived(name)
    if r is None and name in old_names():
        r = by_variable(old_names()[name])
    if r is None and name.startswith("--"):
        r = by_key(name[2:])
    return r


def proposer(name: str) -> str:
    connus = list(_index()[0]) + list(_index()[1])
    proches = difflib.get_close_matches(name, connus, n=3, cutoff=0.6)
    return f" (did you mean: {', '.join(proches)}?)" if proches else ""


def family_and_name(r: dict) -> tuple[str, str]:
    return r["family"], r["key"][len(r["family"]) + 1:]


# ---------------------------------------------------------------------------------------------------- valeurs
_INTEGER = re.compile(r"-?(0|[1-9][0-9]*)")
TRUE = {"1", "true", "yes", "on", "oui"}
FAKE = {"0", "false", "no", "off", "non"}


def to_text(r: dict, v: Any) -> str:
    """Value from pli.toml or the command line -> text of the variable read by the code."""

    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return v
    raise ValueError(f"{r['key']} : a simple value is expected (text, number, true/false), not {type(v).__name__}")


def option_value(r: dict, v: Any) -> Any:
    """Value from pli.toml, a variable or the command line -> parser default for the setting's option."""

    action = r.get("action", "")
    if action in ("_StoreTrueAction", "BooleanOptionalAction"):
        if isinstance(v, bool):
            return v
        t = str(v).strip().lower()
        if t in TRUE:
            return True
        if t in FAKE:
            return False
        raise ValueError(f"{r['key']} : true or false expected, not {v!r}")
    if action == "_AppendAction":
        if isinstance(v, list):
            return [str(x) for x in v]
        return [x.strip() for x in str(v).split(",") if x.strip()]
    if isinstance(v, (list, dict)):
        raise ValueError(f"{r['key']} : a simple value is expected")
    text = to_text(r, v)
    errors, _ = check(r, text)
    if errors:
        raise ValueError("; ".join(errors))
    return text                                    # argparse applies the option type to a text default


def check(r: dict, text: str) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the value ``texte`` of the setting ``r``."""

    errors: list[str] = []
    avert: list[str] = []
    typ = r["type"]
    t = text.strip()
    if typ == "entier" and t and not _INTEGER.fullmatch(t.lstrip("+")):
        errors.append(f"{r['key']} : integer expected, not {text!r}")
    elif typ == "reel" and t:
        try:
            float(t)
        except ValueError:
            errors.append(f"{r['key']} : number expected, not {text!r}")
    elif typ == "drapeau" and r["source"] == "variable":
        admis = {"0", "1", ""} | set(r.get("choices") or ())
        if t not in admis:
            avert.append(f"{r['key']} : the code compares this value to {'/'.join(sorted(admis - {''}))} ; "
                         f"{text!r} is not part of it")
    elif typ == "choix":
        admis = set(r.get("choices") or ())
        if r["source"] == "option" and t not in admis:
            errors.append(f"{r['key']} : a value among {', '.join(sorted(admis))} is expected, not {text!r}")
        elif r["source"] == "variable" and t not in admis | {"", "0"}:
            avert.append(f"{r['key']} : the code compares this value to {', '.join(sorted(admis))} ; "
                         f"{text!r} is not part of it")
    return errors, avert


def from_text(r: dict, text: str) -> Any:
    """Variable text -> value to write in pli.toml, such that vers_texte renders it identically."""

    if r["type"] == "drapeau" and text in ("0", "1"):
        v: Any = text == "1"
    elif _INTEGER.fullmatch(text):
        v = int(text)
    else:
        try:
            f = float(text)
            v = f if repr(f) == text else text
        except ValueError:
            v = text
    return v if to_text(r, v) == text else text


# ---------------------------------------------------------------------------------------------------- pli.toml
def read_toml(path: Path | str) -> dict[str, Any]:
    """{dotted key: value} from a pli.toml (nested tables flattened)."""

    data = tomllib.loads(Path(path).expanduser().read_text())
    output: dict[str, Any] = {}

    def plat(d: dict, prefix: str) -> None:
        for k, v in d.items():
            if not prefix and k in RESERVEES and isinstance(v, dict):
                continue                       # not settings: kept as they are by the web page, read by pli.webui
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                plat(v, key)
            else:
                output[key] = v

    plat(data, "")
    return output


def unknown_keys(values: dict[str, Any]) -> list[str]:
    return [c for c in values if by_key(c) is None]


def toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return json.dumps(str(v), ensure_ascii=False)


def to_toml_text(values: dict[str, Any], header: str = "") -> str:
    """A complete pli.toml: one section per family, in family order, keys sorted."""

    lines = [f"# {l}" if l else "#" for l in header.splitlines()] if header else []
    for fam in families():
        keys = sorted(c for c in values if by_key(c) and by_key(c)["family"] == fam)
        if not keys:
            continue
        if lines:
            lines.append("")
        lines.append(f"[{fam}]")
        for c in keys:
            lines.append(f"{family_and_name(by_key(c))[1]} = {toml_value(values[c])}")
    return "\n".join(lines) + "\n"


def write_key(path: Path | str, key: str, value: Any | None) -> None:
    """Set (or remove, value None) a key in pli.toml while keeping the rest of the file and its comments."""

    r = by_key(key)
    if r is None:
        raise ValueError(f"unknown key: {key}{proposer(key)}")
    path = Path(path).expanduser()
    lines = path.read_text().splitlines() if path.is_file() else []
    fam, name = family_and_name(r)
    start = next((i for i, l in enumerate(lines) if l.strip() == f"[{fam}]"), None)
    new = None if value is None else f"{name} = {toml_value(value)}"
    if start is None:
        if new is not None:
            if lines and lines[-1].strip():
                lines.append("")
            lines += [f"[{fam}]", new]
    else:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        pattern = re.compile(rf"\s*{re.escape(name)}\s*=")
        lieu = next((i for i in range(start + 1, end) if pattern.match(lines[i])), None)
        if lieu is not None:
            if new is None:
                del lines[lieu]
            else:
                lines[lieu] = new
        elif new is not None:
            last = max([i for i in range(start, end) if lines[i].strip()] or [start])
            lines.insert(last + 1, new)
    text = "\n".join(lines) + "\n"
    try:
        read_from = read_toml_text(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} : the key cannot be set without breaking the file ({exc}) ; "
                         "edit the file manually") from None
    if (value is None and key in read_from) or (value is not None and read_from.get(key) != value):
        raise ValueError(f"{path} : the key {key} is written elsewhere in the file (dot form?); "
                         "edit the file manually")
    path.write_text(text)


def read_toml_text(text: str) -> dict[str, Any]:
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
        f.write(text)
    try:
        return read_toml(f.name)
    finally:
        os.unlink(f.name)


# ---------------------------------------------------------------------------------------------------- .env -> toml
def read_shell_env(files: list[Path | str]) -> dict[str, str]:
    """Variables set by ``set -a; . A; . B`` (like the production launcher), read by bash itself."""

    def launch(names: list[str]) -> dict[str, str]:
        # one ". "$1" " line per file, no loop variable (set -a would export it)
        script = "set -a; " + "".join(f'. "${{{i}}}"; ' for i in range(1, len(names) + 1)) + "env -0"
        output = subprocess.run(["/bin/bash", "-c", script, "bash", *names],
                                env={"PATH": "/usr/bin:/bin"}, capture_output=True, check=True).stdout
        return dict(e.split("=", 1) for e in output.decode().split("\0") if "=" in e)

    base = launch([])
    everything = launch([str(Path(f).expanduser()) for f in files])
    return {k: v for k, v in everything.items() if base.get(k) != v}


def env_to_keys(env: dict[str, str]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Variables (including old names) -> ({key: value pli.toml}, [(ignored name, reason)])."""

    new = old_names()
    canon: dict[str, str] = {}
    ignores = []
    for k, v in env.items():                       # like env_names.apply: the new name wins
        if k in new:
            if new[k] not in env:
                canon[new[k]] = v
        elif by_alias(k) is not None and by_alias(k)["source"] == "variable":
            canon.setdefault(by_alias(k)["variable"], v)
        elif by_derived(k) is not None:
            canon[k] = v
        else:
            canon[k] = v
    values = {}
    for k, v in canon.items():
        r = by_variable(k) or by_derived(k)
        if r is None:
            ignores.append((k, "unknown to PLI" if k.startswith("PLI_") else "not a PLI setting (remains in "
                                                                              "l'environnement)"))
            continue
        values[r["key"]] = from_text(r, v)
    return values, ignores


def options_to_keys(options: list[str]) -> dict[str, Any]:
    """Options for ``pli serve`` (without the model) -> {key: value} of options that differ from the default."""

    from pli import cli

    parser = cli.build_parser()
    args = parser.parse_args(["serve", "MODEL", *options])
    defaults = parser.parse_args(["serve", "MODEL"])
    values = {}
    for r in settings():
        if r["source"] != "option":
            continue
        v = getattr(args, r["dest"])
        if v != getattr(defaults, r["dest"]) and v is not None:
            values[r["key"]] = v
    return values


# ---------------------------------------------------------------------------------------------------- pli serve
@dataclass
class Preparation:
    argv: list[str]
    defaults: dict[str, Any] = field(default_factory=dict)
    file: Path | None = None
    of_file: int = 0
    of_the_line: int = 0
    aliases: int = 0
    old: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def announce(self, write: Callable[[str], None] = lambda t: print(t, flush=True)) -> None:
        if self.old:
            def key(n: str) -> str:
                r = by_variable(n)
                return f", {r['key']}" if r else ""
            write("[pli] old setting names, still accepted: " +
                   ", ".join(f"{o} (-> {n}{key(n)})" for o, n in self.old) + "; see pli config:check")
        parts = []
        if self.of_file:
            parts.append(f"{self.of_file} de {self.file}")
        if self.of_the_line:
            parts.append(f"{self.of_the_line} from the command line")
        if self.aliases:
            parts.append(f"{self.aliases} by names derived from keys")
        if parts:
            write("[pli] settings: " + ", ".join(parts))
        for n in self.notes:
            write("[pli] " + n)


def _value_in_argv(argv: list[str], option: str) -> str | None:
    for i, a in enumerate(argv):
        if a == option and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(option + "="):
            return a.split("=", 1)[1]
    return None


def extract(argv: list[str]) -> tuple[list[str], list[tuple[dict, Any]]]:
    """Removes ``--family.setting [value]`` from ``argv``; returns the rest and [(setting, value)]."""

    rest: list[str] = []
    trouves: list[tuple[dict, Any]] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        name, equal, val = a.partition("=")
        r = by_key(name[2:]) if a.startswith("--") and "." in name else None
        if r is None:
            if a.startswith("--") and "." in name and name[2:].split(".")[0] in families():
                raise ValueError(f"unknown setting: {name}{proposer(name[2:])}")
            rest.append(a)
            i += 1
            continue
        flag = r["type"] == "drapeau"
        if equal:
            trouves.append((r, val))
            i += 1
        elif flag and (i + 1 >= len(argv) or argv[i + 1].lower() not in TRUE | FAKE):
            trouves.append((r, True))
            i += 1
        elif i + 1 < len(argv):
            trouves.append((r, argv[i + 1]))
            i += 2
        else:
            raise ValueError(f"{name}: a value is expected")
    return rest, trouves


def _flag(r: dict, v: Any) -> Any:
    """``--ane.ffn`` alone or ``--ane.ffn true`` -> "1" for a flag variable."""

    if r["type"] == "drapeau" and isinstance(v, str) and v.lower() in TRUE | FAKE:
        return v.lower() in TRUE
    return v


def _option_in_tokens(r: dict, v: Any) -> list[str]:
    """An option setting given as ``--family.setting`` -> tokens of the existing option."""

    v = option_value(r, v)
    option = r["options"][0]
    action = r.get("action", "")
    if action == "_StoreTrueAction":
        return [option] if v else []
    if action == "BooleanOptionalAction":
        return [option] if v else ["--no-" + option[2:]]
    if action == "_AppendAction":
        return [x for item in v for x in (option, item)]
    return [option, v]


def preparer(argv: list[str], environ: MutableMapping[str, str] | None = None) -> Preparation:
    """Before the ``pli serve`` parser: pli.toml, ``--family.setting``, names derived from keys, old names.

    Without a file (neither ``--config`` nor ``PLI_CONFIG``), without ``--famille.reglage`` and without a name taken from a key, ``argv``
    and the environment come out unchanged.
    """

    environ = os.environ if environ is None else environ
    from pli.additions import env_names

    prep = Preparation(argv=list(argv))
    prep.old = [(o, n) for o, n in env_names.RENAMED if o in environ]
    # the file; PLI_CONFIG leaves the environment (it would otherwise enter the settings fingerprint)
    de_env = environ.pop(FILE_VARIABLE, None)
    named = _value_in_argv(argv, "--config") or de_env
    rest, of_line = extract(argv[1:])
    options_data = {a.split("=", 1)[0] for a in rest if a.startswith("--")}
    # names derived from keys: set the code name, then leave the environment
    options_env: dict[str, Any] = {}
    for name in [n for n in list(environ) if by_alias(n) is not None and by_variable(n) is None]:
        r = by_alias(name)
        value = environ.pop(name)
        prep.aliases += 1
        if r["source"] == "option":
            options_env[r["dest"]] = option_value(r, value)
        elif r["variable"] not in environ:
            environ[r["variable"]] = value
        elif environ[r["variable"]] != value:
            prep.notes.append(f"{name}={value!r} ignored: {r['variable']}={environ[r['variable']]!r} is set and wins")
    # pli.toml : sous l'environnement
    if named:
        prep.file = Path(named).expanduser()
        if not prep.file.is_file():
            raise FileNotFoundError(f"settings file not found: {prep.file}")
        try:
            values = read_toml(prep.file)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{prep.file} : {exc}") from None
        inconnues = unknown_keys(values)
        if inconnues:
            raise ValueError(f"{prep.file}: unknown key: " +
                             ", ".join(f"{c}{proposer(c)}" for c in inconnues) + " (pli config:check)")
        for key, v in values.items():
            r = by_key(key)
            prep.of_file += 1
            if r["source"] == "derive":
                continue                            # lower down, after the environment
            if r["source"] == "option":
                if r.get("action") == "_AppendAction" and options_data & set(r["options"]):
                    continue                        # --alias from the line replaces the file list
                prep.defaults[r["dest"]] = option_value(r, v)
            else:
                text = to_text(r, v)
                errors, _ = check(r, text)
                if errors:
                    raise ValueError(f"{prep.file} : " + "; ".join(errors))
                environ.setdefault(r["variable"], text)
    prep.defaults.update(options_env)                 # variable d'option > pli.toml
    # derived settings: line > variable > file; they set the code variables they name
    voulus: dict[str, tuple[Any, bool]] = {}          # key -> (value, comes from file)
    if named:
        voulus.update({c: (v, True) for c, v in values.items() if by_key(c)["source"] == "derive"})
    for r in derives():
        if r["variable"] in environ:
            voulus[r["key"]] = (environ.pop(r["variable"]), False)
    for r, v in of_line:
        if r["source"] == "derive":
            voulus[r["key"]] = (_flag(r, v), False)
    for key, (v, of_file) in voulus.items():
        r = by_key(key)
        text = to_text(r, _flag(r, v))
        if text not in ("0", "1", ""):
            raise ValueError(f"{key} : expected true or false, not {v!r}")
        if text != "1":
            continue
        for var, val in r["pose"].items():
            if var in environ and environ[var] != val:
                if of_file:
                    continue                        # the deployed variable takes precedence over the file
                raise ValueError(f"{key} requires {var}={val}, but {var}={environ[var]!r} is deployed: choose one "
                                 "or the other")
            environ[var] = val
    # --family.setting: above everything else
    ajouts: list[str] = []
    for r, v in of_line:
        prep.of_the_line += 1
        if r["source"] == "derive":
            continue
        if r["source"] == "option":
            ajouts += [str(x) for x in _option_in_tokens(r, v)]
        else:
            text = to_text(r, _flag(r, v))
            errors, _ = check(r, text)
            if errors:
                raise ValueError("; ".join(errors))
            environ[r["variable"]] = text
    prep.argv = [argv[0], *rest, *ajouts]
    for dest, v in prep.defaults.items():
        r = next(x for x in settings() if x.get("dest") == dest)
        if r["type"] == "choix" and str(v) not in r["choices"]:
            raise ValueError(f"{r['key']} : expected one of {', '.join(r['choices'])}, not {v!r}")
    return prep


# ---------------------------------------------------------------------------------------------------- where it comes from
def origin(r: dict, environ: MutableMapping[str, str], file: dict[str, Any] | None, file_name: str = "",
            profile: dict[str, str] | None = None, profile_name: str = "") -> tuple[Any, str]:
    """(value, source) of a setting outside the command line: variable, pli.toml, profile, code default."""

    file = file or {}
    profile = profile or {}
    if r["source"] == "derive":
        if r["variable"] in environ:
            return environ[r["variable"]], f"variable {r['variable']}"
        if r["key"] in file:
            return to_text(r, file[r["key"]]), f"pli.toml {file_name}".strip()
        return r["default"], "default"
    if r["source"] == "variable":
        var = r["variable"]
        old = [o for o, n in old_names().items() if n == var and o in environ]
        if var in environ:
            if old and all(environ[o] == environ[var] for o in old):
                return environ[var], f"variable {old[0]} (old name of {var})"
            return environ[var], f"variable {var}"
        if r.get("alias") and r["alias"] in environ:
            return environ[r["alias"]], f"variable {r['alias']}"
        if r["key"] in file:
            return to_text(r, file[r["key"]]), f"pli.toml {file_name}".strip()
        if var in profile:
            return profile[var], f"profil {profile_name}".strip()
        return r["default"], "default (code)"
    if r.get("variable") and r["variable"] in environ:
        return environ[r["variable"]], f"variable {r['variable']}"
    if r["key"] in file:
        return file[r["key"]], f"pli.toml {file_name}".strip()
    return r["default"], "default (option)"
