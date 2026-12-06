"""Private LoRA catalogues (PLI_GEN_CATALOGUE_PRIVE): TOML files outside the repository, added to the public catalogues.

PLI_GEN_CATALOGUE_PRIVE: one or more TOML file paths, separated by « : » (os.pathsep). Absent or empty:
nothing changes. The supervisor sets it in the child processes' environment from the « catalogue_prive » key of
PLI_GEN_CONFIG (gen/config.py): in the server environment, this PLI_* would change the checkpoints' keys. Standard library only (tomllib, Python 3.11 or newer): this module is also loaded by
path by the image child process, which runs in a different Python environment and does not import pli.

One section per LoRA, under [image.NOM] or [video.NOM]:

    [image.mon-lora]
    fichier = "/chemin/mon-lora.safetensors"      # obligatoire
    base = "krea2"                                # model(s) from the image catalogue: text or list (required)
    force = 1.0                                   # optional (default 1.0)
    cibles = [{source = "img_mod.1", modele = "img_mod_linear"}]   # facultatif (qwen21, qwen2512)
    defauts = {passes = 8, taille = "1024x1024", guidance = 1.0}   # facultatif

    [video.mon-lora-video]
    fichier = "/chemin/lora.safetensors"          # obligatoire
    base = "h3"                                   # optional (default: h3)
    force = 1.0
    mode = "sauvegardee"                          # or « a_la_demande » (default)
    taille_go = 62                                # optional: disk space for a new merge
    defauts = {passes = 8, taille = "512x512", secondes = 2}

« defauts »: values used when a request names this LoRA without providing them (steps, size, guidance for image;
steps, size, seconds for video); the request always takes precedence. A name already present in the public catalogue, or
in two private files, is refused (ValueError): never silent overwriting. Any unknown key is refused.
Entries keep « prive »: true. The route guard (gen/guard.py) applies to requests as before.
"""

from __future__ import annotations

import os
import re
from typing import Any
from pli import compat_keys

ENV = "PLI_GEN_CATALOGUE_PRIVE"
FAMILIES = ("image", "video")
RE_SIZE = re.compile(r"^\d{2,5}x\d{2,5}$")
KEYS = {
    "image": {"file", "base", "force", "targets", "defaults"},
    "video": {"file", "base", "force", "mode", "size_gb", "defaults"},
}
DEFAULTS = {"image": {"passes", "size", "guidance"}, "video": {"passes", "size", "seconds"}}
MODES = ("sauvegardee", "a_la_demande", "en_memoire")


def paths(environ=os.environ) -> list[str]:
    raw = environ.get(ENV, "") or ""
    return [os.path.expanduser(c.strip()) for c in raw.split(os.pathsep) if c.strip()]


def _toml(path: str) -> dict[str, Any]:
    try:
        import tomllib                                    # Python 3.11 and newer
    except ImportError:                                   # pragma: no cover - Python 3.10 and older
        try:
            import tomli as tomllib
        except ImportError:
            raise ValueError(f"{ENV} : reading TOML requires Python 3.11 or newer (or the tomli package)") from None
    try:
        with open(path, "rb") as f:
            return compat_keys.english(tomllib.load(f), str(path))
    except OSError as e:
        raise ValueError(f"{ENV} : {path} illisible ({e.strerror})") from None
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{ENV} : {path} : invalid TOML ({e})") from None


def _number(v: Any, ou: str, bas: float, top: float, integer: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)) or not bas <= v <= top:
        kind = "an integer" if integer else "a number"
        raise ValueError(f"{ou} : {kind} between {bas:g} and {top:g} expected, not {v!r}")
    return v


def _entry(family: str, name: str, s: Any, ou: str) -> dict[str, Any]:
    if not isinstance(s, dict):
        raise ValueError(f"{ou} : [{family}.{name}] must be a table")
    inconnues = set(s) - KEYS[family]
    if inconnues:
        raise ValueError(f"{ou} : [{family}.{name}] : unknown key(s) {', '.join(sorted(inconnues))} "
                         f"(allowed: {', '.join(sorted(KEYS[family]))})")
    if not isinstance(s.get("file"), str) or not s["file"]:
        raise ValueError(f"{ou} : [{family}.{name}] : « fichier » (LoRA path) required")
    base = s.get("base", "h3" if family == "video" else None)
    base = [base] if isinstance(base, str) else base
    if not isinstance(base, list) or not base or not all(isinstance(b, str) and b for b in base):
        raise ValueError(f"{ou} : [{family}.{name}] : « base » (model or list of models) required")
    e: dict[str, Any] = {"path": os.path.expanduser(s["file"]), "base": base, "private": True,
                         "force": float(_number(s.get("force", 1.0), f"{ou} : [{family}.{name}] force", -10, 10))}
    if family == "image" and "targets" in s:
        c = s["targets"]
        if not isinstance(c, list) or not all(isinstance(x, dict) and set(x) == {"source", "model"} for x in c):
            raise ValueError(f"{ou} : [image.{name}] : « cibles »: list of {{source = ..., modele = ...}}")
        e["targets"] = [dict(x) for x in c]
    if family == "video":
        e["mode"] = s.get("mode", "a_la_demande")
        if e["mode"] not in MODES:
            raise ValueError(f"{ou} : [video.{name}] : « mode » one of {', '.join(MODES)}")
        if "size_gb" in s:
            e["size_gb"] = float(_number(s["size_gb"], f"{ou} : [video.{name}] taille_go", 0.001, 10000))
    d = s.get("defaults", {})
    if not isinstance(d, dict):
        raise ValueError(f"{ou} : [{family}.{name}] : « defauts » must be a table")
    inconnues = set(d) - DEFAULTS[family]
    if inconnues:
        raise ValueError(f"{ou} : [{family}.{name}].defauts : unknown key(s) {', '.join(sorted(inconnues))} "
                         f"(allowed: {', '.join(sorted(DEFAULTS[family]))})")
    defaults: dict[str, Any] = {}
    if "passes" in d:
        defaults["passes"] = int(_number(d["passes"], f"{ou} : [{family}.{name}] passes", 1, 200 if family == "image" else 1000, True))
    if "size" in d:
        if not isinstance(d["size"], str) or not RE_SIZE.match(d["size"]):
            raise ValueError(f"{ou} : [{family}.{name}] taille: « WIDTHxHEIGHT » expected, not {d['size']!r}")
        defaults["size"] = d["size"]
    if "guidance" in d:
        defaults["guidance"] = float(_number(d["guidance"], f"{ou} : [image.{name}] guidance", 0, 100))
    if "seconds" in d:
        defaults["seconds"] = float(_number(d["seconds"], f"{ou} : [video.{name}] secondes", 0.01, 3600))
    if defaults:
        e["defaults"] = defaults
    return e


def read(listing: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """File entries, by family; a name present in two files is refused."""

    out: dict[str, dict[str, dict[str, Any]]] = {f: {} for f in FAMILIES}
    origin: dict[tuple[str, str], str] = {}
    for path in listing:
        data = _toml(path)
        inconnues = set(data) - set(FAMILIES)
        if inconnues:
            raise ValueError(f"{ENV} : {path} : unknown section(s) {', '.join(sorted(inconnues))} "
                             f"(allowed: [image.NOM], [video.NOM])")
        for family in FAMILIES:
            sections = data.get(family, {})
            if not isinstance(sections, dict):
                raise ValueError(f"{ENV} : {path} : [{family}] must contain tables [{family}.NOM]")
            for name, s in sections.items():
                if (family, name) in origin:
                    raise ValueError(f"{ENV} : LoRA {family} « {name} » defined twice ({origin[(family, name)]} and {path})")
                origin[(family, name)] = path
                out[family][name] = _entry(family, name, s, f"{ENV} : {path}")
    return out


def entries(family: str, environ=os.environ) -> dict[str, dict[str, Any]]:
    listing = paths(environ)
    return read(listing)[family] if listing else {}


def merge(catalog: dict[str, Any], family: str, environ=os.environ) -> dict[str, Any]:
    """Adds the family's private LoRAs to the catalog (before validation); a public name is rejected."""

    privees = entries(family, environ)
    if not privees:
        return catalog
    loras = catalog.get("lora") or {}
    if not isinstance(loras, dict):
        raise ValueError("catalog: 'lora' must be an object")
    doublons = sorted(set(privees) & set(loras))
    if doublons:
        raise ValueError(f"{ENV}: LoRA {family} already in the public catalog: {', '.join(doublons)} "
                         f"(a private name does not replace a public name)")
    catalog["lora"] = {**loras, **privees}
    return catalog


__all__ = ["ENV", "paths", "read", "entries", "merge"]
