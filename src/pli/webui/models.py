"""Choosing the model from the memory of the machine (docs/web-ui.md, section Model).

Reads what PLI already knows, loads nothing: the physical RAM and the share of it a model may use (``server/memory_budget``:
``MEMORY_FRACTION``, ``PLI_MEMORY_LIMIT_GB``, ``PROCESS_BYTES``), the machine profile rule of ``pli setup`` (the m1-ultra
profile for an Ultra chip with 64 GB or more), the checkpoints on disk (the Hugging Face cache and the folders named in
``[ui] model_dirs``) and the checkpoints each family says it is tested with (``pli models``).

The verdict is the one of ``pli plan`` without the GPU ceiling (no MLX is imported): weights against the budget, less the
process reserve. It is an estimate of the weights only: the server measures the caches and the context at load.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pli.server import memory_budget

GIB = 1024**3
TIGHT_GIB = 8.0              # under this much room left after the weights, the context caches will be short
TIGHT_SHARE = 0.15           # ... or under this share of the budget
MAX_FOUND = 200


def puce() -> str:
    try:
        from pli.install import machine

        return machine._out("sysctl", "-n", "machdep.cpu.brand_string")
    except Exception:  # noqa: BLE001 - a missing chip name never stops the page
        return ""


def machine(environ: Any = os.environ, ram: int | None = None, chip: str | None = None) -> dict[str, Any]:
    """RAM, budget and the machine profile PLI would pick."""

    ram = memory_budget.physical_memory_bytes() if ram is None else ram
    chip = puce() if chip is None else chip
    budget = int(memory_budget.MEMORY_FRACTION * ram)
    explicit = environ.get(memory_budget.LIMIT_ENV)
    if explicit:
        try:
            budget = min(ram, int(float(explicit) * GIB))
        except ValueError:
            pass
    from pli.additions import profiles

    ram_gb = ram // GIB
    suggested = "m1-ultra" if "Ultra" in chip and ram_gb >= 64 else ""
    return {"ram_gib": round(ram / GIB, 1), "chip": chip, "budget_gib": round(budget / GIB, 1),
            "process_gib": round(memory_budget.PROCESS_BYTES / GIB, 1), "budget_explicit": bool(explicit),
            "weights_gib_max": round(max(0, budget - memory_budget.PROCESS_BYTES) / GIB, 1),
            "profile_suggested": suggested if suggested in profiles.available() else "",
            "profiles": profiles.available()}


def verdict(poids: int | None, budget_gib: float, process_gib: float = 3.0) -> dict[str, Any]:
    """``fits``, ``tight`` (fits with little room for caches and context) or ``no`` (weights above the budget)."""

    if not poids:
        return {"state": "unknown", "headroom_gib": None}
    rest = budget_gib - process_gib - poids / GIB
    state = "no" if rest <= 0 else "tight" if rest < max(TIGHT_GIB, TIGHT_SHARE * budget_gib) else "fits"
    return {"state": state, "headroom_gib": round(rest, 1)}


def weight_bytes(directory: Path) -> int | None:
    """Bytes of the safetensors of a model folder (the cache's links followed); None if there are none or if shards are missing."""

    try:
        from pli import hub

        if list(directory.glob("model-*-of-*.safetensors")) or (directory / "model.safetensors.index.json").is_file():
            if not hub._cached_weights_complete(directory):
                return None
        files = [p for p in directory.glob("*.safetensors") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
    except OSError:
        return None
    return total or None


def _cache_hf(environ: Any = os.environ) -> Path:
    if environ.get("HF_HUB_CACHE"):
        return Path(environ["HF_HUB_CACHE"]).expanduser()
    base = environ.get("HF_HOME") or "~/.cache/huggingface"
    return Path(base).expanduser() / "hub"


def _type(directory: Path) -> str:
    try:
        return str(json.loads((directory / "config.json").read_text()).get("model_type") or "")
    except (OSError, ValueError):
        return ""


def dirs(extra: list[str] | None = None, environ: Any = os.environ) -> list[tuple[str, Path]]:
    """(name to give ``pli serve``, folder) of the checkpoints on disk."""

    trouves: list[tuple[str, Path]] = []
    cache = _cache_hf(environ)
    if cache.is_dir():
        for d in sorted(cache.glob("models--*--*")):
            snaps = [s for s in (d / "snapshots").glob("*") if (s / "config.json").is_file()] if (d / "snapshots").is_dir() else []
            if snaps:
                name = d.name[len("models--"):].replace("--", "/", 1)
                trouves.append((name, max(snaps, key=lambda s: s.stat().st_mtime)))
    for raw in extra or []:
        p = Path(str(raw)).expanduser()
        if (p / "config.json").is_file():
            trouves.append((str(p), p))
        elif p.is_dir():
            trouves += [(str(c), c) for c in sorted(p.iterdir()) if (c / "config.json").is_file()]
    return trouves[:MAX_FOUND]


def candidates(extra: list[str] | None = None, environ: Any = os.environ, infos: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    infos = infos or machine(environ)
    output = []
    for name, directory in dirs(extra, environ):
        poids = weight_bytes(directory)
        output.append({"id": name, "path": str(directory), "model_type": _type(directory),
                       "weights_gib": round(poids / GIB, 1) if poids else None,
                       **verdict(poids, infos["budget_gib"], infos["process_gib"])})
    return sorted(output, key=lambda c: (c["weights_gib"] is None, -(c["weights_gib"] or 0)))


def connus() -> list[dict[str, str]]:
    """The checkpoints each family is tested with (``pli models``): names only, nothing is downloaded."""

    try:
        from pli import families

        output = []
        for kind, family in sorted(families.families().items()):
            for repo in getattr(family.package, "MODELS", ()):
                output.append({"id": repo, "family": getattr(family, "title", kind)})
        return output
    except Exception:  # noqa: BLE001 - the list is a hint
        return []


def evaluate(model: str, extra: list[str] | None = None, environ: Any = os.environ) -> dict[str, Any]:
    """What to serve for ``modele`` (a folder or an id of the disk's checkpoints): its verdict, or ValueError.

    Nothing is downloaded: a repo that is not on disk is refused with the ``pli pull`` command to run."""

    infos = machine(environ)
    text = str(model or "").strip()
    if not text or len(text) > 400 or any(c in text for c in "\n\r\0"):
        raise ValueError("a model folder or a Hugging Face repo id is expected")
    p = Path(text).expanduser()
    directory = p if p.is_dir() else None
    if directory is None:
        for name, d in dirs(extra, environ):
            if name == text:
                directory = d
                break
    if directory is None or not (directory / "config.json").is_file():
        raise ValueError(f"{text} is not on this machine: run  pli pull {text}  (or give a model folder)")
    poids = weight_bytes(directory)
    return {"id": text, "path": str(directory), "model_type": _type(directory), "machine": infos,
            "weights_gib": round(poids / GIB, 1) if poids else None,
            **verdict(poids, infos["budget_gib"], infos["process_gib"])}
