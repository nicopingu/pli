"""``pli recommend``: the models that fit this Mac, by category, and their download (PLI 7.8.0).

Nicolas, 05/12/2026: « un assistant de configuration de PLI simplifié pour proposer en fonction de la configuration
machine puce M / ram / vitesse disque / usage serveur (pli uniquement) ou station de travail intégrée (serveur+logiciel
sur la même machine) et les modèles qui s'y prêtent dans les différentes catégories » ; « possible également en ligne de
commande ». The web page uses the same functions (``plan``).

What it reads: the chip and the memory (``install/machine.probe``), the read speed of the models' disk
(``install/storage.measure``, a 256 MB file written and read with the cache off), and the use:

- ``server``: PLI is the only heavy program; models may take 75 % of the memory;
- ``workstation``: PLI shares the Mac with your apps; models take at most 50 % of the memory.

Then, category by category (text first, then router, voice, transcription, image), the best-ranked model of the
catalog (``config/catalog.json``) whose memory still fits the budget left, with its low-memory variant when the full
one does not fit and the disk is fast enough. Nothing is downloaded without ``--download`` and a yes (or ``--yes``).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

CATALOG = Path(__file__).resolve().parents[1] / "config" / "catalog.json"
SHARES = {"server": 0.75, "workstation": 0.50}
ORDER = ("text", "router", "voice", "transcription", "image")
ON_DEMAND = ("image",)           # loaded when asked: the text model is set aside while it works (gen/supervisor.py)


@dataclass
class Machine:
    chip: str
    ram_gb: float
    disk_read_mb_s: float | None
    free_disk_gb: float


@dataclass
class Choice:
    category: str
    model: str
    title: str
    memory_gb: float
    repos: list[str]
    variant: str = "full"
    args: list[str] = field(default_factory=list)
    why: str = ""
    estimated: bool = False


def load_catalog(path: Path = CATALOG) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def budget_gb(machine: Machine, use: str) -> float:
    return max(0.0, machine.ram_gb * SHARES[use])


def plan(machine: Machine, use: str, catalog: dict[str, Any], categories: tuple[str, ...] = ORDER,
         router: bool | None = None) -> tuple[list[Choice], list[str], float]:
    """(choices, notes, budget): the best model per category that fits what is left of the budget.

    The router is proposed only in front of a slow text model (``needs_router`` in the catalog; ``router`` forces it
    on or off)."""

    budget = budget_gb(machine, use)
    left, choices, notes = budget, [], []
    models = catalog["models"]
    slow = {m["id"] for m in models if m.get("needs_router")}
    for cat in categories:
        slow_text = any(c.category == "text" and c.model in slow for c in choices)
        if cat == "router" and (router is False or (router is None and not slow_text)):
            continue                     # a router pays only in front of a slow text model (a dense 27B)
        best = None
        room = left
        if cat in ON_DEMAND:             # the text model may be set aside: what is left without it
            room = left + sum(c.memory_gb for c in choices if c.category == "text")
        for m in sorted((m for m in models if m["category"] == cat), key=lambda m: m.get("rank", 99)):
            if cat == "router" and any(m["repos"] == c.repos for c in choices):
                continue                       # the text model already is this one
            if m["memory_gb"] <= room:
                best = Choice(cat, m["id"], m["title"], m["memory_gb"], list(m["repos"]), why=m.get("speed", ""),
                              estimated=bool(m.get("estimated")), args=list(m.get("serve", [])))
                break
            low = m.get("options", {}).get("low_memory")
            fast = machine.disk_read_mb_s is None or machine.disk_read_mb_s >= low.get("needs_disk_mb_s", 0) if low else False
            if low and low["memory_gb"] <= room and fast:
                best = Choice(cat, m["id"], m["title"], low["memory_gb"], list(m["repos"]), variant="low_memory",
                              args=list(m.get("serve", [])) + list(low.get("args", [])), why=low.get("speed", ""),
                              estimated=bool(m.get("estimated")))
                break
            if low and low["memory_gb"] <= room and not fast:
                notes.append(f"{m['title']}: its low-memory variant reads from the disk, which is too slow here "
                             f"({machine.disk_read_mb_s:.0f} MB/s, {low['needs_disk_mb_s']} needed)")
        if best is None:
            notes.append(f"{catalog['categories'].get(cat, cat)}: nothing fits in the {room:.0f} GB left")
            continue
        choices.append(best)
        if cat in ON_DEMAND:
            best.why = (best.why + "; " if best.why else "") + "loaded on demand, the text model set aside meanwhile"
        else:
            left -= best.memory_gb
    return choices, notes, budget


def probe_machine(models_dir: Path | None = None, measure_disk: bool = True) -> Machine:
    from pli.install import machine, storage

    mac = machine.probe()
    point = str(models_dir or Path.home())
    disk = storage.measure(point) if measure_disk else None
    return Machine(mac.chip or "unknown chip", float(mac.ram_gb), disk.read_mb_s if disk else None,
                   float(mac.free_gb))


def show(machine: Machine, use: str, choices: list[Choice], notes: list[str], budget: float) -> str:
    out = [f"This Mac: {machine.chip}, {machine.ram_gb:.0f} GB memory"
           + (f", models' disk reads {machine.disk_read_mb_s:.0f} MB/s" if machine.disk_read_mb_s else "")
           + f", {machine.free_disk_gb:.0f} GB free",
           f"Use: {use} ({int(SHARES[use] * 100)} % of the memory for models: {budget:.0f} GB)", ""]
    width = max((len(c.title) for c in choices), default=10)
    for c in choices:
        mark = " (estimated)" if c.estimated else ""
        variant = " [low memory]" if c.variant != "full" else ""
        out.append(f"  {c.category:<13} {c.title:<{width}}{variant}  {c.memory_gb:>5.1f} GB{mark}  {c.why}")
    used = sum(c.memory_gb for c in choices if c.category not in ON_DEMAND)
    out += ["", f"Held at once: {used:.0f} of {budget:.0f} GB (on-demand models not counted)"] + [f"note: {n}" for n in notes]
    return "\n".join(out)


def download(choices: list[Choice], catalog: dict[str, Any], *, yes: bool = False, workers: str = "auto") -> int:
    from pli.install import adaptive_download

    repos = [r for c in choices for r in c.repos]
    extra = {m["tokenizer_from"]: m["repos"][0] for m in catalog["models"]
             if m.get("tokenizer_from") and any(c.model == m["id"] for c in choices)}
    print("To download: " + ", ".join(repos + [f"{t} (tokenizer files only)" for t in extra]))
    if not yes:
        try:
            if input("Download now? [y/N] ").strip().lower() not in ("y", "yes", "o", "oui"):
                print("nothing downloaded")
                return 1
        except EOFError:
            return 1
    for r in repos:
        adaptive_download.download(r, workers=workers)
    for tok_repo, model_repo in extra.items():
        adaptive_download.copy_tokenizer(tok_repo, model_repo)
    return 0


def command(a: argparse.Namespace) -> int:
    catalog = load_catalog()
    if getattr(a, "ram_gb", None):
        m = Machine(a.chip or "given", float(a.ram_gb), a.disk_mb_s, 0.0)
    else:
        m = probe_machine(measure_disk=not a.no_disk_test)
    choices, notes, budget = plan(m, a.use, catalog)
    if a.json:
        print(json.dumps({"machine": asdict(m), "use": a.use, "budget_gb": budget,
                          "choices": [asdict(c) for c in choices], "notes": notes}, indent=1))
    else:
        print(show(m, a.use, choices, notes, budget))
    if a.download:
        return download(choices, catalog, yes=a.yes, workers=a.workers)
    return 0


def register(commands) -> None:
    p = commands.add_parser("recommend", help="the models that fit this Mac, by category (and their download)",
                            description="Read this Mac (chip, memory, disk speed), then propose per category the "
                                        "models that fit, for a Mac kept for PLI (server) or shared with your apps "
                                        "(workstation).")
    p.add_argument("--use", choices=tuple(SHARES), default="server",
                   help="server: PLI alone, 75 %% of the memory; workstation: shared with your apps, 50 %%")
    p.add_argument("--download", action="store_true", help="download the proposed models (asks first)")
    p.add_argument("--yes", action="store_true", help="download without asking")
    p.add_argument("--workers", default="auto", help="parallel downloads: auto (adapts to the measured speed) or a number")
    p.add_argument("--no-disk-test", action="store_true", help="skip the disk speed test (256 MB written and read)")
    p.add_argument("--ram-gb", type=float, default=None, help="plan for another Mac: its memory in GB")
    p.add_argument("--disk-mb-s", type=float, default=None, help="with --ram-gb: its disk read speed in MB/s")
    p.add_argument("--chip", default=None, help="with --ram-gb: its chip name, for the display")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=command)
