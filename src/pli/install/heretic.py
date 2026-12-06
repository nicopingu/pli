"""PLI 7 (Nicolas, 25/11/2026 14:24): Heretic on demand, to lift a model's refusals.

Heretic (p-e-w/heretic, PyPI ``heretic-llm``) and its MLX port (scoltzero/heretic-mlx, installed from its GitHub
repository: it is not on PyPI) are AGPL-3.0 programs: PLI never vendors nor imports them. ``pli heretic`` finds the
program in its own venv (or installs it there when asked: ``--installer``), then runs it as a separate process with the
arguments given after ``--``. The requantization of the result and its switch into production stay the person's
decision; on c3po a run goes through the bench queue (it loads a model), which this command does not do by itself.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROGRAMMES = {
    "mlx": {"binary": "heretic-mlx", "pip": "git+https://github.com/scoltzero/heretic-mlx",
            "venvs": ("~/venvs/heretic-mlx", "~/.local/share/pli/heretic-mlx")},
    "torch": {"binary": "heretic", "pip": "heretic-llm",
              "venvs": ("~/venvs/heretic", "~/.local/share/pli/heretic")},
}


def find(engine: str) -> str | None:
    p = PROGRAMMES[engine]
    for v in p["venvs"]:
        b = Path(os.path.expanduser(v)) / "bin" / p["binary"]
        if b.exists() and os.access(b, os.X_OK):
            return str(b)
    return shutil.which(p["binary"])


def installer(engine: str, python: str | None = None) -> str:
    p = PROGRAMMES[engine]
    venv = Path(os.path.expanduser(p["venvs"][-1]))
    venv.parent.mkdir(parents=True, exist_ok=True)
    if not (venv / "bin" / "python").exists():
        subprocess.run([python or sys.executable, "-m", "venv", str(venv)], check=True)
    subprocess.run([str(venv / "bin" / "pip"), "install", "-U", p["pip"]], check=True)
    return str(venv / "bin" / p["binary"])


def command(a: argparse.Namespace) -> int:
    rest = list(a.args or [])
    if rest[:1] == ["--"]:
        rest = rest[1:]
    b = find(a.engine)
    if a.installer and b is None:
        print(f"installing {PROGRAMMES[a.engine]['pip']} in its own venv (AGPL-3.0, run as a separate program)")
        b = installer(a.engine)
    if b is None:
        print(f"pli heretic: {PROGRAMMES[a.engine]['binary']} not found; pli heretic --moteur {a.engine} --installer "
              f"installs {PROGRAMMES[a.engine]['pip']} in its own venv", file=sys.stderr)
        return 1
    if a.check:
        print(f"{a.engine}: {b}")
        return 0
    if not rest:
        print("pli heretic: give the program's arguments after --, e.g. pli heretic -- MODEL --n-trials 100", file=sys.stderr)
        return 2
    return subprocess.call([b, *rest])


def register(commands) -> None:
    p = commands.add_parser("heretic", help="run Heretic (outside program, AGPL-3.0) to lift a model's refusals")
    p.add_argument("--engine", "--moteur", dest='engine', choices=sorted(PROGRAMMES), default="mlx", help="mlx (heretic-mlx) or torch (heretic-llm)")
    p.add_argument("--installer", action="store_true", help="install it in its own venv if it is missing")
    p.add_argument("--verify", "--verifier", dest='check', action="store_true", help="only say where it is")
    p.add_argument("args", nargs=argparse.REMAINDER, help="-- then the program's own arguments")
    p.set_defaults(func=command)
