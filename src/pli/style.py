"""Readable terminal output for the ``pli`` commands (PLI 6): bold titles, bullets, simple boxes, statuses ✓ / ✗.

Plain ANSI sequences, no dependency (rich is only an optional extra of PLI). Only bold, underline, green and red are
used: they read on a black and on a white background (no yellow, no grey).

Mode: ``auto`` (default: styled at a terminal, plain otherwise), ``plain`` or ``rich``. From, in order: the variable
``PLI_CLI_STYLE`` (read once, then taken out of the environment so that it never reaches a server's settings
fingerprint), ``[ui] cli_style`` of the settings file, then ``auto``. ``NO_COLOR`` (any value) and an output that is not
a terminal (pipes, service logs) always give plain text, ``rich`` included.
"""

from __future__ import annotations

import os
import sys
from typing import Any, TextIO

MODES = ("auto", "plain", "rich")
VARIABLE = "PLI_CLI_STYLE"
_mode: str | None = None

GRAS, UNDERLINE, VERT, ROUGE, END = "\033[1m", "\033[4m", "\033[32m", "\033[31m", "\033[0m"


def _from_file() -> str | None:
    try:
        from pli.webui import file

        path = os.environ.get("PLI_CONFIG") or str(file.DEFAULT)
        if not os.path.isfile(path):
            return None
        value = file.load(__import__("pathlib").Path(path))["ui"].get("cli_style")
        return value if value in MODES else None
    except Exception:  # noqa: BLE001 - a style never stops a command
        return None


def mode(environ: Any = os.environ) -> str:
    global _mode
    if _mode is None:
        v = environ.pop(VARIABLE, None) if hasattr(environ, "pop") else environ.get(VARIABLE)
        _mode = v if v in MODES else (_from_file() or "auto")
    return _mode


def active(flux: TextIO | None = None, environ: Any = os.environ) -> bool:
    flux = flux or sys.stdout
    if "NO_COLOR" in environ:
        return False
    try:
        tty = flux.isatty()
    except (AttributeError, ValueError):
        tty = False
    return tty and mode(environ) != "plain"


def _s(text: str, *codes: str, flux: TextIO | None = None) -> str:
    return "".join(codes) + text + END if active(flux) else text


def title(text: str, flux: TextIO | None = None) -> str:
    return _s(text, GRAS, flux=flux)


def link(text: str, flux: TextIO | None = None) -> str:
    return _s(text, UNDERLINE, flux=flux)


def ok(text: str, flux: TextIO | None = None) -> str:
    return (_s("✓", GRAS, VERT, flux=flux) if active(flux) else "OK") + " " + text


def ko(text: str, flux: TextIO | None = None) -> str:
    return (_s("✗", GRAS, ROUGE, flux=flux) if active(flux) else "FAILED") + " " + text


def puce(text: str, flux: TextIO | None = None) -> str:
    return ("  • " if active(flux) else "  - ") + text


def cadre(lines: list[str], titre_: str | None = None, flux: TextIO | None = None) -> str:
    """A simple box at a terminal; plain lines otherwise (one per line, the title first)."""

    if not active(flux):
        return "\n".join(([titre_] if titre_ else []) + lines)
    import re

    visible = lambda s: len(re.sub(r"\033\[[0-9;]*m", "", s))  # noqa: E731
    width = max([visible(l) for l in lines] + [visible(titre_ or "") + 2])
    top = "┌─" + (f" {title(titre_, flux)} " if titre_ else "") + "─" * (width - (visible(titre_) + 2 if titre_ else 0)) + "─┐"
    body = [f"│ {l}{' ' * (width - visible(l))} │" for l in lines]
    return "\n".join([top, *body, "└" + "─" * (width + 2) + "┘"])
