"""Make ``pli`` a command of the shell (PLI 6): a link in a folder of the PATH, and how to undo it.

``pli setup`` (and ``pli path``) puts a symbolic link to this installation's ``pli`` in the first writable folder of
``DOSSIERS`` that is already in the PATH (``/opt/homebrew/bin`` on Apple Silicon with Homebrew, then ``/usr/local/bin``,
then ``~/.local/bin``). If none is in the PATH, the link goes to ``~/.local/bin`` and one marked line is added to
``~/.zprofile``. ``pli path --remove`` (and ``pli uninstall``) removes the link and the marked line, nothing else: a link
that points elsewhere, or a file that is not a link, is never touched.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MARQUE = "# added by pli path (pli path --remove takes it away)"


def dirs() -> list[Path]:
    return [Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path.home() / ".local/bin"]


def target() -> Path:
    """This installation's ``pli`` (next to the running Python)."""

    return Path(sys.executable).parent / "pli"


def _in_path(directory: Path, environ=os.environ) -> bool:
    return any(Path(p).expanduser() == directory for p in (environ.get("PATH") or "").split(os.pathsep) if p)


def _line(directory: Path) -> str:
    return f'export PATH="{directory}:$PATH"  {MARQUE}'


def add(environ=os.environ, zprofile: Path | None = None, dirs_: list[Path] | None = None,
            target_: Path | None = None) -> tuple[Path, str]:
    """Returns (the link, what was done). Never replaces a ``pli`` that is not a link to an installation of PLI."""

    target_ = target_ or target()
    zprofile = zprofile or Path.home() / ".zprofile"
    candidates = dirs_ or dirs()
    choices = next((d for d in candidates if d.is_dir() and os.access(d, os.W_OK) and _in_path(d, environ)), None)
    line = False
    if choices is None:
        choices = candidates[-1]
        choices.mkdir(parents=True, exist_ok=True)
        line = True
    link = choices / "pli"
    if link.is_symlink():
        if Path(os.readlink(link)) == target_:
            done = "already there"
        else:
            old = os.readlink(link)
            if not str(old).endswith("/bin/pli"):
                raise ValueError(f"{link} points to {old}, not a PLI installation: left as it is")
            link.unlink()
            link.symlink_to(target_)
            done = f"now points to {target_} (was {old})"
    elif link.exists():
        raise ValueError(f"{link} exists and is not a link: left as it is")
    else:
        link.symlink_to(target_)
        done = f"link to {target_}"
    if line:
        text = zprofile.read_text() if zprofile.exists() else ""
        if MARQUE not in text:
            zprofile.write_text(text + ("" if text.endswith("\n") or not text else "\n") + _line(choices) + "\n")
            done += f"; {zprofile} gains one line (open a new terminal)"
    return link, done


def remove(zprofile: Path | None = None, dirs_: list[Path] | None = None, target_: Path | None = None) -> list[str]:
    """Removes the links to this installation and the marked line. Returns what was removed."""

    target_ = target_ or target()
    zprofile = zprofile or Path.home() / ".zprofile"
    done_items = []
    for d in dirs_ or dirs():
        link = d / "pli"
        if link.is_symlink() and Path(os.readlink(link)) == target_:
            link.unlink()
            done_items.append(str(link))
    if zprofile.exists():
        lines = zprofile.read_text().splitlines(keepends=True)
        gardees = [l for l in lines if MARQUE not in l]
        if len(gardees) != len(lines):
            zprofile.write_text("".join(gardees))
            done_items.append(f"the marked line of {zprofile}")
    return done_items


def command(a) -> int:
    from pli import style

    try:
        if getattr(a, "remove", False):
            done_items = remove()
            print(style.ok("pli path: removed " + (", ".join(done_items) if done_items else "nothing (no link to this installation)")))
        else:
            link, done = add()
            print(style.ok(f"pli path: {link}: {done}. To undo: pli path --remove"))
        return 0
    except (OSError, ValueError) as exc:
        print(style.ko(f"pli path: {exc}", sys.stderr), file=sys.stderr)
        return 1
