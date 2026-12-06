"""The reload of the web page: the same command line, started again after a clean stop (docs/web-ui.md, section Reload).

A loaded server stops the usual way (SIGTERM: requests ended, conversations saved, generation children stopped,
``cli.cmd_serve``'s cleanup) and then replaces its own process with ``execv``: same pid (a service manager keeps
watching the same process), same environment, same arguments. ``pli web`` (no model) does the same towards ``pli serve``.
Nothing here runs without a confirmation from the page.
"""

from __future__ import annotations

import os
import re
import signal
import sys
import threading
from typing import Any

SECRET_OPTION = re.compile(r"(api[-_.]key|token|secret|password)", re.I)
DELAY_S = 0.6                # the answer to the page leaves before the stop begins
# PLI 6: the environment before pli.toml became PLI_* variables (cli.main). A reload starts with it, so that a variable
# changed in the file is read again instead of the old value the first launch put in the environment.
LAUNCH_ENV: dict[str, str] | None = None


def argv_courant() -> list[str] | None:
    """The command line of this process, ready for ``execv``: the interpreter, then what python was given."""

    orig = list(getattr(sys, "orig_argv", None) or [])
    if len(orig) < 2:
        return None
    return [sys.executable, *orig[1:]]


def with_model(argv: list[str], old: str | None, new: str | None) -> list[str] | None:
    """``argv`` with the model argument replaced; None if the old model is not there exactly once."""

    if new is None or new == old:
        return argv
    positions = [i for i, a in enumerate(argv) if a == old] if old else []
    if len(positions) != 1:
        return None
    return [*argv[:positions[0]], new, *argv[positions[0] + 1:]]


def argv_serve(model: str, file: str, host: str, port: int, token_file: str | None = None) -> list[str]:
    """What ``pli web`` starts once a model is chosen."""

    argv = [sys.executable, "-m", "pli", "serve", model, "--web", "--config", str(file), "--host", str(host),
            "--port", str(int(port))]
    if token_file:
        argv += ["--web-token-file", str(token_file)]
    return argv


def masquer(argv: list[str]) -> list[str]:
    """The command line for display: the value of an option that looks like a secret is hidden."""

    output, cache = [], False
    for a in argv:
        if cache:
            output.append("***")
            cache = False
        elif a.startswith("--") and "=" in a and SECRET_OPTION.search(a.split("=", 1)[0]):
            output.append(a.split("=", 1)[0] + "=***")
        elif a.startswith("--") and SECRET_OPTION.search(a) and not a.endswith(("-file", "_file")):
            output.append(a)
            cache = True
        else:
            output.append(a)
    return output


def plan(app: Any, argv: list[str]) -> None:
    """Asks the host of the page to stop cleanly, then ``relancer_si_demande`` starts ``argv``."""

    app.restart = argv
    halt = getattr(app, "stop_requested", None) or (lambda: os.kill(os.getpid(), signal.SIGTERM))
    timer = threading.Timer(DELAY_S, halt)
    timer.daemon = True
    timer.start()


def executer(argv: list[str]) -> None:
    print(f"[pli] web page: starting again ({' '.join(masquer(argv))})", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(argv[0], argv, dict(LAUNCH_ENV) if LAUNCH_ENV is not None else dict(os.environ))
