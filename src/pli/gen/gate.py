"""PLI 5.8: the gate in front of the general model, in the parent process of ``pli serve --supervise``.

Text requests pass through it on their way to the general model (the child process). While the child is not
there (set aside for a generation, loading again, starting) the gate is closed and the requests wait in a queue
ordered by priority level (server/priority.py: 1 Shyrka, 2 a person, 3 background), then by arrival. When the gate
opens they are let through one at a time: the next one leaves only when the previous one has been sent to the child,
so that the child sees them in the order of the queue and a level 1 request is first.

States: ``demarrage`` (first load), ``charge`` (open), ``de_cote`` (stopped for a generation), ``reprise`` (loading
again). Only ``charge`` lets requests through. This module imports nothing from the engine.
"""

from __future__ import annotations

import heapq
import itertools
import threading
import time
from typing import Any, Callable

STARTING = "demarrage"
LOADED = "charge"
DE_COTE = "de_cote"
RESUME = "reprise"


class Billet:
    """One request in the gate: waiting, then let through (``accorde``), then done."""

    __slots__ = ("level", "seq", "t", "info", "granted", "sent", "cancelled", "finished")

    def __init__(self, level: int, seq: int, info: dict[str, Any]) -> None:
        self.level = level
        self.seq = seq
        self.t = time.monotonic()
        self.info = info
        self.granted = self.sent = self.cancelled = self.finished = False


class Gate:
    def __init__(self, state: str = STARTING) -> None:
        self._c = threading.Condition()
        self.state = state
        self.since = time.time()
        self._file: list[tuple[int, int, Billet]] = []
        self._seq = itertools.count()
        self._actifs: set[Billet] = set()
        self._in_send = 0
        self.set_asides = 0
        self.resumes = 0
        self.load_once = state == LOADED

    # state ------------------------------------------------------------------------------------------------------

    def changer(self, state: str) -> None:
        """Sets the state; entering ``charge`` lets the queue go."""

        with self._c:
            if state != self.state:
                self.state = state
                self.since = time.time()
            if state == LOADED:
                self.load_once = True
            self._dispatch()
            self._c.notify_all()

    def open_gate(self) -> None:
        self.changer(LOADED)

    def close(self, state: str, delay_s: float) -> bool:
        """Closes the gate for ``etat`` and waits for the requests in progress to end (``delai_s``).

        New requests wait from now on. If some are still running at the end of the delay the gate opens again and
        the result is False: nothing is cut.
        """

        end = time.monotonic() + max(0.0, delay_s)
        with self._c:
            before = self.state
            if before != state:
                self.state = state
                self.since = time.time()
            while self._actifs:
                rest = end - time.monotonic()
                if rest <= 0:
                    self.state = before
                    self.since = time.time()
                    self._dispatch()
                    self._c.notify_all()
                    return False
                self._c.wait(min(rest, 0.5))
            if state == DE_COTE:
                self.set_asides += 1
            return True

    # requests ---------------------------------------------------------------------------------------------------

    def enter(self, level: int, delay_s: float | None = None, gone: Callable[[], bool] | None = None,
               info: dict[str, Any] | None = None) -> Billet | None:
        """Waits for the turn of a request. None: the delay ended or the client left (nothing was taken)."""

        end = None if delay_s is None else time.monotonic() + delay_s
        with self._c:
            b = Billet(int(level), next(self._seq), info or {})
            heapq.heappush(self._file, (b.level, b.seq, b))
            self._dispatch()
            while not b.granted:
                rest = None if end is None else end - time.monotonic()
                if rest is not None and rest <= 0:
                    self._remove(b)
                    return None
                self._c.wait(0.5 if rest is None else min(0.5, rest))
                if not b.granted and gone is not None and gone():
                    self._remove(b)
                    return None
            return b

    def _remove(self, b: Billet) -> None:         # lock held: a cancelled ticket does not stay in the heap
        b.cancelled = True
        self._file = [x for x in self._file if x[2] is not b]
        heapq.heapify(self._file)

    def sent(self, b: Billet) -> None:
        """The request has been sent to the child: the next one may leave."""

        with self._c:
            if b.granted and not b.sent:
                b.sent = True
                self._in_send -= 1
                self._dispatch()
                self._c.notify_all()

    def leave(self, b: Billet) -> None:
        """The request is over (answered, failed or abandoned)."""

        self.sent(b)
        with self._c:
            if b.granted and not b.finished:
                b.finished = True
                self._actifs.discard(b)
                self._c.notify_all()

    def _dispatch(self) -> None:                 # lock held
        while self._file and self.state == LOADED and self._in_send == 0:
            _, _, b = heapq.heappop(self._file)
            if b.cancelled:
                continue
            b.granted = True
            self._actifs.add(b)
            self._in_send += 1
            self._c.notify_all()

    # for the supervisor ---------------------------------------------------------------------------------------------

    def blocked(self) -> int:
        """Requests waiting while the gate is closed (the general model is not there); 0 when it is open."""

        with self._c:
            return 0 if self.state == LOADED else sum(1 for _, _, b in self._file if not b.cancelled)

    def level1(self) -> bool:
        """A level 1 request is waiting or being served."""

        with self._c:
            return (any(b.level <= 1 and not b.cancelled for _, _, b in self._file)
                    or any(b.level <= 1 for b in self._actifs))

    # for /health ------------------------------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        with self._c:
            now = time.monotonic()
            waiting = sorted((b for _, _, b in self._file if not b.cancelled), key=lambda b: (b.level, b.seq))
            return {"state": self.state, "since": self.since, "running": len(self._actifs),
                    "pending": len(waiting), "set_asides": self.set_asides, "resumes": self.resumes,
                    "file": [{"level": b.level, "wait_s": round(now - b.t, 1), **b.info}
                             for b in waiting[:16]]}
