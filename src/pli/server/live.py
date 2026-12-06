"""One redrawn live throughput line, cleared by other output, off unless stdout is a terminal."""

from __future__ import annotations

import collections
import os
import shutil
import sys
import threading
import time
from typing import Any, Callable

WINDOW = 2.0          # seconds a decode rate averages over, and a prefill chunk's rate stays shown
EVERY = 0.5           # seconds between redraws
CLEAR = "\r\x1b[2K"   # back to the line's start and erase it


class Meter:
    """Decode tokens as rounds land them; ``rate`` averages the last ``window`` seconds."""

    def __init__(self, window: float = WINDOW, clock: Callable[[], float] = time.monotonic) -> None:
        self.window, self.clock = float(window), clock
        self._events: collections.deque[tuple[float, int]] = collections.deque()
        self._lock = threading.Lock()

    def add(self, tokens: int) -> None:
        if tokens > 0:
            with self._lock:
                self._events.append((self.clock(), int(tokens)))

    def rate(self) -> float:
        now = self.clock()
        with self._lock:
            while self._events and self._events[0][0] < now - self.window:
                self._events.popleft()
            return sum(n for _, n in self._events) / self.window


class ChunkRate:
    """Prefill: the newest prompt chunk's own tokens a second, shown for ``window`` seconds after it ends.

    PLI 7.2: with ``active`` (a prompt is still being read), the newest chunk's rate stays shown up to ``HOLD`` seconds:
    a chunk of 2,048 rows takes about 11 s on the 27B at long context, so a 2 s window read 0 between two chunks."""

    HOLD = 120.0

    def __init__(self, window: float = WINDOW, clock: Callable[[], float] = time.monotonic) -> None:
        self.window, self.clock = float(window), clock
        self._last: tuple[float, float] | None = None       # (when it ended, tokens a second)

    def add(self, tokens: int, seconds: float) -> None:
        if tokens > 0 and seconds > 0:
            self._last = (self.clock(), tokens / seconds)

    def rate(self, active: bool = False) -> float:
        last = self._last
        if last is None:
            return 0.0
        return last[1] if self.clock() - last[0] <= (self.HOLD if active else self.window) else 0.0


def snapshot(scheduler: Any) -> dict[str, float]:
    """The live line's numbers, for /health: open connections, how many wait, decode and prefill tokens a second."""

    waiting = scheduler.waiting
    fills = list(getattr(scheduler, "_fills", ()) or ())
    try:                                    # PLI 7.2: the prompts being read now, all together
        total = sum(len(f.job.prompt_ids) for f in fills)
        done = sum(max(0, len(f.job.prompt_ids) - max(0, int(f.left))) for f in fills)
    except Exception:  # noqa: BLE001 - a missed reading never brings /health down
        total = done = 0
    try:
        rate = scheduler.prefilled.rate(active=bool(fills))
    except TypeError:                       # a meter without ``active`` (tests, older engines)
        rate = scheduler.prefilled.rate()
    out = {"connections": scheduler.active + len(scheduler.filling) + waiting, "waiting": waiting,
           "decode_tokens_per_second": round(scheduler.decoded.rate(), 1),
           "prefill_tokens_per_second": round(rate, 1),
           "prefill_tokens": done, "prefill_total": total}
    ane = ane_load()
    if ane is not None:
        out["ane"] = ane
    return out


_ANE: dict[str, Any] = {"t": None, "ms": 0.0, "pct": 0.0}
_ANE_LOCK = threading.Lock()


def ane_load(clock: Callable[[], float] = time.monotonic) -> dict[str, Any] | None:
    """PLI 7.2: the Neural Engine's share of the time since the previous reading (``pct``, 0 to 100), its calls and its
    trip message, from the counters of ``additions/ane/ffn.py``. None when that module is not loaded (no ANE path).

    macmon and powermetrics read 0 W for this private path: these counters are the only reading of its load.
    ``ane_ms`` adds, for each call, the longest of its blocks: the share is that of the wall clock, not per block.
    Readings closer than 0.5 s keep the previous share."""

    mod = sys.modules.get("pli.additions.ane.ffn")
    count = getattr(mod, "count", None) if mod is not None else None
    if not isinstance(count, dict):
        return None
    now, ms = clock(), float(count.get("ane_ms", 0.0) or 0.0)
    with _ANE_LOCK:
        t0 = _ANE["t"]
        if t0 is None or now - t0 >= 0.5 or ms < _ANE["ms"]:
            if t0 is not None and now > t0 and ms >= _ANE["ms"]:
                _ANE["pct"] = max(0.0, min(100.0, (ms - _ANE["ms"]) / ((now - t0) * 1000.0) * 100.0))
            _ANE["t"], _ANE["ms"] = now, ms
        pct = _ANE["pct"]
    return {"pct": round(pct, 1), "calls": int(count.get("ane", 0) or 0), "ms_total": round(ms, 1),
            "tripped": str(count.get("tripped", "") or "")}


# PLI: entries of "requests" at most in /health; the waits beyond stay counted in live.waiting
REQUESTS_MAX = 32


def requests(scheduler: Any, clock: Callable[[], float] = time.perf_counter) -> list[dict[str, Any]]:
    """PLI: one entry per engine request, for /health (per-slot view of a supervision dashboard).

    First the requests that decode (``decoding``), then those whose prompt is being prefilled (``prefilling``), then those
    that wait (``waiting``, in their order of service). PLI has no fixed slot: ``id`` (the request's internal
    identifier) is the only stable key from one reading to the next. ``prefilled_tokens`` also counts the tokens
    reused from the cache (``cached_tokens``). PLI 5.6.6: ``origine`` and ``extrait`` (the first characters of the last
    user message, kept in memory only, see server/origin.py; ``PLI_ORIGINE=0`` removes them).
    Read from the HTTP thread without the engine's lock: copies of the lists, and any surprise returns an empty list rather
    than an error, so as never to bring /health down.
    """

    try:
        now = clock()
        out = [_request(job, "decoding", now) for job in list(getattr(scheduler, "_jobs", {}).values())]
        out += [_request(f.job, "prefilling", now, left=f.left) for f in list(getattr(scheduler, "_fills", ()))]
        held = getattr(scheduler, "_held", None)
        waiting = [] if held is None else [held]
        pending = getattr(scheduler, "_queue", None)
        if pending is not None:
            with pending.mutex:
                entries = sorted(pending.queue, key=lambda entry: entry[:2])
            waiting += [entry[2] for entry in entries]
        out += [_request(job, "waiting", now) for job in waiting[:max(0, REQUESTS_MAX - len(out))]]
        return out[:REQUESTS_MAX]
    except Exception:  # noqa: BLE001 - a missed reading is better than an /health in error
        return []


def waiting(job: Any, within_s: float = 1.5) -> dict[str, Any] | None:
    """PLI 5.8.2: why ``job`` waits (``raison``: short French text, ``depuis``: epoch), None if it is not held for a
    generation now."""

    seen = getattr(job, "_pli_held_seen", 0.0)
    if not seen or time.monotonic() - seen > within_s:
        return None
    return {"reason": getattr(job, "_pli_held_reason", "") or "memory taken by a generation",
            "since": round(float(getattr(job, "_pli_held_epoch", time.time())), 1)}


def job_status(scheduler: Any, job: Any | None) -> str:
    """PLI 5.8.2: one line for the stream's sign of life (never put in ``content``)."""

    if job is None:
        return "preparing the request"
    held = waiting(job)
    if held is not None:
        return f"waiting: {held['reason']} (for {max(0, int(time.time() - held['since']))} s)"
    p = prompt_progress(scheduler, job)
    total, processed = p["total"], p["processed"]
    if total <= 0:
        return "preparing the request"
    if processed >= total:
        return "writing the reply"
    count = lambda n: f"{n:,}".replace(",", " ")  # noqa: E731
    return f"reading the prompt {round(processed / total * 100)} % ({count(processed)} / {count(total)} tokens)"


def prompt_progress(scheduler: Any, job: Any | None) -> dict[str, int]:
    """PLI 5.8.2: llama-server's ``prompt_progress`` of a request (``total``, ``processed``, ``cache``, ``time_ms``), read
    without the engine's lock; zeros while the job does not exist yet (the prompt is being prepared)."""

    if job is None:
        return {"total": 0, "processed": 0, "cache": 0, "time_ms": 0}
    try:
        total = len(job.prompt_ids)
        processed = 0
        filling = next((f for f in list(getattr(scheduler, "_fills", ())) if f.job is job), None)
        if filling is not None:                        # the stream exists from the first chunk: the open prompt decides
            processed = max(0, total - int(filling.left))
        elif getattr(job, "stream", None) is not None:
            processed = total
        stream = getattr(job, "stream", None)
        cached = getattr(stream, "cached_tokens", None) if stream is not None else None
        cache = int(cached if cached is not None else getattr(job, "cached_tokens", 0) or 0)
        time_ms = int(max(0.0, time.perf_counter() - job.submitted_at) * 1000)
        return {"total": total, "processed": min(total, processed), "cache": cache, "time_ms": time_ms}
    except Exception:  # noqa: BLE001 - a sign of life never fails for a missing reading
        return {"total": 0, "processed": 0, "cache": 0, "time_ms": 0}


def _request(job: Any, state: str, now: float, left: int | None = None) -> dict[str, Any]:
    """PLI: the entry of ``job`` in ``requests`` (``left``: prompt tokens not yet prefilled, during prefill)."""

    stream = getattr(job, "stream", None)
    prompt = len(job.prompt_ids)
    read = {"decoding": prompt, "prefilling": prompt - int(left or 0)}.get(state, 0)
    cached = getattr(stream, "cached_tokens", None) if stream is not None else None
    started = float(getattr(job, "started_at", 0.0) or 0.0)
    from pli.server import origin            # PLI 5.6.6: who sent it and what it asks (memory only)

    held = waiting(job) if state == "waiting" else None
    return {"id": str(job.job_id), "state": state, **origin.court(str(job.job_id)),
            **({"waiting": held} if held else {}),
            "background": bool(getattr(job, "background", False)),
            "level": 3 if getattr(job, "background", False) else min(3, max(1, int(getattr(job, "priority", 2) or 2))),
            "decision": bool(getattr(job, "label_ids", ())),
            "prompt_tokens": prompt, "prefilled_tokens": max(0, min(prompt, read)),
            "cached_tokens": int(cached if cached is not None else getattr(job, "cached_tokens", 0) or 0),
            "generated_tokens": len(stream.emitted) if state == "decoding" and stream is not None else 0,
            # PLI 7.2: the reading speed of this prompt (its newest chunk), while it is read
            **({"prefill_tokens_per_second": round(float(getattr(job, "_pli_read_rate", 0.0) or 0.0), 1)}
               if state == "prefilling" else {}),
            "max_tokens": int(job.max_tokens),
            "age_s": round(max(0.0, now - job.submitted_at), 1),
            "running_s": round(max(0.0, now - started), 1) if started and state != "waiting" else None}


def status(scheduler: Any) -> str:
    """``[pli] 3 connections (1 waiting) · decode 142 tok/s · prefill 1,210 tok/s``."""

    now = snapshot(scheduler)
    open_, waiting = now["connections"], now["waiting"]
    line = f"[pli] {open_} connection{'' if open_ == 1 else 's'}"
    if waiting:
        line += f" ({waiting} waiting)"
    return line + (f" · decode {now['decode_tokens_per_second']:,.0f} tok/s"
                   f" · prefill {now['prefill_tokens_per_second']:,.0f} tok/s")


class LiveLine:
    """Redraws ``render()`` on the terminal's last line; writes through ``install``'s proxies clear it first."""

    def __init__(self, render: Callable[[], str], out: Any, every: float = EVERY) -> None:
        self.render, self.out, self.every = render, out, float(every)
        self._lock = threading.RLock()
        self._shown = False
        self._line_start = True          # the newest write ended its line: a redraw can't split a log line
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._tick, name="pli-live", daemon=True)
        self._saved: tuple[Any, Any] | None = None

    def write(self, text: str, real: Any) -> int:
        with self._lock:
            if self._shown:
                self.out.write(CLEAR)
                self.out.flush()
                self._shown = False
            written = real.write(text)
            if text:
                self._line_start = text.endswith("\n")
            return written

    def draw(self) -> None:
        with self._lock:
            if not self._line_start:
                return
            try:
                text = self.render()
            except Exception as exc:  # noqa: BLE001 - a status line must never take the server down
                text = f"[pli] status unavailable: {type(exc).__name__}"
            width = max(20, shutil.get_terminal_size((100, 20)).columns - 1)     # a wrapped line can't be redrawn
            self.out.write(CLEAR + text[:width])
            self.out.flush()
            self._shown = True

    def _tick(self) -> None:
        while not self._stop.wait(self.every):
            self.draw()

    def install(self) -> "LiveLine":
        self._saved = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _Proxy(self, sys.stdout), _Proxy(self, sys.stderr)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            if self._saved is not None:
                sys.stdout, sys.stderr = self._saved
                self._saved = None
            if self._shown:
                self.out.write(CLEAR)
                self.out.flush()
                self._shown = False


class _Proxy:
    """stdout or stderr with the live line cleared before each write."""

    def __init__(self, live: LiveLine, real: Any) -> None:
        self._live, self._real = live, real

    def write(self, text: str) -> int:
        return self._live.write(text, self._real)

    def flush(self) -> None:
        self._real.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def start(app: Any) -> LiveLine | None:
    """The live line for ``app``'s scheduler in a terminal; None when stdout is redirected or PLI_NO_LIVE=1."""

    if os.environ.get("PLI_NO_LIVE") == "1" or not sys.stdout.isatty():
        return None
    scheduler = getattr(app, "scheduler", None)
    return None if scheduler is None else LiveLine(lambda: status(scheduler), sys.stdout).install()
