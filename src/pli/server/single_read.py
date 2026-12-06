"""PLI 7.2 (R2 and R1): one reading per prompt, a free-memory floor for long readings, a guard on slowed readings,
and the reading that follows a summary of the conversation by the client (Hermes) put first among the long ones.

Seen in production on 27/11/2026: the same prompt of 86,592 tokens read twice at the same time (1,278 s and 1,380 s,
63 tokens a second instead of about 185), and 17 readings of 30,000 to 40,000 tokens after a summary of Hermes, some
passed by the short prompts (388 s for 30,000 tokens). This module decides; the scheduler and the prompt filling call it.

Settings (environment, read at import):
  PLI_READ_ONCE=1             a long prompt that extends a prompt being read waits for that reading, then resumes from
                              its stored prefix (0: off)
  PLI_READ_LONG=8192          tokens left to read from which a reading is "long"
  PLI_READ_FLOOR_GB=4         below this free memory (GB: free, speculative, purgeable and file-cache pages), one long
                              reading at a time; the short
                              prompts still pass (0: off)
  PLI_READ_SLOW_RATIO=0.5     a chunk read under this share of the usual speed at the same depth is slow
  PLI_READ_SLOW_S=30          slow for this long: the reading is "slowed" (event lecture_freinee, no new long reading)
  PLI_READ_AFTER_SUMMARY=1    a long prompt whose known conversation stops right after a system block (a summary by the
                              client) is read first among the long readings (0: off)
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
import time
from typing import Any, Callable, Iterable


ONCE = os.environ.get("PLI_READ_ONCE", "1") != "0"
LONG = int(float(os.environ.get("PLI_READ_LONG", "8192") or 8192))
FLOOR_GB = float(os.environ.get("PLI_READ_FLOOR_GB", "4") or 4)
SLOW_RATIO = float(os.environ.get("PLI_READ_SLOW_RATIO", "0.5") or 0.5)
SLOW_S = float(os.environ.get("PLI_READ_SLOW_S", "30") or 30)
AFTER_SUMMARY = os.environ.get("PLI_READ_AFTER_SUMMARY", "1") != "0"
SETTINGS = {"once": ONCE, "long": LONG, "floor_gb": FLOOR_GB, "slow_ratio": SLOW_RATIO, "slow_s": SLOW_S,
            "after_summary": AFTER_SUMMARY}
GB = 1024 ** 3


# --- free memory (macOS sysctl, no subprocess; None elsewhere) -------------------------------------------------------
_libc = None
_mem_lock = threading.Lock()
_mem_cache: dict[str, Any] = {"t": -1e9, "v": None}


def _sysctl_int(name: str) -> int | None:
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL(ctypes.util.find_library("c"))
        size = ctypes.c_size_t(8)
        buf = ctypes.c_uint64(0)
        if _libc.sysctlbyname(name.encode(), ctypes.byref(buf), ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
            return None
        return int(buf.value) if size.value == 8 else int(buf.value & 0xFFFFFFFF)
    except Exception:  # noqa: BLE001 - no reading: no floor, never an error
        return None


def _swap_used() -> int | None:
    class XswUsage(ctypes.Structure):
        _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                    ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_uint32)]
    try:
        global _libc
        if _libc is None:
            _libc = ctypes.CDLL(ctypes.util.find_library("c"))
        u = XswUsage()
        size = ctypes.c_size_t(ctypes.sizeof(u))
        if _libc.sysctlbyname(b"vm.swapusage", ctypes.byref(u), ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
            return None
        return int(u.used)
    except Exception:  # noqa: BLE001
        return None


def memory(max_age_s: float = 2.0, clock: Callable[[], float] = time.monotonic) -> dict[str, float] | None:
    """{"free_gb", "swap_gb"} read at most every ``max_age_s``; None where the platform gives nothing. ``free_gb`` counts
    the pages macOS can hand out without writing anything: free, speculative, purgeable and file cache."""

    now = clock()
    with _mem_lock:
        if now - _mem_cache["t"] < max_age_s:
            return _mem_cache["v"]
        page = _sysctl_int("hw.pagesize")
        free = _sysctl_int("vm.page_free_count")
        spec = _sysctl_int("vm.page_speculative_count")
        purge = _sysctl_int("vm.page_purgeable_count")
        files = _sysctl_int("vm.page_pageable_external_count")      # file cache macOS gives back at once
        swap = _swap_used()
        v = None
        if page and free is not None:
            v = {"free_gb": round((free + (spec or 0) + (purge or 0) + (files or 0)) * page / GB, 2),
                 "swap_gb": None if swap is None else round(swap / GB, 2)}
        _mem_cache.update(t=now, v=v)
        return v


# --- prefixes ---------------------------------------------------------------------------------------------------------
def common_prefix(a: Any, b: Any) -> int:
    """Length of the common prefix of two token lists (slice comparisons: C speed, log2(n) of them)."""

    n = min(len(a), len(b))
    if n == 0:
        return 0
    a, b = list(a[:n]), list(b[:n])
    if a == b:
        return n
    lo, hi = 0, n                    # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


# --- admission: wait for a reading in progress, or for memory ---------------------------------------------------------
def wait(job: Any, fills: Iterable[Any], mem: Callable[[], dict[str, float] | None] = memory) -> str | None:
    """Why ``job`` should wait before its prompt is opened, or None. Only long prompts ever wait."""

    fills = [f for f in fills if getattr(f, "job", None) is not job]
    total = len(job.prompt_ids)
    if total < LONG or not fills:
        return None
    if ONCE:
        for f in fills:
            if int(getattr(f, "left", 0)) <= 0:
                continue
            common = common_prefix(job.prompt_ids, f.job.prompt_ids)
            if common >= LONG and common >= 0.9 * total:
                return f"same prompt as {getattr(f.job, 'job_id', '?')}, being read ({common} tokens in common)"
    longues = [f for f in fills if int(getattr(f, "left", 0)) >= LONG]
    if not longues:
        return None
    if any(getattr(f, "_pli_braked", False) for f in longues):
        return "a long reading is slowed down: it goes first"
    if FLOOR_GB > 0:
        m = mem()
        if m is not None and m["free_gb"] < FLOOR_GB:
            return f"free memory {m['free_gb']} GB under the {FLOOR_GB:g} GB floor: one long reading at a time"
    return None


# --- the order of the chunks ------------------------------------------------------------------------------------------
def read_rank(f: Any) -> tuple:
    """Sort key of an open prompt for the next chunk: background last; then the short prompts (left under LONG), fewest
    tokens first, as before; then the long readings, the one that follows a summary first."""

    left = int(getattr(f, "left", 0))
    longue = left >= LONG
    after = bool(getattr(f.job, "_pli_after_resume", False)) if AFTER_SUMMARY else False
    return (bool(getattr(f.job, "background", False)), 0 if not longue else (1 if after else 2), left)


def after_summary(prompt: Any, cached: int, entries: Iterable[Any]) -> int | None:
    """The length of the known conversation if ``prompt`` (resumed at ``cached`` from a system block) is a summary of it:
    a stored conversation of the same start that stops agreeing within 512 tokens after the resumed block, and that was
    long (at least ``cached + LONG``). None otherwise."""

    if cached <= 0 or len(prompt) - cached < LONG:
        return None
    best = None
    for e in entries:
        if getattr(e, "pinned", False):
            continue
        tokens = getattr(e, "tokens", None) or ()
        if len(tokens) < cached + LONG:
            continue
        common = common_prefix(prompt, tokens)
        if cached <= common <= cached + 512:
            best = max(best or 0, len(tokens))
    return best


# --- the guard on slowed readings -------------------------------------------------------------------------------------
class ReadTracker:
    """The usual chunk speed per depth (8,192-token bands), and the readings that stay under SLOW_RATIO of it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.ref: dict[int, float] = {}

    def observe(self, filling: Any, fed: int, seconds: float, depth: int) -> dict[str, Any] | None:
        """After a chunk of ``fed`` tokens read in ``seconds`` at ``depth``: the event to write when the reading
        becomes slowed (once, until it recovers), else None."""

        if fed < 256 or seconds <= 0:
            return None
        rate = fed / seconds
        band = int(depth) // 8192
        own = self.ref.get(band)
        ref = own
        if ref is None and self.ref:          # no reading seen at this depth yet: the nearest depth's speed
            ref = self.ref[min(self.ref, key=lambda b: abs(b - band))]
        now = self.clock()
        lent = ref is not None and rate < SLOW_RATIO * ref
        if not lent:
            self.ref[band] = rate if own is None else 0.8 * own + 0.2 * rate
            filling._pli_lent_since = None
            if getattr(filling, "_pli_braked", False):
                filling._pli_braked = False
            return None
        since = getattr(filling, "_pli_lent_since", None)
        if since is None:
            filling._pli_lent_since = now
            return None
        if now - since >= SLOW_S and not getattr(filling, "_pli_braked", False):
            filling._pli_braked = True
            m = memory() or {}
            return {"speed": round(rate, 1), "expected": round(ref, 1), "since_s": round(now - since, 1),
                    "free_gb": m.get("free_gb"), "swap_go": m.get("swap_gb")}
        return None
