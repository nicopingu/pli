"""PLI 5: the general model frees memory before an image or video child process loads (behind PLI_GEN=1).

``liberer_pour_gen(octets)``: on the engine thread (``Scheduler.on_engine``, engine at rest: no live stream, no
open prompt, so no checkpoint being written), empties the MLX buffer cache, then evicts conversation checkpoints
from oldest to newest, those that can be found on disk or that the next checkpoint continues (the others remain),
waits for writes to finish, measures what is actually freed, and lowers the MLX memory limit, the MLX cache limit and
the prompt admission budget by that amount so the general model does not reclaim it.
``plafonner_pour_gen()`` (PLI 5.6.3): when a child starts without anything to free, empties the buffer cache and caps
the MLX memory limit and the prompt budget at what the general model holds now (plus the margin), so that it does not
grow into the child's memory while the child computes; its new conversations push older checkpoints to disk instead.
``rendre_apres_gen()``: restores these limits (evicted checkpoints are re-read from disk on demand).
``limiter_parallele(n)``: during a video (key video_parallele_general), the general model admits only n generations at a
time; None restores the original count. Scheduler._room re-reads ``lanes`` each turn (server/scheduler.py:497-500):
excess requests wait in the scheduler queue, none are refused, those already started continue.
This module does not import MLX: the execution layer (``mx``) and the engine thread are given to it.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

GB = 1024**3


class GeneralMemory:
    def __init__(self, *, store: Any, runtime: Any, on_engine: Callable[..., Any],
                 free_tampons: Callable[[], None] | None = None,
                 wait_writes: Callable[[float], bool] | None = None,
                 prompt_memory: Any = None,
                 can_write: Callable[[Any], bool] | None = None,
                 en_cours: Callable[[Any], bool] | None = None,
                 margin_bytes: int = 2 * GB, delay_engine_s: float = 5.0, delay_write_s: float = 120.0,
                 cache_pendant_gen_bytes: int = 2 * GB, scheduler: Any = None) -> None:
        self.scheduler = scheduler
        self._lanes_origin: int | None = None
        self.store = store
        self.runtime = runtime
        self.on_engine = on_engine
        self.free_tampons = free_tampons
        self.wait_writes = wait_writes
        self.prompt_memory = prompt_memory
        self.can_write = can_write
        self.en_cours = en_cours or (lambda entry: any(getattr(item, "pli_live", 0) for item in entry.cache))
        self.margin_bytes = int(margin_bytes)
        # MLX buffer cache left to the general model during a child: 0 made it give back and ask again for each buffer
        # (bench gen5-bench2 of 11/13/2026: first token 1k 5.17 s -> 6.9 to 7.1 s, write -11%)
        self.cache_pendant_gen_bytes = max(0, int(cache_pendant_gen_bytes))
        self.delay_engine_s = float(delay_engine_s)
        self.delay_write_s = float(delay_write_s)
        self._lock = threading.Lock()
        self._before: dict[str, int] | None = None      # original limits, present while the general model is lowered
        self.rendered_total = 0                           # bytes kept for child processes since the first lowering
        self.evinces = 0
        self._family_cap: str | None = None       # family of the child the cap was taken for (status message only)

    # --- API interne ---------------------------------------------------------------------------------------------
    def release_for_gen(self, nbytes: int) -> int:
        """Bytes actually freed (0 if the engine is not free in time: nothing is then touched)."""

        nbytes = int(nbytes)
        if nbytes <= 0:
            return 0
        abandon = threading.Event()

        def on_engine(_engine: Any) -> int:
            if abandon.is_set():                       # the caller gave up: the queued call does nothing
                return 0
            with self._lock:
                return self._release(nbytes)

        try:
            return int(self.on_engine(on_engine, timeout=self.delay_engine_s))
        except TimeoutError:
            abandon.set()
            return 0

    def give_back_after_gen(self) -> None:
        with self._lock:
            before, self._before = self._before, None
            self.rendered_total = 0
            self._family_cap = None
            if before is None:
                return
            self.runtime.set_memory_limit(before["limit"])
            self.runtime.set_cache_limit(before["cache"])
            if self.prompt_memory is not None:
                self.prompt_memory.budget += before["budget_retire"]

    def cap_for_gen(self, required: int | None = None, free: int | None = None, family: str | None = None) -> bool:
        """Caps the general model at its current use while a child runs (True: capped now or already lowered).

        PLI 5.8.2: ``requis`` (what the child needs) and ``libre`` (memory available when it starts) given, the general
        model keeps the growth that the child leaves it (``libre - requis``, never below the margin): the cap no longer
        takes the whole free budget for a child that asks for 4 GB (21:56 incident of 11/18, 16.6 GiB withheld from a
        78k-token request for a voice child at rest). Without them: the former cap (current use + margin)."""

        abandon = threading.Event()

        def on_engine(_engine: Any) -> bool:
            if abandon.is_set():
                return False
            with self._lock:
                if self._before is not None:          # already lowered by a release: those limits stay
                    return True
                self._empty()
                self._cap(required, free)
                self._family_cap = family
                return True

        try:
            return bool(self.on_engine(on_engine, timeout=self.delay_engine_s))
        except TimeoutError:
            abandon.set()
            return False

    def lowered(self) -> bool:
        return self._before is not None

    def held(self) -> int:
        """Bytes of the prompt budget given up to a generation child now (0: none)."""

        before = self._before
        return int(before.get("budget_retire", 0)) if before else 0

    def hold_reason(self) -> str:
        """PLI 5.8.2: the status of a request held for a generation (shown in /health and in the stream's sign of life)."""

        name = f"\"{self._family_cap}\"" if self._family_cap else "image, video or voice"
        return (f"memory taken by the {name} generation ({self.held() / GB:.1f} GiB to give back): "
                "given back as soon as its children are idle")

    def limit_parallel(self, n: int | None) -> None:
        if self.scheduler is None:
            return
        if self._lanes_origin is None:
            self._lanes_origin = int(self.scheduler.lanes)
        # an integer assignment: the engine thread reads it on the next turn, without a lock
        self.scheduler.lanes = self._lanes_origin if n is None else max(1, min(int(n), self._lanes_origin))

    # --- on the engine thread ------------------------------------------------------------------------------------
    def _used(self) -> int:
        return int(self.runtime.get_active_memory()) + int(self.runtime.get_cache_memory())

    def _empty(self) -> None:
        if self.free_tampons is not None:
            self.free_tampons()
        self.runtime.clear_cache()

    def _release(self, nbytes: int) -> int:
        before = self._used()
        self._empty()
        render = before - self._used()
        while render < nbytes:
            estimated = render
            evince = False
            while estimated < nbytes:
                entry = None if self.store is None else self.store.evict_oldest(can_write=self.can_write, in_use=self.en_cours)
                if entry is None:
                    break
                evince = True
                self.evinces += 1
                estimated += int(entry.nbytes)
            if not evince:
                break
            if self.wait_writes is not None:
                self.wait_writes(self.delay_write_s)     # written arrays remain in memory until then
            self._empty()
            render = before - self._used()
        render = max(0, render)
        if render > 0:
            self._lower(render)
        return render

    def _cap(self, required: int | None = None, free: int | None = None) -> None:
        old_cache = int(self.runtime.set_cache_limit(self.cache_pendant_gen_bytes))
        if old_cache < self.cache_pendant_gen_bytes:
            self.runtime.set_cache_limit(old_cache)
        self._kept_cache = min(old_cache, self.cache_pendant_gen_bytes)
        growth = self.margin_bytes
        if required is not None and free is not None:      # PLI 5.8.2: what is left once the child has its memory
            growth = max(growth, int(free) - int(required))
        limit = max(self._used() + growth + self._kept_cache, 1)
        old = int(self.runtime.set_memory_limit(limit))
        if old < limit:                        # never above the original setting
            self.runtime.set_memory_limit(old)
            limit = old
        retire = 0
        if self.prompt_memory is not None:
            retire = max(0, min(int(self.prompt_memory.budget), int(self.prompt_memory.budget) - limit))
            self.prompt_memory.budget -= retire
        self._before = {"limit": old, "cache": old_cache, "budget_retire": retire}
        self.rendered_total = 0

    def _lower(self, render: int) -> None:
        first = self._before is None
        total = render if first else self.rendered_total + render
        if first:
            old_cache = int(self.runtime.set_cache_limit(self.cache_pendant_gen_bytes))
            if old_cache < self.cache_pendant_gen_bytes:      # never go above the original setting
                self.runtime.set_cache_limit(old_cache)
            self._kept_cache = min(old_cache, self.cache_pendant_gen_bytes)
        limit = max(self._used() + self.margin_bytes + getattr(self, "_kept_cache", 0), 1)
        if first:
            old = self.runtime.set_memory_limit(limit)
            self._before = {"limit": int(old), "cache": int(old_cache), "budget_retire": 0}
        target = min(self._before["limit"], max(limit, self._before["limit"] - total))
        self.runtime.set_memory_limit(target)
        self.rendered_total = total
        if self.prompt_memory is not None:
            retire = min(render, int(self.prompt_memory.budget))
            self.prompt_memory.budget -= retire
            self._before["budget_retire"] += retire


def plug(supervisor: Any, app: Any) -> GeneralMemory:
    """Links the supervisor to the general model of ``app`` via two callbacks; MLX is imported only here."""

    import mlx.core as mx

    prompt_memory = getattr(app, "prompt_memory", None)
    runtime = getattr(prompt_memory, "runtime", None) or mx
    scheduler = app.scheduler
    writer = getattr(app, "spill_writer", None)
    spill_bytes = int(getattr(app, "spill_bytes", 0) or 0)

    def tampons() -> None:
        getattr(scheduler.engine, "release_rounds", lambda: None)()
        if prompt_memory is not None:
            prompt_memory.release_freed()

    memory = GeneralMemory(
        store=getattr(app, "checkpoints", None), runtime=runtime, on_engine=scheduler.on_engine, free_tampons=tampons,
        wait_writes=writer.drain if writer is not None else None, prompt_memory=prompt_memory,
        can_write=lambda entry: int(entry.nbytes) <= spill_bytes,
        margin_bytes=int(float(os.environ.get("PLI_GEN_MARGE_GO", "2")) * GB),
        cache_pendant_gen_bytes=int(float(os.environ.get("PLI_GEN_CACHE_GO", "2")) * GB), scheduler=scheduler,
        # PLI 5.6.3: up to 60 s for the engine to be at rest between two requests (5 s gave up during short text turns)
        delay_engine_s=float(os.environ.get("PLI_GEN_ENGINE_WAIT_S", "60")))
    supervisor.release = memory.release_for_gen
    supervisor.give_back = memory.give_back_after_gen
    supervisor.cap = memory.cap_for_gen
    supervisor.parallel = memory.limit_parallel
    # PLI 5.7: a request that fits only once the child gives the memory back waits for it (Scheduler._held_for_generation)
    scheduler.withheld = memory.held
    scheduler.withheld_reason = memory.hold_reason
    return memory
