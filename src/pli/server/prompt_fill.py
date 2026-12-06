"""Open prompts prefill a chunk a step, the fewest tokens left first, with the live streams' rounds between chunks."""

from __future__ import annotations

import os

from dataclasses import dataclass, field
from pli.additions import events as _ev
from pli.additions import trace as _tr
from pli.additions import trace_layers as _tc
import time
from typing import Any

from pli.engine.lane_engine import LaneStream
from pli.server.cancellation import PrefillGuard, RequestCancelled
from pli.server.checkpoints import choose_checkpoints
from pli.server import single_read as _was_read
_KEEP_REPLY = __import__("os").environ.get("PLI_KEEP_REPLY", "0") == "1"   # PLI (23/10/2026): see server/text.py
# PLI (30/10/2026, event log of 29-30/10: 53 requests read again in full, 4,300 s in 24 h): PLI_REREAD_DISK=1 (off)
# looks at the disk again at a request's first chunk. Between the open (the only lookup until now) and that chunk,
# the request's checkpoint can be evicted by another request's (two agent sessions taking turns under the budget); it is
# then on disk (spilled), and reads back in 1 to 2 s instead of 4 to 6 min of prefill. No effect when memory already has the longest.
_REREAD_DISK = __import__("os").environ.get("PLI_REREAD_DISK", "0") == "1"
# PLI (04/11/2026, ported to 4.1.2 on 10/11): under PLI_KEEP_REPLY, memory resumes a reply-end checkpoint (not a chunk start)
# but the disk was searched at chunk starts only: a spilled reply end was never read back (production journal 20/10 -> 04/11:
# 249 requests read again over half their prompt while that checkpoint was on disk; 05/11 -> 10/11 on 4.1.2: 7 requests,
# 700 s a day). PLI_DISK_REPLY_END=1 (off): the disk takes the lengths memory takes. Same state as if it had stayed in memory.
_DISK_REPLY_END = __import__("os").environ.get("PLI_DISK_REPLY_END", "0") == "1"


def _disk_accepts(starts: Any) -> Any:
    """The checkpoint lengths the disk lookup takes for this prompt (memory's under the setting)."""

    if _DISK_REPLY_END and _KEEP_REPLY:
        return lambda n: n in starts or _KEEP_REPLY
    return lambda n: n in starts
from pli.server.errors import CapacityError, RequestError


# PLI 7.2: one "lecture" event per chunk for prompts of at least this many tokens (the long readings only)
READ_EVENT_MIN = 4096


_CHECKPOINT_TRACE = os.environ.get("PLI_CHECKPOINT_TRACE") == "1"   # PLI 0.7.83: the store at each resume, in the log


@dataclass(eq=False)
class Filling:
    """An open prompt: its job, its prefill steps, the shared-prefix starts it keeps, and where its fill stands."""

    job: Any
    steps: Any = None          # its prefill steps, from its first chunk (``_start_fill``)
    starts: Any = None         # its prompt's chunk starts
    shared_at: set[int] = field(default_factory=set)
    left: int = 0              # prompt tokens not fed yet
    passed: int = 0            # other prompts' chunks since this one's last
    held: Any = None           # its PromptMemory reservation (None: no prompt memory)


class PromptFill:
    """The scheduler's prompt filling: its planned chunks keep each stream's solo bits; rounds get a bounded share."""

    clock = staticmethod(time.perf_counter)      # what chunks and rounds are timed with (tests set their own)

    def _start_job(self, job: Any) -> None:
        """Open ``job`` and prefill its whole prompt now (the loop's admissions run rounds between chunks)."""

        filling = self._open_job(job)
        while filling is not None and filling in self._fills:
            self._fill(filling)

    def _open_job(self, job: Any) -> Filling | None:
        """Reserve its memory beside the open prompts; its stored prefix and stream come at its first chunk."""

        job.started_at = time.perf_counter()
        self.starts += 1
        _ev.ev("prefill_start", job, prompt=len(job.prompt_ids))
        self._starting = job
        filling = Filling(job, left=len(job.prompt_ids))
        try:
            job.cancellation.check()
            memory = self.prompt_memory
            if memory is not None:
                getattr(self.engine, "release_rounds", lambda: None)()     # no stream live: rows are nobody's (#95)
                filling.held = memory.begin(len(job.prompt_ids), self._reserved(int(job.max_tokens)),
                                            admit=self.checkpoints is None or job.vision is not None)
                if job.vision is not None:
                    memory.require_workspace(self.engine.model.vision.estimate_workspace_bytes(job.vision))
            # checkpoints sit at the prompt's chunk starts: a shared prefix is kept at the start at or before its end
            starts = filling.starts = self.engine.prompt_chunks(job.prompt_ids)
            filling.shared_at = {starts.floor(n) for n in job.shared_prefix_lens} - {0}
            if self.checkpoints is not None and job.vision is None:
                self._read_disk_block(job.prompt_ids, _disk_accepts(starts))
                entry = self.checkpoints.peek(job.prompt_ids, usable=lambda n: n in starts or _KEEP_REPLY)
                if memory is not None:
                    memory.require(current_cache=None if entry is None else entry.cache, keep=entry)
                filling.left -= 0 if entry is None else len(entry.tokens)
        except Exception as exc:  # noqa: BLE001 - reported to the waiting request, as a failed prefill is
            self._end_fill(filling, exc)
            return None
        if _tr.active():
            _tr.pt("open", job.job_id, t=job.started_at, ms=(time.perf_counter() - job.started_at) * 1e3,
                   prompt=len(job.prompt_ids), left=filling.left, prefills=len(self._fills))
        self._fills.append(filling)
        return filling

    def _start_fill(self, filling: Filling) -> None:
        """Its first chunk: the longest stored prefix now (another prompt may have stored it), then its stream."""

        job, starts, shared_at = filling.job, filling.starts, filling.shared_at
        _tr_t0 = time.perf_counter()
        cache = None
        cached = 0
        last_prompt: list[int] | None = None
        checkpoints_at: list[int] = []
        if self.checkpoints is not None and job.vision is None:
            if _REREAD_DISK:
                self._read_disk_block(job.prompt_ids, _disk_accepts(starts))
            usable = lambda n: n in starts or _KEEP_REPLY   # PLI: a point at the end of a reply is not a chunk start
            entry = self.checkpoints.peek(job.prompt_ids, usable=usable)
            take = False
            memory = self.prompt_memory
            if memory is not None:
                # Keep the resumed prefix through admission; use its stored arrays as the working cache if copying cannot fit.
                memory.require(current_cache=None if entry is None else entry.cache, keep=entry)
                take = entry is not None and not memory.fits_now()
            hit = self.checkpoints.match(job.prompt_ids, usable=usable, take=take)
            entry = None        # held through the prefill, a stored prefix evicted for this prompt's copy stays
            if hit is not None:
                cached, cache, last_prompt = hit
                if filling.held is not None:
                    filling.held.cache = cache            # its working cache until the first chunk grows it
                if self.disk_blocks is not None and cached in shared_at:
                    self.disk_blocks.touch(job.prompt_ids[:cached])
            filling.left = len(job.prompt_ids) - cached
            if _was_read.AFTER_SUMMARY and cached > 0 and filling.left >= _was_read.LONG:
                try:                              # PLI 7.2 (R1): a summary by the client rewrote the conversation
                    with self.checkpoints._lock:
                        entries = list(self.checkpoints._entries)
                    known = _was_read.after_summary(job.prompt_ids, cached, entries)
                except Exception:  # noqa: BLE001 - a missed detection keeps the usual order
                    known = None
                if known is not None:
                    job._pli_after_resume = True
                    _ev.ev("relecture_apres_resume", job, prompt=len(job.prompt_ids), repris=cached, connue=known)
            nearest = getattr(self.checkpoints, "nearest_prompt", None)
            if last_prompt is None and callable(nearest):
                # PLI (PLI_FORK_MIN): with no resume, the fork point is looked for in the kept prompts (same document, other question)
                last_prompt = nearest(job.prompt_ids)
            chosen = choose_checkpoints(job.history_len, cached, last_prompt, job.prompt_ids)
            checkpoints_at = sorted(at for at in {*(starts.floor(n) for n in chosen), *shared_at}
                                    if cached < at < len(job.prompt_ids))
            if _CHECKPOINT_TRACE:                  # PLI 0.7.83: what the store held and which entries this prompt could use
                with self.checkpoints._lock:
                    held = [(len(e.tokens), len(e.tokens) in starts, bool(e.pinned)) for e in self.checkpoints._entries]
                print(f"[pli] checkpoint trace {job.job_id}: prompt={len(job.prompt_ids)} history={job.history_len} "
                      f"cached={cached} chosen={chosen} at={checkpoints_at} held={held}", flush=True)
        proposer = job.proposer
        if proposer is None and job.drafts and self.proposer_factory is not None:
            proposer = self.proposer_factory()
        stream = LaneStream(
            stream_id=job.job_id,
            prompt_ids=list(job.prompt_ids),
            max_new_tokens=int(job.max_tokens),
            eos_ids=frozenset() if job.ignore_eos else self.eos_ids,
            stop_check=job.stop_check,
            proposer=proposer if job.drafts else None,
            drafts=bool(job.drafts),
            sampling=job.sampling,
            think_budget=int(job.think_budget),
            think_close=tuple(job.think_close),
            think_end=int(job.think_end),
            think_open=bool(job.think_budget),
            call_gate=job.call_gate,
            constraint=job.constraint,
            penalties=_penalty_state(getattr(job, "penalties", None)),
            prompt_data=job.vision,
            retain=job.vision is None,
        )
        if job.label_ids:
            stream.label_ids = tuple(job.label_ids)     # the prefill stops at these logits and draws nothing
        job.stream = stream
        _tr_t1 = time.perf_counter()
        filling.steps = self.engine.begin_stream(stream, cache=cache, cached_tokens=cached,
                                                 checkpoints_at=checkpoints_at)
        if _tr.active():
            _tr.pt("prefix_resume", job.job_id, t=_tr_t0, ms=(_tr_t1 - _tr_t0) * 1e3,
                   stream_ms=(time.perf_counter() - _tr_t1) * 1e3, reused=cached, left=filling.left,
                   checkpoints=len(checkpoints_at), no_copy=bool(cache is not None and filling.held is not None
                                                                 and filling.held.cache is cache) or None)

    def _rounds_had_turn(self) -> bool:
        """Whether rounds spent the credit chunks gave them (decode_share of each chunk's time) or fill_rounds ran."""

        return self._credit <= 0.0 or self._rounds_left <= 0

    def _spend_round(self, seconds: float) -> None:
        self._credit -= seconds
        self._rounds_left -= 1

    def _next_fill(self) -> Filling:
        """Next chunk's prompt: one passed over fill_guard chunks, else foreground, fewest tokens left, opened first."""

        due = [f for f in self._fills if f.passed >= self.fill_guard]
        if due:
            return max(due, key=lambda f: f.passed)         # the most passed over; ties to the one opened first
        return min(self._fills, key=_was_read.read_rank)      # PLI 7.2 (R1): short ones first, then the long readings

    def _chunk_due(self) -> bool:
        """A chunk runs next with no stream live, else once rounds had their share and it fits beside the streams."""

        return bool(self._fills) and (self.engine.active_count == 0 or (self._rounds_had_turn() and self._chunk_fits()))

    def _chunk_fits(self) -> bool:
        """Whether the next chunk fits now: while streams hold more than its admission saw, it waits, not fails."""

        filling = self._next_fill()
        if filling.held is None:
            return True
        self.prompt_memory.focus(filling.held)
        return self.prompt_memory.fits(filling.held.cache)

    def _fill(self, filling: Filling | None = None, abort: BaseException | None = None) -> None:
        """The next chunk of ``filling``, else of the rule's pick (``abort``: stop it between chunks)."""

        filling = filling or self._next_fill()
        started = self.clock()
        fed = getattr(self.engine, "prefill_tokens", 0)
        # several plan chunks a forward only for a lone foreground prompt, with no live stream waiting on it (#72)
        wide = (not getattr(filling.job, "background", False) and len(self._fills) == 1
                and (self.decode_share <= 0 or getattr(self.engine, "active_count", 0) == 0))
        self.engine.prefill_guard = PrefillGuard(filling.job.cancellation, self.prompt_memory, wide=wide)
        if filling.held is not None:
            self.prompt_memory.focus(filling.held)
        try:
            if abort is not None and filling.steps is None:
                raise abort                          # not started: nothing to stop between chunks
            if abort is not None:
                filling.steps.throw(abort)
            else:
                if filling.steps is None:
                    self._start_fill(filling)
                next(filling.steps)
        except StopIteration:
            self._end_fill(filling, None)
        except Exception as exc:  # noqa: BLE001 - a failed or cancelled prefill ends only its own request
            self._end_fill(filling, exc)
        finally:
            self.engine.prefill_guard = None
        fed = getattr(self.engine, "prefill_tokens", 0) - fed
        filling.left -= fed
        self.prefilled.add(fed, self.clock() - started)
        if fed > 0:                           # PLI 7.2: the reading of a prompt, seen by /health and the events
            seconds = max(1e-6, self.clock() - started)
            try:
                filling.job._pli_read_rate = fed / seconds
            except Exception:  # noqa: BLE001 - a job without attributes keeps its reading
                pass
            total = len(filling.job.prompt_ids)
            tracking = getattr(self, "_read_tracking", None)
            if tracking is None:
                tracking = self._read_tracking = _was_read.ReadTracker()
            brake = tracking.observe(filling, fed, seconds, depth=max(0, total - max(0, filling.left) - fed))
            if brake is not None:                 # PLI 7.2 (R2): a reading far under its usual speed for 30 s
                _ev.ev("lecture_freinee", filling.job, total=total, **brake)
                print(f"[pli] reading slowed: {getattr(filling.job, 'job_id', '?')} at {brake['speed']} tok/s "
                      f"(usual {brake['expected']}), free {brake['free_gb']} GB, swap {brake['swap_go']} GB", flush=True)
            if total >= READ_EVENT_MIN:
                _ev.ev("lecture", filling.job, tokens_read=max(0, total - max(0, filling.left)), total=total,
                       speed=round(fed / seconds, 1))
        if _tr.active():
            _tr.pt("chunk", filling.job.job_id, t=started, tokens=fed, ms=(self.clock() - started) * 1e3,
                   left=filling.left, wide=wide, prefills=len(self._fills),
                   streams=int(getattr(self.engine, "active_count", 0)), abort=abort is not None or None)
            if _tc.ACTIVE and fed:     # PLI_TRACE_LAYERS (evolution mode): the detail of the chunk, same request
                d = _tc.take()
                if d:
                    _tr.pt("sub_chunk", filling.job.job_id, t=started, tokens=fed, **d)
        if abort is None:
            for other in self._fills:
                other.passed = 0 if other is filling else other.passed + 1
        # a debt of the last round carries over, an unspent credit does not
        self._credit = min(self._credit, 0.0) + self.decode_share * (self.clock() - started)
        self._rounds_left = self.fill_rounds

    def _end_fill(self, filling: Filling, error: BaseException | None) -> None:
        """A prompt's prefill ended: its stream joins the rounds, or its cancellation or error goes to its request."""

        if filling in self._fills:
            self._fills.remove(filling)
        job, shared_at = filling.job, filling.shared_at
        try:
            if error is not None:
                raise error
            stream = job.stream
            _tr_t0 = time.perf_counter()
            self._keep_checkpoints(job, shared_at)
            if _tr.active():
                _tr.pt("checkpoints", job.job_id, t=_tr_t0, ms=(time.perf_counter() - _tr_t0) * 1e3)
            scored = getattr(stream, "scored", None)
            if scored is not None:
                job.scored = scored
            job.cancellation.check()
            job.prefilled_at = time.perf_counter()
            job.cached_tokens = int(stream.cached_tokens)      # 0 when a stored state was not at a chunk start
            _ev.ev("prefill_end", job, prompt=len(job.prompt_ids), cache=job.cached_tokens,
                   duration=job.prefilled_at - job.started_at)
            if stream.emitted:
                job.chunks.put(list(stream.emitted))
            if stream.finished:
                self._retire(job)
            else:
                self._jobs[stream.stream_id] = job
        except RequestCancelled:
            self._keep_checkpoints(job, shared_at)      # a prefill stopped between chunks: a retry resumes there
            self._discard_job(job)
        except Exception as exc:  # noqa: BLE001 - reported to the waiting request
            if job.stream is None and self._retry_after_generation(job, exc):
                return                                    # PLI 5.8.2: queued again, it waits for the generation's memory
            job.error = (getattr(job, "_pli_refusal_override", None)
                         or (exc.with_traceback(None) if isinstance(exc, RequestError) else exc))
            self._keep_checkpoints(job, shared_at)
            print(f"[pli] start failed {job.job_id} cached={job.cached_tokens}: {type(exc).__name__}: {exc}",
                  flush=True)
            self._finish(job)
        finally:
            if filling.held is not None:
                self.prompt_memory.end(filling.held)

    def _retry_after_generation(self, job: Any, exc: BaseException) -> bool:
        """PLI 5.8.2: a memory refusal while a generation child holds memory (``withheld`` > 0) is not final.

        Admission (``would_fit``) counts every stored prefix as freeable, but opening the prompt keeps the one it resumes:
        with the budget lowered for a child, a 80k-token turn passed admission and was refused at once (11/18, 22:23:54),
        and Hermes, reading « shorten the prompt », gave the whole turn up. A refusal that would not have happened with the
        child's memory is queued again (it is held by ``_held_for_generation`` until the memory comes back, at most
        ``hold_max_s``); after that it is refused with a transient capacity error that does not blame the prompt.
        """

        if not isinstance(exc, RequestError) or isinstance(exc, CapacityError) or getattr(exc, "code", None):
            return False
        memory, withheld = self.prompt_memory, getattr(self, "withheld", None)
        if memory is None or withheld is None or not hasattr(memory, "would_fit") or job.cancellation.cancelled:
            return False
        try:
            extra = int(withheld() or 0)
            reply = self._reserved(int(job.max_tokens))
            if extra <= 0 or not memory.would_fit(len(job.prompt_ids), reply, extra=extra):
                return False
        except Exception:  # noqa: BLE001 - never hold on a broken hook
            return False
        since = getattr(job, "_pli_held_gen", 0.0)
        if since and time.monotonic() - since >= self.hold_max_s:
            job._pli_refusal_override = CapacityError(
                f"Memory is taken for now by an image, video or voice generation ({extra / 2**30:.1f} GiB): "
                "the request is not too long, retry in a minute")
            return False
        if not since:
            job._pli_held_gen = time.monotonic()
            _ev.ev("waiting", job, prompt=len(job.prompt_ids), reason="generation")
            print(f"[pli] request of {len(job.prompt_ids)} tokens refused by the memory while a generation holds "
                  f"{extra / 2**30:.1f} GiB: waits for it instead", flush=True)
        job._pli_refused_gen = True
        self._note_hold(job)
        self._queue.put(job)
        return True

    def _preempt_filling(self, filling: Filling) -> None:
        """Stop a background prefill between chunks for a waiting foreground job; its rerun resumes the progress."""

        self._fills.remove(filling)
        job = filling.job
        try:
            if filling.steps is not None:
                filling.steps.close()              # the prefill keeps its progress as a checkpoint
        finally:
            job.preempted = True
            self.preemptions += 1
            self._keep_checkpoints(job, filling.shared_at)
            if job.stream is not None:
                self.engine.discard_stream(job.stream)
                job.stream.finish_reason = "preempted"
                job.stream.proposer = None
            if filling.held is not None:
                self.prompt_memory.end(filling.held)
            self._finish(job)


__all__ = ["Filling", "PromptFill"]


def _penalty_state(penalties):
    """PLI 7.6.10: a fresh state per stream (a rerun starts from its prompt again), None when neutral."""

    if penalties is None:
        return None
    from pli.engine.penalties import PenaltyState

    return PenaltyState(penalties)
