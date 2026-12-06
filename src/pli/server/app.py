"""The chat app renders requests and queues them onto one lane engine thread."""

from __future__ import annotations

from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable
import uuid

from pli.engine.lane_engine import LaneEngine, SuffixLookupProposer
from pli.additions import recall as _recall
from pli.additions import events as _ev
from pli.additions import trace as _tr
from pli.additions.falcon import tokens as _falcon_tokens


def _pli_times(received_at) -> str:
    """PLI: arrival and end time of the request at the end of the "done" line, if PLI_LOG_TIMES=1 (off: line unchanged)."""
    import os
    if os.environ.get("PLI_LOG_TIMES", "0") != "1":
        return ""
    end = time.time()
    duration = max(0.0, time.perf_counter() - received_at) if received_at else 0.0
    f = lambda t: time.strftime("%H:%M:%S", time.localtime(t)) + ".%d" % int(t * 10 % 10)
    return f" received={f(end - duration)} end={f(end)} day={time.strftime('%Y-%m-%d', time.localtime(end))}"
from pli.engine import grammar
from pli.server.admission import concurrency
from pli.server.checkpoints import (CheckpointStore, prune_conversations,
                                           save_conversations, spill_conversation)
from pli.server.cancellation import Cancellation
from pli.server.errors import CONTEXT_LIMIT, ContextLengthError, RequestError
from pli.server.choose_requests import ChooserRequests
from pli.server.decision_requests import DecisionRequests
from pli.server.prompt_blocks import PromptBlocks, _REQUEST
from pli.server.request_options import RequestOptions
from pli.server.http import served_model_ids
from pli.server import metrics
from pli.server.scheduler import ChatJob, Scheduler
from pli.server.stopping import StopPolicy, matched_stop
from pli.server.thinking_notes import unanswered
from pli.vision.images import DEFAULT_LIMITS, ImageLimits
from pli.server.text import (
    IncrementalText,
    _LockedTokenizer,
    eos_ids_of,
    hide_tool_calls,
    is_title_request,
    parse_harmony_output,
    CHANNEL_MARKERS, INKLING_MARKERS, INKLING_TEXT_OPEN, inkling_text, is_minicpm5, is_olala, minicpm_text, olala_text,
    reasoning_count,
    split_thinking, think_markers,
    streaming_visible_text,
    template_late_system,
    strip_trailing_stops,
)


def _short_origin(job_id: str) -> str | None:
    from pli.server import origin
    return origin.court(job_id).get("origin")


def _mlx_version() -> str:
    import mlx.core as mx

    return str(mx.__version__)


def _token_sha(tokens: list[int]) -> str:
    """A short fingerprint of a reply's tokens: two runs match byte for byte iff these match."""

    import hashlib

    return hashlib.sha256(",".join(str(int(t)) for t in tokens).encode()).hexdigest()[:12]



def _prefix_points(system_len: int, tools_len: int) -> tuple[int, ...]:
    """Checkpoints of a chat request's system block: its end, 2048 and 512 tokens before it (a client's changing tail);
    PLI 6.0.3: when the tools block ends well before, its end replaces the -512 point. At most 3, each at least 512."""

    if tools_len >= 512 and system_len - tools_len >= 1024:
        # the -512 point falls inside a changing tail of about 1 400 tokens (Hermes, 24/11/2026): it gives way
        pts = {n for n in (system_len - 2048, system_len) if n >= 512}
        if all(abs(tools_len - n) >= 512 for n in pts):
            pts.add(tools_len)
    else:
        pts = {n for n in (system_len - 2048, system_len - 512, system_len) if n >= 512}
    return tuple(sorted(pts))

class ChatApp(RequestOptions, PromptBlocks, DecisionRequests, ChooserRequests):
    """One model behind the OpenAI endpoint (``server.http.make_handler``)."""

    accepts_sampling = True
    accepts_cancellation = True
    accepts_raw_prompt = True
    # the request's tool list never stops prose from streaming
    streams_prose_with_tools = True

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        served_name: str,
        engine_factory: Callable[..., Any] | None = None,
        lanes: int = 1,
        max_rows: int = 16,
        max_draft: int = 32,
        min_match: int = 4,
        default_max_tokens: int = 4096,
        context_window: int = 0,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        thinking_budget: int = 0,
        default_sampling: dict[str, Any] | None = None,
        max_snapshots: int = 3,
        checkpoint_slots: int | None = None,
        checkpoint_budget_bytes: int | None = 16 * 1024**3,
        spill_bytes: int = 0,
        memory_budget_bytes: int | None = None,
        memory_runtime: Any = None,
        model_aliases: list[str] | None = None,
        use_proposer: bool = True,
        snapshot_dir: Path | None = None,
        model_id: str = "",
        model_dir: Path | None = None,
        memory_fraction: float | None = None,
        memory_overhead_bytes: int | None = None,
        fit_context: bool = False,
        decode_share: float = 0.25,
        grow_checkpoints: bool = False,
        vision_max_images: int | None = None,
        fit_wait_s: float = 0.0,
        fit_step_s: float = 5.0,
    ) -> None:
        # three candidate entries per conversation (history boundary, stable prefix, reply end)
        if checkpoint_slots is None:
            checkpoint_slots = max(3 * int(lanes), 8)
        self._model = model
        self.vision = getattr(model, "vision", None)
        self.image_limits = DEFAULT_LIMITS if vision_max_images is None else ImageLimits(max_images=vision_max_images)
        self.served_name = served_name
        self.model_ids = served_model_ids(served_name, model_aliases)
        self.max_batch_size = int(lanes)
        self.tokenizer = tokenizer
        self.tokenizer_lock = threading.Lock()
        self.default_max_tokens = int(default_max_tokens)
        # prompt + reply tokens a request may use (0: no limit)
        self.context_window = int(context_window)
        self.enable_thinking = bool(enable_thinking)
        self.reasoning_effort = reasoning_effort
        # the default thinking budget (0: none; a request's "thinking_budget" overrides it)
        self.thinking_budget = int(thinking_budget)
        self._think_tokens: tuple[tuple[int, ...], int] | None = None
        self.think_markers = think_markers(tokenizer)
        self.olala = is_olala(self.tokenizer)                      # PLI 7.6.6: Olala's reply channels
        self.minicpm = is_minicpm5(self.tokenizer)                 # PLI 7.6.16: MiniCPM5's tool calls
        self.inkling = self.think_markers == INKLING_MARKERS and not self.olala   # PLI 7.6: Inkling 2's reply messages
        # ``exact_sampling.Sampling`` fields used when a request names none (None: greedy)
        self.default_sampling = dict(default_sampling) if default_sampling else None
        self.max_snapshots = int(max_snapshots)
        factory = engine_factory or LaneEngine
        self.exact_mode = {
            "mode": "exact",
            "engine": "lanes",
            "note": "every token is the model's own sample at its position; drafts only change speed",
        }
        self.stop_ids = eos_ids_of(tokenizer)
        self.model_dir = model_dir                    # response_format's grammar compiler reads its tokenizer
        self.late_system = template_late_system(tokenizer)
        self.engine = factory(model, max_rows=int(max_rows), max_draft=int(max_draft),
                              retain_finished_caches=int(checkpoint_slots) > 0)
        from pli.server.memory_budget import cache_nbytes

        self.checkpoints = (
            CheckpointStore(int(checkpoint_slots), copy_fn=self.engine.copy_single_cache,
                            budget_bytes=checkpoint_budget_bytes,
                            sizer=cache_nbytes if memory_budget_bytes is not None else self.engine.cache_nbytes,
                            pinned_slots=max(3, self.max_snapshots))
            if int(checkpoint_slots) > 0 else None
        )
        self.requests_completed = 0
        # Delay background requests while foreground requests arrive and prepare so the session turn is admitted first.
        self.background_grace_s = 0.15
        self._preparing = 0
        self._preparing_lock = threading.Lock()
        self.min_match = int(min_match)
        self.use_proposer = bool(use_proposer)
        self.prompt_memory: Any = None
        self.context_fitted = False       # the window is what the memory budget fits, below the configured one
        if memory_budget_bytes is not None:
            from pli.server.prompt_memory import PromptMemory, probe_tokens

            self.prompt_memory = PromptMemory(memory_budget_bytes, model, runtime=memory_runtime,
                                              store=self.checkpoints, window_tokens=self.context_window,
                                              chunk_rows=getattr(self.engine.prefill_plan, "step",
                                                                 self.engine.prefill_step),
                                              **({} if memory_overhead_bytes is None
                                                 else {"overhead_bytes": memory_overhead_bytes}))
            if self.checkpoints is not None:
                # admission evicts on demand, so a long conversation keeps its newest prefix past the budget
                self.checkpoints.admit_oversize = True
        measure = lambda: (concurrency(self.engine, self.prompt_memory, float(memory_fraction), int(lanes),
                                       self.default_max_tokens) if memory_fraction and lanes > 1 else None)
        admission = measure() if self.prompt_memory is None else self.prompt_memory.sized(
            self.engine, measure, probe_tokens(tokenizer))
        if self.prompt_memory is not None:
            # PLI (15/11/2026): just after another server let its memory go, the startup probes can measure more work than
            # they will once the machine is quiet (pose v54, 15/11: 204,544 then 227,328 tokens afforded for 229,376, a
            # later start fits). The window's refusal waits up to fit_wait_s (cli: 90 s), the probes measured again every
            # fit_step_s, before it is raised. Same window, same sizes: only when the server gives up changes.
            deadline = time.monotonic() + max(0.0, float(fit_wait_s))
            while True:
                try:
                    self.context_window, self.context_fitted = self.prompt_memory.fit_window(self.context_window,
                                                                                             fit_context)
                    break
                except ValueError as exc:
                    if time.monotonic() + float(fit_step_s) > deadline:
                        raise
                    print(f"[pli] {exc}; the startup probes run again in {float(fit_step_s):g} s "
                          f"(for up to {float(fit_wait_s):g} s)", flush=True)
                    time.sleep(float(fit_step_s))
                    import gc

                    gc.collect()
                    self.prompt_memory.runtime.clear_cache()
                    admission = self.prompt_memory.sized(self.engine, measure, probe_tokens(tokenizer))
            if grow_checkpoints and self.checkpoints is not None and self.checkpoints.budget_bytes is not None:
                self._grow_checkpoints(admission.round_bytes(int(lanes)) if admission is not None else 0)
        self.scheduler = Scheduler(
            self.engine,
            lanes=int(lanes),
            admission=admission,
            eos_ids=self.stop_ids,
            checkpoints=self.checkpoints,
            # PLI: recall of text already read, off without PLI_RECALL=1 (pli/recall.py)
            proposer_factory=(lambda: _recall.wrap(SuffixLookupProposer(min_match=self.min_match)))
            if use_proposer else None,
            snapshot_dir=snapshot_dir,
            session_dir=None if snapshot_dir is None else Path(snapshot_dir).parent / "session-snapshots",
            model_id=model_id,
            prompt_memory=self.prompt_memory,
            decode_share=decode_share,
        )
        # PLI (16/11/2026): PLI_TASKS, PLI's own background tasks in the quiet moments (pli/tasks/__init__.py; off by default)
        from pli import tasks as _tasks

        if _tasks.names_from_env():
            self.scheduler.tasks = _tasks.from_env(self._task_context(model), busy=self._generation_busy)
        # evicted conversations go to disk (``spill_bytes`` of this model's files at most) and come back on demand
        self.spill_bytes = int(spill_bytes) if self.checkpoints is not None and self.scheduler.session_dir else 0
        self.spill_writer: Any = None
        if self.spill_bytes > 0:
            session_dir, spill_limit = Path(self.scheduler.session_dir), self.spill_bytes
            from pli.additions import spill_writer as _sw

            if _sw.ENABLED:     # PLI (10/11/2026): the engine prepares, a thread of its own writes (PLI_SPILL_BACKGROUND=1)
                self.spill_writer = _sw.SpillWriter(session_dir, model_id, limit_bytes=spill_limit)
                self.checkpoints.on_evict = self.spill_writer.submit
                self.scheduler.spill_writer = self.spill_writer
            else:
                self.checkpoints.on_evict = lambda entry: spill_conversation(entry, session_dir, model_id,
                                                                             limit_bytes=spill_limit)
        loaded_count = 0
        if snapshot_dir is not None and self.checkpoints is not None:
            from pli.engine.prefix_snapshots import load_snapshots

            loaded_at = time.perf_counter()
            allow = None if self.prompt_memory is None else lambda path: self.prompt_memory.allow_load(path.stat().st_size)
            loaded = list(load_snapshots(snapshot_dir, model_id, limit=self.max_snapshots, allow=allow))
            for tokens, cache in reversed(loaded):        # the newest ends up most recently used
                self.checkpoints.insert(tokens, cache, last_prompt=tokens, pinned=True)
                print(f"[pli] loaded system-block snapshot tokens={len(tokens)} "
                      f"in {time.perf_counter() - loaded_at:.1f}s", flush=True)
            loaded_count = len(loaded)
            del loaded
        self.warming = False
        self.scheduler.start()
        if snapshot_dir is not None and self.checkpoints is not None and not loaded_count:
            # only when these kernels have no block yet: a warmed block is pinned after the loaded ones
            self._warm_known_blocks(snapshot_dir, model_id)

    def _task_context(self, model: Any) -> dict[str, Any]:
        """What the background tasks may use: the session-snapshot folder, the DFlash2 drafter and how to reload it."""

        head = getattr(model, "head_drafts", None)
        drafter = getattr(head, "drafter", None)
        reload = None
        if drafter is not None and hasattr(drafter, "pli_bits"):
            from pli.families.qwen3_5 import reload_drafter as reload
        return {"session_dir": self.scheduler.session_dir, "drafter": drafter, "reload_drafter": reload,
                "model_id": getattr(self.scheduler, "model_id", ""), "family": model,
                "tokenizer": getattr(self, "tokenizer", None)}

    def _generation_busy(self) -> bool:
        """Whether a generation child (image, voice, video) is working: background GPU steps wait for it."""

        gen = getattr(self, "gen", None)
        if gen is None:
            return False
        for name in getattr(gen, "families", {}) or {}:
            if int(gen.child_state(name).get("running", 0) or 0) > 0:
                return True
        return False

    def _grow_checkpoints(self, work: int) -> None:
        """The default prompt cache takes what the weights, a whole-window request and a shared round leave idle."""

        window = self.context_window or int(self.prompt_memory.affordable or 0)       # 0: no limit, the largest fits
        spare = self.prompt_memory.spare(window, work)
        if spare > self.checkpoints.budget_bytes:
            self.checkpoints.budget_bytes = spare
            print(f"[pli] prompt cache up to {spare / 1024**3:.1f} GiB: the memory the weights, a "
                  f"{window:,}-token request and a shared round leave idle, freed whenever a request needs it",
                  flush=True)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        on_delta: Any | None = None,
        tools: list[dict[str, Any]] | None = None,
        sampling: dict[str, Any] | None = None,
        cancellation: Cancellation | None = None,
        prompt: str | list[int] | None = None,
    ) -> dict[str, Any]:
        """A reply to ``messages``, or with ``prompt`` (text or token ids) a raw completion: no template, no thinking."""

        _REQUEST.sampling = sampling   # per HTTP thread
        received_at = time.perf_counter()
        fields = sampling or {}
        limit = max(1, int(max_tokens or self.default_max_tokens))
        background = is_title_request(messages, tools) or fields.get("priority") == "background"
        from pli.server import priority as _priorite      # PLI 5.7: 1 voice assistant, 2 a person, 3 background
        level = _priorite.level(fields, background)
        background = background or level == 3
        preparing = None if background else self._Preparing(self)
        cancellation = cancellation or Cancellation()
        try:
            return self._chat_prepared(messages, max_tokens=limit, temperature=temperature, on_delta=on_delta,
                                       tools=tools, received_at=received_at, background=background,
                                       level=level, preparing=preparing, reply_limit_explicit=max_tokens is not None,
                                       cancellation=cancellation, prompt=prompt)
        except BaseException:
            self.scheduler.cancel(cancellation)
            raise
        finally:
            if preparing is not None:
                preparing.release()
            metrics.finish_request()

    class _Preparing:
        """A user's request between arrival and submission: background requests wait for these."""

        def __init__(self, app: "ChatApp") -> None:
            self.app = app
            with app._preparing_lock:
                app._preparing += 1
            self.released = False

        def release(self) -> None:
            with self.app._preparing_lock:
                if not self.released:
                    self.released = True
                    self.app._preparing -= 1

    def _chat_prepared(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        on_delta: Any | None,
        tools: list[dict[str, Any]] | None,
        received_at: float,
        background: bool,
        level: int = 2,
        preparing: "ChatApp._Preparing | None",
        reply_limit_explicit: bool = True,
        cancellation: Cancellation | None = None,
        prompt: str | list[int] | None = None,
    ) -> dict[str, Any]:
        # a request's chat_template_kwargs.enable_thinking (via the sampling fields) overrides the server's
        cancellation = cancellation or Cancellation()
        cancellation.check()
        fields = getattr(_REQUEST, "sampling", None) or {}
        stops = StopPolicy(fields, self.tokenizer, self.tokenizer_lock, self.stop_ids)
        requested = fields.get("enable_thinking")
        thinking = self.enable_thinking if requested is None else bool(requested)
        from pli.server.prompts import prepare_prompt

        if prompt is not None:
            thinking = False
        rendered = prepare_prompt(self, messages, tools, thinking, prompt, fields)
        prompt_ids, history_len = rendered.tokens, rendered.history_len
        _tr_template = time.perf_counter()                # PLI trace: template and tokens done
        cancellation.check()
        if not prompt_ids:
            raise RequestError("rendered prompt is empty")
        limit = max(1, int(max_tokens))
        if self.context_window:
            room = self.context_window - len(prompt_ids)
            if room < 1:
                why = ", the most this server's memory budget fits" if self.context_fitted else ""
                raise ContextLengthError(f"{CONTEXT_LIMIT} {self.context_window} tokens{why}, but the rendered prompt "
                                         f"has {len(prompt_ids)} tokens and leaves no room for a reply, which exceeds "
                                         "the context window. Compact or shorten the conversation.")
            if reply_limit_explicit and limit > room:
                raise ContextLengthError(
                    f"{CONTEXT_LIMIT} {self.context_window} tokens, but the rendered prompt has {len(prompt_ids)} "
                    f"tokens and requests {limit} reply tokens, which exceeds the context window. Reduce the prompt "
                    f"to at most {max(0, self.context_window - limit)} prompt tokens or request at most {room} reply "
                    "tokens, including chat template and thinking tokens."
                )
            limit = min(limit, room)
        if prompt is not None:
            system_len = self.raw_prefix_len(prompt_ids) if rendered.vision is None else 0   # PLI lfm-latence
        else:
            system_len = 0 if rendered.vision is not None else self.system_prefix_len(messages, tools, prompt_ids, thinking=thinking)
        tools_len = (self.tools_prefix_len(messages, tools, prompt_ids, thinking=thinking)
                     if prompt is None and system_len and rendered.vision is None else 0)   # PLI 6.0.3
        spec = self._resolve_sampling(fields, temperature, prompt_ids)
        drafts = self.use_proposer and fields.get("draft", True) is not False
        shaped = thinking and (any(fields.get(k) is not None for k in grammar.FIELDS)
                               or (grammar.TOOL_GRAMMAR and bool(tools)))   # PLI: the tools grammar starts after it too
        think_end = self._token_id(self.think_markers[1]) if shaped else -1     # a grammar starts after it

        conv_pli = _ev.conversation(messages) if (_ev.active() and prompt is None) else ""   # PLI 3.6.0

        from pli.server.fairness import Fairness as _Fairness      # PLI 6.1.1: kept across the reruns of this request
        fairness = _Fairness.from_env("PLI_EQUITE") if background else None

        def make_job() -> ChatJob:
            job = ChatJob(
                job_id=f"req-{uuid.uuid4().hex[:12]}",
                prompt_ids=prompt_ids,
                max_tokens=limit,
                temperature=float(temperature),
                history_len=history_len,
                # Snapshot before the system block ends to retain reusable prefixes when session-specific tails differ.
                # PLI 6.0.3: plus the end of the tools block (kept when the system text changes); at most 3 points
                shared_prefix_lens=((system_len,) if prompt is not None else
                                    _prefix_points(system_len, tools_len)) if system_len else (),
                sampling=spec,
                penalties=self._resolve_penalties(fields),     # PLI 7.6.10
                background=background,
                priority=level,
                drafts=drafts,
                ignore_eos=stops.ignore_eos, stop_check=stops if stops.strings else None,
                cancellation=cancellation, call_gate=self._call_gate(fields, prompt_ids, tools),
                constraint=grammar.request_constraint(self, fields, think_end if think_end >= 0 else None,
                                                      tools=tools if prompt is None else None),
                vision=rendered.vision,
            )
            job.fairness = fairness
            budget = int(fields.get("thinking_budget") or self.thinking_budget) if thinking else 0
            if budget > 0:
                job.think_close, job.think_end = self._think_close()
                job.think_budget = budget if job.think_end >= 0 else 0
            if drafts:
                base: Any = _recall.wrap(SuffixLookupProposer(min_match=self.min_match))
                if tools:
                    from pli.engine.tool_draft import ToolCallProposer

                    form = self._call_form()          # LFM2.5 writes no <tool_call>: no Qwen-shaped call to open with
                    base = ToolCallProposer(_LockedTokenizer(self.tokenizer, self.tokenizer_lock), tools,
                                            len(prompt_ids), fallback=base,
                                            open_at_start=not (form and form[0] == "<|tool_call_start|>"))
                job.proposer = base
            _ev.bind(job, conv_pli)
            from pli.server import origin as _origin          # PLI 5.6.6: dashboard, memory only
            _origin.noter(job.job_id, messages, prompt, getattr(_origin._local, "model", None))
            tracking = getattr(_origin._local, "tracking", None)      # PLI 5.8.2: the stream's keep-alive reads this job's progress
            if isinstance(tracking, dict):
                tracking["job"] = job
            return job

        job = make_job()
        if background:
            # Let the session's foreground turn arrive and render before submitting background work.
            deadline = received_at + self.background_grace_s
            while time.perf_counter() < deadline or (self._preparing and time.perf_counter() < received_at + 2.0):
                cancellation.check()
                time.sleep(0.005)
        cancellation.check()
        self.scheduler.submit(job)
        metrics.begin(self, len(prompt_ids), received_at)
        _ev.ev("arrival", job, prompt=len(prompt_ids), history=history_len, max=limit, background=True if background else None,
               level=level if level != 2 else None,
               src=_short_origin(job.job_id))   # PLI 5.6.6: who sent it (the label only, never the text)
        metrics.bind(job)
        if preparing is not None:
            preparing.release()           # submitted: a waiting background request may go now

        collected: list[int] = []
        streamed = ""
        streamed_reasoning = ""
        streaming_done = False
        first_token_at = 0.0
        # tool calls stream as OpenAI tool_call deltas while they are written
        from pli.engine.tool_draft import ToolCallStreamer

        calls_stream = ToolCallStreamer(tools) if (tools and on_delta is not None) else None
        visible_text = IncrementalText(self.tokenizer, self.tokenizer_lock)
        replay: list[int] = []        # tokens a preempted job already delivered, owed again by its rerun
        preemptions = 0
        _tr_stream, _tr_n, _tr_start = 0.0, 0, 0.0         # PLI trace: time spent handling the received chunks
        while True:
            if _tr_start:
                _tr_stream += time.perf_counter() - _tr_start
                _tr_n, _tr_start = _tr_n + 1, 0.0
            cancellation.check()
            try:
                chunk = job.chunks.get(timeout=0.05)
            except queue.Empty:
                continue
            _tr_start = time.perf_counter()
            cancellation.check()
            if chunk is None:
                if job.preempted and job.error is None:
                    # Replay preempted work with the same prompt and sampling, dropping tokens already delivered.
                    preemptions += 1
                    replay = list(collected)
                    job = make_job()
                    self.scheduler.submit(job)
                    _ev.ev("resume", job, reason="preemption", already=len(collected))
                    metrics.bind(job)
                    continue
                break
            if replay:
                owed = replay[:len(chunk)]
                if list(chunk[:len(owed)]) != owed:
                    print(f"[pli] rerun of a preempted request diverged: {chunk[:len(owed)]} != {owed}",
                          flush=True)
                replay = replay[len(owed):]
                chunk = chunk[len(owed):]
                if not chunk:
                    continue
            if not first_token_at:
                first_token_at = time.perf_counter()
            collected.extend(chunk)
            metrics.tokens(len(collected), first_token_at)
            if on_delta is None or streaming_done:
                continue
            fresh = []
            for token in chunk:
                if token in stops.eos_ids:
                    streaming_done = True
                    break
                fresh.append(token)
            text = stops.visible(visible_text.extend(fresh), partial=True)
            if len(visible_text.tokens) and visible_text._read < len(visible_text.tokens):
                continue                    # a character still split across tokens: wait for the rest
            if self.inkling:
                text = inkling_text(("" if thinking else INKLING_TEXT_OPEN) + text, finished=False)
            elif self.olala:
                text = olala_text(text, thinking=thinking, finished=False)
            elif self.minicpm:
                text = minicpm_text(text, finished=False)
            answer = text
            if thinking or self.think_markers in (CHANNEL_MARKERS, INKLING_MARKERS):
                # the prompt opened a think block: reasoning streams as reasoning_content until </think>
                reasoning_so_far, answer = split_thinking(text, finished=False, markers=self.think_markers)
                piece = reasoning_so_far[len(streamed_reasoning):]
                if piece:
                    streamed_reasoning = reasoning_so_far
                    on_delta({"reasoning_content": piece})
            shown = hide_tool_calls(answer, finished=False) if calls_stream is not None else answer
            visible = streaming_visible_text(shown)
            delta = visible[len(streamed):]
            if delta:
                streamed = visible
                on_delta(delta)
            if calls_stream is not None:
                for call_delta in calls_stream.feed(answer):   # never the reasoning: a call it mentions is not made
                    on_delta(call_delta)
        _tr_loop = time.perf_counter()
        if _tr_start:
            _tr_stream += _tr_loop - _tr_start
            _tr_n += 1
        if job.error is not None:
            raise job.error

        content_tokens = strip_trailing_stops(collected, set(stops.eos_ids))
        with self.tokenizer_lock:
            raw_text = self.tokenizer.decode(content_tokens)
            text = stops.visible(raw_text)
        if self.inkling:
            text = inkling_text(("" if thinking else INKLING_TEXT_OPEN) + text, finished=True)
        elif self.olala:
            text = olala_text(text, thinking=thinking, finished=True)
        elif self.minicpm:
            text = minicpm_text(text, finished=True)
        if thinking or self.think_markers in (CHANNEL_MARKERS, INKLING_MARKERS):
            reasoning_text, content = split_thinking(text, finished=True, markers=self.think_markers)
            reasoning = reasoning_text.strip() or None
        else:
            content, reasoning = parse_harmony_output(text)
        stops.flush(on_delta, content, reasoning, streamed, streamed_reasoning, calls_stream is not None)
        stream = job.stream
        seconds = max(0.0, job.finished_at - job.submitted_at)
        decode_seconds = max(0.0, job.finished_at - job.prefilled_at) if job.prefilled_at else 0.0
        decode_tokens = max(0, len(collected) - 1)
        reply: dict[str, Any] = {
            "content": content,
            "stop_sequence": matched_stop(raw_text, stops.strings),
            "reasoning": reasoning,
            "tool_calls_streamed": bool(calls_stream is not None and calls_stream.streamed),
            "finish_reason": stream.finish_reason if stream is not None else "length",
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": int(job.cached_tokens),
            "completion_tokens": len(collected),
            "reasoning_tokens": reasoning_count(collected, (self._token_id("<|end_message|>") if self.inkling
                                                            else self._token_id("<|channel_end|>") if self.olala
                                                            else self._token_id(self.think_markers[1])) if thinking else -1),
            "seconds": seconds,
            "runtime": {
                "enable_thinking": thinking,
                "reasoning_effort": self.effort_for(fields.get("reasoning_effort")) if thinking else "none",
                "engine": self.exact_mode["engine"],
                "tokens_per_second": (decode_tokens / decode_seconds) if decode_seconds > 0 else 0.0,
                "seconds": seconds,
                "prefill_seconds": max(0.0, job.prefilled_at - job.submitted_at) if job.prefilled_at else None,
                # plan chunks each prompt forward took (a prompt pass takes several while it fills alone)
                "prefill_widths": list(getattr(stream, "prefill_widths", None) or []),
                # whether each of those forwards kept its freed buffers in the raised pass cache
                "prefill_raised": list(getattr(stream, "prefill_raised", None) or []),
                "time_to_first_token": (first_token_at - received_at) if first_token_at else None,
                "sampling": "exact" if spec is not None else "greedy",
                "drafts": bool(job.drafts),
                # the reply's token ids, hashed: drafted and ``"draft": false`` replies must match
                "token_sha": _token_sha(collected),
                # the narrowest verify window of the reply's rounds (drafted replies: 2 or more)
                "min_rows": int(getattr(job.stream, "min_rows", 0) or 0),
            },
        }
        if stream is not None:
            speculative: dict[str, Any] = {
                "rounds": stream.rounds,
                "drafted": stream.drafted,
                "accepted": stream.accepted,
                "acceptance_rate": (stream.accepted / stream.drafted) if stream.drafted else 0.0,
                "tokens_per_round": (len(collected) / stream.rounds) if stream.rounds else 0.0,
            }
            if stream.proposer is not None and hasattr(stream.proposer, "telemetry"):
                speculative["proposer"] = stream.proposer.telemetry()
            reply["speculative"] = speculative
        self.requests_completed += 1
        store = self.checkpoints
        warning = unanswered(reply["finish_reason"], thinking, content)
        if warning:
            print(warning, flush=True)
        if _tr.active():
            def _ms(a: float, b: float) -> float | None:
                return (b - a) * 1e3 if a and b else None

            _tr.pt("request", job.job_id, t=received_at, conv=getattr(job, "pli_conv", "") or None,
                   prompt=len(prompt_ids), cache=job.cached_tokens, output=len(collected), background=bool(background),
                   preemptions=preemptions or None,
                   template_ms=_ms(received_at, _tr_template), before_queue_ms=_ms(_tr_template, job.submitted_at),
                   queue_ms=_ms(job.submitted_at, job.started_at), prefill_ms=_ms(job.started_at, job.prefilled_at),
                   first_token_ms=_ms(received_at, first_token_at),
                   decode_ms=_ms(job.prefilled_at, job.finished_at), after_engine_ms=_ms(job.finished_at, _tr_loop),
                   stream_ms=_tr_stream * 1e3, stream_chunks=_tr_n, output_ms=_ms(_tr_loop, time.perf_counter()),
                   total_ms=_ms(received_at, time.perf_counter()), reason=reply["finish_reason"])
        if _falcon_tokens.FOLDER:          # PLI (11/11/2026): FALCON B, the tokens of the request for the night job
            _falcon_tokens.record(prompt_ids, collected, model=_ev._model_name(), conv=getattr(job, "pli_conv", "") or "",
                                  request=job.job_id, cached=job.cached_tokens, reason=reply["finish_reason"],
                                  vision=rendered.vision is not None, background=bool(background))
        _ev.ev("done", job, prompt=len(prompt_ids), cache=job.cached_tokens, output=len(collected),
               tok_s=float(reply["runtime"]["tokens_per_second"]), reason=reply["finish_reason"],
               wait=(first_token_at - received_at) if first_token_at else None,
               prefill=(job.prefilled_at - job.started_at) if job.started_at and job.prefilled_at else None)
        print(
            f"[pli] done {job.job_id} prompt={len(prompt_ids)} cached={job.cached_tokens} "
            f"thinking={thinking} effort={reply['runtime']['reasoning_effort']} "
            f"tokens={len(collected)} sha={_token_sha(collected)} finish={reply['finish_reason']} "
            f"tok/s={reply['runtime']['tokens_per_second']:.1f} "
            f"ttft={(first_token_at - received_at) if first_token_at else -1:.2f}s "
            f"prefill={max(0.0, job.prefilled_at - job.started_at) if job.started_at and job.prefilled_at else -1:.2f}s "
            + (f"background preemptions={preemptions} " if background else "")
            + f"rounds={stream.rounds if stream else 0} "
            f"accepted={stream.accepted if stream else 0}/{stream.drafted if stream else 0} "
            + self._round_profile(stream)
            + (
                f"checkpoints={len(store)} ({store.nbytes / 1024**3:.2f} GiB, "
                f"hits={store.hits} misses={store.misses} evictions={store.evictions})"
                if store is not None
                else "checkpoints=off"
            )
            + _pli_times(received_at),
            flush=True,
        )
        return reply

    def _round_profile(self, stream: Any) -> str:
        """Mean ms per round of this stream's last rounds."""

        rounds = int(getattr(stream, "rounds", 0) or 0) if stream is not None else 0
        stats = list(self.scheduler.engine.round_stats[-rounds:]) if rounds else []
        if not stats or self.scheduler.active:
            return ""
        n = len(stats)
        return (f"ms/round={sum(r.total_ms for r in stats) / n:.1f} "
                f"forward={sum(r.forward_ms for r in stats) / n:.1f} "
                f"draft={sum(r.draft_ms for r in stats) / n:.1f} post={sum(r.post_ms for r in stats) / n:.1f} "
                f"rows={sum(r.width for r in stats) / n:.1f} ")

    def close(self) -> None:
        self.scheduler.on_stop = self.save_sessions    # saved by the scheduler thread, which owns the arrays
        self.scheduler.stop(timeout=120.0)

    def save_sessions(self) -> int:
        """At shutdown, the most recent conversations' checkpoints to disk (read back on demand)."""

        if self.scheduler.session_dir is None or self.checkpoints is None:
            return 0
        directory, model = Path(self.scheduler.session_dir), self.scheduler.model_id
        if self.spill_writer is not None:      # PLI (10/11/2026): the writes in progress end first, no partial file left
            if not self.spill_writer.close(timeout=120.0):
                print("[pli] spill writer: writes still in progress after 120 s at shutdown", flush=True)
        if self.spill_bytes > 0:        # with spilling, the directory holds every conversation that fits its budget
            saved = save_conversations(self.checkpoints, directory, model, keep=1 << 30, limit_bytes=self.spill_bytes)
            prune_conversations(directory, model, self.spill_bytes)
            return saved
        return save_conversations(self.checkpoints, directory, model)
