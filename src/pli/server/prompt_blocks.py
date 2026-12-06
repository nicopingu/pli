"""Render chat prompts and warm saved system blocks."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pli.server.checkpoints import longest_common_prefix
from pli.server.scheduler import ChatJob
from pli.server.text import render_prompt_ids

_REQUEST = threading.local()


class PromptBlocks:
    """ChatApp prompt rendering and saved system-block warmup."""

    def render(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        thinking: bool | None = None,
    ) -> tuple[list[int], int]:
        """Prompt ids plus the length of the rendered history that prefixes them."""

        thinking = self.enable_thinking if thinking is None else bool(thinking)
        effort = self.effort_for((getattr(_REQUEST, "sampling", None) or {}).get("reasoning_effort"))
        with self.tokenizer_lock:
            prompt = render_prompt_ids(self.tokenizer, messages, tools=tools, enable_thinking=thinking,
                                       reasoning_effort=effort, late_system=self.late_system)
            history = render_prompt_ids(self.tokenizer, messages, tools=tools, enable_thinking=thinking,
                                        reasoning_effort=effort, add_generation_prompt=False,
                                        late_system=self.late_system)
        history_len = len(history) if 0 < len(history) < len(prompt) and prompt[: len(history)] == history else 0
        if not history_len and len(prompt) > 1 and history == prompt:
            # Gemma 4 after a tool result has no generation suffix, so the checkpoint sits one token short of the end.
            history_len = len(prompt) - 1
        return prompt, history_len

    def system_prefix_len(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
        prompt_ids: list[int], thinking: bool | None = None,
    ) -> int:
        """A reusable system prefix, found with a probe in place of the first user message; zero for short matches."""

        effort = self.effort_for((getattr(_REQUEST, "sampling", None) or {}).get("reasoning_effort"))
        first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
        if first_user is None:
            return 0
        probe = [*messages[:first_user], {"role": "user", "content": "⁣probe"}]
        try:
            with self.tokenizer_lock:
                other = render_prompt_ids(
                    self.tokenizer, probe, tools=tools,
                    enable_thinking=self.enable_thinking if thinking is None else bool(thinking),
                    reasoning_effort=effort, late_system=self.late_system)
        except Exception:  # noqa: BLE001 - a template quirk must not fail the request
            return 0
        shared = longest_common_prefix(prompt_ids, other)
        return shared if shared >= 512 else 0

    def tools_prefix_len(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
        prompt_ids: list[int], thinking: bool | None = None,
    ) -> int:
        """PLI 6.0.3: where the tools block ends, when the chat template renders tools before the system text (Qwen).

        A probe with the system text replaced shares with the prompt exactly the part before that text. A checkpoint
        there survives an edit of the system text (SOUL, skills list, memory) for every client with the same tools.
        Zero without tools, without a leading system message, or for a short or unhelpful match."""

        if not tools or not messages or messages[0].get("role") != "system":
            return 0
        effort = self.effort_for((getattr(_REQUEST, "sampling", None) or {}).get("reasoning_effort"))
        probe = [{**messages[0], "content": "\u2063probe-system"}, *messages[1:2]]
        try:
            with self.tokenizer_lock:
                other = render_prompt_ids(
                    self.tokenizer, probe, tools=tools,
                    enable_thinking=self.enable_thinking if thinking is None else bool(thinking),
                    reasoning_effort=effort, late_system=self.late_system)
        except Exception:  # noqa: BLE001 - a template quirk must not fail the request
            return 0
        shared = longest_common_prefix(prompt_ids, other)
        return shared if shared >= 1024 else 0

    # PLI lfm-latence (18/11/2026): a raw prompt (/v1/completions) has no messages to probe, so its shared system block
    # was never kept: a router that sends the same long instructions before each short phrase prefilled them every time.
    # With ``raw_prefix_reuse`` (set by a family's ``setup``), the prefix a raw prompt has in common with one of the last
    # raw prompts is kept as a checkpoint (at the chunk start at or before it), so the next ones resume from it.
    raw_prefix_reuse = False
    raw_prefix_min = 256
    _raw_recent: list[list[int]] | None = None

    def raw_prefix_len(self, prompt_ids: list[int]) -> int:
        """The longest prefix ``prompt_ids`` shares with one of the last four raw prompts (0 below ``raw_prefix_min``)."""

        if not self.raw_prefix_reuse:
            return 0
        recent = self._raw_recent
        if recent is None:
            recent = self._raw_recent = []
        best = 0
        for other in list(recent):
            if other[:1] == prompt_ids[:1]:
                best = max(best, longest_common_prefix(prompt_ids, other))
        if best >= len(prompt_ids):
            best = 0                      # the same prompt again: nothing before its end to keep
        if not any(other == prompt_ids for other in recent):
            recent.insert(0, list(prompt_ids))
            del recent[4:]
        return best if best >= self.raw_prefix_min else 0

    def _warm_known_blocks(self, snapshot_dir: Path, model_id: str) -> None:
        """Compute the newest system block saved by other kernels in the background, a prompt chunk a job."""

        from pli.engine.prefill_plan import block_jobs
        from pli.engine.prefix_snapshots import blocks_to_warm

        blocks = blocks_to_warm(snapshot_dir, model_id)[:max(1, min(3, int(getattr(self, "max_snapshots", 1))))]   # PLI 6.0.3: up to 3, was 1
        if not blocks:
            return
        pad = int(self.tokenizer.encode("\n", add_special_tokens=False)[-1])

        def warm() -> None:
            try:
                warm_blocks()
            finally:
                self.warming = False

        def warm_blocks() -> None:
            for tokens in blocks:
                started = time.perf_counter()
                jobs = block_jobs(self.engine.prefill_plan, tokens, pad)
                for i, (prompt, at) in enumerate(jobs):
                    final = i == len(jobs) - 1
                    while True:
                        job = ChatJob(
                            job_id=f"warm-{uuid.uuid4().hex[:8]}", prompt_ids=prompt, max_tokens=1,
                            temperature=0.0, history_len=at, shared_prefix_lens=(at,) if final else (),
                            drafts=False, background=True)
                        self.scheduler.submit(job)
                        while job.chunks.get() is not None:
                            pass
                        if not job.preempted:
                            break
                print(f"[pli] warmed system block tokens={jobs[-1][1] if jobs else 0} of {len(tokens)} in "
                      f"{time.perf_counter() - started:.1f}s", flush=True)

        print(f"[pli] warming {len(blocks)} saved system block(s) for these kernels in the background: "
              "until it ends, a request first waits for one prompt chunk (GET /health reports warming)", flush=True)
        self.warming = True
        threading.Thread(target=warm, name="warm-blocks", daemon=True).start()
