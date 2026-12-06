"""``/v1/pli/choose`` on a ChatApp: one prefill per split, read at its last row (see choose.py)."""

from __future__ import annotations

import time
import uuid
from typing import Any

from pli.server import choose as _ch
from pli.server import priority as _priorite
from pli.server.errors import RequestError
from pli.server.scheduler import ChatJob

_WAIT_S = 120.0


class ChooserRequests:
    """Choose among options without generating: the options' tokens are read, nothing is written."""

    def _choose_primer(self, body: dict[str, Any], prefix: str) -> dict[str, Any]:
        """The prompt (tokens), what precedes it in the cache, and how to tokenize an option after it."""

        tok = self.tokenizer

        def encoder(text: str, special: bool = False) -> list[int]:
            with self.tokenizer_lock:
                return [int(t) for t in tok.encode(text, add_special_tokens=special)]

        messages = body.get("messages")
        if isinstance(messages, list) and messages:
            from pli.server.messages import normalize_messages
            from pli.server.prompts import has_images

            if has_images(messages):
                raise RequestError("choisir reads no images")
            normalises = normalize_messages(messages, late_system=self.late_system)
            ids, history = self.render(normalises, None, thinking=False)
            base = list(ids) + (encoder(prefix) if prefix else [])

            def suite(option: str) -> list[int]:
                return encoder(option)

            return {"base": base, "history": history, "messages": normalises, "brut": False,
                    "suite": suite, "avert": []}
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
            prompt = prompt[0]
        if isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt):
            if any(t < 0 for t in prompt):
                raise RequestError("the prompt's tokens must be positive integers")
            base = list(prompt) + (encoder(prefix) if prefix else [])
            return {"base": base, "history": 0, "messages": None, "brut": True,
                    "suite": lambda option: encoder(option), "avert": []}
        if not isinstance(prompt, str) or not prompt:
            raise RequestError("a prompt (string or tokens) or messages is needed")
        text = prompt + prefix
        with self.tokenizer_lock:
            base = [int(t) for t in tok.encode(text)]            # as /v1/completions: the same prefix cache
        queue = text[-64:]
        base_queue = encoder(queue)
        avert: list[str] = []

        def suite_brute(option: str) -> list[int]:
            # An option's tokens glued to the text: only the end of the text can change them (a token can merge
            # with the last letter). Otherwise the option is tokenized alone, and the reply says so.
            conjoint = encoder(queue + option)
            if conjoint[:len(base_queue)] == base_queue and len(conjoint) > len(base_queue):
                return conjoint[len(base_queue):]
            avert.append(f"option {option!r} merges with the end of the prompt: tokenized alone")
            return encoder(option)

        return {"base": base, "history": 0, "messages": None, "brut": True, "suite": suite_brute, "avert": avert}

    def choose(self, body: dict[str, Any]) -> dict[str, Any]:
        """The option chosen, each one's normalized probability, the tokens read: no text is generated."""

        start = time.perf_counter()
        options, prefix, temperature = _ch.read_body(body)
        primer = self._choose_primer(body, prefix)
        base: list[int] = primer["base"]
        sequences = [primer["suite"](option) for option in options]
        _ch.check_sequences(options, sequences)
        passes = _ch.plan(sequences)
        if not base:
            raise RequestError("the prompt is empty")
        length_max = len(base) + max(len(p.path) for p in passes) + 1
        if self.context_window and length_max >= self.context_window:
            raise RequestError(f"the prompt has {len(base)} tokens: it does not fit the "
                               f"{self.context_window}-token window")
        level = _priorite.level({"priority": body.get("priority")}, False)
        first = list(base) + passes[0].path
        if primer["messages"] is not None:
            system = self.system_prefix_len(primer["messages"], None, first, thinking=False)
            shared = tuple(n for n in (system - 2048, system - 512, system) if n >= 512) if system else ()
        else:
            raw = self.raw_prefix_len(first)           # PLI lfm-latence: the block raw prompts share
            shared = (raw,) if raw else ()
        jobs = []
        for rang, pass_ in enumerate(passes):
            ids = list(base) + pass_.path
            job = ChatJob(
                job_id=f"choisir-{uuid.uuid4().hex[:8]}",
                prompt_ids=ids, max_tokens=1, temperature=0.0, drafts=False,
                label_ids=tuple(pass_.tokens),
                history_len=primer["history"] if rang == 0 else len(base),
                shared_prefix_lens=shared,
                priority=level, background=level == 3,
            )
            jobs.append(job)
        try:
            for job in jobs:
                self.scheduler.submit(job)
            lectures = []
            for job in jobs:
                if not job.done.wait(_WAIT_S):
                    raise TimeoutError("the engine did not read the tokens in time")
                if isinstance(job.error, ValueError):
                    raise RequestError(str(job.error)) from job.error
                if job.error is not None:
                    raise job.error
                lectures.append(job.scored)
        except BaseException:
            for job in jobs:
                if not job.done.is_set():
                    self.scheduler.cancel(job.cancellation)
            raise

        def text(token: int) -> str:
            with self.tokenizer_lock:
                return self.tokenizer.decode([token])

        result = _ch.compute(options, passes, lectures, temperature, text)
        first_job = jobs[0]
        calcules = sum(len(j.prompt_ids) - int(j.cached_tokens) for j in jobs)
        return {
            "object": "pli.choix",
            "model": body.get("model") or getattr(self, "served_name", "default"),
            "choice": options[result.choice],     # 7.7.1: the chosen option (choix of 7.6; choices of 7.7.0 read by no client)
            "index": result.choice,
            "probabilities": dict(zip(options, result.probabilities)),
            "read_tokens": result.tokens_read,
            "passes": len(passes),
            "priority": level,
            "en_cache": int(first_job.cached_tokens),
            "prompt_tokens": len(first_job.prompt_ids),
            "computed_tokens": calcules,
            "duration_ms": round((time.perf_counter() - start) * 1e3, 3),
            **({"warnings": primer["avert"]} if primer["avert"] else {}),
            "usage": {"prompt_tokens": len(first_job.prompt_ids), "completion_tokens": 0,
                      "total_tokens": len(first_job.prompt_ids),
                      "prompt_tokens_details": {"cached_tokens": int(first_job.cached_tokens)}},
        }
