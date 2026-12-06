"""OpenAI-compatible model, health, chat and completion endpoints with streaming, tool calls and reasoning text."""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pli.server import access_log
from pli.engine import grammar
from pli.server import anthropic, live, responses, token_routes
from pli.server.tools import (active_tool_specs, parse_tool_calls_from_content, stream_tool_call_deltas,
                                     tool_choice_requires_call)
from pli.server.decisions import DecisionError
from pli.server.errors import CapacityError, RequestError, error_body
from pli.server.request_options import parse_numbers, thinking_fields
from pli.server.probabilities import probability_options
from pli.server.messages import normalize_messages, validate_modalities, with_system_prefix
from pli.server.tool_policy import ToolCallPolicy
from pli.server.cancellation import RequestCancelled, socket_cancellation
from pli.server import metrics
from pli.server.stacks import Rearming
from pli.server.request_body import read_body
from pli import compat_keys

# PLI_REQUEST_LOG=path appends every request body (one JSON a line), for exact replays of real traffic
_REQUEST_LOG = os.environ.get("PLI_REQUEST_LOG", "")


def _model_origin(body: Any) -> None:
    """PLI 5.6.6: the model name the client asked for, joined to the request's origin (memory only)."""

    from pli.server import origin
    name = body.get("model") if isinstance(body, dict) else None
    origin._local.model = name[:40] if isinstance(name, str) and name else None


def _memory(reset_peak: bool, *, admission: Any = None) -> dict[str, int]:
    """MLX's memory in bytes: live buffers, its cache of freed ones, and the peak (since the last reset)."""

    if admission is not None:
        return admission.memory_snapshot(reset_peak)
    try:
        import mlx.core as mx
    except ImportError:          # no MLX in this process
        return {}
    memory = {"active": int(mx.get_active_memory()), "cache": int(mx.get_cache_memory()),
              "peak": int(mx.get_peak_memory())}
    if reset_peak:
        mx.reset_peak_memory()
    return memory


class Server(ThreadingHTTPServer):
    """One thread a connection; the listen backlog takes a burst of clients connecting at once."""

    request_queue_size = 128


def redact_images(value: Any) -> Any:
    """A request body for the request log: every image part's URL or data replaced, the rest kept."""

    if isinstance(value, list):
        return [redact_images(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "image_url":
        return {**value, "image_url": {"url": "<redacted>"}}
    return {key: redact_images(item) for key, item in value.items()}


def reply_model(app: Any, body: Any) -> str:
    """The id a reply names: the one the request asked for when this endpoint answers to it, else the served name."""

    asked = body.get("model") if isinstance(body, dict) else None
    name = str(getattr(app, "served_name", "") or getattr(app, "served", "") or "")
    return asked if isinstance(asked, str) and asked in (getattr(app, "model_ids", None) or [name]) else name


def served_model_ids(served_name: str, aliases: list[str] | None = None) -> list[str]:
    """Return the OpenAI model ids this endpoint advertises."""

    ids: list[str] = []
    for value in [served_name, *(aliases or [])]:
        model_id = str(value or "").strip()
        if model_id and model_id not in ids:
            ids.append(model_id)
    return ids


def wants_use_chunk(body: Any) -> bool:
    """Whether the request asked for the spec's usage-only chunk before [DONE] (stream_options.include_usage)."""

    options = body.get("stream_options") if isinstance(body, dict) else None
    return bool(isinstance(options, dict) and options.get("include_usage"))


def make_handler(app: Any) -> type[BaseHTTPRequestHandler]:
    # PLI 5: audio, image, video generation in child processes, only with PLI_GEN=1 (gen/config.py)
    gen = None
    if os.environ.get("PLI_GEN") == "1":
        from pli.gen import config as gen_config
        from pli.gen import distant as gen_distant
        gen = getattr(app, "gen", None)
        if gen is None:
            gen_path = os.environ.get("PLI_GEN_CONFIG", "")
            with open(gen_path, encoding="utf-8") as f_gen:
                service_gen = gen_distant.config_service(json.load(f_gen), gen_path)
            # PLI 5.7: with « service » the supervisor runs in its own process (gen/service.py), this server relays
            gen = app.gen = (gen_distant.RemoteSupervisor(service_gen) if service_gen
                             else gen_config.supervisor_from_env())
            app.gen_service = service_gen
            if hasattr(getattr(app, "scheduler", None), "on_engine"):   # the general model frees memory before a heavy child
                from pli.gen import general_memory
                app.general_memory = general_memory.plug(gen, app)

    class Handler(Rearming):              # USR1's stack dump armed again after each request
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if access_log.wanted(self.address_string(), args):      # PLI 7.6: local probes are not written
                print(f"[pli] {self.address_string()} {format % args}")

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(compat_keys.out(payload)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:                    # so a pooling client does not reuse the socket
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _discard_body(self) -> None:
            """Read a refused request's body, so it cannot reach the next request on this connection."""

            try:
                read_body(self)
            except RequestError:
                pass  # the reader closes the connection when framing cannot be drained

        def _route(self) -> str:
            # Tolerate query strings, trailing slashes and client URLs with or without the /v1 prefix.
            return self.path.split("?", 1)[0].rstrip("/")

        def do_GET(self) -> None:
            route = self._route()
            if getattr(app, "webui", None) is not None and self.path.split("?", 1)[0] in ("", "/"):
                from pli.webui import addresses
                return addresses.redirect_to_page(self)          # PLI 6: the port alone opens the page
            if getattr(app, "webui", None) is not None and (route == "/ui" or route.startswith("/ui/")):
                return app.webui.get(self, route)              # PLI 6: the settings and monitoring page
            if route.startswith(("/v1/pli/requests", "/pli/requests", "/v1/pli/requetes", "/pli/requetes")):  # PLI 5.6.6: origin and text, in memory (7.7: requests)
                from pli.server import origin
                ident = route.rsplit("/", 1)[-1]
                if ident in ("requests", "requetes"):
                    return self._send_json({"object": "list", "data": origin.listing()})
                d = origin.detail(ident)
                return self._send_json(d if d else {"error": {"message": "unknown or forgotten request"}},
                                       status=200 if d else 404)
            if gen is not None:                      # reading a video job (PLI_GEN=1 only)
                from pli.gen import routes as gen_routes
                family = gen_routes.read_family(route)
                if family is not None:
                    return gen_routes.serve(self, gen, family, app=app, method="GET")
            if responses.route(route):
                return responses.get(self, app, responses.route(route))
            if route in {"/metrics", "/v1/metrics"}:
                return metrics.send(self, app)
            if route in {"", "/health"}:
                if getattr(getattr(app, "auth", None), "enabled", False):
                    self._send_json({"status": "ok"})
                    return
                self._send_json(
                    {
                        "status": "ok",
                        "model": app.served_name,
                        "model_ids": app.model_ids,
                        "max_batch_size": app.max_batch_size,
                        # PLI (04/11/2026): served weights, draft, MTP head and version (null outside "pli serve")
                        "checkpoint": getattr(app, "checkpoint", None),
                        "warming": bool(getattr(app, "warming", False)),
                        **({"gen": gen.general_state()} if gen is not None else {}),
                        "generation_hold": (app.scheduler.held_generation()
                                               if hasattr(getattr(app, "scheduler", None), "held_generation") else 0),
                        "memory": _memory("reset_peak=1" in self.path, admission=getattr(app, "prompt_memory", None)),
                        **({"live": live.snapshot(app.scheduler), "requests": live.requests(app.scheduler)}
                           if getattr(app, "scheduler", None) is not None else {}),
                    }
                )
                return
            if route.endswith("/models") or route == "/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "pli",
                                **({"checkpoint": app.checkpoint} if getattr(app, "checkpoint", None) else {}),
                            }
                            for model_id in app.model_ids
                        ],
                    }
                )
                return
            self._send_json({"error": {"message": f"unknown path {self.path}"}}, status=404)

        def _legacy_prompt_to_text(self, prompt: Any) -> str:
            if isinstance(prompt, str):
                return prompt
            if isinstance(prompt, list):
                if all(isinstance(token_id, int) for token_id in prompt):
                    with app.tokenizer_lock:
                        return app.tokenizer.decode([int(token_id) for token_id in prompt])
                return "\n".join(self._legacy_prompt_to_text(item) for item in prompt)
            if prompt is None:
                return ""
            return str(prompt)

        def _legacy_prompt(self, prompt: Any) -> str | list[int]:
            """A completion's prompt as the model reads it: token ids as given, anything else as text."""

            if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
                with app.tokenizer_lock:
                    tokenizer = app.tokenizer
                    if not hasattr(type(tokenizer), "__len__"):
                        tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
                    try:
                        vocab = len(tokenizer)
                    except TypeError:
                        vocab = int(tokenizer.vocab_size)
                if any(type(t) is not int or not 0 <= t < vocab for t in prompt):
                    raise RequestError(f"prompt token ids must be integers in the valid range 0 to {vocab - 1}")
                return list(prompt)
            return self._legacy_prompt_to_text(prompt)

        def do_DELETE(self) -> None:
            route = self._route()
            if gen is not None and not route.endswith("/content"):     # cancellation of a video job (PLI_GEN=1)
                from pli.gen import routes as gen_routes
                family = gen_routes.read_family(route)
                if family is not None:
                    return gen_routes.serve(self, gen, family, app=app, method="DELETE")
            responses.delete(self, app, responses.route(route))

        def do_POST(self) -> None:
            if getattr(app, "webui", None) is not None and (self._route() == "/ui" or self._route().startswith("/ui/")):
                return app.webui.post(self, self._route())      # PLI 6: writes of the settings page
            if gen is not None and self._route().startswith("/v1/pli/general/"):
                return self._post_service_memory()
            from pli.server import origin
            origin.from_headers(self.headers)     # PLI 5.6.6: who sent it, for the dashboard (memory only)
            from pli.server import priority as _priorite
            _priorite.from_headers(self.headers)   # PLI 5.7: the level its headers ask for
            if gen is None:
                return self._post_general()
            from pli.gen import routes as gen_routes
            family = gen_routes.family_of(self._route())
            if family is not None:
                return gen_routes.serve(self, gen, family, app=app)
            # Any other POST request is for the general model: the flag makes children wait between two steps.
            # The handlers (including streaming) work in this execution thread, so the finally covers the whole request.
            gen.general_start()
            try:
                return self._post_general()
            finally:
                gen.general_end()

        def _post_service_memory(self) -> None:
            """PLI 5.7: a memory call of the generation service (gen/distant.py), checked by its token."""

            from pli.gen import distant as gen_distant
            service_gen = getattr(app, "gen_service", None)
            memory = getattr(app, "general_memory", None)
            try:
                body = compat_keys.english(json.loads(read_body(self) or b"{}"), warn=False)
            except (RequestError, ValueError):
                return self._send_json({"error": {"message": "bad body"}}, status=400)
            expected = gen_distant.token(service_gen["token_file"]) if service_gen else ""
            if not expected or (self.headers.get("X-PLI-Token") or self.headers.get("X-PLI-Jeton", "")) != expected:
                return self._send_json({"error": {"message": "forbidden"}}, status=403)
            action = self._route().rsplit("/", 1)[-1]
            action = {"ui-etat": "ui-state", "ui-reappliquer": "ui-reapply", "liberer": "release", "plafonner": "cap",
                      "rendre": "give_back", "parallele": "parallel"}.get(action, action)  # 7.7: French name of 7.6 read one version
            if action in ("ui-state", "ui-reapply"):   # PLI 6: the parent's web page (webui/parent_ui.py)
                ui = getattr(app, "webui_internal", None)
                if ui is None:
                    return self._send_json({"error": {"message": "no settings file in this process"}}, status=404)
                try:
                    return self._send_json(ui.internal(action))
                except Exception as exc:  # noqa: BLE001
                    return self._send_json({"error": {"message": f"{type(exc).__name__}"}}, status=500)
            if memory is None or action not in gen_distant.ACTIONS:
                return self._send_json({"error": {"message": f"unknown action {action}"}}, status=404)
            try:
                return self._send_json(gen_distant.reply_memory(memory, action, body if isinstance(body, dict) else {}))
            except Exception as exc:  # noqa: BLE001
                return self._send_json({"error": {"message": f"{type(exc).__name__}: {exc}"}}, status=500)

        def _post_general(self) -> None:
            route = self._route()
            if route.endswith("/decisions"):
                return self._post_decisions(app)
            if route.endswith(("/pli/choose", "/pli/choisir")):   # PLI decision: choose among options by reading first tokens (7.7: choose; choisir stays for gen/guard.py)
                return self._post_decisions(app, "choose", old_names=route.endswith("/pli/choisir"))   # gen/guard.py reads probabilites
            if anthropic.route(self.path):
                return anthropic.post(self, app)
            if responses.route(route) == "":         # a Response: this handler's chat completion, translated
                return responses.post(self, app)
            if route in token_routes.ROUTES:         # vLLM's /tokenize and /detokenize
                return self._post_tokenizer(route.endswith("/detokenize"))

            # PLI 6.2 (P2): /v1/pli/prefill reads a chat request's prompt and keeps its checkpoints (system blocks pinned
            # and saved to disk) without answering: one token in the background, a small JSON back (a client's start)
            prefill_only = route.endswith("/pli/prefill")
            is_chat_completion = route.endswith("/chat/completions") or prefill_only
            is_text_completion = route.endswith("/completions") and not is_chat_completion
            if not is_chat_completion and not is_text_completion:
                self._discard_body()
                self._send_json({"error": {"message": f"unknown path {self.path}"}}, status=404)
                return
            field = "messages" if is_chat_completion else "prompt"   # the field an error's code names (OpenAI's param)

            try:
                body = parse_numbers(compat_keys.english(json.loads(read_body(self) or b"{}"), warn=False))
                if prefill_only:
                    for key in ("max_completion_tokens", "stream_options", "return_progress", "n"):
                        body.pop(key, None)
                    body.update({"max_tokens": 1, "stream": False, "temperature": 0,
                                 "priority": body.get("priority", "background")})
                    # a base alone (system and tools) has no user turn, which chat templates refuse (Qwen: « No user
                    # query found in messages »): one short user message closes it; the checkpoints kept are the
                    # system blocks before it, the same prefix as the client's real turns
                    msgs = body.get("messages")
                    if isinstance(msgs, list) and not any(isinstance(m, dict) and m.get("role") == "user" for m in msgs):
                        body["messages"] = [*msgs, {"role": "user", "content": "."}]
                validate_modalities(body)
                probability_options(body)
                named = reply_model(app, body)          # the id the request asked for, as vLLM names it
                _model_origin(body)
                if _REQUEST_LOG and body.get("priority") != "background":   # batch jobs are not client traffic
                    with open(_REQUEST_LOG, "a") as handle:
                        handle.write(json.dumps(redact_images(body)) + "\n")
                raw_kw: dict[str, Any] = {}
                if is_chat_completion:
                    messages = with_system_prefix(normalize_messages(body.get("messages"),
                                                                     allow_images=getattr(app, "vision", None) is not None))
                    tools = active_tool_specs(body.get("tools"), body.get("tool_choice"))
                elif isinstance(body.get("messages"), list) and body["messages"]:
                    messages, tools = with_system_prefix(normalize_messages(
                        body["messages"], allow_images=getattr(app, "vision", None) is not None)), []
                elif getattr(app, "accepts_raw_prompt", False):
                    # a text completion reads its prompt raw, as vLLM and mlx_lm do: no chat template, no think block
                    messages, tools = [], []
                    raw_kw["prompt"] = self._legacy_prompt(body.get("prompt", ""))
                else:
                    messages = [{"role": "user", "content": self._legacy_prompt_to_text(body.get("prompt", ""))}]
                    tools = []
                max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
                temperature = float(body.get("temperature") or 0.0)
                # Preserve raw sampling and scheduling options; an absent temperature differs from temperature zero.
                sampling_fields = {k: body[k] for k in ("temperature", "top_p", "top_k", "min_p", "seed", "priority",
                                                        "presence_penalty", "repetition_penalty",   # PLI 7.6.10
                                                        "draft", "thinking_budget", "ignore_eos", "stop",
                                                        *grammar.FIELDS)
                                   if k in body}
                problem = grammar.refusal(body, app)        # compiled before a stream's headers: a bad grammar is a 400
                if problem:
                    raise RequestError(problem)
                if tools and tool_choice_requires_call(body.get("tool_choice")):
                    sampling_fields["tool_call_required"] = True     # the engine opens the answer with a call
                sampling_fields.update(thinking_fields(body, getattr(app, "effort_levels", frozenset())))
                sampling_kw = ({"sampling": sampling_fields}
                               if getattr(app, "accepts_sampling", False) else {})
                if getattr(app, "accepts_cancellation", False):
                    sampling_kw["cancellation"] = socket_cancellation(self.connection)
                stream = bool(body.get("stream", False))
                progression_fast = body.get("return_progress") is True   # PLI 5.8.4: llama-server's field (Hermes sends it)
                separate_use = wants_use_chunk(body)      # usage then rides its own chunk before [DONE]
                tool_policy = ToolCallPolicy(body)
            except RequestError as exc:
                self._send_json({"error": error_body(exc, field)},
                                status=503 if isinstance(exc, CapacityError) else 400)
                return
            except Exception as exc:
                self._send_json({"error": {"message": str(exc)}}, status=400)
                return

            completion_id = (
                f"chatcmpl-{uuid.uuid4().hex}"
                if is_chat_completion
                else f"cmpl-{uuid.uuid4().hex}"
            )
            created = int(time.time())

            def use_from_reply(reply: dict[str, Any]) -> dict[str, Any]:
                return {
                    "prompt_tokens": reply["prompt_tokens"],
                    "completion_tokens": reply["completion_tokens"],
                    "total_tokens": reply["prompt_tokens"] + reply["completion_tokens"],
                    "prompt_tokens_details": {"cached_tokens": reply["cached_tokens"]},
                    "completion_tokens_details": {"reasoning_tokens": reply.get("reasoning_tokens", 0)},
                }

            def response_extras(reply: dict[str, Any]) -> dict[str, Any]:
                extras: dict[str, Any] = {
                    "exact_mode": app.exact_mode.get("mode", "target-verified")
                }
                if reply.get("stop_sequence") is not None:
                    extras["stop_sequence"] = reply["stop_sequence"]
                if reply.get("batch_size"):
                    extras["pli"] = {
                        "batch_size": reply["batch_size"],
                        "seconds": reply["seconds"],
                    }
                if reply.get("runtime"):
                    extras["pli"] = reply["runtime"]
                if reply.get("speculative"):
                    extras["speculative"] = reply["speculative"]
                if reply.get("pass_economics"):
                    extras["pass_economics"] = reply["pass_economics"]
                return extras

            def attach_tool_calls(reply: dict[str, Any]) -> dict[str, Any]:
                return tool_policy.finish(reply, tools, parse_tool_calls_from_content)

            def stream_chunk(
                delta: str | dict[str, Any] = "",
                finish_reason: str | None = None,
            ) -> dict[str, Any]:
                if is_text_completion:
                    return {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": named,
                        "choices": [
                            {
                                "index": 0,
                                "text": delta,
                                "finish_reason": finish_reason,
                                "logprobs": None,
                            }
                        ],
                    }
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": named,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta if isinstance(delta, dict) else ({"content": delta} if delta else {}),
                            "finish_reason": finish_reason,
                        }
                    ],
                }

            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    # PLI 5.8.2: signs of life. The handler thread writes the tokens; this thread writes, every
                    # PLI_STREAM_KEEPALIVE_S s without any write, an empty-delta chunk with a llama-server
                    # ``prompt_progress`` (Hermes counts it as a live chunk: it killed the stream after 900 s of silence
                    # while a request waited or read a long prompt, then sent it again). 0 turns it off.
                    write = threading.Lock()
                    vie = {"last": time.monotonic(), "fini": False}
                    tracking: dict[str, Any] = {}
                    from pli.server import origin as _origin_vie
                    _origin_vie._local.tracking = tracking

                    def emit(payload: dict[str, Any]) -> None:
                        with write:
                            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            vie["last"] = time.monotonic()

                    try:
                        interval_vie = float(os.environ.get("PLI_STREAM_KEEPALIVE_S", "15"))
                    except ValueError:
                        interval_vie = 15.0
                    if progression_fast and interval_vie > 0:
                        interval_vie = min(interval_vie, 1.0)     # return_progress: about one a second, as llama-server
                    role_sent = [False]

                    def emit_role() -> None:
                        if is_chat_completion and not role_sent[0]:
                            role_sent[0] = True
                            # PLI 5.8.4: the role chunk carries prompt_progress too: a client that takes the chunks with
                            # a prompt_progress for progress (Hermes) does not count it as the first token
                            from pli.server import live as _live_role
                            first = stream_chunk({"role": "assistant"})
                            sched_r, travail_r = getattr(app, "scheduler", None), tracking.get("job")
                            first["prompt_progress"] = _live_role.prompt_progress(sched_r, travail_r)
                            first["pli_status"] = _live_role.job_status(sched_r, travail_r)
                            emit(first)

                    def heartbeat_loop() -> None:
                        from pli.server import live as _live
                        while True:
                            rest = interval_vie - (time.monotonic() - vie["last"])
                            if rest > 0:
                                if _vie_stop.wait(min(rest, 1.0)):
                                    return
                                continue
                            try:
                                with write:
                                    if vie["fini"]:
                                        return
                                    chunk = stream_chunk()
                                    sched, work = getattr(app, "scheduler", None), tracking.get("job")
                                    chunk["prompt_progress"] = _live.prompt_progress(sched, work)
                                    chunk["pli_status"] = _live.job_status(sched, work)
                                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                    vie["last"] = time.monotonic()
                            except (OSError, ValueError):
                                return

                    _vie_stop = threading.Event()

                    def stop_heartbeat() -> None:
                        with write:
                            vie["fini"] = True
                        _vie_stop.set()

                    if interval_vie > 0:
                        threading.Thread(target=heartbeat_loop, name="pli-stream-vie", daemon=True).start()
                    emit_role()

                    def finish_stream(
                        finish_reason: str | None,
                        *,
                        error: BaseException | None = None,
                        extras: dict[str, Any] | None = None,
                        use: dict[str, Any] | None = None,
                    ) -> None:
                        if error is not None:
                            payload = {"error": {"message": str(error), "type": "server_error"}}
                        else:
                            payload = stream_chunk("", finish_reason or "length")
                            if extras:
                                payload.update(extras)
                        emit(payload)
                        if use is not None:
                            emit({**stream_chunk(), "choices": [], "usage": use})   # the spec's own usage chunk
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()

                    def on_delta(delta: str | dict[str, Any]) -> None:
                        # Text completions carry content strings only, excluding reasoning deltas as non-streamed replies do.
                        if is_text_completion and not isinstance(delta, str):
                            return
                        emit(stream_chunk(delta))

                    try:
                        if tools:
                            streamed = [False]

                            def on_prose(delta: str | dict[str, Any]) -> None:
                                delta = tool_policy.delta(delta)
                                if not delta:
                                    return
                                if not streamed[0]:
                                    streamed[0] = True
                                    emit_role()
                                emit(stream_chunk(delta))

                            extra = (
                                {"on_delta": on_prose}
                                if getattr(app, "streams_prose_with_tools", False) else {}
                            )
                            reply = attach_tool_calls(
                                app.chat(
                                    messages,
                                    max_tokens=max_tokens,
                                    temperature=temperature,
                                    tools=tools,
                                    **extra,
                                    **sampling_kw,
                                    **raw_kw,
                                )
                            )
                            tail = tool_policy.flush()
                            if tail:
                                if not streamed[0]:
                                    streamed[0] = True
                                    emit_role()
                                emit(stream_chunk(tail))
                            tool_calls = reply.get("tool_calls")
                            if tool_calls and not reply.get("tool_calls_streamed"):
                                # (calls the app already streamed as they were written are not sent twice)
                                emit_role()
                                for delta in stream_tool_call_deltas(tool_calls):
                                    emit(stream_chunk(delta))
                            elif reply.get("content") and not streamed[0]:
                                emit(stream_chunk(str(reply["content"])))
                        else:
                            reply = app.chat(
                                messages,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                on_delta=on_delta,
                                **sampling_kw,
                                **raw_kw,
                            )
                    except (BrokenPipeError, ConnectionResetError):
                        stop_heartbeat()
                        raise
                    except RequestCancelled:
                        stop_heartbeat()
                        return
                    except RequestError as exc:
                        stop_heartbeat()
                        emit({"error": error_body(exc, field)})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    except Exception as exc:
                        stop_heartbeat()
                        print(
                            f"[pli] stream error: {type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        traceback.print_exc()
                        try:
                            finish_stream(None, error=exc)
                        except BrokenPipeError:
                            pass
                        return
                    stop_heartbeat()
                    extras = response_extras(reply)
                    counted = "prompt_tokens" in reply and "completion_tokens" in reply
                    use = use_from_reply({"cached_tokens": 0, **reply}) if counted else None
                    if use is not None and not separate_use:
                        # Clients that time the stream count tokens from here.
                        extras["usage"] = use
                    finish_stream(reply.get("finish_reason") or "length", extras=extras,
                                  use=use if separate_use else None)
                    return

                reply = attach_tool_calls(
                    app.chat(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        tools=tools or None,
                        **sampling_kw,
                        **raw_kw,
                    )
                )
                if prefill_only:
                    self._send_json({"object": "pli.prefill", "model": named, "prompt_tokens": reply["prompt_tokens"],
                                     "cached_tokens": reply.get("cached_tokens", 0)})
                    return
                if is_text_completion:
                    self._send_json(
                        {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": named,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": reply["content"],
                                    "finish_reason": reply["finish_reason"],
                                    "logprobs": None,
                                }
                            ],
                            "usage": use_from_reply(reply),
                            **response_extras(reply),
                        }
                    )
                    return

                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": None if reply.get("tool_calls") else reply["content"],
                }
                if reply.get("reasoning"):
                    message["reasoning_content"] = reply["reasoning"]
                if reply.get("tool_calls"):
                    message["tool_calls"] = reply["tool_calls"]
                self._send_json(
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": named,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": reply["finish_reason"],
                            }
                        ],
                        "usage": use_from_reply(reply),
                        **response_extras(reply),
                    }
                )
            except (BrokenPipeError, ConnectionResetError, RequestCancelled):
                pass
            except RequestError as exc:
                self._send_json({"error": error_body(exc, field)}, status=400)
            except Exception as exc:  # surface runner errors to the client
                print(f"[pli] request error: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                try:
                    self._send_json({"error": {"message": str(exc)}}, status=500)
                except Exception:
                    pass


        def _post_tokenizer(self, detokenize: bool) -> None:
            try:
                body = compat_keys.english(json.loads(read_body(self) or b"{}"), warn=False)
                reply = token_routes.detokenize(app, body) if detokenize else token_routes.tokenize(app, body)
            except RequestError as exc:
                self._send_json({"error": error_body(exc)}, status=503 if isinstance(exc, CapacityError) else 400)
                return
            except Exception as exc:  # noqa: BLE001 - a body the tokenizer cannot read is a client error
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            self._send_json(reply)

        def _post_decisions(self, app: Any, method: str = "decisions", old_names: bool = False) -> None:
            decide = getattr(app, method, None)
            if decide is None:
                self._discard_body()
                self._send_json({"error": {"message": f"unknown path {self.path}"}}, status=404)
                return
            try:
                body = parse_numbers(compat_keys.english(json.loads(read_body(self) or b"{}"), warn=False))
                if not isinstance(body, dict):
                    raise RequestError("request body must be an object")
            except RequestError as exc:
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            except Exception as exc:  # noqa: BLE001 - a bad body is a client error
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            try:
                payload = decide(body)
            except (RequestError, DecisionError) as exc:
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            except Exception as exc:  # a scoring failure is the server's, not a bad body
                print(f"[pli] request error: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                try:
                    self._send_json({"error": {"message": str(exc)}}, status=500)
                except Exception:
                    pass
                return
            self._send_json(compat_keys.with_old(payload) if old_names and isinstance(payload, dict) else payload)

    from pli.server.auth_http import handler
    return handler(Handler, app)
