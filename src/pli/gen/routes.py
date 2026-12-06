"""OpenAI generation routes for the HTTP server: routing to the supervisor (behind PLI_GEN=1)."""

from __future__ import annotations

import json
import os
import re
import select
import socket
from typing import Any

from pli.gen import guard, edit_body
from pli.gen.supervisor import Supervisor, error
from pli.server.errors import RequestError
from pli.server.request_body import read_body

LIMIT = 128 * 1024**2        # an audio file to transcribe exceeds the limit of text routes

# only with the /v1 prefix: auth_http.gated() keeps only these paths
ROUTES = {
    "/v1/audio/speech": "audio",
    "/v1/audio/transcriptions": "audio",
    "/v1/images/generations": "image",
    "/v1/images/edits": "image",
    "/v1/videos": "video",
}
# reading a video job: state, then file (GET only)
ROUTES_GET = re.compile(r"^/v1/videos/[^/]+(/content)?$")


def family_of(route: str) -> str | None:
    return ROUTES.get(route)


def read_family(route: str) -> str | None:
    return "video" if ROUTES_GET.match(route) else None


def general_loaded(app: Any) -> bool:
    """Is the general model loaded in this process?

    The server loads it before listening (cli.py, load then wire_resident) and never unloads it: the only release,
    residency.unwire, happens at shutdown. App.scheduler (app.py:187) exists only when this model is served; an app
    without it (tests, server without model) counts as unloaded. "general_charge" on the app (boolean or
    function) takes precedence, for a future unloading. No "reduced" state exists today: it is not detected.
    """

    surcharge = getattr(app, "general_loaded", None)
    if surcharge is not None:
        return bool(surcharge() if callable(surcharge) else surcharge)
    return getattr(app, "scheduler", None) is not None


def general_refusal(app: Any) -> bool:
    """True if the video child process must be warned that the general is loaded (header X-PLI-General: charge): it refuses
    then with 503 "general_charge" if it runs without --ssd-streaming. PLI_GEN_VIDEO_AVEC_GENERAL=1: never warned."""

    return general_loaded(app) and os.environ.get("PLI_GEN_VIDEO_AVEC_GENERAL") != "1"


def serve(handler: Any, supervisor: Supervisor, family: str, app: Any = None, method: str = "POST") -> None:
    """Relays the request to the family child process and returns its response as is (or the supervisor's error).

    Video: with the general model loaded, creation carries the header X-PLI-General: charge; the child decides (accepts in
    --ssd-streaming mode, memory deciding as usual; refuses with 503 "general_charge" without streaming).
    GET and DELETE /v1/videos/{id} relay the reading and cancellation of a job. Image and video (creation) pass
    through the guard (guard.py) before the relay: 400 {"error":{"type":"garde"}}; audio is not filtered.
    PLI 5.8.8: the multipart form of POST /v1/images/edits becomes JSON first (edit_body.py), so the guard, the
    supervisor and the image child read one JSON body (the reference images in base64).
    """

    body = b""
    en_tetes = dict(handler.headers.items())
    if method != "POST" and (handler.headers.get("Content-Length") or handler.headers.get("Transfer-Encoding")):
        try:
            read_body(handler, limit=LIMIT)              # cleared: it must not reach the next request
        except RequestError:
            pass
    if method == "POST":
        en_tetes = {k: v for k, v in en_tetes.items() if k.lower() != "x-pli-general"}   # set here only
        if family == "video" and general_refusal(app) and not getattr(app, "supervise", False):
            # --supervise: the supervisor decides (it waits for the set-aside, gen/supervisor.py)
            en_tetes["X-PLI-General"] = "charge"
        try:
            body = read_body(handler, limit=LIMIT)
        except RequestError as exc:
            handler._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
            return
        content_type = handler.headers.get("Content-Type", "")
        if family == "image" and handler.path.split("?", 1)[0].rstrip("/") == "/v1/images/edits" \
                and edit_body.is_multipart(content_type):
            try:
                body = edit_body.multipart_to_json(body, content_type)
            except ValueError as exc:
                handler._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            content_type = "application/json"
            en_tetes = {**{k: v for k, v in en_tetes.items() if k.lower() not in ("content-type", "content-length")},
                        "Content-Type": content_type}
        # PLI 6: who asked and at which level, for the .json kept next to the media (gen/media_origin.py)
        from pli.gen import media_origin
        try:
            raw = json.loads(body) if body[:1] == b"{" else None
        except ValueError:
            raw = None
        try:
            desc = media_origin.describe(handler.headers, raw if isinstance(raw, dict) else None)
            en_tetes = {k: v for k, v in en_tetes.items() if k.lower() not in (media_origin.HEADER.lower(), media_origin.HEADER_76.lower())}
            en_tetes[media_origin.HEADER] = media_origin.header(desc)
        except Exception:  # noqa: BLE001 - the origin never stops a generation
            pass
        g = getattr(app, "guard", None) or guard.Guard.from_env()
        second_opinion = None
        if g.llm and g.second_opinion is None and hasattr(app, "chat") and general_loaded(app):
            second_opinion = guard.general_second_opinion(app, supervisor)          # second opinion from the 27B of the same process (guard.py)
        verdict = g.check(family, body, content_type, second_opinion=second_opinion)
        if verdict.refuse:                                   # no word or reason in the response: only the log keeps the reason
            handler._send_json({"error": {"type": "garde", "message": guard.MESSAGE}}, status=400)
            return
    code, en_tetes, data = supervisor.relay(family, method, handler.path, en_tetes, body,
                                                  client_gone=lambda: _client_gone(handler))
    _reply(handler, code, en_tetes, data)


def _client_gone(handler: Any) -> bool:
    """True if the client closed its connection (reading 1 byte without consuming it: end of stream = gone)."""

    try:
        sock = handler.connection
        readable, _, _ = select.select([sock], [], [], 0)
        from pli.gen.parent import regarder        # PLI 7.6.13 : HTTPS compris
        return bool(readable) and regarder(sock) == b""
    except (OSError, ValueError, AttributeError):
        return False


def _reply(handler: Any, code: int, en_tetes: dict[str, str], data: bytes) -> None:
    handler.send_response(code)
    handler.send_header("Content-Type", en_tetes.get("Content-Type", "application/octet-stream"))
    handler.send_header("Content-Length", str(len(data)))
    if handler.close_connection:
        handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(data)


__all__ = ["ROUTES", "family_of", "read_family", "general_loaded", "general_refusal", "serve", "error"]
