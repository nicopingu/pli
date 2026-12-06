"""Shared authentication before either HTTP server dispatches a request."""

import json

from pli.server import metrics


def gated(path, metrics_open=False):
    path = path.split("?", 1)[0].rstrip("/")
    if metrics_open and path in {"/metrics", "/v1/metrics"}:
        return False
    return (path == "/v1" or path.startswith("/v1/") or
            path in {"/metrics", "/tokenize", "/detokenize", "/models", "/messages",
                     "/messages/count_tokens", "/chat/completions", "/completions", "/decisions"} or
            path == "/responses" or path.startswith("/responses/") or
            path.endswith(("/chat/completions", "/completions", "/decisions", "/models")))


class Authenticated:
    """Connection reuse resets identity before every request."""

    def _authenticate(self):
        if not self._host_admitted():
            return False
        store = self.auth
        if self.command == "OPTIONS" or store is None or not store.enabled:
            return True
        self.key_label = store.match(self.headers)
        if not gated(self.path, store.metrics_open) or self.key_label is not None:
            return True
        page = getattr(getattr(self, "auth_app", None), "webui", None)   # PLI 7.6.4: the page's Try tab
        if page is not None and hasattr(page, "session_api") and page.session_api(self.headers):
            self.key_label = "web-ui"
            return True
        internal = getattr(getattr(self, "auth_app", None), "token_internal", None)
        if internal is not None and self._internal(internal):
            self.key_label = "pli-internal"
            return True
        path = self.path.split("?", 1)[0].rstrip("/")
        message = "A valid API key is required"
        if path in {"/v1/messages", "/v1/messages/count_tokens", "/messages", "/messages/count_tokens"}:
            payload = {"type": "error", "error": {"type": "authentication_error", "message": message}}
        else:
            payload = {"error": {"message": message, "type": "invalid_request_error",
                                 "param": None, "code": "invalid_api_key"}}
        self.close_connection = True
        blob = json.dumps(payload).encode()
        self.send_response(401)
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(blob)
        return False

    def _internal(self, token_of):
        """PLI 6: a request of the parent to itself (its Ollama routes): loopback and the token parent and child share."""

        try:
            local = str(self.client_address[0]) in ("127.0.0.1", "::1")
            expected = token_of() or ""
        except Exception:  # noqa: BLE001 - no token, no exception
            return False
        received = self.headers.get("X-PLI-Token") or self.headers.get("X-PLI-Jeton") or ""
        import hmac
        return bool(local and expected and hmac.compare_digest(received.encode(), expected.encode()))

    def _host_admitted(self):
        # PLI: Host/Origin guard, off without PLI_HOST_GUARD=1 (host_guard.py)
        guard = getattr(self, "host_guard", None)
        reason = guard.refuse(self.headers) if guard is not None else None
        if reason is None:
            return True
        print(f"[pli] PLI guard: refused {self.command} {self.path.split('?', 1)[0]} ({reason})", flush=True)
        self.close_connection = True
        payload = {"error": {"message": "Forbidden: request origin not allowed", "type": "invalid_request_error",
                             "param": None, "code": "forbidden_origin"}}
        blob = json.dumps(payload).encode()
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(blob)
        return False

    def parse_request(self):
        self.key_label = None
        self._auth_counted = [False]
        return super().parse_request() and self._authenticate()

    def handle_expect_100(self):
        return self._authenticate() and super().handle_expect_100()

    def send_response(self, code, message=None):
        counted = getattr(self, "_auth_counted", [False])
        if self.auth is not None and self.auth.enabled and not counted[0]:
            if code >= 200:
                counted[0] = True
                metrics.http_request(self.auth_app, self.key_label or "unauthenticated", code)
        return super().send_response(code, message)

    def log_message(self, fmt, *args):
        if self.auth is not None and self.auth.enabled:
            fmt += " key=" + (getattr(self, "key_label", None) or "unauthenticated")
        super().log_message(fmt, *args)


def handler(base, app):
    store = getattr(app, "auth", None)
    guard = getattr(app, "host_guard", None)

    class Handler(Authenticated, base):
        auth = store
        host_guard = guard
        auth_app = app

    return Handler
