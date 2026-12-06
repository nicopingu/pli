"""Token, sessions and CSRF values of the web page (docs/web-ui.md, section Security).

The token is a file (default ``~/.config/pli/web-token``, mode 0600, created at the first ``--web`` launch). It is
never sent by the page and never printed: only its path is. A browser exchanges it once for a session cookie
(``HttpOnly``, ``SameSite=Strict``) and a CSRF value that the page sends back in a header on every write; a script can send the token
itself as ``Authorization: Bearer``. Sessions live in memory only (a restart ends them).
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import os
import secrets
import stat
import threading
import time
from pathlib import Path

DEFAULT_FILE = Path("~/.config/pli/web-token").expanduser()
SESSION_S = 8 * 3600
MAX_SESSIONS = 50
FAILS = 5                  # failed logins ...
WINDOW_S = 60              # ... within this many seconds lock the client for the rest of the window
MIN_LENGTH = 16
NEW_MIN_LENGTH = 12        # a token chosen by a person
ITERATIONS = 200_000


def client_key(client: str) -> str:
    """The lock key of a client: its IPv4 address, its IPv6 /64 (one machine owns a whole /64), else the text itself."""

    try:
        a = ipaddress.ip_address(str(client).split("%", 1)[0])
    except ValueError:
        return str(client)
    if a.version == 6 and a.ipv4_mapped is not None:
        return str(a.ipv4_mapped)
    if a.version == 6:
        return str(ipaddress.ip_network(f"{a}/64", strict=False))
    return str(a)


def hacher(token: str, salt: bytes | None = None) -> str:
    """``pbkdf2_sha256$iterations$salt$hash`` (hex): what ``[ui] token_hash`` of the settings file holds."""

    salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", token.encode("utf-8"), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


def check_hash(token: str, stored: str) -> bool:
    m = re.fullmatch(r"pbkdf2_sha256\$(\d{1,7})\$([0-9a-f]{8,64})\$([0-9a-f]{64})", stored or "")
    if not m or not token:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", token.encode("utf-8", "replace"), bytes.fromhex(m.group(2)), int(m.group(1)))
    return hmac.compare_digest(digest.hex(), m.group(3))


def validate_new(token: object) -> str | None:
    """The reason a chosen token is refused, or None."""

    if not isinstance(token, str) or len(token) < NEW_MIN_LENGTH or len(token) > 200 or any(c.isspace() for c in token):
        return f"the token needs {NEW_MIN_LENGTH} to 200 characters, no space"
    return None


class Guardian:
    def __init__(self, path: str | os.PathLike | None = None, clock=time.monotonic, token_hash: str | None = None) -> None:
        self.path = Path(path).expanduser() if path else DEFAULT_FILE
        self.created = False
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, dict] = {}
        self._fails: dict[str, list[float]] = {}
        self._hash = token_hash or None            # [ui] token_hash of the settings file: when set, the file below is not used
        self._token = "" if self._hash else self._load()

    @property
    def has_hash(self) -> bool:
        return self._hash is not None

    def set_hash(self, stored: str) -> None:
        """A token chosen on the page replaces the first-start file token; every session ends."""

        with self._lock:
            self._hash = stored
            self._sessions.clear()

    def _load(self) -> str:
        if not self.path.exists():
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_urlsafe(24) + "\n")
            self.created = True
        info = self.path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError(f"the web page's token file {self.path} must be a regular file readable by you only "
                             "(chmod 600)")
        token = self.path.read_text(encoding="utf-8").strip()
        if len(token) < MIN_LENGTH or any(c.isspace() for c in token):
            raise ValueError(f"the web page's token file {self.path} needs one token of {MIN_LENGTH}+ characters")
        return token

    def check(self, candidate: str | None) -> bool:
        with self._lock:
            stored, token = self._hash, self._token
        return self._comparer(candidate, stored, token)

    @staticmethod
    def _comparer(candidate: str | None, stored: str | None, token: str) -> bool:
        if not candidate:
            return False
        if stored:
            return check_hash(candidate, stored)
        a = hashlib.sha256(candidate.encode("utf-8", "replace")).digest()
        b = hashlib.sha256(token.encode()).digest()
        return hmac.compare_digest(a, b)

    def verify(self, client: str, candidate: str | None) -> tuple[bool, int]:
        """(True, 0) when the token is right; (False, seconds to wait) once ``FAILS`` wrong ones locked the client
        (0 seconds: wrong token, not locked). Every check that answers to a client goes through here."""

        client = client_key(client)
        now = self._clock()
        with self._lock:
            recent = [t for t in self._fails.get(client, []) if now - t < WINDOW_S]
            if len(recent) >= FAILS:
                self._fails[client] = recent
                return False, max(1, int(WINDOW_S - (now - recent[0])))
            stored, token = self._hash, self._token
        ok = self._comparer(candidate, stored, token)             # the slow PBKDF2 runs outside the lock
        with self._lock:
            if ok:
                self._fails.pop(client, None)
                return True, 0
            now = self._clock()
            recent = [t for t in self._fails.get(client, []) if now - t < WINDOW_S]
            recent.append(now)
            self._fails[client] = recent
            return False, 0

    def login(self, client: str, candidate: str | None) -> tuple[dict | None, int]:
        """(session, 0) when the token is right; (None, wait) otherwise, as ``verify``."""

        ok, wait = self.verify(client, candidate)
        if not ok:
            return None, wait
        now = self._clock()
        with self._lock:
            for sid in [s for s, v in self._sessions.items() if v["expires"] < now]:
                del self._sessions[sid]
            while len(self._sessions) >= MAX_SESSIONS:
                del self._sessions[min(self._sessions, key=lambda s: self._sessions[s]["expires"])]
            sid = secrets.token_urlsafe(24)
            self._sessions[sid] = {"id": sid, "csrf": secrets.token_urlsafe(24), "expires": now + SESSION_S}
            return dict(self._sessions[sid]), 0

    def session(self, sid: str | None) -> dict | None:
        if not sid:
            return None
        with self._lock:
            s = self._sessions.get(sid)
            if s is None or s["expires"] < self._clock():
                self._sessions.pop(sid, None)
                return None
            return dict(s)

    def logout(self, sid: str | None) -> None:
        with self._lock:
            self._sessions.pop(sid or "", None)
