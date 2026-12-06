"""Downloadable LoRA library (PLI 5.8): a public catalogue, a verified cache, downloads on demand.

A request that names a LoRA of the library which is not on disk downloads it first. Nothing changes for the LoRAs
that are already configured (public catalogues, PLI_GEN_CATALOGUE_PRIVE): a name defined there is never replaced by the
library. Turned off with {"actif": false} in the settings file.

Standard library only (Python 3.9 or newer): this module is also loaded by path by the image child process, which
runs in a different Python environment and does not import pli.

Settings: ~/.config/pli/lora.json (optional, and every key too)
    {"actif": true,                      # false: the library adds nothing to the catalogues
     "dossier": "~/.cache/pli/lora",     # the cache
     "cache_go": 30,                     # cap in GB: the least recently used LoRA go first, pinned ones never
     "catalogues": ["/x/mes-lora.json"], # more catalogues, read after the shipped one and the user one
     "delai_s": 30,                      # network timeout of one read
     "delai_total_s": 21600,             # total time of one HTTPS download (6 h; the .part is kept and resumed)
     "hf": "https://huggingface.co",     # Hugging Face address (a mirror)
     "aria2c": ""}                       # path of aria2c (empty: search the PATH)
The user catalogue ~/.config/pli/lora-catalogue.json (written by `pli lora add`) is read when it exists. Without a HOME
variable the library is off. No PLI_* variable: a PLI_* setting in the server's environment would change the key of its
checkpoints.

Catalogue (JSON; the shipped one is lora_catalogue.json next to this file), one object per LoRA:
    {"version": 1, "lora": {"nom": {
        "type": "image" | "video",              # which child process serves it
        "base": ["flux3klein"],                 # model names of the generation catalogue it fits
        "fichier": "dir/file.safetensors",      # the file in the repository
        "sha256": "...", "taille": 123,         # expected SHA-256 and size in bytes: nothing unverified is kept
        "sources": [{"hf": "owner/repo", "revision": "sha"},      # tried in order
                    {"url": "https://..."},
                    {"magnet": "magnet:?xt=urn:btih:..."}],      # torrent of the whole repository: aria2c
        "licence": "apache-2.0", "licence_url": "...", "avis": "...",
        "acceptation": false,                   # true: refused until `pli lora get NOM --accept-license`
        "force": 1.0, "defauts": {...},         # as the private catalogue (gen/private_catalog.py)
        "mots_declencheurs": ["..."], "description": "...", "limites": "...",
        "mode": "en_memoire"}}}                 # video only (default en_memoire)
image only: "horaire", "etapes", "guidance", "cibles" (as the generation catalogue).

Cache: DOSSIER/NOM/{FILE, meta.json, .utilise, natif-*.safetensors} and DOSSIER/etat.json (pins, accepted licences).
A file enters the cache only after its size and SHA-256 were checked; it is written as .part first and resumed after an
interruption. The converted copy of a video LoRA (native layout of h3.c) lives in the same directory and goes with it.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


class _CompatKeys:
    """pli.compat_keys when pli is importable (7.6 names read during 7.7), else files are read as they are."""

    @staticmethod
    def english(obj, source="", warn=True):
        try:
            from pli import compat_keys as ck
        except ImportError:
            return obj
        return ck.english(obj, source, warn=warn)


compat_keys = _CompatKeys()

try:
    import fcntl
except ImportError:  # pragma: no cover - not a Unix system
    fcntl = None

GB = 1024**3
CATALOG_LIVRE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_catalogue.json")
DEFAULT_HF = "https://huggingface.co"
TYPES = ("image", "video")
MODES = ("sauvegardee", "a_la_demande", "en_memoire")
RE_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
RE_SHA = re.compile(r"^[0-9a-f]{64}$")
RE_DEPOT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
RE_SIZE = re.compile(r"^\d{2,5}x\d{2,5}$")
HOTES_LOCAL = ("127.0.0.1", "localhost", "::1")
DISK_MARGIN = 1 * GB
BLOC = 1024 * 1024
TENTATIVES = 3
SETTING_KEYS = {"active", "directory", "cache_gb", "cache_go", "catalogs", "delay_s", "hf", "aria2c", "delay_magnet_s",
                "delay_total_s",
                "delai_s", "delai_magnet_s", "delai_total_s"}   # PLI 7.8.0: the French names of 7.7, still read
INPUT_KEYS = {"type", "base", "file", "sha256", "size", "sources", "license", "license_url", "avis", "acceptation",
               "force", "defaults", "trigger_words", "description", "limits", "mode", "scheduler", "steps", "guidance",
               "targets"}
KEY_DEFAULTS = {"image": {"passes", "size", "guidance"}, "video": {"passes", "size", "seconds"}}
# Never in the library (ACCEPTABLE_USE.md: PLI is never used for content involving minors): a LoRA that changes the
# apparent age, and any name or text that evokes a minor. A word filter, like gen/guard.py: it supports the rule.
RE_AGE = re.compile(r"age[-_ .]?(?:slider|shift|control|tweak|modif\w*|changer)|(?:slider|control)[-_ .]?age"
                    r"|de-?age|younger|rejuven|loli|shota|underage|child|\bkids?\b|teen|minor|toddler|infant|\bbaby\b",
                    re.IGNORECASE)
# The same rule on the name as typed: accents, case, full-width and invisible characters, separators (de-aging, de aging).
RE_AGE_COMPACT = re.compile(r"deage|deaging|rajeun|rejuven|ageslider|sliderage|agecontrol|controlage|ageshift|agetweak|"
                            r"agemodif|agechang|younger|young|jeune|mineur|enfant|fillette|gamine|adolesc|child|underage|"
                            r"loli|shota|schoolgirl|schoolboy")
LICENCES_LIBRES = ("apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "unlicense")


class LibraryError(Exception):
    """A library operation failed. ``code``: 404 unknown name, 403 licence not accepted, 502 sources failed or file
    refused, 503 offline or no BitTorrent client, 507 no room in the cache."""

    def __init__(self, message: str, code: int = 502) -> None:
        super().__init__(message)
        self.message, self.code = message, code


class Interrupted(Exception):
    """Raised by a progress callback to stop a download: the .part file is kept and resumed next time."""


class _SourceFailure(Exception):
    """This source did not deliver the file (the next one is tried)."""


class _SourceOffline(_SourceFailure):
    """This source cannot be reached (no network, no BitTorrent client)."""


# ---------------------------------------------------------------- settings

@dataclass
class Settings:
    active: bool = True
    directory: str = ""
    cache_gb: float = 30.0
    catalogs: list = field(default_factory=list)
    delay_s: float = 30.0
    hf: str = DEFAULT_HF
    aria2c: str = ""
    delay_magnet_s: float = 180.0
    delay_total_s: float = 21600.0         # whole duration of one HTTPS download (each read has delai_s)
    catalog_user: str = ""        # written by `pli lora add`
    file: str = ""                      # the settings file


def config_dir(environ=os.environ) -> str:
    home = environ.get("HOME") or ""
    base = environ.get("XDG_CONFIG_HOME") or (os.path.join(home, ".config") if home else "")
    return os.path.join(base, "pli") if base else ""


def read_settings(path: str | None = None, environ=os.environ) -> Settings:
    """The settings; without a HOME the library is off (nothing reads or writes outside a user's home)."""

    home = environ.get("HOME") or ""
    if not home:
        return Settings(active=False)
    config = config_dir(environ)
    r = Settings(directory=os.path.join(home, ".cache", "pli", "lora"),
                 catalog_user=os.path.join(config, "lora-catalogue.json"))
    file = path or os.path.join(config, "lora.json")
    r.file = file
    try:
        with open(file, encoding="utf-8") as f:
            d = compat_keys.english(json.load(f), file)
    except FileNotFoundError:
        return r
    except (OSError, ValueError) as exc:
        raise ValueError(f"{file} : unreadable settings ({exc})") from None
    if not isinstance(d, dict) or set(d) - SETTING_KEYS:
        raise ValueError(f"{file} : an object with keys among {', '.join(sorted(SETTING_KEYS))} expected")
    if "active" in d:
        if not isinstance(d["active"], bool):
            raise ValueError(f"{file} : « actif » must be true or false")
        r.active = d["active"]
    if "directory" in d:
        if not isinstance(d["directory"], str) or not d["directory"]:
            raise ValueError(f"{file} : « dossier » must be a path")
        r.directory = os.path.expanduser(d["directory"])
    for attr, keys, bas in (("cache_gb", ("cache_gb", "cache_go"), 1e-6), ("delay_s", ("delay_s", "delai_s"), 1),
                            ("delay_magnet_s", ("delay_magnet_s", "delai_magnet_s"), 1),
                            ("delay_total_s", ("delay_total_s", "delai_total_s"), 0.01)):
        key = next((k for k in keys if k in d), None)
        if key is not None:
            v = d[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < bas:
                raise ValueError(f"{file} : « {key} » must be a number of at least {bas}")
            setattr(r, attr, float(v))
    if "catalogs" in d:
        c = d["catalogs"]
        if not isinstance(c, list) or not all(isinstance(x, str) and x for x in c):
            raise ValueError(f"{file} : « catalogues » must be a list of file paths")
        r.catalogs = [os.path.expanduser(x) for x in c]
    for key in ("hf", "aria2c"):
        if key in d:
            if not isinstance(d[key], str):
                raise ValueError(f"{file} : « {key} » must be a text")
            setattr(r, key, d[key].rstrip("/") if key == "hf" else os.path.expanduser(d[key]))
    return r


# ---------------------------------------------------------------- catalogue

@dataclass(frozen=True)
class Entry:
    name: str
    type: str
    base: tuple
    file: str
    sha256: str
    size: int
    sources: tuple
    license: str
    license_url: str = ""
    second_opinion: str = ""
    acceptation: bool = False
    force: float = 1.0
    defaults: dict = field(default_factory=dict)
    trigger_words: tuple = ()
    description: str = ""
    limits: str = ""
    mode: str = "en_memoire"
    extra: dict = field(default_factory=dict)       # image: horaire, etapes, guidance, cibles
    origin: str = ""

    @property
    def file_name(self) -> str:
        return os.path.basename(self.file)

    def license_fingerprint(self) -> str:
        return hashlib.sha256(f"{self.license}\n{self.license_url}\n{self.second_opinion}".encode()).hexdigest()[:16]

    def raw(self) -> dict:
        """The catalogue form (what `pli lora add` writes)."""

        d: dict = {"type": self.type, "base": list(self.base), "file": self.file, "sha256": self.sha256,
                   "size": self.size, "sources": [dict(s) for s in self.sources], "license": self.license}
        for key, v in (("license_url", self.license_url), ("avis", self.second_opinion), ("description", self.description),
                       ("limits", self.limits)):
            if v:
                d[key] = v
        if self.acceptation:
            d["acceptation"] = True
        if self.force != 1.0:
            d["force"] = self.force
        if self.defaults:
            d["defaults"] = dict(self.defaults)
        if self.trigger_words:
            d["trigger_words"] = list(self.trigger_words)
        if self.type == "video" and self.mode != "en_memoire":
            d["mode"] = self.mode
        d.update(self.extra)
        return d


def _text(v: Any, ou: str, key: str, required: bool = False) -> str:
    if v is None and not required:
        return ""
    if not isinstance(v, str) or (required and not v.strip()):
        raise ValueError(f"{ou} : « {key} » must be a{' non-empty' if required else ''} text")
    return v


def _normalize(x: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", x) if not unicodedata.combining(c)).casefold()


def _compacter(x: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _normalize(x))


def check_age_rule(name: str, *texts: Any) -> None:
    """Refuses a LoRA whose name or description evokes a minor or an age change (ACCEPTABLE_USE.md)."""

    for t in texts:
        for x in (t if isinstance(t, (list, tuple)) else [t]):
            if isinstance(x, str) and (RE_AGE.search(_normalize(x)) or RE_AGE_COMPACT.search(_compacter(x))):
                raise ValueError(f"LoRA {name} refused: PLI never serves a LoRA that changes the apparent age or evokes a "
                                 f"minor (ACCEPTABLE_USE.md, no exception)")


class _RedirectionHttps(urllib.request.HTTPRedirectHandler):
    """A redirection must stay on https (an http address only from a local mirror to a local address): a download
    never follows a link to a plain http server or from https down to http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        p, d = urllib.parse.urlsplit(target), urllib.parse.urlsplit(req.full_url)
        if not (p.scheme == "https" or (p.scheme == "http" and d.scheme == "http" and p.hostname in HOTES_LOCAL
                                        and d.hostname in HOTES_LOCAL)) or not p.hostname:
            raise _SourceFailure("redirection to a non-https address refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _url_allowed(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    p = urllib.parse.urlsplit(url)
    return bool(p.hostname) and (p.scheme == "https" or (p.scheme == "http" and p.hostname in HOTES_LOCAL))


def read_entry(name: str, d: Any, ou: str) -> Entry:
    if not isinstance(name, str) or not RE_NAME.match(name):
        raise ValueError(f"{ou} : name {name!r}: lowercase letters, digits, . _ - (64 characters at most) expected")
    ou = f"{ou} : [{name}]"
    if not isinstance(d, dict):
        raise ValueError(f"{ou} must be an object")
    inconnues = set(d) - INPUT_KEYS
    if inconnues:
        raise ValueError(f"{ou} : unknown key(s) {', '.join(sorted(inconnues))}")
    type_ = d.get("type")
    if type_ not in TYPES:
        raise ValueError(f"{ou} : « type » one of {', '.join(TYPES)}")
    base = d.get("base")
    if not isinstance(base, list) or not base or not all(isinstance(b, str) and b for b in base):
        raise ValueError(f"{ou} : « base » must list model names")
    file = _text(d.get("file"), ou, "fichier", True)
    if file.startswith("/") or ".." in file.split("/") or "\\" in file:
        raise ValueError(f"{ou} : « fichier » must be a relative path inside the repository")
    sha = d.get("sha256")
    if not isinstance(sha, str) or not RE_SHA.match(sha):
        raise ValueError(f"{ou} : « sha256 » (64 lowercase hex characters) required: nothing unverified is kept")
    size = d.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"{ou} : « taille » (size in bytes) required")
    sources = d.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"{ou} : « sources » must list at least one source")
    for s in sources:
        if not isinstance(s, dict):
            raise ValueError(f"{ou} : a source must be an object")
        if "hf" in s:
            if set(s) - {"hf", "revision"} or not isinstance(s["hf"], str) or not RE_DEPOT.match(s["hf"]):
                raise ValueError(f"{ou} : source {{hf: owner/repo, revision}} expected, not {s!r}")
            if "revision" in s and not (isinstance(s["revision"], str) and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", s["revision"])):
                raise ValueError(f"{ou} : source revision: a commit, tag or branch name")
        elif "url" in s:
            if set(s) != {"url"} or not _url_allowed(s["url"]):
                raise ValueError(f"{ou} : source {{url}}: https address expected (http only for the local machine)")
        elif "magnet" in s:
            if set(s) != {"magnet"} or not isinstance(s["magnet"], str) or not s["magnet"].startswith("magnet:?xt=urn:btih:"):
                raise ValueError(f"{ou} : source {{magnet}}: « magnet:?xt=urn:btih:... » expected")
        else:
            raise ValueError(f"{ou} : a source needs « hf », « url » or « magnet »")
    force = d.get("force", 1.0)
    if isinstance(force, bool) or not isinstance(force, (int, float)) or not -10 <= force <= 10:
        raise ValueError(f"{ou} : « force » between -10 and 10")
    defaults = d.get("defaults", {})
    if not isinstance(defaults, dict) or set(defaults) - KEY_DEFAULTS[type_]:
        raise ValueError(f"{ou} : « defauts » keys among {', '.join(sorted(KEY_DEFAULTS[type_]))}")
    if "size" in defaults and not (isinstance(defaults["size"], str) and RE_SIZE.match(defaults["size"])):
        raise ValueError(f"{ou} : defauts.taille: « WIDTHxHEIGHT »")
    for key in defaults:
        if key != "size" and (isinstance(defaults[key], bool) or not isinstance(defaults[key], (int, float))):
            raise ValueError(f"{ou} : defauts.{key}: a number")
    words = d.get("trigger_words", [])
    if not isinstance(words, list) or not all(isinstance(m, str) and m for m in words):
        raise ValueError(f"{ou} : « mots_declencheurs » must be a list of words")
    mode = d.get("mode", "en_memoire")
    if mode not in MODES or (type_ == "image" and "mode" in d):
        raise ValueError(f"{ou} : « mode » (video only) one of {', '.join(MODES)}")
    extra: dict = {}
    for key in ("scheduler", "steps", "guidance", "targets"):
        if key in d:
            if type_ != "image":
                raise ValueError(f"{ou} : « {key} » is for image LoRA")
            extra[key] = d[key]
    if not isinstance(d.get("acceptation", False), bool):
        raise ValueError(f"{ou} : « acceptation » must be true or false")
    description = _text(d.get("description"), ou, "description")
    check_age_rule(name, name, description, words, file, [s.get("hf", "") for s in sources])
    return Entry(name=name, type=type_, base=tuple(base), file=file, sha256=sha, size=size,
                  sources=tuple(dict(s) for s in sources), license=_text(d.get("license"), ou, "licence", True),
                  license_url=_text(d.get("license_url"), ou, "licence_url"), second_opinion=_text(d.get("avis"), ou, "avis"),
                  acceptation=bool(d.get("acceptation", False)), force=float(force), defaults=dict(defaults),
                  trigger_words=tuple(words), description=description,
                  limits=_text(d.get("limits"), ou, "limites"), mode=mode, extra=extra)


def read_catalog_file(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = compat_keys.english(json.load(f), path)
    except OSError as exc:
        raise ValueError(f"{path} : unreadable ({exc.strerror})") from None
    except ValueError as exc:
        raise ValueError(f"{path} : invalid JSON ({exc})") from None
    if not isinstance(d, dict) or set(d) - {"version", "lora", "_note"} or d.get("version", 1) != 1:
        raise ValueError(f"{path} : an object {{\"version\": 1, \"lora\": {{...}}}} expected")
    loras = d.get("lora", {})
    if not isinstance(loras, dict):
        raise ValueError(f"{path} : « lora » must be an object")
    output = {}
    for name, raw in loras.items():
        e = read_entry(name, raw, path)
        output[name] = Entry(**{**e.__dict__, "origin": path})
    return output


def read_catalog(r: Settings, tolerant: bool = False) -> dict:
    """The shipped catalogue, then the user catalogue, then ``catalogues`` of the settings: a later file replaces a name.

    ``tolerant``: a user file that does not read is reported on stderr and skipped (a child process must start)."""

    output = read_catalog_file(CATALOG_LIVRE)
    for path in [r.catalog_user, *r.catalogs]:
        if not path or (path == r.catalog_user and not os.path.exists(path)):
            continue
        try:
            output.update(read_catalog_file(path))
        except ValueError as exc:
            if not tolerant:
                raise
            print(f"[lora] catalogue ignored: {exc}", file=sys.stderr, flush=True)
    return output


# ---------------------------------------------------------------- hashing, state files, locks

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(BLOC)
            if not block:
                return h.hexdigest()
            h.update(block)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: str, default: Any) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return compat_keys.english(json.load(f), path, warn=False)
    except (OSError, ValueError):
        return default


_LOCKS: dict = {}
_KEEP_LOCK = threading.Lock()


class _Lock:
    """One download, conversion or deletion of an entry at a time, across threads and processes.
    ``attendre=False``: ``pris`` tells whether the lock was free."""

    def __init__(self, directory: str, name: str, wait: bool = True) -> None:
        self.path = os.path.join(directory, f".verrou-{name}")
        self.wait, self.fd, self.pris = wait, None, False
        with _KEEP_LOCK:
            self.lock = _LOCKS.setdefault(self.path, threading.Lock())

    def __enter__(self) -> "_Lock":
        if not self.lock.acquire(blocking=self.wait):
            return self
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            if fcntl is not None:
                self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX | (0 if self.wait else fcntl.LOCK_NB))
                except OSError:
                    os.close(self.fd)
                    self.fd = None
                    self.lock.release()
                    return self
            self.pris = True
        except BaseException:
            self.lock.release()
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self.pris:
            if self.fd is not None:
                os.close(self.fd)
            self.lock.release()


class Bail:
    """A lease on cached LoRA: a shared flock (LOCK_SH) on one lock file per entry (``.bail-NOM`` in the cache folder,
    never on the .safetensors, which macOS flock would tie to the data). Held by the caller while the file serves
    (loading and generation); eviction takes the same file exclusively without waiting and skips a held entry.
    Context manager; ``close`` is idempotent."""

    def __init__(self) -> None:
        self.fds: dict = {}

    @property
    def names(self) -> list:
        return sorted(self.fds)

    def take(self, directory: str, name: str) -> None:
        if name in self.fds or fcntl is None:
            return
        os.makedirs(directory, exist_ok=True)
        fd = os.open(os.path.join(directory, f".bail-{name}"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        except BaseException:
            os.close(fd)
            raise
        self.fds[name] = fd

    def close(self) -> None:
        fds, self.fds = self.fds, {}
        for fd in fds.values():
            try:
                os.close(fd)                                    # closing releases the flock
            except OSError:
                pass

    def __enter__(self) -> "Bail":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _lease_free(directory: str, name: str):
    """Takes the exclusive lock of an entry without waiting: its file descriptor (to close), or None when a lease holds it."""

    if fcntl is None:
        return -1
    os.makedirs(directory, exist_ok=True)
    fd = os.open(os.path.join(directory, f".bail-{name}"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


# ---------------------------------------------------------------- BitTorrent metadata

def _bdecode(b: bytes, i: int = 0) -> tuple:
    c = b[i:i + 1]
    if c == b"i":
        j = b.index(b"e", i)
        return int(b[i + 1:j]), j + 1
    if c in (b"l", b"d"):
        i += 1
        elements = []
        while b[i:i + 1] != b"e":
            v, i = _bdecode(b, i)
            elements.append(v)
        if c == b"l":
            return elements, i + 1
        return dict(zip(elements[0::2], elements[1::2])), i + 1
    j = b.index(b":", i)
    n = int(b[i:j])
    if n < 0:
        raise ValueError("negative length in the torrent")
    return b[j + 1:j + 1 + n], j + 1 + n


def torrent_files(path: str) -> list:
    """(aria2c index starting at 1, path, size) of each file of a .torrent."""

    with open(path, "rb") as f:
        info = _bdecode(f.read())[0][b"info"]
    name = info[b"name"].decode("utf-8", "replace")
    if b"files" not in info:
        return [(1, name, int(info[b"length"]))]
    return [(i, "/".join([name] + [p.decode("utf-8", "replace") for p in x[b"path"]]), int(x[b"length"]))
            for i, x in enumerate(info[b"files"], 1)]


# ---------------------------------------------------------------- the library

Progres = Callable[[int, int], None]


class Library:
    def __init__(self, settings: Settings | None = None, environ=os.environ, tolerant: bool = False) -> None:
        self.r = settings if settings is not None else read_settings(environ=environ)
        self.entries = read_catalog(self.r, tolerant) if (self.r.active or settings is not None) else {}

    # ---- paths and state
    def _entry(self, name: str) -> Entry:
        e = self.entries.get(name)
        if e is None:
            raise LibraryError(f"LoRA {name!r} is not in the library catalogue (pli lora list)", 404)
        return e

    def directory(self, name: str) -> str:
        return os.path.join(self.r.directory, name)

    def path(self, name: str) -> str:
        """Where the file is (or will be) in the cache."""

        return os.path.join(self.directory(name), self._entry(name).file_name)

    def native_path(self, name: str, suffix: str = "h3") -> str:
        return os.path.join(self.directory(name), f"natif-{suffix}-{self._entry(name).sha256[:12]}.safetensors")

    def _part(self, name: str) -> str:
        e = self._entry(name)
        return os.path.join(self.directory(name), f"{e.file_name}.{e.sha256[:12]}.part")

    def _path_state(self) -> str:
        return os.path.join(self.r.directory, "etat.json")

    def _state(self) -> dict:
        e = _read_json(self._path_state(), {})
        return e if isinstance(e, dict) else {}

    def pinned_list(self) -> set:
        v = self._state().get("pinned_list", [])
        return set(v) if isinstance(v, list) else set()

    def pin(self, name: str, oui: bool = True) -> None:
        self._entry(name)
        with _Lock(self.r.directory, "etat"):
            state = self._state()
            pins = set(state.get("pinned_list", []))
            if oui:
                pins.add(name)
            else:
                pins.discard(name)
            state["pinned_list"] = sorted(pins)
            _write_json(self._path_state(), state)

    def accepted(self, name: str) -> bool:
        e = self._entry(name)
        return not e.acceptation or self._state().get("acceptances", {}).get(name) == e.license_fingerprint()

    def accept(self, name: str) -> None:
        e = self._entry(name)
        with _Lock(self.r.directory, "etat"):
            state = self._state()
            state.setdefault("acceptances", {})[name] = e.license_fingerprint()
            _write_json(self._path_state(), state)

    def present(self, name: str) -> bool:
        """Complete in the cache: the file has the expected size and a meta.json written after its verification."""

        e = self._entry(name)
        meta = _read_json(os.path.join(self.directory(name), "meta.json"), None)
        try:
            return (isinstance(meta, dict) and meta.get("sha256") == e.sha256
                    and os.path.getsize(self.path(name)) == e.size)
        except OSError:
            return False

    def text_state(self, name: str) -> str:
        if self.present(name):
            return "cached"
        part = self._part(name)
        return "partial" if os.path.exists(part) and os.path.getsize(part) > 0 else "absent"

    def toucher(self, name: str) -> None:
        try:
            marque = os.path.join(self.directory(name), ".utilise")
            with open(marque, "a"):
                pass
            os.utime(marque, None)
        except OSError:
            pass

    def use(self, name: str) -> float:
        for path in (os.path.join(self.directory(name), ".utilise"), self.directory(name)):
            try:
                return os.path.getmtime(path)
            except OSError:
                continue
        return 0.0

    def nbytes(self, name: str) -> int:
        total = 0
        for root, _, files in os.walk(self.directory(name)):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total

    def cached_names(self) -> list:
        """Every directory of the cache that belongs to a catalogue name (complete or not)."""

        try:
            return sorted(n for n in os.listdir(self.r.directory) if n in self.entries
                          and os.path.isdir(os.path.join(self.r.directory, n)))
        except OSError:
            return []

    # ---- eviction
    def _evict(self, cap: int, simuler: bool = False, keep: tuple = ()) -> tuple:
        """Deletes the least recently used LoRA (never a pinned one, never ``garder``) until the cache holds at most
        ``plafond`` bytes. Returns the evicted names and the bytes left."""

        pins = self.pinned_list()
        size = {n: self.nbytes(n) for n in self.cached_names()}
        total = sum(size.values())
        output: list = []
        for name in sorted((n for n in size if n not in pins and n not in keep), key=self.use):
            if total <= cap:
                break
            bail = _lease_free(self.r.directory, name)
            if bail is None:
                continue                                        # a generation is using it (a lease is held)
            try:
                if not simuler:
                    with _Lock(self.r.directory, name, wait=False) as v:
                        if not v.pris:
                            continue                            # being downloaded or converted elsewhere
                        shutil.rmtree(self.directory(name), ignore_errors=True)
            finally:
                if bail >= 0:
                    os.close(bail)
            total -= size[name]
            output.append(name)
        return output, total

    def release(self, need: int, simuler: bool = False, keep: tuple = ()) -> list:
        """Makes room for ``besoin`` more bytes under the cap, evicting the least recently used LoRA.
        Returns the evicted names; ErreurBibliotheque (507) when it cannot be done."""

        cap = int(self.r.cache_gb * GB)
        if need > cap:
            raise LibraryError(f"{need / GB:.2f} GB do not fit the cache cap of {self.r.cache_gb:g} GB "
                                     f"(« cache_go » of {self.r.file or 'the settings'})", 507)
        output, total = self._evict(cap - need, simuler, keep)
        if total + need > cap:
            raise LibraryError(f"the cache cap of {self.r.cache_gb:g} GB leaves no room: the pinned LoRA hold "
                                     f"{total / GB:.2f} GB (pli lora gc, pli lora unpin)", 507)
        return output

    def gc(self, limit_gb: float | None = None, everything: bool = False, simuler: bool = False) -> tuple:
        """Brings the cache under its cap (or under ``limite_go``); ``tout``: empties it except pinned LoRA.
        Returns the evicted names and the bytes left."""

        cap = 0 if everything else int((self.r.cache_gb if limit_gb is None else limit_gb) * GB)
        return self._evict(cap, simuler)

    # ---- download
    def assurer(self, name: str, progress: Progres | None = None, accept: bool = False) -> str:
        """The path of the verified file, downloaded first when it is not in the cache. Raises ErreurBibliotheque."""

        e = self._entry(name)
        if accept and e.acceptation:
            self.accept(name)
        if not self.present(name):
            if not self.accepted(name):
                raise LibraryError(
                    f"LoRA {name} is under the licence {e.license}" + (f" ({e.license_url})" if e.license_url else "")
                    + (f": {e.second_opinion.rstrip('.')}" if e.second_opinion else "")
                    + f". Read it, then run: pli lora get {name} --accept-license", 403)
            os.makedirs(self.r.directory, exist_ok=True)
            with _Lock(self.r.directory, name):
                if not self.present(name):
                    self._download(e, progress)
        self.toucher(name)
        return self.path(name)

    def borrow(self, names: list, progress: Progres | None = None, accept: bool = False) -> Bail:
        """``assurer`` for several LoRA, and a lease on each (shared lock taken before the download, so that no eviction
        can slip in between the end of the download and the use). The caller keeps the lease while the files serve and
        closes it (``with`` or ``close``). Raises ErreurBibliotheque or Interrompu: the leases already taken are released."""

        bail = Bail()
        try:
            for name in names:
                self._entry(name)
                bail.take(self.r.directory, name)
                self.assurer(name, progress, accept)
        except BaseException:
            bail.close()
            raise
        return bail

    def check(self, name: str) -> bool:
        """Reads the cached file again and compares its SHA-256."""

        return self.present(name) and file_sha256(self.path(name)) == self._entry(name).sha256

    def _download(self, e: Entry, progress: Progres | None) -> None:
        os.makedirs(self.directory(e.name), exist_ok=True)
        part = self._part(e.name)
        already = os.path.getsize(part) if os.path.exists(part) else 0
        self.release(max(e.size - already, 0), keep=(e.name,))
        free = shutil.disk_usage(self.r.directory).free
        if free < e.size - already + DISK_MARGIN:
            raise LibraryError(f"not enough disk space for {e.name}: {e.size / GB:.2f} GB needed, "
                                     f"{free / GB:.2f} GB free in {self.r.directory}", 507)
        errors: list = []
        offline = 0
        for source in e.sources:
            etiquette = self._label(source)
            try:
                if "magnet" in source:
                    self._magnet(e, source["magnet"], part, progress)
                else:
                    self._http(self._url(e, source), part, e.size, progress)
                self._check(e, part)
            except _SourceOffline as exc:
                offline += 1
                errors.append(f"{etiquette}: {exc}")
            except _SourceFailure as exc:
                errors.append(f"{etiquette}: {exc}")
            else:
                self._ranger(e, part, etiquette)
                return
        if offline == len(e.sources):
            raise LibraryError(f"offline: cannot reach any source of {e.name} (" + "; ".join(errors)
                                     + f"). Connect, or run pli lora get {e.name} later", 503)
        raise LibraryError(f"no source delivered {e.name}: " + "; ".join(errors), 502)

    @staticmethod
    def _label(source: dict) -> str:
        return f"hf:{source['hf']}" if "hf" in source else "url" if "url" in source else "magnet"

    def _url(self, e: Entry, source: dict) -> str:
        if "url" in source:
            return source["url"]
        return (f"{self.r.hf}/{source['hf']}/resolve/{urllib.parse.quote(source.get('revision', 'main'), safe='')}/"
                f"{urllib.parse.quote(e.file)}")

    def _check(self, e: Entry, part: str) -> None:
        """Size, then SHA-256: a file that fails is deleted and the next source is tried."""

        size = os.path.getsize(part)
        if size != e.size:
            os.unlink(part)
            raise _SourceFailure(f"size {size} instead of {e.size}")
        if file_sha256(part) != e.sha256:
            os.unlink(part)
            raise _SourceFailure("SHA-256 does not match the catalogue: file refused")

    def _ranger(self, e: Entry, part: str, source: str) -> None:
        os.replace(part, self.path(e.name))
        _write_json(os.path.join(self.directory(e.name), "meta.json"),
                     {"sha256": e.sha256, "size": e.size, "file": e.file_name, "source": source,
                      "date": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def _http(self, url: str, part: str, size: int, progress: Progres | None) -> None:
        """HTTPS download with resume (Range): the bytes already in ``part`` are kept."""

        if not _url_allowed(url):
            raise _SourceFailure("https address expected")
        last = ""
        end = time.monotonic() + self.r.delay_total_s              # one bound for the whole download, not only per read
        open_gate = urllib.request.build_opener(_RedirectionHttps()).open
        for trial in range(TENTATIVES):
            if time.monotonic() >= end:
                raise _SourceFailure(f"total time of {self.r.delay_total_s:g} s exceeded (the partial file is kept)")
            start = os.path.getsize(part) if os.path.exists(part) else 0
            if start > size:
                os.unlink(part)
                start = 0
            if start == size:
                return
            headers = {"User-Agent": "pli-lora/1"}
            if start:
                headers["Range"] = f"bytes={start}-"
            try:
                with open_gate(urllib.request.Request(url, headers=headers),
                            timeout=max(0.01, min(self.r.delay_s, end - time.monotonic()))) as rep:
                    if start and rep.status == 206:
                        if not (rep.headers.get("Content-Range") or "").startswith(f"bytes {start}-"):
                            raise _SourceFailure("the server answered another range")
                        mode = "ab"
                    elif rep.status == 200:
                        mode, start = "wb", 0                     # no resume: start again
                    else:
                        raise _SourceFailure(f"HTTP {rep.status}")
                    done = start
                    with open(part, mode) as f:
                        read = getattr(rep, "read1", rep.read)          # returns what one read brought: the clock is checked
                        while True:
                            if time.monotonic() >= end:
                                raise _SourceFailure(f"total time of {self.r.delay_total_s:g} s exceeded "
                                                   "(the partial file is kept)")
                            block = read(BLOC)
                            if not block:
                                break
                            done += len(block)
                            if done > size:
                                f.close()
                                os.unlink(part)
                                raise _SourceFailure("the server sent more than the expected size")
                            f.write(block)
                            if progress:
                                progress(done, size)
                if os.path.getsize(part) == size:
                    return
                last = "connection closed before the end"
            except urllib.error.HTTPError as exc:
                if exc.code == 416:                               # our start is beyond the file: start again
                    if os.path.exists(part):
                        os.unlink(part)
                    last = "HTTP 416"
                    continue
                if exc.code in (401, 403, 404, 410):
                    raise _SourceFailure(f"HTTP {exc.code}") from None
                last = f"HTTP {exc.code}"
            except (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException, OSError) as exc:
                if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
                    raise LibraryError("the disk is full", 507) from None
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                last = str(reason) or type(exc).__name__
                if isinstance(reason, (socket.gaierror, ConnectionRefusedError)) or getattr(reason, "errno", None) in (
                        errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
                    raise _SourceOffline(last) from None
            if trial + 1 < TENTATIVES:
                time.sleep(min(0.2 * 2 ** trial, max(0.0, end - time.monotonic())))
        raise _SourceFailure(f"{last} after {TENTATIVES} attempts")

    def find_aria2c(self) -> str:
        if self.r.aria2c:
            return self.r.aria2c if os.access(self.r.aria2c, os.X_OK) else ""
        return shutil.which("aria2c") or ""

    def _magnet(self, e: Entry, magnet: str, part: str, progress: Progres | None) -> None:
        """BitTorrent fallback with aria2c: the magnet lists a whole repository, so only the file's index is selected."""

        aria2c = self.find_aria2c()
        if not aria2c:
            raise _SourceOffline("aria2c not found: install it to use magnet links (brew install aria2)")
        work = tempfile.mkdtemp(prefix=".bt-", dir=self.directory(e.name))
        try:
            try:
                subprocess.run([aria2c, "--bt-metadata-only=true", "--bt-save-metadata=true", "--seed-time=0", "--dir",
                                work, magnet], capture_output=True, timeout=self.r.delay_magnet_s, check=True)
            except subprocess.TimeoutExpired:
                raise _SourceFailure(f"no torrent metadata after {self.r.delay_magnet_s:g} s (no peer?)") from None
            except (subprocess.CalledProcessError, OSError) as exc:
                raise _SourceFailure(f"aria2c failed to fetch the torrent metadata ({exc})") from None
            torrents = [f for f in os.listdir(work) if f.endswith(".torrent")]
            if not torrents:
                raise _SourceFailure("aria2c saved no torrent metadata")
            torrent = os.path.join(work, torrents[0])
            try:
                listing = torrent_files(torrent)
            except (OSError, ValueError, KeyError, IndexError, TypeError, RecursionError):
                raise _SourceFailure("unreadable torrent metadata") from None
            voulus = [x for x in listing if (x[1] == e.file or x[1].endswith("/" + e.file)) and x[2] == e.size]
            if not voulus:
                raise _SourceFailure(f"{e.file} ({e.size} bytes) is not in the torrent")
            index, torrent_path, _ = voulus[0]
            if torrent_path.startswith("/") or any(p in ("", ".", "..") for p in torrent_path.split("/")):
                raise _SourceFailure("the torrent names a path outside its folder: refused")
            data = os.path.join(work, "donnees")
            os.makedirs(data)
            waiting = max(600.0, e.size / (50 * 1024))                 # 50 KB/s at least
            try:
                subprocess.run([aria2c, f"--select-file={index}", "--seed-time=0", "--bt-stop-timeout=300",
                                "--file-allocation=none", "--check-integrity=true", "--auto-file-renaming=false",
                                "--allow-overwrite=true", "--dir", data, torrent],
                               capture_output=True, timeout=waiting, check=True)
            except subprocess.TimeoutExpired:
                raise _SourceFailure("the torrent download did not finish in time") from None
            except (subprocess.CalledProcessError, OSError) as exc:
                raise _SourceFailure(f"aria2c failed ({exc})") from None
            root = os.path.realpath(data)
            file = os.path.realpath(os.path.join(data, torrent_path))
            if not file.startswith(root + os.sep):
                raise _SourceFailure("the torrent names a path outside its folder: refused")
            if not os.path.isfile(file):
                raise _SourceFailure("aria2c delivered no file")
            if os.path.exists(part):
                os.unlink(part)
            shutil.move(file, part)
            if progress:
                progress(e.size, e.size)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    # ---- converted copy (video, native layout of h3.c)
    def native(self, name: str, convert: Callable[[str, str], None], suffix: str = "h3") -> str:
        """The converted file of a cached LoRA, made by ``convertir(source, sortie)`` the first time and kept with it."""

        target = self.native_path(name, suffix)
        if os.path.exists(target):
            self.toucher(name)
            return target
        source = self.assurer(name)
        with _Lock(self.r.directory, name):
            if not os.path.exists(target):
                tmp = target + ".tmp"
                try:
                    convert(source, tmp)
                    os.replace(tmp, target)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
        return target

    # ---- entry of the generation catalogues
    def for_catalog(self, name: str, bases: list) -> dict:
        e = self._entry(name)
        d: dict = {"path": self.path(name), "base": list(bases), "force": e.force, "library": name,
                   "size_bytes": e.size}
        if e.type == "video":
            d["native_path"] = self.native_path(name)           # the converted copy goes with the entry in the cache
        if e.defaults:
            d["defaults"] = dict(e.defaults)
        if e.trigger_words:
            d["trigger_words"] = list(e.trigger_words)
        if e.type == "video":
            d["mode"] = e.mode
        d.update({k: (list(v) if isinstance(v, list) else v) for k, v in e.extra.items()})
        return d


# ---------------------------------------------------------------- integration with the generation catalogues

def merge(catalog: dict, type_: str, environ=os.environ, settings: Settings | None = None) -> dict:
    """Adds the library LoRA of ``type_`` to a generation catalogue (before its validation), without touching the disk:
    the entries point at their place in the cache. A name already in the catalogue stays as it is, and an entry keeps
    only the models it fits that the catalogue has."""

    r = settings if settings is not None else read_settings(environ=environ)
    if not r.active:
        return catalog
    b = Library(r, tolerant=True)
    models = catalog.get("models") or {}
    loras = catalog.get("lora") or {}
    if not isinstance(loras, dict):
        return catalog                                    # the catalogue's own validation reports it
    for name, e in b.entries.items():
        if e.type != type_ or name in loras:
            continue
        bases = [x for x in e.base if x in models]
        if bases:
            loras[name] = b.for_catalog(name, bases)
    catalog["lora"] = loras
    return catalog


def ensure_request(loras: dict, names: list, environ=os.environ, settings: Settings | None = None,
                    progress: Progres | None = None) -> None:
    """For the LoRA a request names: downloads those that come from the library and are not in the cache.
    ``loras`` is the "lora" object of the catalogue. Raises ErreurBibliotheque."""

    voulus = [n for n in names if isinstance(loras.get(n), dict) and loras[n].get("library")]
    if not voulus:
        return
    b = Library(settings if settings is not None else read_settings(environ=environ), tolerant=True)
    for n in voulus:
        b.assurer(loras[n]["library"], progress)


# ---------------------------------------------------------------- `pli lora add`: an entry from the Hugging Face page

def borrow_request(loras: dict, names: list, environ=os.environ, settings: Settings | None = None,
                      progress: Progres | None = None) -> Bail:
    """``assurer_requete`` that returns the lease (``Bail``) on the library LoRA of the request: the caller holds it
    while the files serve. An empty lease when none comes from the library."""

    voulus = [n for n in names if isinstance(loras.get(n), dict) and loras[n].get("library")]
    if not voulus:
        return Bail()
    b = Library(settings if settings is not None else read_settings(environ=environ), tolerant=True)
    return b.borrow([loras[n]["library"] for n in voulus], progress)


def info_hf(depot: str, file: str, revision: str = "", settings: Settings | None = None) -> dict:
    """Size, SHA-256 (the ``lfs.sha256`` field), licence and tags of a file, from the API of its repository."""

    r = settings or Settings()
    if not RE_DEPOT.match(depot):
        raise LibraryError(f"{depot!r}: owner/repo expected", 400)
    url = (f"{r.hf}/api/models/{depot}" + (f"/revision/{urllib.parse.quote(revision, safe='')}" if revision else "")
           + "?blobs=true")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pli-lora/1"}), timeout=r.delay_s) as rep:  # https Hugging Face API URL; nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            d = json.load(rep)
    except urllib.error.HTTPError as exc:
        raise LibraryError(f"Hugging Face answered HTTP {exc.code} for {depot}", 404 if exc.code == 404 else 502) from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LibraryError(f"cannot read the page of {depot}: {getattr(exc, 'reason', exc)}", 503) from None
    fiche = next((s for s in d.get("siblings", []) if s.get("rfilename") == file), None)
    if fiche is None:
        names = ", ".join(sorted(s["rfilename"] for s in d.get("siblings", []) if s["rfilename"].endswith(".safetensors"))[:12])
        raise LibraryError(f"{depot} has no file {file!r} (safetensors files: {names or 'none'})", 404)
    tags = d.get("tags") or []
    license = (d.get("cardData") or {}).get("license") or next((t[8:] for t in tags if t.startswith("license:")), "")
    return {"sha256": (fiche.get("lfs") or {}).get("sha256"), "size": fiche.get("size"), "license": license or "",
            "revision": d.get("sha", ""), "tags": tags}


def add_to_user_catalog(r: Settings, name: str, raw: dict, replace: bool = False) -> str:
    """Checks an entry as a catalogue load does, then writes it into the user catalogue. Returns the file."""

    e = read_entry(name, raw, "new entry")
    path = r.catalog_user
    if not path:
        raise LibraryError("no HOME: cannot write the user catalogue", 503)
    content = _read_json(path, {"version": 1, "lora": {}})
    if not isinstance(content, dict) or not isinstance(content.get("lora"), dict):
        raise LibraryError(f"{path} is not a catalogue: fix or remove it first", 400)
    if name in content["lora"] and not replace:
        raise LibraryError(f"{name} is already in {path} (--replace to overwrite it)", 409)
    content["lora"][name] = e.raw()
    content["version"] = 1
    _write_json(path, content)
    return path
