"""PLI 5.8: the downloadable LoRA library (no network, no model): a local HTTP server, a fake aria2c, the child processes'
catalogues and the `pli lora` command."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pli import cli
from pli.gen import child_image, child_video, lora_library as L

from test_gen_video_file import wait, engines  # noqa: F401  (fixture)


# ---------------------------------------------------------------- a local server of repositories

class Depot:
    """Files by URL path, with Range, and the faults the tests ask for (cut after N bytes, range ignored, other bytes)."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.request_list: list[tuple[str, str]] = []
        self.cut_after: int | None = None        # the first answer closes the connection after this many bytes
        self.ignorer_range = False
        self.api: dict[str, dict] = {}
        self.redirections: dict[str, str] = {}      # path -> Location (answered 302)
        self.slowness = 0.0                          # seconds between the 5 pieces of a body (a trickling server)

        depot = self

        class Manager(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                depot.request_list.append((self.path, self.headers.get("Range") or ""))
                if self.path.startswith("/api/models/"):
                    d = depot.api.get(self.path.split("?")[0][len("/api/models/"):])
                    return self._json(d) if d else self.send_error(404)
                if self.path in depot.redirections:
                    self.send_response(302)
                    self.send_header("Location", depot.redirections[self.path])
                    self.send_header("Content-Length", "0")
                    return self.end_headers()
                body = depot.files.get(self.path)
                if body is None:
                    return self.send_error(404)
                start = 0
                m = re.match(r"bytes=(\d+)-", self.headers.get("Range") or "")
                if m and not depot.ignorer_range:
                    start = int(m.group(1))
                    if start >= len(body):
                        return self.send_error(416)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
                else:
                    self.send_response(200)
                chunk = body[start:]
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                if depot.cut_after is not None:
                    n, depot.cut_after = depot.cut_after, None
                    self.wfile.write(chunk[:n])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if depot.slowness:
                    pas = max(1, len(chunk) // 5)
                    for i in range(0, len(chunk), pas):
                        self.wfile.write(chunk[i:i + pas])
                        self.wfile.flush()
                        time.sleep(depot.slowness)
                    return
                self.wfile.write(chunk)

            def _json(self, d):
                body = json.dumps(d).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Manager)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def depot():
    d = Depot()
    yield d
    d.stop()


def nbytes(seed: str, n: int) -> bytes:
    output, i = b"", 0
    while len(output) < n:
        output += hashlib.sha256(f"{seed}{i}".encode()).digest()
        i += 1
    return output[:n]


def entry(depot: Depot, name: str, n: int = 300_000, depot_hf: str = "o/r", **plus) -> dict:
    body = nbytes(name, n)
    file = plus.pop("file", f"{name}.safetensors")
    depot.files[f"/{depot_hf}/resolve/rev1/{file}"] = body
    d = {"type": "video", "base": ["h3"], "file": file, "sha256": hashlib.sha256(body).hexdigest(), "size": n,
         "sources": [{"hf": depot_hf, "revision": "rev1"}], "license": "apache-2.0"}
    d.update(plus)
    return d


class Everyone:
    """A home directory, its settings, a catalogue of test entries and the library on top."""

    def __init__(self, tmp_path, depot: Depot, entries: dict, cache_gb: float = 1.0, **settings) -> None:
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.environ = {"HOME": str(self.home)}
        self.config = self.home / ".config" / "pli"
        self.config.mkdir(parents=True)
        self.catalog = self.config / "lora-catalogue.json"
        self.catalog.write_text(json.dumps({"version": 1, "lora": entries}))
        self.settings = {"hf": depot.url, "cache_go": cache_gb, "delai_s": 5, **settings}
        (self.config / "lora.json").write_text(json.dumps(self.settings))
        self.depot = depot

    def library(self) -> L.Library:
        return L.Library(L.read_settings(environ=self.environ))

    def write_catalog(self, entries: dict) -> None:
        self.catalog.write_text(json.dumps({"version": 1, "lora": entries}))


@pytest.fixture
def everyone(tmp_path, depot):
    def make(entries=None, **kw):
        return Everyone(tmp_path, depot, entries if entries is not None else {"a": entry(depot, "a")}, **kw)
    return make


# ---------------------------------------------------------------- download

def test_download_checked_then_cached(everyone, depot):
    m = everyone()
    b = m.library()
    assert b.text_state("a") == "absent"
    path = b.assurer("a")
    assert path == str(m.home / ".cache/pli/lora/a/a.safetensors") and os.path.getsize(path) == 300_000
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == b.entries["a"].sha256
    assert b.text_state("a") == "cached" and b.check("a")
    meta = json.load(open(m.home / ".cache/pli/lora/a/meta.json"))
    assert meta["sha256"] == b.entries["a"].sha256 and meta["source"] == "hf:o/r"
    n = len(depot.request_list)
    assert m.library().assurer("a") == path and len(depot.request_list) == n          # in the cache: no request
    assert not [f for f in os.listdir(os.path.dirname(path)) if f.endswith(".part")]


def test_resume_after_connection_cut(everyone, depot):
    m = everyone()
    depot.cut_after = 123_457
    path = m.library().assurer("a")
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == m.library().entries["a"].sha256
    gets = [r for r in depot.request_list if r[0].endswith("a.safetensors")]
    assert gets[0][1] == "" and gets[1][1] == "bytes=123457-"                       # the second one resumed


def test_resume_of_partial_file_left_by_a_stop(everyone, depot):
    m = everyone()
    b = m.library()
    os.makedirs(b.directory("a"))
    body = depot.files["/o/r/resolve/rev1/a.safetensors"]
    open(b._part("a"), "wb").write(body[:200_000])
    assert b.text_state("a") == "partial"
    b.assurer("a")
    assert depot.request_list[-1][1] == "bytes=200000-" and b.text_state("a") == "cached"


def test_server_without_range_restart_from_beginning(everyone, depot):
    m = everyone()
    b = m.library()
    os.makedirs(b.directory("a"))
    open(b._part("a"), "wb").write(b"x" * 1000)                                   # a bad start
    depot.ignorer_range = True
    path = b.assurer("a")
    assert b.check("a") and os.path.getsize(path) == 300_000


def test_wrong_fingerprint_refused_and_nothing_in_cache(everyone, depot):
    e = entry(depot, "a")
    depot.files["/o/r/resolve/rev1/a.safetensors"] = nbytes("autre", 300_000)    # same size, other bytes
    m = everyone({"a": e})
    b = m.library()
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("a")
    assert exc.value.code == 502 and "SHA-256" in exc.value.message
    assert b.text_state("a") == "absent" and not b.present("a")
    assert not os.path.exists(b.path("a")) and not os.path.exists(b._part("a"))


def test_wrong_size_refused(everyone, depot):
    e = entry(depot, "a")
    depot.files["/o/r/resolve/rev1/a.safetensors"] += b"plus"
    with pytest.raises(L.LibraryError) as exc:
        everyone({"a": e}).library().assurer("a")
    assert exc.value.code == 502 and "more than the expected size" in exc.value.message


def test_next_source_when_first_fails(everyone, depot):
    e = entry(depot, "a")
    e["sources"] = [{"hf": "inconnu/depot", "revision": "x"}, {"url": depot.url + "/o/r/resolve/rev1/a.safetensors"}]
    b = everyone({"a": e}).library()
    b.assurer("a")
    assert json.load(open(os.path.join(b.directory("a"), "meta.json")))["source"] == "url"


def test_offline_clear_error_and_cache_intact(everyone, depot):
    m = everyone()
    depot.stop()                                                               # nothing answers any more
    b = m.library()
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("a")
    assert exc.value.code == 503 and "offline" in exc.value.message and "pli lora get a" in exc.value.message
    assert not b.present("a")


def test_license_acceptance(everyone, depot):
    e = entry(depot, "a", acceptation=True, license="other", license_url="https://x.example/L", avis="Read it.")
    m = everyone({"a": e})
    b = m.library()
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("a")
    assert exc.value.code == 403 and "--accept-license" in exc.value.message and not depot.request_list
    b.assurer("a", accept=True)
    assert m.library().accepted("a")
    e["license_url"] = "https://x.example/L2"                                      # the licence changed: ask again
    m.write_catalog({"a": e})
    assert not m.library().accepted("a")


# ---------------------------------------------------------------- cache cap, eviction, pins

def fill(everyone, depot, names, n=400_000, cache_bytes=1_000_000):
    m = everyone({x: entry(depot, x, n) for x in names}, cache_go=cache_bytes / L.GB)
    return m, m.library()


def test_least_recently_used_eviction(everyone, depot):
    m, b = fill(everyone, depot, "abc")
    b.assurer("a")
    b.assurer("b")
    os.utime(os.path.join(b.directory("a"), ".utilise"), (1000, 1000))              # a: the oldest use
    os.utime(os.path.join(b.directory("b"), ".utilise"), (2000, 2000))
    b.assurer("c")                                                                # 3 x 400 kB do not fit in 1 MB
    assert [n for n in "abc" if b.present(n)] == ["b", "c"]
    assert not os.path.exists(b.directory("a"))


def test_recent_use_protects(everyone, depot):
    m, b = fill(everyone, depot, "abc")
    b.assurer("a")
    b.assurer("b")
    os.utime(os.path.join(b.directory("a"), ".utilise"), (1000, 1000))
    os.utime(os.path.join(b.directory("b"), ".utilise"), (2000, 2000))
    b.assurer("a")                                                                # a is used again: now the newest
    b.assurer("c")
    assert [n for n in "abc" if b.present(n)] == ["a", "c"]


def test_a_pinned_lora_is_never_evicted(everyone, depot):
    m, b = fill(everyone, depot, "abc")
    b.assurer("a")
    b.assurer("b")
    os.utime(os.path.join(b.directory("a"), ".utilise"), (1000, 1000))
    b.pin("a")
    assert m.library().pinned_list() == {"a"}
    b.assurer("c")
    assert [n for n in "abc" if b.present(n)] == ["a", "c"]                       # b went, though a is older
    assert b.gc(everything=True)[0] == ["c"] and b.present("a")
    b.pin("a", False)
    assert b.gc(everything=True)[0] == ["a"]


def test_cache_full_of_pins_507(everyone, depot):
    m, b = fill(everyone, depot, "abc")
    for n in "ab":
        b.assurer(n)
        b.pin(n)
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("c")
    assert exc.value.code == 507 and "pinned" in exc.value.message and b.present("a") and b.present("b")
    assert not b.present("c") and not os.path.exists(b._part("c"))


def test_a_lora_bigger_than_the_cap_507(everyone, depot):
    m = everyone({"a": entry(depot, "a", 400_000)}, cache_go=100_000 / L.GB)
    with pytest.raises(L.LibraryError) as exc:
        m.library().assurer("a")
    assert exc.value.code == 507 and "cap" in exc.value.message and not depot.request_list


def test_gc_simulation_limit_and_all(everyone, depot):
    m, b = fill(everyone, depot, "abc", n=300_000, cache_bytes=2_000_000)
    for i, n in enumerate("abc"):
        b.assurer(n)
        os.utime(os.path.join(b.directory(n), ".utilise"), (1000 + i, 1000 + i))
    assert b.gc(simuler=True)[0] == []                                            # under the cap: nothing
    names, rest = b.gc(limit_gb=400_000 / L.GB, simuler=True)
    assert names == ["a", "b"] and 300_000 <= rest < 400_000
    assert all(b.present(n) for n in "abc")                                       # a dry run removes nothing
    names, _ = b.gc(limit_gb=400_000 / L.GB)
    assert names == ["a", "b"] and [n for n in "abc" if b.present(n)] == ["c"]


def test_converted_copy_lives_and_dies_with_entry(everyone, depot):
    m, b = fill(everyone, depot, "ab")
    appels = []

    def convert(source, output):
        appels.append(source)
        open(output, "wb").write(b"natif" * 10)

    native = b.native("a", convert)
    assert native == b.native_path("a") and os.path.dirname(native) == b.directory("a") and open(native, "rb").read() == b"natif" * 10
    assert b.native("a", convert) == native and len(appels) == 1                    # made once
    assert b.nbytes("a") > 400_000 + 40                                           # counted in the cache
    b.gc(everything=True)
    assert not os.path.exists(native) and not os.path.exists(b.directory("a"))


def test_failed_conversion_leaves_nothing(everyone, depot):
    m, b = fill(everyone, depot, "a")

    def wrong(source, output):
        open(output, "wb").write(b"moitie")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        b.native("a", wrong)
    assert not os.path.exists(b.native_path("a")) and not os.path.exists(b.native_path("a") + ".tmp")


# ---------------------------------------------------------------- catalogues

def test_shipped_catalog_valid_and_without_age_rule():
    c = L.read_catalog_file(L.CATALOG_LIVRE)
    assert set(c) == {"angles-flux3klein", "h3-turbo-v4", "h3-turbo-4step", "h3-realism-people", "h3-image-2step"}
    for name, e in c.items():
        assert not L.RE_AGE.search(json.dumps(e.raw()) + name)
        assert e.license and e.size > 0 and len(e.sha256) == 64
        assert e.acceptation == (e.license != "apache-2.0")
    # the MiniMax licences exclude territories: refused until accepted
    assert c["h3-realism-people"].acceptation and "European Union" in c["h3-realism-people"].second_opinion


def test_user_catalog_adds_and_replaces(everyone, depot):
    m = everyone({"mienne": entry(depot, "mienne", base=["flux3klein"], type="image", trigger_words=["zz"])})
    b = m.library()
    assert {"mienne", "h3-turbo-v4"} <= set(b.entries) and b.entries["mienne"].trigger_words == ("zz",)
    m.write_catalog({"h3-turbo-v4": entry(depot, "h3-turbo-v4")})              # same name as a shipped one: the user wins
    assert m.library().entries["h3-turbo-v4"].origin == str(m.catalog)
    (m.config / "lora.json").write_text(json.dumps({**m.settings, "catalogs": [str(m.home / "autre.json")]}))
    (m.home / "autre.json").write_text(json.dumps({"version": 1, "lora": {"x": entry(depot, "x")}}))
    assert "x" in m.library().entries


@pytest.mark.parametrize("changement,message", [
    ({"sha256": "abc"}, "sha256"), ({"size": 0}, "taille"), ({"sources": []}, "sources"),
    ({"sources": [{"url": "http://exemple.org/x"}]}, "https"), ({"sources": [{"magnet": "http://x"}]}, "magnet"),
    ({"file": "../x"}, "relative path"), ({"type": "audio"}, "type"), ({"inconnue": 1}, "unknown key"),
    ({"defaults": {"couleur": 1}}, "defauts"), ({"mode": "volant"}, "mode"), ({"license": ""}, "licence"),
])
def test_invalid_input_refused(depot, changement, message):
    raw = {**entry(depot, "a"), **changement}
    with pytest.raises(ValueError, match=message):
        L.read_entry("a", raw, "t")


@pytest.mark.parametrize("name,plus", [
    ("age-slider", {}), ("beau", {"description": "makes the subject younger"}), ("beau", {"trigger_words": ["child"]}),
    ("loli-style", {}), ("beau", {"file": "teen_look.safetensors"}), ("beau", {"description": "a de-age effect"}),
])
def test_a_lora_that_changes_the_age_is_refused(depot, name, plus):
    with pytest.raises(ValueError, match="ACCEPTABLE_USE"):
        L.read_entry(name, {**entry(depot, "a"), **plus}, "t")


def test_broken_user_catalog_tolerated_by_children(everyone, depot, capsys):
    m = everyone()
    m.catalog.write_text("{pas du json")
    with pytest.raises(ValueError, match="invalid JSON"):
        m.library()                                                                # the command reports it
    b = L.Library(L.read_settings(environ=m.environ), tolerant=True)          # a child process starts anyway
    assert "h3-turbo-v4" in b.entries and "catalogue ignored" in capsys.readouterr().err


def test_invalid_settings_and_without_home(tmp_path):
    assert not L.read_settings(environ={}).active
    (tmp_path / ".config" / "pli").mkdir(parents=True)
    (tmp_path / ".config" / "pli" / "lora.json").write_text('{"cache_go": "beaucoup"}')
    with pytest.raises(ValueError, match="cache_go"):
        L.read_settings(environ={"HOME": str(tmp_path)})
    (tmp_path / ".config" / "pli" / "lora.json").write_text('{"vitesse": 3}')
    with pytest.raises(ValueError, match="keys among"):
        L.read_settings(environ={"HOME": str(tmp_path)})


# ---------------------------------------------------------------- BitTorrent through aria2c (a fake one)

def bencode(x):
    if isinstance(x, int):
        return b"i%de" % x
    if isinstance(x, bytes):
        return b"%d:%s" % (len(x), x)
    if isinstance(x, str):
        return bencode(x.encode())
    if isinstance(x, list):
        return b"l" + b"".join(bencode(v) for v in x) + b"e"
    return b"d" + b"".join(bencode(k) + bencode(x[k]) for k in sorted(x)) + b"e"


FAKE_ARIA2C = '''#!{python}
import json, os, sys
cfg = json.load(open({cfg!r}))
args = sys.argv[1:]
open({journal!r}, "a").write(json.dumps(args) + "\\n")
dossier = args[args.index("--dir") + 1]
if "--bt-metadata-only=true" in args:
    if cfg.get("sans_metadonnees"):
        sys.exit(1)
    open(os.path.join(dossier, "0123456789abcdef.torrent"), "wb").write(open(cfg["torrent"], "rb").read())
else:
    n = int([a for a in args if a.startswith("--select-file=")][0].split("=")[1])
    chemin, contenu = cfg["files"][n - 1]
    os.makedirs(os.path.dirname(os.path.join(dossier, chemin)), exist_ok=True)
    open(os.path.join(dossier, chemin), "wb").write(bytes.fromhex(contenu))
'''


def fake_aria2c(tmp_path, files: list, name="depot", **cfg):
    """A fake aria2c and its torrent: ``fichiers`` = [(path in the repository, bytes)], index 1 first."""

    torrent = tmp_path / "t.torrent"
    torrent.write_bytes(bencode({"info": {"name": name, "files": [{"length": len(c), "path": p.split("/")} for p, c in files]}}))
    log = tmp_path / "aria2c.log"
    config = tmp_path / "aria2c.json"
    config.write_text(json.dumps({"torrent": str(torrent), "files": [[f"{name}/{p}", c.hex()] for p, c in files], **cfg}))
    script = tmp_path / "aria2c"
    script.write_text(FAKE_ARIA2C.format(python=sys.executable, cfg=str(config), journal=str(log)))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script), log


MAGNET = "magnet:?xt=urn:btih:055a73c8fcc48539e9f7f619237e856c1a292bc9&tr=udp%3A%2F%2Ft.example%3A6969%2Fannounce"


def magnet_entry(depot, name="a", n=300_000):
    e = entry(depot, name, n)
    e["sources"] = [{"hf": "o/absent", "revision": "rev1"}, {"magnet": MAGNET}]          # Hugging Face fails, then the torrent
    return e


def test_bittorrent_fallback_picks_torrent_file(everyone, depot, tmp_path):
    e = magnet_entry(depot)
    body = depot.files["/o/r/resolve/rev1/a.safetensors"]
    aria2c, log = fake_aria2c(tmp_path, [("autre.bin", b"zz"), ("sous/a.safetensors", body), ("z.bin", b"y")])
    m = everyone({"a": e}, aria2c=aria2c)
    b = m.library()
    b.assurer("a")
    assert b.check("a") and json.load(open(os.path.join(b.directory("a"), "meta.json")))["source"] == "magnet"
    appels = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(appels) == 2 and MAGNET in appels[0] and "--bt-metadata-only=true" in appels[0]
    assert "--select-file=2" in appels[1] and "--seed-time=0" in appels[1]          # only the LoRA's index
    assert not [f for f in os.listdir(b.directory("a")) if f.startswith(".bt-")]       # work folder removed


def test_bittorrent_wrong_bytes_refused(everyone, depot, tmp_path):
    e = magnet_entry(depot)
    aria2c, _ = fake_aria2c(tmp_path, [("a.safetensors", nbytes("autre", 300_000))])
    b = everyone({"a": e}, aria2c=aria2c).library()
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("a")
    assert "SHA-256" in exc.value.message and not b.present("a") and not os.path.exists(b._part("a"))


def test_bittorrent_file_missing_from_torrent(everyone, depot, tmp_path):
    aria2c, _ = fake_aria2c(tmp_path, [("autre.bin", b"zz")])
    with pytest.raises(L.LibraryError) as exc:
        everyone({"a": magnet_entry(depot)}, aria2c=aria2c).library().assurer("a")
    assert "is not in the torrent" in exc.value.message


def test_bittorrent_without_aria2c_clear_message(everyone, depot, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    b = everyone({"a": magnet_entry(depot)}).library()
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("a")
    assert "brew install aria2" in exc.value.message and not b.present("a")


def test_bittorrent_metadata_introuvables(everyone, depot, tmp_path):
    aria2c, _ = fake_aria2c(tmp_path, [("a.safetensors", b"x")], sans_metadonnees=True)
    with pytest.raises(L.LibraryError) as exc:
        everyone({"a": magnet_entry(depot)}, aria2c=aria2c).library().assurer("a")
    assert "metadata" in exc.value.message


def test_http_first_fallback_not_launched(everyone, depot, tmp_path):
    e = entry(depot, "a")
    e["sources"].append({"magnet": MAGNET})
    aria2c, log = fake_aria2c(tmp_path, [("a.safetensors", b"x")])
    everyone({"a": e}, aria2c=aria2c).library().assurer("a")
    assert not log.exists()


def test_torrent_file_read(tmp_path):
    (tmp_path / "x.torrent").write_bytes(bencode({"info": {"name": "r", "files": [{"length": 5, "path": ["d", "f.bin"]}]}}))
    (tmp_path / "y.torrent").write_bytes(bencode({"info": {"name": "seul.bin", "length": 9}}))
    assert L.torrent_files(str(tmp_path / "x.torrent")) == [(1, "r/d/f.bin", 5)]
    assert L.torrent_files(str(tmp_path / "y.torrent")) == [(1, "seul.bin", 9)]


# ---------------------------------------------------------------- generation catalogues and child processes

def image_catalog():
    return {"default": "krea2", "models": {"krea2": {"class": "krea2", "path": "/m/k", "scheduler": "er_sde", "steps": 8,
                                                      "guidance": 1.0},
                                           "flux3klein": {"class": "flux3klein", "path": "/m/f", "steps": 16}},
            "lora": {"deja": {"path": "/x/deja.safetensors", "base": ["krea2"]}}}


def test_merge_in_image_catalog(everyone, depot):
    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein", "qwen21"], defaults={"passes": 12},
                             trigger_words=["<mva>"]),
               "deja": entry(depot, "deja", type="image", base=["krea2"]),
               "other": entry(depot, "autre", type="image", base=["qwen21"]),
               "film": entry(depot, "film")})
    cat = child_image.load_catalog(_write(m.home / "ci.json", image_catalog()), environ=m.environ)
    assert set(cat["lora"]) == {"deja", "img", "angles-flux3klein"}               # not the others: no such model, other type
    assert cat["lora"]["deja"] == {"path": "/x/deja.safetensors", "base": ["krea2"]}   # a configured name is untouched
    img = cat["lora"]["img"]
    assert img["base"] == ["flux3klein"] and img["path"].endswith("/.cache/pli/lora/img/img.safetensors")
    assert img["library"] == "img" and img["defaults"] == {"passes": 12} and img["trigger_words"] == ["<mva>"]
    plan = child_image.resolve({"prompt": "p", "model": "flux3klein", "lora": [{"name": "img"}]}, cat)
    assert plan.steps == 12 and plan.loras == [("img", 1.0)]


def test_no_changed_without_library(everyone, depot, tmp_path):
    m = everyone()
    ref = child_image.load_catalog(_write(tmp_path / "c.json", image_catalog()), environ={})
    assert set(ref["lora"]) == {"deja"}                                           # no HOME: the library is off
    (m.config / "lora.json").write_text(json.dumps({**m.settings, "active": False}))
    assert set(child_image.load_catalog(str(tmp_path / "c.json"), environ=m.environ)["lora"]) == {"deja"}


def _write(path, obj) -> str:
    path.write_text(json.dumps(obj))
    return str(path)


def test_image_request_downloads_lora_then_keeps_it(everyone, depot):
    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein"])})
    cat = child_image.load_catalog(_write(m.home / "ci.json", image_catalog()), environ=m.environ)
    plan = child_image.resolve({"prompt": "p", "model": "flux3klein", "lora": ["img"]}, cat)
    assert not os.path.exists(cat["lora"]["img"]["path"])
    child_image.ensure_library(cat, plan, m.environ)
    assert os.path.getsize(cat["lora"]["img"]["path"]) == 300_000
    n = len(depot.request_list)
    child_image.ensure_library(cat, plan, m.environ)                           # in the cache: no request
    assert len(depot.request_list) == n


def test_image_request_offline_clear_error(everyone, depot):
    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein"])})
    cat = child_image.load_catalog(_write(m.home / "ci.json", image_catalog()), environ=m.environ)
    depot.stop()
    plan = child_image.resolve({"prompt": "p", "model": "flux3klein", "lora": ["img"]}, cat)
    with pytest.raises(child_image.RequestError) as exc:
        child_image.ensure_library(cat, plan, m.environ)
    assert exc.value.code == 503 and exc.value.type == "lora" and "offline" in exc.value.message


def test_a_configured_lora_does_not_touch_the_library(everyone, depot):
    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein"])})
    cat = child_image.load_catalog(_write(m.home / "ci.json", image_catalog()), environ=m.environ)
    plan = child_image.resolve({"prompt": "p", "model": "krea2", "lora": ["deja"]}, cat)
    child_image.ensure_library(cat, plan, m.environ)
    assert not depot.request_list


def test_image_thread_loads_module_without_pli(everyone, depot):
    """The image child loads the library by its path (another Python environment): it must not need pli."""

    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein"])})
    import subprocess
    code = ("import importlib.util, sys, json\n"
            "spec = importlib.util.spec_from_file_location('_x', sys.argv[1]); mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['_x'] = mod; spec.loader.exec_module(mod)\n"
            "assert 'pli' not in sys.modules\n"
            "c = {'models': {'flux3klein': {}}, 'lora': {}}\n"
            "print(json.dumps(sorted(mod.merge(c, 'image', {'HOME': sys.argv[2]})['lora'])))\n")
    out = subprocess.run([sys.executable, "-I", "-c", code, L.__file__, str(m.home)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == ["angles-flux3klein", "img"]


def video_catalog(env, **plus):
    base = env / "MiniMax-H3"
    base.mkdir(exist_ok=True)
    c = {"default": "h3", "models": {"h3": {"path": str(base)}}, "lora": {}, "lora_native": {}, "fusion": {"margin_gb": 0},
         "cache_merges": str(env / "cache"), "merges_dir": str(env / "sauvegardes")}
    c.update(plus)
    return c


def test_video_downloads_then_converts_in_library_cache(everyone, depot, engines, tmp_path, monkeypatch):
    m = everyone({"lib": entry(depot, "lib", defaults={"passes": 6})})
    monkeypatch.setenv("HOME", m.environ["HOME"])                                   # the video child reads its own HOME
    cat = child_video.validate_catalog(L.merge(video_catalog(tmp_path), "video", m.environ))
    assert cat["lora"]["lib"]["mode"] == "en_memoire" and cat["lora_native"]["directory"] == ""
    word = engines(tmp_path, cat)
    t = word.create({"prompt": "x", "lora": [{"name": "lib", "force": 0.5}]})          # no lora_natif.dossier needed
    wait(lambda: t.status in ("completed", "failed"))
    assert t.status == "completed", (t.error, t.error_type)
    b = m.library()
    assert b.present("lib") and os.path.exists(b.native_path("lib"))
    assert t.merge["files"] == [b.native_path("lib")]
    argv = open(word._path(t.id, ".mp4"), encoding="utf-8").read()
    assert f"--lora {b.native_path('lib')}@0.5" in argv and "--steps 6" in argv
    u = word.create({"prompt": "y", "lora": [{"name": "lib"}]})
    wait(lambda: u.status == "completed")
    assert len([r for r in depot.request_list if r[0].endswith("lib.safetensors")]) == 1      # downloaded once


def test_video_offline_job_fails_with_reason(everyone, depot, engines, tmp_path, monkeypatch):
    m = everyone({"lib": entry(depot, "lib")})
    monkeypatch.setenv("HOME", m.environ["HOME"])
    cat = child_video.validate_catalog(L.merge(video_catalog(tmp_path), "video", m.environ))
    depot.stop()
    word = engines(tmp_path, cat)
    t = word.create({"prompt": "x", "lora": [{"name": "lib"}]})
    wait(lambda: t.status in ("completed", "failed"))
    v = word.view(t)
    assert t.status == "failed" and "offline" in v["error"] and v["error_type"] == "lora"


def test_video_configured_lora_keep_their_behavior(everyone, depot, engines, tmp_path, monkeypatch):
    m = everyone({"lib": entry(depot, "lib")})
    monkeypatch.setenv("HOME", m.environ["HOME"])
    f = tmp_path / "vieux.safetensors"
    f.write_bytes(b"lora" * 10)
    cat = video_catalog(tmp_path, lora={"vieux": {"path": str(f), "mode": "en_memoire"}}, lora_native={"directory": str(tmp_path / "natif")})
    cat = child_video.validate_catalog(L.merge(cat, "video", m.environ))
    word = engines(tmp_path, cat)
    t = word.create({"prompt": "x", "lora": [{"name": "vieux"}]})
    wait(lambda: t.status == "completed")
    assert not depot.request_list and os.listdir(tmp_path / "natif")                   # converted where it always was


# ---------------------------------------------------------------- `pli lora`

def lora(everyone, capsys, *argv, code=0):
    old = os.environ.get("HOME")
    os.environ["HOME"] = everyone.environ["HOME"]
    try:
        assert cli.main(["lora", *argv]) == code
    finally:
        os.environ["HOME"] = old
    output = capsys.readouterr()
    return output.out, output.err


def test_command_list_show_get_pin_gc(everyone, depot, capsys):
    m = everyone({"a": entry(depot, "a"), "b": entry(depot, "b", acceptation=True, license="other")}, cache_go=1.0)
    out, _ = lora(m, capsys, "list")
    assert re.search(r"^a\s+video\s+h3\s+\S+ \S+\s+absent", out, re.M) and "other (to accept)" in out
    assert json.loads(lora(m, capsys, "list", "--json")[0])["lora"][0]["name"] in ("a", "b", "angles-flux3klein")
    assert "sha256:" in lora(m, capsys, "show", "a")[0]
    out, _ = lora(m, capsys, "get", "a", "--verify")
    assert "downloaded, SHA-256 verified" in out
    assert "already cached" in lora(m, capsys, "get", "a")[0]
    _, err = lora(m, capsys, "get", "b", code=1)
    assert "--accept-license" in err and not depot.request_list[-1:] == [("/o/r/resolve/rev1/b.safetensors", "")]
    assert "downloaded" in lora(m, capsys, "get", "b", "--accept-license")[0]
    assert "pinned" in lora(m, capsys, "pin", "a")[0]
    out, _ = lora(m, capsys, "gc", "--all")
    assert "removed: b" in out and "removed: a" not in out and "1 pinned" in out
    assert "unpinned" in lora(m, capsys, "unpin", "a")[0]
    assert "would remove: a" in lora(m, capsys, "gc", "--all", "--dry-run")[0]
    _, err = lora(m, capsys, "show", "inconnue", code=1)
    assert "not in the library catalogue" in err


def test_get_command_offline_code_1(everyone, depot, capsys):
    m = everyone()
    depot.stop()
    _, err = lora(m, capsys, "get", "a", code=1)
    assert "offline" in err


def test_add_command_reads_hugging_face_page(everyone, depot, capsys):
    m = everyone({})
    body = nbytes("nouveau", 5000)
    depot.files["/neuf/depot/resolve/c0ffee/w/x.safetensors"] = body
    depot.api["neuf/depot/revision/c0ffee"] = depot.api["neuf/depot"] = {
        "sha": "c0ffee", "tags": ["lora", "license:other"], "cardData": {"license": "other"},
        "siblings": [{"rfilename": "w/x.safetensors", "size": 5000, "lfs": {"sha256": hashlib.sha256(body).hexdigest()}},
                     {"rfilename": "README.md", "size": 10}]}
    out, _ = lora(m, capsys, "add", "neuf", "--hf", "neuf/depot", "--file", "w/x.safetensors", "--type", "image",
                  "--base", "flux3klein,krea2", "--trigger", "mot")
    assert "added to" in out
    e = m.library().entries["neuf"]
    assert e.sha256 == hashlib.sha256(body).hexdigest() and e.size == 5000 and e.acceptation and e.license == "other"
    assert e.sources == ({"hf": "neuf/depot", "revision": "c0ffee"},) and e.base == ("flux3klein", "krea2")
    assert "downloaded" in lora(m, capsys, "get", "neuf", "--accept-license")[0]
    args = ["--hf", "neuf/depot", "--type", "image", "--base", "krea2"]
    assert "already in" in lora(m, capsys, "add", "neuf", "--file", "w/x.safetensors", *args, code=1)[1]
    err = lora(m, capsys, "add", "autre", "--file", "absent.safetensors", *args, code=1)[1]
    assert "no file" in err and "w/x.safetensors" in err
    err = lora(m, capsys, "add", "autre", "--file", "README.md", *args, code=1)[1]
    assert "no SHA-256" in err


def test_add_command_without_network_and_age_rule(everyone, depot, capsys):
    m = everyone({})
    sha = "a" * 64
    base = ["--hf", "o/r", "--file", "f.safetensors", "--type", "video", "--base", "h3"]
    lora(m, capsys, "add", "libre", *base, "--sha256", sha, "--size", "10", "--license", "apache-2.0", "--magnet", MAGNET)
    e = m.library().entries["free"]
    assert not e.acceptation and e.sources[1] == {"magnet": MAGNET} and not depot.request_list
    err = lora(m, capsys, "add", "age-slider", *base, "--sha256", sha, "--size", "10", "--license", "mit", code=1)[1]
    assert "ACCEPTABLE_USE" in err and "age-slider" not in m.library().entries
    err = lora(m, capsys, "add", "autre", *base, "--sha256", sha, code=1)[1]
    assert "go together" in err
    err = lora(m, capsys, "add", "autre", *base, "--sha256", "xyz", "--size", "10", "--license", "mit", code=1)[1]
    assert "sha256" in err


@pytest.mark.parametrize("text", ["de-aging", "deaging", "de aging", "de_age", "rajeunir", "mineur", "Ch\u200bild",
                                   "\uff43\uff48\uff49\uff4c\uff44", "Young Girl"])
def test_age_rule_insensitive_to_input_tricks(depot, text):
    with pytest.raises(ValueError, match="ACCEPTABLE_USE"):
        L.read_entry("beau", {**entry(depot, "a"), "description": text}, "t")


def test_bittorrent_path_outside_folder_refused(everyone, depot, tmp_path):
    victim = tmp_path / "victime"
    victim.mkdir()
    file = victim / "a.safetensors"
    file.write_bytes(b"ma-donnee")
    aria2c, _ = fake_aria2c(tmp_path, [("a.safetensors", nbytes("autre", 300_000))], name=str(victim))
    with pytest.raises(L.LibraryError) as exc:
        everyone({"a": magnet_entry(depot)}, aria2c=aria2c).library().assurer("a")
    assert "outside" in exc.value.message
    assert file.read_bytes() == b"ma-donnee"


def test_malformed_torrent_refused_without_looping(tmp_path):
    path = tmp_path / "x.torrent"
    path.write_bytes(b"l-3:")
    with pytest.raises(ValueError):
        L.torrent_files(str(path))


# ---------------------------------------------------------------- lease while a LoRA serves (no eviction under use)

def test_a_lease_protects_lora_from_eviction(everyone, depot):
    m, b = fill(everyone, depot, "abc")
    b.assurer("a")
    b.assurer("b")
    os.utime(os.path.join(b.directory("a"), ".utilise"), (1000, 1000))              # a: the oldest, the first to go
    os.utime(os.path.join(b.directory("b"), ".utilise"), (2000, 2000))
    with b.borrow(["a"]) as bail:
        assert bail.names == ["a"]
        assert b.gc(simuler=True, everything=True)[0] == ["b"]                           # a is skipped, even by a dry run
        b.assurer("c")                                                             # 3 x 400 kB do not fit: b goes, not a
        assert b.present("a") and b.present("c") and not os.path.exists(b.directory("b"))
        assert b.gc(everything=True)[0] == ["c"] and b.present("a")
    assert b.gc(everything=True)[0] == ["a"] and not os.path.exists(b.directory("a"))      # released: evictable again


def test_a_lease_from_another_process_also_protects(everyone, depot):
    m, b = fill(everyone, depot, "ab")
    b.assurer("a")
    code = ("import fcntl, os, sys\n"
            "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_SH)\n"
            "print('pris', flush=True); sys.stdin.read()\n")
    import subprocess
    p = subprocess.Popen([sys.executable, "-I", "-c", code, os.path.join(b.r.directory, ".bail-a")],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "pris"
        assert b.gc(everything=True)[0] == [] and b.present("a")
    finally:
        p.stdin.close()
        p.wait(10)
    assert b.gc(everything=True)[0] == ["a"]


def test_borrow_fails_cleanly_and_gives_back_leases(everyone, depot):
    m, b = fill(everyone, depot, "ab")
    depot.stop()
    with pytest.raises(L.LibraryError):
        b.borrow(["a", "b"])
    os.makedirs(b.directory("a"), exist_ok=True)
    open(os.path.join(b.directory("a"), "x"), "wb").write(b"x")
    assert b.gc(everything=True)[0] == ["a"]                                             # no lease left behind


def test_image_lora_not_evicted_during_generation(everyone, depot, monkeypatch):
    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein"])})
    monkeypatch.setenv("HOME", m.environ["HOME"])
    cat = child_image.load_catalog(_write(m.home / "ci.json", image_catalog()), environ=m.environ)
    vus: dict = {}

    class Engine(child_image.SimEngine):
        def _produce(self, plan):
            vus["pendant"] = m.library().gc(everything=True, simuler=True)[0]
            return super()._produce(plan)

    server = child_image.make_server(0, Engine(cat, ""), cat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        r = _poster(server, "/v1/images/generations", {"prompt": "p", "model": "flux3klein", "lora": ["img"]})
        assert r[0] == 200
        assert vus["pendant"] == []                                               # held during the generation
        assert m.library().gc(everything=True, simuler=True)[0] == ["img"]                # and released after it
    finally:
        server.shutdown()
        server.server_close()


def test_video_lora_not_evicted_during_job(everyone, depot, engines, tmp_path, monkeypatch):
    m = everyone({"lib": entry(depot, "lib")})
    monkeypatch.setenv("HOME", m.environ["HOME"])
    cat = child_video.validate_catalog(L.merge(video_catalog(tmp_path), "video", m.environ))
    word = engines(tmp_path, cat)
    vus: list = []
    follow = child_video.Engine._follow

    def espion(self, t, *a, **k):
        vus.append(m.library().gc(everything=True, simuler=True)[0])
        return follow(self, t, *a, **k)

    monkeypatch.setattr(child_video.Engine, "_follow", espion)
    t = word.create({"prompt": "x", "lora": [{"name": "lib"}]})
    wait(lambda: t.status in ("completed", "failed"))
    assert t.status == "completed", (t.error, t.error_type)
    assert vus and all(v == [] for v in vus)                                       # conversion and rendering
    assert t.bail is None and m.library().gc(everything=True, simuler=True)[0] == ["lib"]


# ---------------------------------------------------------------- the image server keeps serving during a download

def _poster(server, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as rep:
            return rep.status, json.loads(rep.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _read(server, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}", timeout=10) as rep:
        return rep.status, json.loads(rep.read())


def test_image_a_download_does_not_block_other_routes(everyone, depot, monkeypatch):
    m = everyone({"img": entry(depot, "img", type="image", base=["flux3klein"])})
    cat = child_image.load_catalog(_write(m.home / "ci.json", image_catalog()), environ=m.environ)
    monkeypatch.setenv("HOME", m.environ["HOME"])
    bib = child_image.library().Library
    commence, freed, true = threading.Event(), threading.Event(), bib._download

    def slow(self, e, progress):
        commence.set()
        assert freed.wait(30)
        return true(self, e, progress)

    monkeypatch.setattr(bib, "_download", slow)
    server = child_image.make_server(0, child_image.SimEngine(cat, ""), cat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    response: list = []
    worker = threading.Thread(target=lambda: response.append(
        _poster(server, "/v1/images/generations", {"prompt": "p", "model": "flux3klein", "lora": ["img"]})))
    try:
        worker.start()
        assert commence.wait(10)                                                   # the download is under way, blocked
        assert _read(server, "/sante") == (200, {"ok": True})
        assert _read(server, "/etat")[0] == 200
        assert _poster(server, "/v1/images/generations", {"prompt": "p", "model": "krea2", "lora": ["deja"]})[0] == 200
        assert _poster(server, "/annuler", {})[0] == 200
        assert worker.is_alive() and not response                                      # the request is still waiting
    finally:
        freed.set()
        worker.join(30)
        server.shutdown()
        server.server_close()
    assert response and response[0][0] == 200 and m.library().present("img")


# ---------------------------------------------------------------- download: total bound, redirections

def test_download_bounded_in_total_duration(everyone, depot):
    m = everyone(delai_s=5, delai_total_s=1.0)
    depot.slowness = 0.5                                                           # 5 pieces, 2.5 s in all, each read fast
    b = m.library()
    start = time.monotonic()
    with pytest.raises(L.LibraryError) as exc:
        b.assurer("a")
    assert time.monotonic() - start < 2.4 and exc.value.code == 502 and "total time" in exc.value.message
    assert os.path.getsize(b._part("a")) > 0                                      # kept: the next try resumes


def test_total_timeout_in_settings(everyone):
    m = everyone(delai_total_s=90)
    assert m.library().r.delay_total_s == 90.0 and L.read_settings(environ={"HOME": "/nonexistent"}).delay_total_s == 21600.0
    (m.config / "lora.json").write_text(json.dumps({"delai_total_s": 0}))
    with pytest.raises(ValueError):
        L.read_settings(environ=m.environ)


def test_redirect_to_http_refused(everyone, depot):
    m = everyone()
    depot.redirections["/o/r/resolve/rev1/a.safetensors"] = "http://exemple.invalid/a.safetensors"
    with pytest.raises(L.LibraryError) as exc:
        m.library().assurer("a")
    assert exc.value.code == 502 and "non-https" in exc.value.message and not m.library().present("a")


def test_https_to_http_redirect_refused_and_local_followed():
    import urllib.request as ur
    h = L._RedirectionHttps()
    with pytest.raises(L._SourceFailure):
        h.redirect_request(ur.Request("https://exemple.org/a"), None, 302, "", {}, "http://127.0.0.1/b")
    with pytest.raises(L._SourceFailure):
        h.redirect_request(ur.Request("https://exemple.org/a"), None, 302, "", {}, "http://exemple.org/b")
    with pytest.raises(L._SourceFailure):
        h.redirect_request(ur.Request("http://127.0.0.1/a"), None, 302, "", {}, "ftp://exemple.org/b")
    assert h.redirect_request(ur.Request("https://exemple.org/a"), None, 302, "", {}, "https://exemple.org/c").full_url == "https://exemple.org/c"
    assert h.redirect_request(ur.Request("http://127.0.0.1/a"), None, 302, "", {}, "http://127.0.0.1/b").full_url == "http://127.0.0.1/b"


def test_local_redirect_followed_and_file_verified(everyone, depot):
    m = everyone()
    body = depot.files["/o/r/resolve/rev1/a.safetensors"]
    depot.files["/ailleurs/a.safetensors"] = body
    depot.redirections["/o/r/resolve/rev1/a.safetensors"] = depot.url + "/ailleurs/a.safetensors"
    assert m.library().check("a") is False
    m.library().assurer("a")
    assert m.library().check("a")


# ---------------------------------------------------------------- without an explicit request, nothing changes

@pytest.fixture
def without_network(monkeypatch):
    """Any network access outside the loopback, any download, any aria2c: the test fails."""

    import socket

    def forbidden(*a, **k):
        raise AssertionError("network access")

    true_connect, true_info = socket.socket.connect, socket.getaddrinfo

    def connect(self, address):
        if not str(address[0]).startswith("127.") and address[0] != "::1":
            forbidden()
        return true_connect(self, address)

    def info(host, *a, **k):
        if host not in ("127.0.0.1", "localhost", "::1", None):
            forbidden()
        return true_info(host, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", info)
    for mod in (L, child_image.library()):
        for name in ("_download", "_http", "_magnet", "find_aria2c"):
            monkeypatch.setattr(mod.Library, name, forbidden)


def _tree(root):
    return sorted((os.path.relpath(os.path.join(d, f), root), os.path.getsize(os.path.join(d, f)))
                  for d, _, fs in os.walk(root) for f in fs)


def test_without_explicit_request_image_generations_do_not_changed(tmp_path, without_network):
    home = tmp_path / "home"
    cache = home / ".cache" / "pli" / "lora" / "angles-flux3klein"
    cache.mkdir(parents=True)
    (cache / "angles-flux3klein.safetensors").write_bytes(b"faux")                # a fake cache, no settings file at all
    env = {"HOME": str(home)}
    before = _tree(home)
    ref = child_image.load_catalog(_write(tmp_path / "c.json", image_catalog()), environ={})
    cat = child_image.load_catalog(str(tmp_path / "c.json"), environ=env)
    assert not (home / ".config" / "pli" / "lora.json").exists() and L.read_settings(environ=env).active
    assert "angles-flux3klein" in cat["lora"]                                      # available on request...
    assert {n: v for n, v in cat["lora"].items() if "library" not in v} == ref["lora"]       # ...nothing else moved
    assert {k: v for k, v in cat.items() if k != "lora"} == {k: v for k, v in ref.items() if k != "lora"}
    for request in ({"prompt": "p", "model": "krea2", "seed": 3}, {"prompt": "p", "model": "krea2", "seed": 3, "lora": ["deja"]}):
        plans = [child_image.resolve(request, c) for c in (ref, cat)]
        assert plans[0] == plans[1] and plans[0].key == plans[1].key
        sorties = []
        for c, p in ((ref, plans[0]), (cat, plans[1])):
            engine = child_image.SimEngine(c, "")
            png, infos = engine.generate(p)
            assert child_image.ensure_library(c, p, env).names == []            # no lease, no download
            sorties.append((png, engine.key, infos["steps"], infos["scheduler"]))
        assert sorties[0] == sorties[1]
    server = child_image.make_server(0, child_image.SimEngine(cat, ""), cat)    # starting the server: no network either
    server.server_close()
    assert _tree(home) == before                                                   # nothing written, nothing downloaded


def test_without_explicit_request_video_jobs_do_not_changed(tmp_path, engines, monkeypatch, without_network):
    home = tmp_path / "home"
    cache = home / ".cache" / "pli" / "lora" / "lib"
    cache.mkdir(parents=True)
    (cache / "lib.safetensors").write_bytes(b"faux")
    monkeypatch.setenv("HOME", str(home))
    f = tmp_path / "vieux.safetensors"
    f.write_bytes(b"lora" * 10)
    argvs = []
    for name, environ in (("ref", {}), ("bib", {"HOME": str(home)})):
        env = tmp_path / name
        env.mkdir()
        cat = video_catalog(env, lora={"vieux": {"path": str(f), "mode": "en_memoire"}},
                              lora_native={"directory": str(env / "natif")})
        cat = child_video.validate_catalog(L.merge(cat, "video", environ))
        assert ("angles-flux3klein" in cat["lora"]) is False or name == "bib"
        word = engines(env, cat)
        for params in ({"prompt": "x"}, {"prompt": "x", "lora": [{"name": "vieux"}]}):
            t = word.create(params)
            wait(lambda: t.status in ("completed", "failed"))
            assert t.status == "completed", (t.error, t.error_type)
            assert t.bail is None and "files" not in (t.merge or {}) or t.merge["files"]
            argvs.append((name, open(word._path(t.id, ".mp4"), encoding="utf-8").read().replace(str(env), "ENV").replace(t.id, "ID")))
    assert [a for n, a in argvs if n == "ref"] == [a for n, a in argvs if n == "bib"]
