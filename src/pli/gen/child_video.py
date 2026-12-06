"""Video generation child process: a job queue, one at a time, each launched as an h3 subprocess (MiniMax H3).

    python -m pli.gen.child_video --port N --catalogue catalogue-video.json --sorties DOSSIER [--simuler]
    python -m pli.gen.child_video --port N --h3 CHEMIN --modele DOSSIER --sorties DOSSIER [--simuler]
    common option: --ssd-streaming yes|no (replaces "ssd_streaming" from the catalog)
    PLI 5.8.1: disk reads on / off, strongest first: the request field « lecture_disque » (true = h3 --ssd-streaming, false =
    resident), then the « lecture_disque.video » key of the generation config (the supervisor writes it into the body as
    « lecture_disque_config »), then --ssd-streaming, then the catalog. A resident job that does not fit in the available
    memory is refused 503 « memoire » (never switched to the disk silently).

Routes (OpenAI-style video format):
    GET    /sante                  -> {"ok": true, "occupe": bool}  (occupe: a job is queued or in progress)
    POST   /v1/videos              -> 202 {"id", "status": "queued", ...}
           JSON: prompt (required), seconds or frames (not both), size "512x512", model (catalog name),
           lora [{"nom": ..., "force": ...}] (one video LoRA at a time), and PLI fields steps, seed, reuse,
           layers, first_frame, last_frame (base64, optional, "data:...;base64," prefix allowed)
    GET    /v1/videos/{id}         -> the job state (see Travail.vue)
    GET    /v1/videos/{id}/content -> the MP4 (409 until the job is finished)
    DELETE /v1/videos/{id}         -> queued or in-progress job: cancelled (200, status "cancelled");
                                      finished job: deleted with its files (200 {"deleted": true})
    POST   /annuler                -> cancels the current job (200 {"annulee": bool}), like other child processes

States ("status"): queued, in_progress, completed, failed, cancelled. "etape" specifies: waiting (queued),
fusion (LoRA fusion, counted in job time), render (h3), null once finished. "attente" gives the reason
for a queued job that does not start: queue (another video is running), general, image_ou_voix, memoire_voix. "position": rank
in the queue (1 = next). "pauses", "en_pause", "secondes_pause": preemption by the general model.

Progress: h3_cli.c:110-125 (cli_progress) writes to stderr "\r<phase 25 car.> <done>/<total>" on each change,
with a newline at the end of the phase. "progress" (0 to 1) follows only the "denoise" phase (done/total of steps);
"phase" gives the last phase read with its done/total ({"nom": "fusion"} during fusion).

Streaming mode (default): h3 receives --ssd-streaming (main.c:270 and 357 of h3.c) and keeps two DiT blocks in memory
(measurement from 14/11/2026, 512x512: 10.5 to 10.9 GB vs 39 to 43 GB without). Memory requirement per model: "memoire_go"
(streaming, default 12) or "memoire_go_resident" (no streaming, default 43), checked at creation if no video is
running and at job start (503 "memoire" / job failed). In streaming, the video is accepted alongside the
loaded general model; without streaming it is refused with 503 "general_charge" when the request carries the header
X-PLI-General: charge (set by routes.py).

Queue and preemption: one job at a time. A job does not start as long as PLI_GEN_DRAPEAU (general model at
work) or PLI_GEN_DRAPEAU_AUTRES (an image or a voice in progress, set by the supervisor) exists. During a job,
h3 (or fusion) has no callback: its group receives SIGSTOP as soon as PLI_GEN_DRAPEAU appears and SIGCONT as soon as it
disappears. Cancellation and stop first resume the process (SIGCONT) then terminate it (SIGTERM, then SIGKILL).

Room for the voice assistant during a video (14/11/2026, video_* keys of PLI_GEN_CONFIG; the supervisor sets these variables, nothing without them):
PLI_GEN_DRAPEAU_VOIX : h3 is also paused while a voice or transcription is in progress (as with the general model).
PLI_GEN_DRAPEAU_VIDEO : set while a job is running (the supervisor then reduces the general model's parallelism).
PLI_GEN_VOIX_OCTETS (audio family need + reserve) and PLI_GEN_VOIX_RESERVE_OCTETS : a job only starts if the
available memory covers its need + PLI_GEN_VOIX_OCTETS, or its need + PLI_GEN_VOIX_RESERVE_OCTETS if PLI_GEN_DRAPEAU_AUDIO
exists (voice loaded); otherwise it stays queued, wait « memoire_voix », and writes what is missing to PLI_GEN_BESOIN (the
supervisor then makes the general model release memory). Beyond PLI_GEN_ATTENTE_MEMOIRE_S (default 1800): failed "memoire".

LoRA (catalog "lora"): a LoRA is merged into the transformer by fusion_lora_h3.py (complete model folder,
transformer rewritten, the rest as links). Already merged for (base model, LoRA file, force): resumed as
is, whether saved ("fusions", "dossier_fusions") or in cache ("cache_fusions"), recognized by its
fusion_lora_h3.json. Otherwise: "sauvegardee" mode -> merge written to "dossier_fusions" and kept; mode
"a_la_demande" -> merge written to "cache_fusions", capped at "cache_go" (eviction of least recently used;
a saved merge is never in the cache, so never evicted). Disk space checked by os.statvfs before the
merge: 507 "disque" at creation, job failed at start if it ran out in the meantime.

LoRA in memory (PLI 5.6.5, 17/11/2026): mode "en_memoire" -> no merge on disk; the LoRA is converted once to the
native layout of h3.c (tools/pli-lora-natif, files in "lora_natif.dossier", named after the source size and date)
and passed to h3 by --lora FILE@FORCE (h3.c with tools/h3c-lora.patch): h3 adds force * B @ A to each block's BF16
weights as it loads them. Several LoRA at once (up to LORA_MAX) only in this mode; the defaults (steps, size,
seconds) come from the first LoRA of the list that has them. Memory: + converted file size + the F32 delta buffer.
Catalog: "lora_natif": {"python": ..., "script": ..., "dossier": ...} (default python and script: those of
"fusion", script pli-lora-natif or lora_natif_h3.py next to the fusion script).

Catalogue (JSON) : voir docs/gen/catalogue-video.exemple.json.
  {"h3": CHEMIN, "defaut": "h3", "ssd_streaming": true,
   "modeles": {"h3": {"chemin": DOSSIER, "memoire_go": 12, "memoire_go_resident": 43}},
   "lora": {"turbo": {"chemin": FICHIER, "force": 1.0, "mode": "sauvegardee|a_la_demande",
                           "base": ["h3"], "taille_go": 33, "steps": null}},
   "fusions": [DOSSIER, ...], "dossier_fusions": DOSSIER, "cache_fusions": DOSSIER, "cache_go": 150,
   "fusion": {"python": CHEMIN, "script": CHEMIN, "taille_go": 62, "marge_go": 4}}

Jobs are written to the outputs folder (<id>.json, <id>.mp4) and re-read at startup; a job in the queue or
running at the time of a stop is re-read as "failed" (interrupted). SIGTERM stops h3 then the child process.
--simuler mode: fake h3 and fake merge (Python scripts that sleep, write their progress and a small file).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import shutil
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from pli.gen.activity import Activity
from pli import compat_keys

MAX_FLAG_WAIT_S = 6 * 3600.0     # a flag never removed does not block the queue forever
PAS_FLAG_S = 0.05
MEMORY_STEP_S = 0.5                    # memory measurement (vm_stat) while waiting for "memoire_voix"


from pli.server.fairness import Fairness                    # noqa: E402  (shared with the text scheduler)


def _erase(path: str) -> None:
    if path:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _set(path: str, oui: bool) -> None:
    if not path:
        return
    if oui:
        open(path, "w").close()
    else:
        _erase(path)


BODY_LIMIT = 256 * 1024**2           # first and last images in base64
RE_ID = re.compile(r"^video_[0-9a-f]{16}$")
RE_REQ = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def short_path(path: str | None) -> str | None:
    """Short name of a model: a folder of the machine by its last name only."""

    return os.path.basename(path.rstrip("/")) if path else None
RE_SIZE = re.compile(r"^(\d{2,5})x(\d{2,5})$")
RE_PROGRES = re.compile(r"^(?P<phase>.+?)\s+(?P<fait>\d+)/(?P<total>\d+)\s*$")
MODEL = "minimax-h3"
GB = 1024**3
STREAMING_MEMORY_GB = 12.0            # 10.5 to 10.9 GB measured (14/11/2026) + margin
RESIDENT_MEMORY_GB = 43.0             # 39 to 43 GB measured without streaming
MERGE_SIZE_GB = 62.0                # 33 to 62 GB per merge (14/11/2026)
DISK_MARGIN_GB = 4.0                  # fusion_lora_h3.py itself requires 2 GiB of margin (main, "insufficient space")
CACHE_GB = 150.0
MODES_LORA = ("sauvegardee", "a_la_demande", "en_memoire")
LORA_MAX = 4                           # LoRA in memory per video (h3.c accepts 8)
DELTA_LORA_GB = 0.6                    # F32 delta buffer of h3: FFN*2*HIDDEN floats (h3_dit.c, lora_load_all)
NATIVE_FACTOR = 1.5                    # converted size / source size before conversion (turbo: 1.36, qkv 3r)
META_MERGE = "fusion_lora_h3.json"    # written by fusion_lora_h3.py at the end of a successful merge
MARQUE_USE = ".pli_usage"            # date of last use of a cache merge (LRU eviction)
FINIS = ("completed", "failed", "cancelled")

FAKE_H3 = r'''
import sys, time, os
a = sys.argv[1:]
sortie = a[a.index("-o") + 1]
duree = float(os.environ.get("FAUX_H3_PAS_S", "0"))
sys.stderr.write("h3: simulation\n")
for phase, n in (("text encoder", 2), ("denoise", 4), ("FFmpeg", 2)):
    for i in range(0, n + 1):
        sys.stderr.write("\r%-25s %4d/%-4d" % (phase, i, n)); sys.stderr.flush()
        time.sleep(duree)
    sys.stderr.write("\n")
if os.environ.get("FAUX_H3_ECHEC"):
    sys.stderr.write("h3: echec simule\n"); sys.exit(2)
with open(sortie, "wb") as f:
    f.write(b"MP4-SIMULE " + " ".join(a).encode())
'''

# same interface as fusion_lora_h3.py: MODELE SORTIE --lora FICHIER@FORCE, fusion_lora_h3.json written at the end
FAKE_MERGE = r'''
import json, os, sys, time
a = sys.argv[1:]
modele, sortie = a[0], a[1]
fichier, _, force = a[a.index("--lora") + 1].rpartition("@")
os.makedirs(sortie, exist_ok=True)
n = int(os.environ.get("FAUSSE_FUSION_PAS", "4"))
for i in range(n):
    print("  shard %d fait" % i, flush=True)
    time.sleep(float(os.environ.get("FAUSSE_FUSION_PAS_S", "0")))
if os.environ.get("FAUSSE_FUSION_ECHEC"):
    print("REFUS : echec simule", file=sys.stderr); sys.exit(2)
with open(os.path.join(sortie, "transformer.bin"), "wb") as f:
    f.write(b"0" * int(os.environ.get("FAUSSE_FUSION_OCTETS", "1024")))
json.dump({"modele": os.path.abspath(modele), "transformer": "FL2VA/transformer", "qkv": ["comfy"],
           "loras": [{"fichier": os.path.abspath(fichier), "force": float(force)}]},
          open(os.path.join(sortie, "fusion_lora_h3.json"), "w"), indent=1)
'''


# same interface as lora_natif_h3.py: MODELE LORA SORTIE
FAKE_NATIVE = r'''
import os, sys
modele, lora, sortie = sys.argv[1:4]
if os.environ.get("FAUX_NATIF_ECHEC"):
    print("REFUS : echec simule", file=sys.stderr); sys.exit(2)
with open(sortie, "wb") as f:
    f.write(b"0" * int(os.environ.get("FAUX_NATIF_OCTETS", "1024")))
'''


class RequestError(Exception):
    def __init__(self, code: int, message: str, type_: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.code, self.message, self.type = code, message, type_


def h3_launch(h3: str) -> dict:
    """cwd and environment for h3 (tests from 13/11/2026): h3.c opens h3_shaders.metal by a path relative to the current
    directory (h3.c:706 and following), and looks for ffmpeg via PATH (H3_FFMPEG replaces it, h3_ffmpeg.c:18); a service
    started by launchd or ssh does not have /opt/homebrew/bin in its PATH."""

    options: dict = {}
    directory = os.path.dirname(os.path.abspath(h3))
    if os.path.exists(os.path.join(directory, "h3_shaders.metal")):
        options["cwd"] = directory
    if not os.environ.get("H3_FFMPEG"):
        ffmpeg = shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "")
        if ffmpeg:
            options["env"] = dict(os.environ, H3_FFMPEG=ffmpeg)
    return options


# ---------------------------------------------------------------- catalogue

def _path(v: Any) -> str:
    return os.path.expanduser(str(v)) if v else ""


def simple_catalog(h3: str, model: str) -> dict[str, Any]:
    """Catalog of a single model, without LoRA (argv --h3 --modele form from before the catalog)."""

    return validate_catalog({"h3": h3, "default": MODEL, "models": {MODEL: {"path": model}}})


def load_catalog(path: str, environ=os.environ) -> dict[str, Any]:
    """The JSON catalog, plus the private LoRAs from PLI_GEN_CATALOGUE_PRIVE (gen/private_catalog.py), then validated."""

    from pli.gen import private_catalog, lora_library

    with open(path, encoding="utf-8") as f:
        c = compat_keys.english(json.load(f), path)
    if isinstance(c, dict):
        private_catalog.merge(c, "video", environ)
        lora_library.merge(c, "video", environ)    # library LoRA (never replaces a configured name)
    return validate_catalog(c)


def validate_catalog(c: dict[str, Any]) -> dict[str, Any]:
    c = compat_keys.english(c, warn=False)
    models, loras = c.get("models"), c.get("lora", {}) or {}
    if not isinstance(models, dict) or not models:
        raise ValueError("video catalog: 'modeles' key missing or empty")
    if not isinstance(loras, dict):
        raise ValueError("video catalog: 'lora' must be an object")
    for name, m in models.items():
        if not isinstance(m, dict):
            raise ValueError(f"model {name}: object expected")
        m["path"] = _path(m.get("path"))
        for key, default in (("memory_gb", STREAMING_MEMORY_GB), ("resident_memory_gb", RESIDENT_MEMORY_GB)):
            v = m.get(key, default)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"model {name}: '{key}' must be a positive number of GB")
            m[key] = float(v)
        # PLI 7: a model may run its own program instead of the catalogue's h3 (the MLX engine:
        # ["{python}", "-m", "pli.gen.h3mlx_cli"]), with arguments added after h3.c's (« h3_args »)
        engine = m.get("h3")
        if engine is not None:
            if isinstance(engine, str) and engine:
                m["h3"] = [_path(engine)]
            elif isinstance(engine, list) and engine and all(isinstance(x, str) and x for x in engine):
                m["h3"] = [str(x) for x in engine]
            else:
                raise ValueError(f"model {name}: 'h3' must be a program path or a non-empty list (argv)")
        extra = m.get("h3_args", [])
        if not isinstance(extra, list) or not all(isinstance(x, (str, int, float)) and not isinstance(x, bool) for x in extra):
            raise ValueError(f"model {name}: 'h3_args' must be a list of arguments")
        m["h3_args"] = [os.path.expanduser(str(x)) for x in extra]
    for name, lo in loras.items():
        if not isinstance(lo, dict) or not lo.get("path"):
            raise ValueError(f"LoRA {name}: « chemin » is required")
        lo["path"] = _path(lo["path"])
        lo["force"] = float(lo.get("force", 1.0))
        lo["mode"] = lo.get("mode", "a_la_demande")
        if lo["mode"] not in MODES_LORA:
            raise ValueError(f"LoRA {name}: « mode » must be one of {', '.join(MODES_LORA)}")
        base = lo.get("base")
        if base is not None and (not isinstance(base, list) or any(b not in models for b in base)):
            raise ValueError(f"LoRA {name}: 'base' must name models from the catalog")
        d = lo.get("defaults", {})
        if not isinstance(d, dict) or set(d) - {"passes", "size", "seconds"}:
            raise ValueError(f"LoRA {name}: « defauts »: passes, taille, secondes only")
        if "size" in d and not RE_SIZE.match(str(d["size"])):
            raise ValueError(f"LoRA {name}: defauts.taille expected in the form 512x512")
    default = c.get("default") or next(iter(models))
    if default not in models:
        raise ValueError(f"video catalog: default {default!r} not in models")
    fusions = c.get("fusions", []) or []
    if not isinstance(fusions, list):
        raise ValueError("video catalog: 'fusions' must be a list of directories")
    merge = c.get("fusion", {}) or {}
    native = c.get("lora_native", {}) or {}
    if not isinstance(native, dict):
        raise ValueError("video catalog: 'lora_natif' must be an object")
    script_merge = _path(merge.get("script"))
    script_native = _path(native.get("script"))
    if not script_native and script_merge:
        voisins = [os.path.join(os.path.dirname(script_merge), n) for n in ("pli-lora-natif", "lora_natif_h3.py")]
        script_native = next((v for v in voisins if os.path.exists(v)), "")
    c.update(default=default, lora=loras, h3=_path(c.get("h3")), ssd_streaming=bool(c.get("ssd_streaming", True)),
             fusions=[_path(f) for f in fusions], merges_dir=_path(c.get("merges_dir")),
             cache_merges=_path(c.get("cache_merges")), cache_gb=float(c.get("cache_go", CACHE_GB)),
             fusion={"python": _path(merge.get("python")) or sys.executable, "script": _path(merge.get("script")),
                     "size_gb": float(merge.get("size_gb", MERGE_SIZE_GB)),
                     "margin_gb": float(merge.get("margin_gb", DISK_MARGIN_GB))},
             lora_native={"python": _path(native.get("python")) or _path(merge.get("python")) or sys.executable,
                         "script": script_native, "directory": _path(native.get("directory"))})
    return c


def read_merge_meta(directory: str) -> tuple[str, list[tuple[str, float]]] | None:
    try:
        with open(os.path.join(directory, META_MERGE), encoding="utf-8") as f:
            d = compat_keys.english(json.load(f), META_MERGE)
        return (os.path.realpath(d["model"]),
                [(os.path.realpath(x["file"]), float(x["force"])) for x in d["loras"]])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def dir_size(directory: str) -> int:
    """Bytes of the clean files in the directory (links to the base model do not count)."""

    total = 0
    for root, dirs, files in os.walk(directory):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if not os.path.islink(os.path.join(root, name)):
                total += st.st_size
    return total


def system_free_space(directory: str) -> int:
    while directory and not os.path.exists(directory):
        directory = os.path.dirname(directory)
    st = os.statvfs(directory or "/")
    return st.f_bavail * st.f_frsize


# ---------------------------------------------------------------- travaux

class Travail:
    def __init__(self, id_: str, params: dict, numero: int = 0) -> None:
        self.id = id_
        self.params = params
        self.numero = numero
        self.status = "queued"
        self.step: str | None = "attente"
        self.waiting: str | None = None
        self.progress = 0.0
        self.phase: dict | None = None
        self.error: str | None = None
        self.error_type: str | None = None
        self.created_at = int(time.time())
        self.completed_at: int | None = None
        self.pauses = 0
        self.paused = False
        self.pause_seconds = 0.0
        self.fairness = Fairness.from_env()
        self.merge: dict | None = None          # {"chemin", "source": sauvegardee|cache|nouvelle, "mode"}
        self.merge_seconds: float | None = None
        self.render_seconds: float | None = None
        self.cancelled = False
        self.req: str | None = None              # identifier of the events (X-PLI-Req of the supervisor, else its own)
        self.bail = None                         # lease on the library LoRA of the job (lora_bibliotheque.Bail)
        self.origin: dict | None = None         # PLI 6: who asked (gen/media_origin.py), kept in the .json

    def view(self, position: int | None = None) -> dict:
        return {"id": self.id, "object": "video", "model": self.params.get("model", MODEL), "status": self.status,
                "step": self.step, "waiting": self.waiting, "position": position,
                "progress": round(self.progress, 4), "phase": self.phase, "error": self.error,
                "error_type": self.error_type, "created_at": self.created_at, "completed_at": self.completed_at,
                "seconds": self.params.get("seconds"), "frames": self.params.get("frames"),
                "size": self.params.get("size"), "lora": self.params.get("lora") or self.params.get("lora_memory"),
                "ssd_streaming": self.params.get("ssd_streaming"), "fusion": self.merge,
                "pauses": self.pauses, "en_pause": self.paused, "pause_seconds": round(self.pause_seconds, 2),
                "fairness": self.fairness.view(), "merge_seconds": self.merge_seconds, "render_seconds": self.render_seconds}


class Engine:
    """The queue, the worker thread and the current child process (fusion or h3)."""

    def __init__(self, h3: str, model: str, sorties: str, simuler: bool = False, *,
                 catalog: dict[str, Any] | None = None, ssd_streaming: bool | None = None,
                 available_memory: Callable[[], int] | None = None,
                 place_free: Callable[[str], int] | None = None) -> None:
        self.cat = catalog if catalog is not None else simple_catalog(h3, model)
        self.h3 = self.cat["h3"]
        self.sorties, self.simuler = sorties, simuler
        self.ssd_streaming = self.cat["ssd_streaming"] if ssd_streaming is None else bool(ssd_streaming)
        if available_memory is None and not simuler:
            from pli.gen.supervisor import system_available_memory
            available_memory = system_available_memory
        self.available_memory = available_memory           # None: no control (simulation)
        self.place_free = place_free or system_free_space
        os.makedirs(sorties, exist_ok=True)
        self.jobs: dict[str, Travail] = {}
        self.activity = Activity("video")      # read by the supervisor (GET /activite) and written to the events
        self.file: queue.Queue[str | None] = queue.Queue()
        self.lock = threading.Lock()
        self.lock_proc = threading.Lock()                     # SIGSTOP, SIGCONT and stopping the current process
        self.halt = threading.Event()
        self.proc: subprocess.Popen | None = None
        self.courant: Travail | None = None
        self.numero = 0
        self.flag = os.environ.get("PLI_GEN_DRAPEAU", "")
        self.flag_others = os.environ.get("PLI_GEN_DRAPEAU_AUTRES", "")
        # room for the voice assistant (see header): variables set by the supervisor according to video_* keys; empty = before
        self.flag_voice = os.environ.get("PLI_GEN_DRAPEAU_VOIX", "")
        self.flag_video = os.environ.get("PLI_GEN_DRAPEAU_VIDEO", "")
        self.flag_audio = os.environ.get("PLI_GEN_DRAPEAU_AUDIO", "")
        self.need_file = os.environ.get("PLI_GEN_BESOIN", "")
        self.voice_bytes = int(os.environ.get("PLI_GEN_VOIX_OCTETS", "0") or 0)
        self.voice_reserve_bytes = int(os.environ.get("PLI_GEN_VOIX_RESERVE_OCTETS", "0") or 0)
        self.max_memory_wait_s = float(os.environ.get("PLI_GEN_ATTENTE_MEMOIRE_S", "1800") or 1800)
        for path in (self.flag_video, self.need_file):     # leftovers from a child stopped without cleanup
            _erase(path)
        self.fake = self.fake_merge = self.fake_native = None
        if simuler:
            self.fake = os.path.join(sorties, ".faux_h3.py")
            self.fake_merge = os.path.join(sorties, ".fausse_fusion.py")
            self.fake_native = os.path.join(sorties, ".faux_natif.py")
            for path, text in ((self.fake, FAKE_H3), (self.fake_merge, FAKE_MERGE), (self.fake_native, FAKE_NATIVE)):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
        self._reread()
        self.worker = threading.Thread(target=self._loop, name="travail-video", daemon=True)
        self.worker.start()

    # disque

    def _path(self, id_: str, ext: str) -> str:
        return os.path.join(self.sorties, id_ + ext)

    def _write(self, t: Travail) -> None:
        tmp = self._path(t.id, ".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({**t.view(), "params": t.params, "origin": t.origin}, f)
        os.replace(tmp, self._path(t.id, ".json"))

    def _reread(self) -> None:
        for name in os.listdir(self.sorties):
            if not name.endswith(".json") or not RE_ID.match(name[:-5]):
                continue
            try:
                with open(os.path.join(self.sorties, name), encoding="utf-8") as f:
                    d = compat_keys.english(json.load(f), name)
                t = Travail(d["id"], d.get("params", {}))
                t.status, t.progress, t.phase = d["status"], d.get("progress", 0.0), d.get("phase")
                t.error, t.created_at, t.completed_at = d.get("error"), d.get("created_at", 0), d.get("completed_at")
                t.pauses, t.merge = d.get("pauses", 0), d.get("fusion")
                t.origin = d.get("origin")
                t.step = None
            except (OSError, ValueError, KeyError):
                continue
            if t.status in ("queued", "in_progress"):
                t.status, t.error = "failed", "interrupted by the stop of the video child"
                self._write(t)
            self.jobs[t.id] = t

    # catalog and fusions

    def _needed_bytes(self, model: str, streaming: bool, loras: list[dict] | None = None) -> int:
        m = self.cat["models"][model]
        return int((m["memory_gb"] if streaming else m["resident_memory_gb"]) * GB) + self._lora_need(loras)

    def _lora_need(self, loras: list[dict] | None) -> int:
        """LoRA in memory: converted file (or source size x NATIF_FACTEUR before conversion) + the delta buffer."""

        if not loras:
            return 0
        total = DELTA_LORA_GB * GB
        for x in loras:
            native = self._native_path(x["name"])
            lo = self.cat["lora"][x["name"]]
            try:
                total += os.path.getsize(native) if native and os.path.exists(native) else \
                    os.path.getsize(lo["path"]) * NATIVE_FACTOR
            except OSError:
                total += (lo.get("size_bytes") or 0) * NATIVE_FACTOR      # library LoRA not downloaded yet
        return int(total)

    def _native_path(self, name: str) -> str:
        """Converted file of a LoRA: name, source size and date (a new source file is converted again)."""

        if self.cat["lora"][name].get("native_path"):             # library LoRA: the converted copy is in its cache entry
            return self.cat["lora"][name]["native_path"]
        directory = self.cat["lora_native"]["directory"]
        if not directory:
            return ""
        try:
            st = os.stat(self.cat["lora"][name]["path"])
        except OSError:
            return ""
        return os.path.join(directory, f"{name}-{st.st_size:x}-{int(st.st_mtime):x}.safetensors")

    def _merge_dirs(self, base: str) -> list[str]:
        """Candidate directories: each entry of 'fusions' (itself a fusion, or a directory of fusions), the
        subdirectories of 'dossier_fusions' (default: the parent directory of the base model) and those of the cache."""

        candidates: list[str] = []
        for d in self.cat["fusions"]:
            if os.path.exists(os.path.join(d, META_MERGE)):
                candidates.append(d)
            elif os.path.isdir(d):
                candidates += [os.path.join(d, n) for n in sorted(os.listdir(d))]
        for d in (self._backup_dir(base), self.cat["cache_merges"]):
            if d and os.path.isdir(d):
                candidates += [os.path.join(d, n) for n in sorted(os.listdir(d)) if not n.endswith(".partiel")]
        return candidates

    def _backup_dir(self, base: str) -> str:
        return self.cat["merges_dir"] or os.path.dirname(os.path.realpath(base))

    def _in_cache(self, directory: str) -> bool:
        cache = self.cat["cache_merges"]
        return bool(cache) and os.path.dirname(os.path.realpath(directory)) == os.path.realpath(cache)

    def find_merge(self, base: str, lora: str, force: float) -> str | None:
        wanted = (os.path.realpath(base), [(os.path.realpath(lora), float(force))])
        for d in self._merge_dirs(base):
            if read_merge_meta(d) == wanted:
                return d
        return None

    def _merge_size(self, lora_name: str) -> int:
        lo = self.cat["lora"][lora_name]
        return int(float(lo.get("size_gb", self.cat["fusion"]["size_gb"])) * GB)

    def cache_merges(self) -> list[tuple[float, str, int]]:
        """(last use, directory, bytes) of the fusions in the cache, the oldest used first."""

        cache = self.cat["cache_merges"]
        if not cache or not os.path.isdir(cache):
            return []
        output = []
        for n in os.listdir(cache):
            d = os.path.join(cache, n)
            if n.endswith(".partiel") or not os.path.isdir(d) or read_merge_meta(d) is None:
                continue
            try:
                use = os.path.getmtime(os.path.join(d, MARQUE_USE))
            except OSError:
                use = os.path.getmtime(d)
            output.append((use, d, dir_size(d)))
        return sorted(output)

    def _destination(self, base: str, lora_name: str, force: float) -> str:
        mode = self.cat["lora"][lora_name]["mode"]
        if mode == "sauvegardee":
            return os.path.join(self._backup_dir(base), f"{os.path.basename(os.path.realpath(base))}-{lora_name}-f{force:g}")
        cache = self.cat["cache_merges"]
        if not cache:
            raise RequestError(503, f"LoRA {lora_name} 'a_la_demande': 'cache_fusions' missing from catalog", "fusion")
        fingerprint = hashlib.sha256(  # PLI 5.6.3: was SHA-1 (merges made before are made again once)
            f"{os.path.realpath(base)}|{self.cat['lora'][lora_name]['path']}|{force:g}"
                                 .encode()).hexdigest()[:8]
        return os.path.join(cache, f"{lora_name}-f{force:g}-{fingerprint}")

    def _disk_check(self, base: str, lora_name: str, force: float, evict: bool) -> str:
        """Destination of the fusion; ErreurDemande 507 'disk' if space is lacking. In on-demand mode, the cache is
        brought under 'cache_go' (eviction of least recently used); evincer=False only counts (creation)."""

        dest = self._destination(base, lora_name, force)
        need = self._merge_size(lora_name)
        margin = int(self.cat["fusion"]["margin_gb"] * GB)
        freeable = 0
        if self._in_cache(dest):
            cap = int(self.cat["cache_go"] * GB)
            if need > cap:
                raise RequestError(507, f"fusion of {lora_name}: {need / GB:.0f} GB estimated, more than the limit of the "
                                         f"cache ({cap / GB:.0f} GB, « cache_go »)", "disque")
            fusions = self.cache_merges()
            busy = sum(o for _, _, o in fusions)
            while fusions and busy + need > cap:
                _, d, nbytes = fusions.pop(0)
                busy -= nbytes
                freeable += nbytes
                if evict:
                    shutil.rmtree(d, ignore_errors=True)
                    print(f"[video] fusion evicted from cache: {d}", flush=True)
            if evict:
                freeable = 0                                # already returned to disk: the measure sees it
        try:
            free = int(self.place_free(os.path.dirname(dest)))
        except OSError as exc:
            raise RequestError(503, f"disk space unreadable for {dest}: {exc}", "disk") from None
        if free + freeable < need + margin:
            raise RequestError(507, f"insufficient disk space to fuse {lora_name} in {os.path.dirname(dest)}: "
                                     f"{free / GB:.1f} GB free, {(need + margin) / GB:.1f} GB required "
                                     f"(fusion {need / GB:.0f} Go + marge {margin / GB:.0f} Go)", "disque")
        return dest

    # creation

    def create(self, body: dict, general_loaded: bool = False, req: str | None = None,
              origin: dict | None = None) -> Travail:
        """Validates the request and puts it in the queue; ErreurDemande (code and message for the client) otherwise."""

        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RequestError(400, "« prompt » (non-empty text) is required")
        if body.get("seconds") is not None and body.get("frames") is not None:
            raise RequestError(400, "« seconds » and « frames » are mutually exclusive")
        name = body.get("model") or self.cat["default"]
        if name == MODEL and name not in self.cat["models"]:
            name = self.cat["default"]
        if name not in self.cat["models"]:
            raise RequestError(400, f"model {name!r} not in catalog (available: {', '.join(self.cat['models'])})")
        force = body.get("disk_read")
        if force is not None and not isinstance(force, bool):
            raise RequestError(400, "« lecture_disque » must be true (read from the disk) or false (in memory)")
        if force is None and isinstance(body.get("disk_read_config"), bool):
            force = body["disk_read_config"]          # « lecture_disque.video » key of the config, put by the supervisor
        stream = self.ssd_streaming if force is None else force
        params: dict = {"prompt": prompt, "model": name, "ssd_streaming": stream}
        if general_loaded and not stream:
            raise RequestError(503, "the general model is loaded and the video runs without --ssd-streaming: it waits "
                                     "for its unloading (ssd_streaming=true in the catalog to run alongside)",
                                "general_charge")
        if body.get("seconds") is not None:
            try:
                sec = float(body["seconds"])
            except (TypeError, ValueError):
                raise RequestError(400, "« seconds » must be a number") from None
            if not 0 < sec <= 3600:
                raise RequestError(400, "« seconds » out of range")
            params["seconds"] = sec
        if body.get("frames") is not None:
            params["frames"] = self._integer(body, "frames", 1, 100000)
        if body.get("size") is not None:
            if not RE_SIZE.match(str(body["size"])):
                raise RequestError(400, "« size » expected in the form 512x512")
            params["size"] = str(body["size"])
        for key, bas, top in (("steps", 1, 1000), ("seed", 0, 2**63 - 1), ("reuse", 1, 3), ("layers", 1, 50)):
            if body.get(key) is not None:
                params[key] = self._integer(body, key, bas, top)
        loras = self._lora(body, name)
        lora = None
        if loras and self.cat["lora"][loras[0]["name"]]["mode"] == "en_memoire":
            without_dir = any(not self.cat["lora"][x["name"]].get("native_path") for x in loras)
            if (without_dir and not self.cat["lora_native"]["directory"]) \
                    or not (self.cat["lora_native"]["script"] or self.fake_native):
                raise RequestError(503, "LoRA in memory not configured (« lora_natif » missing from the catalog)", "lora")
            params["lora_memory"] = loras
        elif loras:
            lora = params["lora"] = loras[0]
        for x in loras:                                 # defaults: the first LoRA that has them
            lo = self.cat["lora"][x["name"]]
            defaults = lo.get("defaults") or {}
            steps = lo.get("steps") or defaults.get("passes")
            if "steps" not in params and steps:
                params["steps"] = int(steps)
            if "size" not in params and defaults.get("size"):
                params["size"] = str(defaults["size"])
            if "seconds" not in params and "frames" not in params and defaults.get("seconds"):
                params["seconds"] = float(defaults["seconds"])
        with self.lock:
            free_de_video = self.courant is None
        if self.available_memory is not None and free_de_video:
            self._memory_check(name, stream, params.get("lora_memory"))
        if lora is not None:
            base = self.cat["models"][name]["path"]
            if self.find_merge(base, self.cat["lora"][lora["name"]]["path"], lora["force"]) is None:
                self._disk_check(base, lora["name"], lora["force"], evict=False)
        id_ = "video_" + uuid.uuid4().hex[:16]
        for key in ("first_frame", "last_frame"):
            if body.get(key) is not None:
                params[key] = self._write_image(id_, key, body[key])
        with self.lock:
            self.numero += 1
            t = Travail(id_, params, self.numero)
            t.req = req or "gen-" + uuid.uuid4().hex[:12]
            t.origin = origin
            self.jobs[id_] = t
            self._write(t)
        self.file.put(id_)
        return t

    def _lora(self, body: dict, model: str) -> list[dict]:
        raw = body.get("lora")
        if raw in (None, []):
            return []
        if not isinstance(raw, list) or not all(isinstance(x, dict) for x in raw):
            raise RequestError(400, "lora: list expected, e.g. [{\"nom\": \"...\", \"force\": 1.0}]")
        if len(raw) > LORA_MAX:
            raise RequestError(400, f"lora: at most {LORA_MAX} video LoRA at a time")
        output: list[dict] = []
        for x in raw:
            name, force = x.get("name"), x.get("force")
            lo = self.cat["lora"].get(name) if isinstance(name, str) else None
            if lo is None:
                raise RequestError(400, f"LoRA {name!r} hors catalogue (disponibles : {', '.join(self.cat['lora']) or 'aucun'})")
            if lo.get("base") and model not in lo["base"]:
                raise RequestError(400, f"LoRA {name}: reserved for {', '.join(lo['base'])}")
            if any(s["name"] == name for s in output):
                raise RequestError(400, f"lora {name}: named twice")
            if force is None:
                force = lo["force"]
            elif isinstance(force, bool) or not isinstance(force, (int, float)) or not -10 <= force <= 10:
                raise RequestError(400, f"lora {name}: « force » must be a number between -10 and 10")
            output.append({"name": name, "force": float(force)})
        modes = {self.cat["lora"][s["name"]]["mode"] for s in output}
        if len(output) > 1 and modes != {"en_memoire"}:
            merge = ", ".join(s["name"] for s in output if self.cat["lora"][s["name"]]["mode"] != "en_memoire")
            raise RequestError(400, f"lora: several LoRA at once only in memory; merged on disk, one at a time: {merge}")
        return output

    def _memory_check(self, model: str, streaming: bool, loras: list[dict] | None = None) -> None:
        need = self._needed_bytes(model, streaming, loras)
        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001 - read failed: do not reject
            return
        if free < need:
            raise RequestError(503, f"insufficient memory for video {model} ({'streaming' if streaming else 'resident'}) :"
                                     f" {free / GB:.1f} GB available, {need / GB:.1f} GB required", "memoire")

    @staticmethod
    def _integer(body: dict, key: str, bas: int, top: int) -> int:
        v = body[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or not bas <= int(v) <= top:
            raise RequestError(400, f"« {key} » must be an integer between {bas} and {top}")
        return int(v)

    def _write_image(self, id_: str, key: str, value) -> str:
        if not isinstance(value, str):
            raise RequestError(400, f"« {key} » must be base64")
        if value.startswith("data:"):
            value = value.partition(",")[2]
        try:
            nbytes = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            raise RequestError(400, f"« {key} » is not valid base64") from None
        if not nbytes:
            raise RequestError(400, f"« {key} » is empty")
        path = self._path(id_, f".{key}")
        with open(path, "wb") as f:
            f.write(nbytes)
        return path

    # lecture

    def busy(self) -> bool:
        with self.lock:
            return any(t.status in ("queued", "in_progress") for t in self.jobs.values())

    def view(self, t: Travail) -> dict:
        with self.lock:
            position = None
            if t.status == "queued":
                position = 1 + sum(1 for u in self.jobs.values() if u.status == "queued" and u.numero < t.numero)
            if t.status == "queued" and t.waiting is None and self.courant is not None:
                return {**t.view(position), "waiting": "file"}
            return t.view(position)

    # annulation

    def cancel(self, id_: str | None = None) -> bool:
        """Cancels job id_ (in queue or running) or, without id_, the running one. False if nothing is cancelled."""

        with self.lock:
            t = self.courant if id_ is None else self.jobs.get(id_)
            if t is None or t.status in FINIS:
                return False
            t.cancelled = True
            if t.status == "queued":
                t.status, t.step, t.error, t.error_type = "cancelled", None, "cancelled", "annulee"
                t.completed_at = int(time.time())
                self._write(t)
                return True
            courant = self.courant is t
        with self.lock_proc:
            proc = self.proc if courant else None
        if proc is not None:
            self._terminate(proc)
        end = time.monotonic() + 5.0                     # the worker thread writes « cancelled » just after
        while t.status not in FINIS and time.monotonic() < end and self.worker.is_alive():
            time.sleep(0.01)
        return True

    def delete(self, id_: str) -> bool:
        with self.lock:
            t = self.jobs.get(id_)
            if t is None or t.status not in FINIS:
                return False
            del self.jobs[id_]
        for ext in (".json", ".mp4", ".first_frame", ".last_frame"):
            try:
                os.unlink(self._path(id_, ext))
            except FileNotFoundError:
                pass
        return True

    # execution

    def _program(self, model: str) -> list[str]:
        """PLI 7: the model's own program (« h3 » of its entry, « {python} » = this interpreter) or the catalogue's h3."""

        clean = (self.cat["models"].get(model) or {}).get("h3")
        if clean:
            return [sys.executable if x == "{python}" else x for x in clean]
        return [self.h3]

    def _command(self, t: Travail, model_dir: str) -> list[str]:
        p = t.params
        argv = [sys.executable, self.fake] if self.fake else self._program(p["model"])
        argv += ["-d", model_dir, "-p", p["prompt"], "-o", self._path(t.id, ".mp4")]
        if "size" in p:
            width, hauteur = p["size"].split("x")
            argv += ["--width", width, "--height", hauteur]
        if "seconds" in p:
            argv += ["--seconds", f"{p['seconds']:g}"]
        if "frames" in p:
            argv += ["--frames", str(p["frames"])]
        for key, option in (("steps", "--steps"), ("seed", "--seed"), ("reuse", "--reuse"), ("layers", "--layers"),
                            ("first_frame", "--first-frame"), ("last_frame", "--last-frame")):
            if key in p:
                argv += [option, str(p[key])]
        if p.get("ssd_streaming", self.ssd_streaming):
            argv.append("--ssd-streaming")                  # h3.c main.c:270, 357
        for file, force in getattr(t, "lora_files", []) or []:
            argv += ["--lora", f"{file}@{force:g}"]      # h3 with tools/h3c-lora.patch (main.c OPT_LORA)
        argv += (self.cat["models"].get(p["model"]) or {}).get("h3_args", [])
        return argv

    def _native(self, t: Travail, base: str, name: str) -> str:
        """Converted file of a LoRA in memory, converted now if absent (tools/pli-lora-natif, a few seconds)."""

        target = self._native_path(name)
        if not target:
            raise RequestError(503, f"LoRA {name}: source file unreadable or « lora_natif.dossier » missing", "lora")
        if os.path.exists(target):
            return target
        ln = self.cat["lora_native"]
        if ln["script"]:
            argv = [ln["python"], ln["script"]]
        elif self.fake_native:
            argv = [sys.executable, self.fake_native]
        else:
            raise RequestError(503, "LoRA in memory: « lora_natif.script » missing from the catalog", "lora")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        partial = target + ".tmp"
        _erase(partial)
        code, end = self._follow(t, argv + [base, self.cat["lora"][name]["path"], partial], {},
                                 stdout=subprocess.PIPE, progress=False)
        if code != 0 or self.halt.is_set() or t.cancelled or not os.path.exists(partial):
            _erase(partial)
            if self.halt.is_set() or t.cancelled:
                raise RequestError(499, "cancelled", "annulee")
            raise RequestError(500, end if code is None else f"conversion of LoRA {name} failed (code {code})"
                                + (f" : {end}" if end and code is not None else ""), "lora")
        os.replace(partial, target)
        return target

    def _free(self) -> str | None:
        """Reason not to start: « general » (PLI_GEN_DRAPEAU), « image_ou_voix » (PLI_GEN_DRAPEAU_AUTRES)."""

        if self.flag and os.path.exists(self.flag):
            return "general"
        if self.flag_others and os.path.exists(self.flag_others):
            return "image_ou_voix"
        return None

    def _voice_missing(self, t: Travail) -> int:
        """Bytes missing to start t while keeping space for the voice; 0 if enough, or no voice reserve."""

        if not self.voice_bytes or self.available_memory is None:
            return 0
        p = t.params
        need = self._needed_bytes(p["model"], p.get("ssd_streaming", self.ssd_streaming), p.get("lora_memory"))
        loaded = bool(self.flag_audio) and os.path.exists(self.flag_audio)
        need += self.voice_reserve_bytes if loaded else self.voice_bytes
        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001 - read failed: do not hold (like _controle_memoire)
            return 0
        return max(0, need - free)

    def _write_need(self, t: Travail, manque: int) -> None:
        if not self.need_file:
            return
        if manque <= 0:
            return _erase(self.need_file)
        tmp = self.need_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"nbytes": int(manque), "id": t.id}, f)
        os.replace(tmp, self.need_file)

    def _wait_free(self, t: Travail) -> str | None:
        """Waits until nothing holds t (general, image or voice, voice memory). Returns the failure message if the
        voice memory does not arrive within attente_memoire_max_s, else None."""

        start = time.monotonic()
        start_memory: float | None = None
        failure = None
        try:
            while not self.halt.is_set() and not t.cancelled and time.monotonic() - start < MAX_FLAG_WAIT_S:
                reason = self._free()
                if reason is None:
                    manque = self._voice_missing(t)
                    self._write_need(t, manque)
                    if manque > 0:
                        reason = "memoire_voix"
                        if start_memory is None:
                            start_memory = time.monotonic()
                        elif time.monotonic() - start_memory > self.max_memory_wait_s:
                            failure = (f"insufficient memory for video alongside the voice after "
                                     f"{self.max_memory_wait_s:g} s d'attente : il manque {manque / GB:.1f} Go")
                            break
                if reason is None:
                    break
                if t.waiting != reason:
                    with self.lock:
                        t.waiting = reason
                        self._write(t)
                time.sleep(MEMORY_STEP_S if reason == "memoire_voix" else PAS_FLAG_S)
        finally:
            self._write_need(t, 0)
        with self.lock:
            t.waiting = None
        return failure

    def _loop(self) -> None:
        while not self.halt.is_set():
            id_ = self.file.get()
            if id_ is None or self.halt.is_set():
                return
            t = self.jobs.get(id_)
            if t is None or t.status != "queued":
                continue                                   # cancelled or deleted while waiting
            failure = self._wait_free(t)
            if self.halt.is_set():
                self._finish(t, "failed", "interrupted by the stop of the video child")
                return
            if t.cancelled:
                continue
            if failure is not None:
                self._finish(t, "failed", failure, "memoire")
                continue
            with self.lock:
                if t.status != "queued":
                    continue
                self.courant = t
                t.status, t.step = "in_progress", ("fusion" if t.params.get("lora") else
                                                    "lora" if t.params.get("lora_memory") else "rendu")
                self._write(t)
            self._activity_start(t)
            _set(self.flag_video, True)                # the supervisor reduces general parallelism
            try:
                self._executer(t)
            except Exception as exc:  # noqa: BLE001 - the worker thread does not die on an unexpected failure
                self._finish(t, "failed", f"{type(exc).__name__} : {exc}")
            finally:
                with self.lock:
                    self.courant = None
                self.activity.model(None)                  # h3 is a process of the job: nothing stays loaded
                _set(self.flag_video, False)

    def _activity_start(self, t: Travail) -> None:
        """The job starts: its task, the model and the LoRA it uses (names), for /activite and the events."""

        p = t.params
        names = [x["name"] for x in p.get("lora_memory") or []] + ([p["lora"]["name"]] if p.get("lora") else [])
        self.activity.request(t.req, "video", real_model=p["model"],
                              model_path=short_path(self.cat["models"][p["model"]]["path"]), lora=names)
        self.activity.state("chargement", {"name": "preparation", "fait": 0, "total": None})

    def _activity_end(self, t: Travail, job_status: str, type_: str | None) -> None:
        """The job ends. A job refused or failed before it started (memory, cancelled in the queue) gets its line too;
        a queued job that fails while another one runs does not touch the running job's state."""

        if self.courant is not None and self.courant is not t:
            return
        if self.activity.view()["req"] != t.req:
            self._activity_start(t)
        if job_status == "completed":
            try:
                nbytes = os.path.getsize(self._path(t.id, ".mp4"))
            except OSError:
                nbytes = None
            self.activity.end("ok", nbytes=nbytes, seconds=t.params.get("seconds"), size=t.params.get("size"))
        elif job_status == "cancelled":
            self.activity.end("annulee")
        elif type_ == "memoire":
            self.activity.end("refusee", type="memoire")
        else:
            self.activity.end("echec", type=type_ or "h3")

    def _finish(self, t: Travail, job_status: str, error: str | None = None, type_: str | None = None) -> None:
        with self.lock:
            t.status, t.error, t.step, t.paused = job_status, error, None, False
            t.error_type = type_ if error else None
            if job_status == "completed":
                t.progress = 1.0
            t.completed_at = int(time.time())
            self._write(t)
        self._activity_end(t, job_status, t.error_type)

    def _read_progress(self, t: Travail, text: str) -> None:
        m = RE_PROGRES.match(text.strip())
        if not m:
            return
        phase, done, total = m["phase"].strip(), int(m["fait"]), int(m["total"])
        if t is self.courant:                                 # h3 phases: « load ... » = weights, the others = computing
            self.activity.state("chargement" if phase.startswith("load") else "calcule")
            self.activity.step(phase, done, total)
        with self.lock:
            t.phase = {"name": phase, "fait": done, "total": total}
            if phase == "denoise" and total > 0:
                t.progress = min(1.0, done / total) * 0.999       # 1.0 only at the end of the job

    def _download_lora(self, t: Travail) -> bool:
        """The library LoRA of the job that are not in the cache are downloaded first (phase "telechargement");
        False when the job was finished (failed, cancelled)."""

        p = t.params
        names = [x["name"] for x in p.get("lora_memory") or []] + ([p["lora"]["name"]] if p.get("lora") else [])
        if not any(self.cat["lora"][n].get("library") for n in names):
            return True
        from pli.gen import lora_library

        with self.lock:
            t.step, t.phase = "telechargement", {"name": "telechargement", "fait": 0, "total": 100}
            self._write(t)
        self.activity.state("chargement", {"name": "telechargement", "fait": 0, "total": 100})
        last = [0.0]

        def progress(done: int, total: int) -> None:
            if self.halt.is_set() or t.cancelled:
                raise lora_library.Interrupted()
            if time.monotonic() - last[0] >= 1.0:
                last[0] = time.monotonic()
                with self.lock:
                    t.phase = {"name": "telechargement", "fait": int(100 * done / max(total, 1)), "total": 100}
                self.activity.step("telechargement", int(100 * done / max(total, 1)), 100)

        try:
            t.bail = lora_library.borrow_request(self.cat["lora"], names, progress=progress)
        except lora_library.Interrupted:
            pass
        except lora_library.LibraryError as exc:
            if not self._end_if_interrupted(t):
                self._finish(t, "failed", exc.message, "lora")
            return False
        if self._end_if_interrupted(t):
            return False
        with self.lock:
            t.step, t.phase = ("fusion" if p.get("lora") else "lora" if p.get("lora_memory") else "rendu"), None
            self._write(t)
        return True

    def _end_if_interrupted(self, t: Travail) -> bool:
        if self.halt.is_set():
            self._finish(t, "failed", "interrupted by the stop of the video child", "arret")
            return True
        if t.cancelled:
            self._finish(t, "cancelled", "cancelled", "annulee")
            return True
        return False

    def _executer(self, t: Travail) -> None:
        """One job; the lease on its library LoRA (taken by the download) is held until it ends, whatever the outcome."""

        try:
            self._executer_travail(t)
        finally:
            bail, t.bail = t.bail, None
            if bail is not None:
                bail.close()

    def _executer_travail(self, t: Travail) -> None:
        p = t.params
        directory = self.cat["models"][p["model"]]["path"]
        if self.available_memory is not None:
            try:
                self._memory_check(p["model"], p.get("ssd_streaming", self.ssd_streaming), p.get("lora_memory"))
            except RequestError as exc:
                return self._finish(t, "failed", exc.message, exc.type)
        t.lora_files = []
        if not self._download_lora(t):
            return
        if p.get("lora_memory"):
            start = time.monotonic()
            with self.lock:
                t.step, t.phase = "lora", {"name": "lora", "fait": 0, "total": len(p["lora_memory"])}
                self._write(t)
            self.activity.state("fusion_lora", {"name": "lora", "fait": 0, "total": len(p["lora_memory"])})
            try:
                for i, x in enumerate(p["lora_memory"]):
                    t.lora_files.append((self._native(t, directory, x["name"]), x["force"]))
                    with self.lock:
                        t.phase = {"name": "lora", "fait": i + 1, "total": len(p["lora_memory"])}
                    self.activity.step("lora", i + 1, len(p["lora_memory"]))
            except RequestError as exc:
                t.merge_seconds = round(time.monotonic() - start, 2)
                if not self._end_if_interrupted(t):
                    self._finish(t, "failed", exc.message, exc.type)
                return
            t.merge_seconds = round(time.monotonic() - start, 2)
            t.merge = {"mode": "en_memoire", "files": [f for f, _ in t.lora_files]}
            if self._end_if_interrupted(t):
                return
            with self.lock:
                t.step, t.phase = "rendu", None
                self._write(t)
        if p.get("lora"):
            start = time.monotonic()
            with self.lock:
                t.step, t.phase = "fusion", {"name": "fusion", "fait": 0, "total": 0}
                self._write(t)
            self.activity.state("fusion_lora", {"name": "fusion", "fait": 0, "total": None})
            error = None
            try:
                directory = self._merge(t, directory)
            except RequestError as exc:
                error = exc
            t.merge_seconds = round(time.monotonic() - start, 2)
            if error is not None:
                if not self._end_if_interrupted(t):
                    self._finish(t, "failed", error.message, error.type)
                return
            if self._end_if_interrupted(t):
                return
            with self.lock:
                t.step, t.phase = "rendu", None
                self._write(t)
        self.activity.state("chargement", {"name": "h3", "fait": 0, "total": None})      # h3 reads its weights first
        start = time.monotonic()
        program = self._program(t.params["model"])
        if self.fake:
            options = {}
        elif len(program) == 1:                             # h3.c (or a binary): its shaders folder and ffmpeg
            options = h3_launch(program[0])
        else:                                                 # the MLX engine: ffmpeg found the same way
            options = {k: v for k, v in h3_launch(program[0]).items() if k == "env"}
        code, end = self._follow(t, self._command(t, directory), options, stdout=subprocess.DEVNULL, progress=True)
        t.render_seconds = round(time.monotonic() - start, 2)
        if code is None:
            return self._finish(t, "failed", end, "lancement")
        if self._end_if_interrupted(t):
            return
        if code == 0 and os.path.exists(self._path(t.id, ".mp4")):
            self._finish(t, "completed")
        else:
            self._finish(t, "failed", f"h3 exited with code {code}" + (f" : {end}" if end else ""), "h3")

    def _merge(self, t: Travail, base: str) -> str:
        """Merged model directory: existing merge (saved or cache), otherwise merge done now."""

        name, force = t.params["lora"]["name"], t.params["lora"]["force"]
        lo = self.cat["lora"][name]
        existing = self.find_merge(base, lo["path"], force)
        if existing is not None:
            source = "cache" if self._in_cache(existing) else "sauvegardee"
            if source == "cache":
                self._mark_use(existing)
            t.merge = {"path": existing, "source": source, "mode": lo["mode"]}
            return existing
        dest = self._disk_check(base, name, force, evict=True)
        partial = dest + ".partiel"
        shutil.rmtree(partial, ignore_errors=True)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if self.fake_merge and not self.cat["fusion"]["script"]:
            argv = [sys.executable, self.fake_merge]
        elif self.cat["fusion"]["script"]:
            argv = [self.cat["fusion"]["python"], self.cat["fusion"]["script"]]
        else:
            raise RequestError(503, "LoRA merge not configured (« fusion.script » missing from the catalog)", "fusion")
        argv += [base, partial, "--lora", f"{lo['path']}@{force:g}"]
        t.merge = {"path": dest, "source": "nouvelle", "mode": lo["mode"]}
        code, end = self._follow(t, argv, {}, stdout=subprocess.PIPE, progress=False)
        if code != 0 or self.halt.is_set() or t.cancelled or read_merge_meta(partial) is None:
            shutil.rmtree(partial, ignore_errors=True)
            if self.halt.is_set() or t.cancelled:
                raise RequestError(499, "cancelled", "annulee")
            raise RequestError(500, end if code is None else f"merge of {name} failed (code {code})"
                                + (f" : {end}" if end and code is not None else ""), "fusion")
        if os.path.exists(dest):
            shutil.rmtree(dest, ignore_errors=True)
        os.rename(partial, dest)
        if self._in_cache(dest):
            self._mark_use(dest)
        return dest

    @staticmethod
    def _mark_use(directory: str) -> None:
        with open(os.path.join(directory, MARQUE_USE), "w") as f:
            f.write(str(time.time()))
        os.utime(os.path.join(directory, MARQUE_USE))

    def _follow(self, t: Travail, argv: list[str], options: dict, *, stdout, progress: bool) -> tuple[int | None, str]:
        """Launches argv in its own group, reads its error output (and stdout if stdout=PIPE), pauses it
        while the general flag is set. (code, last 3 lines); code None: launch impossible (message)."""

        if self.halt.is_set() or t.cancelled:
            return -1, ""
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout,
                                    stderr=subprocess.STDOUT if stdout == subprocess.PIPE else subprocess.PIPE,
                                    start_new_session=True, **options)
        except OSError as exc:
            return None, f"{os.path.basename(argv[0])} not found or not launchable: {exc}"
        with self.lock_proc:
            self.proc = proc
            late = self.halt.is_set() or t.cancelled      # cancelled between the check and the launch
        if late:
            self._terminate(proc)
        end_tracking = threading.Event()
        standby = threading.Thread(target=self._watch_pause, args=(t, proc, end_tracking), daemon=True)
        standby.start()
        flux = proc.stdout if stdout == subprocess.PIPE else proc.stderr
        queue_output: list[str] = []
        rest = ""
        last_write = 0.0
        try:
            while True:
                chunk = os.read(flux.fileno(), 4096)
                if not chunk:
                    break
                rest += chunk.decode("utf-8", "replace")
                *lines, rest = re.split(r"[\r\n]", rest)
                for line in lines:
                    if line.strip():
                        queue_output = (queue_output + [line.strip()])[-10:]
                        if progress:
                            self._read_progress(t, line)
                if progress and rest.strip():
                    self._read_progress(t, rest)          # h3 only writes the newline at the end of the phase
                if time.monotonic() - last_write > 1.0:
                    last_write = time.monotonic()
                    with self.lock:
                        self._write(t)
            code = proc.wait()
        finally:
            end_tracking.set()
            standby.join(5)
            with self.lock_proc:
                self.proc = None
        return code, " | ".join(queue_output[-3:])

    def _watch_pause(self, t: Travail, proc: subprocess.Popen, end: threading.Event) -> None:
        """SIGSTOP to the process group while the general flag (or the voice one, PLI_GEN_DRAPEAU_VOIX)
        exists, SIGCONT when it disappears; a job that has yielded often works through a slice first (Equite)."""

        start_pause = 0.0
        while not end.wait(PAS_FLAG_S):
            general = bool(self.flag) and os.path.exists(self.flag)
            voice = bool(self.flag_voice) and os.path.exists(self.flag_voice)
            wanted = t.fairness.pause_wanted(general, voice, t.paused, time.monotonic())
            with self.lock_proc:
                if proc.poll() is not None:
                    break
                if self.halt.is_set() or t.cancelled:
                    wanted = False                           # the shutdown itself resumes the process
                if wanted and not t.paused:
                    if self._signal(proc, signal.SIGSTOP):
                        t.paused, t.pauses, start_pause = True, t.pauses + 1, time.monotonic()
                        t.fairness.pause_started(voice)
                elif not wanted and t.paused:
                    self._signal(proc, signal.SIGCONT)
                    t.paused = False
                    t.pause_seconds += time.monotonic() - start_pause
        with self.lock_proc:
            if t.paused:
                self._signal(proc, signal.SIGCONT)
                t.paused = False
                t.pause_seconds += time.monotonic() - start_pause

    @staticmethod
    def _signal(proc: subprocess.Popen, sig: int) -> bool:
        try:
            os.killpg(proc.pid, sig)                    # start_new_session: the process is the leader of its group
            return True
        except OSError:
            return False

    def _terminate(self, proc: subprocess.Popen) -> None:
        """Resumes the process (SIGCONT, a stopped process does not handle SIGTERM), then SIGTERM, then SIGKILL."""

        for sig, delay in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 5.0)):
            with self.lock_proc:
                if proc.poll() is not None:
                    return
                self._signal(proc, signal.SIGCONT)
                if not self._signal(proc, sig):
                    return
            try:
                proc.wait(timeout=delay)
                return
            except subprocess.TimeoutExpired:
                continue

    def stop(self) -> None:
        """Clean SIGTERM: the current process first (resumed if it is paused), then the queue."""

        with self.lock_proc:
            self.halt.set()
            proc = self.proc
        self.file.put(None)
        if proc is not None:
            self._terminate(proc)
        self.worker.join(15)
        _erase(self.flag_video)
        _erase(self.need_file)


def make_server(port: int, engine: Engine) -> ThreadingHTTPServer:
    class Manager(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def _send(self, code: int, body: bytes, type_: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", type_)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, loaded: dict) -> None:
            self._send(code, json.dumps(loaded, ensure_ascii=False).encode())

        def _error(self, code: int, type_: str, message: str) -> None:
            self._json(code, {"error": {"type": type_, "message": message}})

        def _travail(self, path: str):
            m = re.match(r"^/v1/videos/([^/]+)(/content)?$", path)
            if not m:
                self._error(404, "inconnu", f"chemin inconnu : {path}")
                return None, None
            t = engine.jobs.get(m.group(1)) if RE_ID.match(m.group(1)) else None
            if t is None:
                self._error(404, "travail_inconnu", f"unknown video: {m.group(1)}")
                return None, None
            return t, m.group(2)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("/health", "/sante"):
                return self._json(200, {"ok": True, "busy": engine.busy(), "ssd_streaming": engine.ssd_streaming})
            if path == "/activite":
                return self._json(200, engine.activity.view())
            if path in ("/memory", "/memoire"):       # PLI 7: h3 runs in its own process; its weights are its fixed part
                return self._json(200, {"fixed_bytes": 0, "soft_bytes": 0})
            t, content = self._travail(path)
            if t is None:
                return
            if not content:
                return self._json(200, engine.view(t))
            if t.status != "completed":
                return self._error(409, "pas_pret", f"the video is « {t.status} »")
            try:
                with open(engine._path(t.id, ".mp4"), "rb") as f:
                    data = f.read()
            except OSError:
                return self._error(410, "fichier_absent", "the MP4 file no longer exists")
            self._send(200, data, "video/mp4")

        def do_DELETE(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(min(length, BODY_LIMIT))
            t, content = self._travail(self.path.split("?", 1)[0].rstrip("/"))
            if t is None:
                return
            if content:
                return self._error(405, "methode", "DELETE applies to /v1/videos/{id}")
            if t.status in FINIS:
                engine.delete(t.id)
                return self._json(200, {"id": t.id, "object": "video.deleted", "deleted": True})
            engine.cancel(t.id)
            self._json(200, engine.view(t))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > BODY_LIMIT:
                self.close_connection = True
                return self._error(413, "trop_gros", "body too large")
            raw = self.rfile.read(length) if length else b""
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/annuler":
                return self._json(200, {"annulee": engine.cancel()})
            if path == "/reduire":       # PLI 7: nothing to give back while h3 runs (a mode switch needs h3's channel)
                return self._json(200, {"released_bytes": 0, "fixed_bytes": 0, "soft_bytes": 0})
            if path != "/v1/videos":
                return self._error(404, "inconnu", f"chemin inconnu : {self.path}")
            try:
                body = compat_keys.english(json.loads(raw or b"{}"), warn=False)
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._error(400, "invalid_request_error", "the body must be a JSON object")
            try:
                req = (self.headers.get("X-PLI-Req") or "").strip()
                from pli.gen import media_origin
                t = engine.create(body, general_loaded=self.headers.get("X-PLI-General", "") == "charge",
                                 req=req if RE_REQ.match(req) else None, origin=media_origin.read(self.headers))
            except RequestError as exc:
                return self._error(exc.code, exc.type, exc.message)
            self._json(202, engine.view(t))

    server = ThreadingHTTPServer(("127.0.0.1", port), Manager)
    server.daemon_threads = True
    return server


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--catalog", "--catalogue", default="")
    p.add_argument("--h3", default="")
    p.add_argument("--model", "--modele", dest='model', default="")
    p.add_argument("--outputs", "--sorties", dest="outputs", required=True)
    p.add_argument("--ssd-streaming", choices=("oui", "non"), default=None,
                   help="replaces « ssd_streaming » from the catalog (catalog default: yes)")
    p.add_argument("--available-memory-gb", "--memoire-disponible-go", dest='available_memory_gb', type=float, default=None,
                   help="imposed available memory (tests); otherwise vm_stat outside --simuler, no check in --simuler")
    p.add_argument("--simulate", "--simuler", action="store_true", dest='simuler')
    a = p.parse_args()
    if a.catalog:
        cat = load_catalog(a.catalog)
    else:
        if not a.simuler and not (a.h3 and a.model):
            p.error("--catalog, or --h3 and --model, are required outside of --simulate")
        cat = simple_catalog(a.h3, a.model)
    if not a.simuler and not cat["h3"]:
        p.error("video catalogue: « h3 » (path to the executable) is required outside of --simuler")
    memory = (lambda: int(a.available_memory_gb * GB)) if a.available_memory_gb is not None else None
    engine = Engine("", "", a.outputs, a.simuler, catalog=cat,
                    ssd_streaming=None if a.ssd_streaming is None else a.ssd_streaming == "oui",
                    available_memory=memory)
    server = make_server(a.port, engine)

    def end(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, end)
    signal.signal(signal.SIGINT, end)
    try:
        server.serve_forever()
    finally:
        engine.stop()
        server.server_close()


if __name__ == "__main__":
    main()
