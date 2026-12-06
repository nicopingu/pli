"""PLI 5 audio child process: voice synthesis (OpenAI /v1/audio/speech) and transcription (/v1/audio/transcriptions).

    VENV_MLX_AUDIO/bin/python child_audio.py --port N [--voix catalogue.json] [--simuler]

Standalone file: standard library, numpy and mlx_audio (imported only outside --simuler). It does not import
pli, because the mlx-audio venv ships a different mlx than the server's.

Voices: a JSON catalog name -> {"modele": "drama3" | "kokoro" | "qwen3tts", "repo": ..., ...}
  drama3   : "references": [[wav, txt], ...]  (cloning by references: a recording and its text)
  kokoro   : "voice", "lang_code"
  tiny-voca: "dossier" required (shyrka-tiny-voca.onnx + .json), "python" (venv tiny-voca), "fils" (onnxruntime threads, 4);
             CPU, private model of Shyrka, run by tiny_voca_child.py in a child process, reloaded when the files change.
  qwen3tts : "repo" required, "voice" and "lang_code", or "references" (a single pair)
Only one synthesis model is loaded at a time; the previous one is unloaded upon change. The transcription
(Qwen3-ASR 0.6B) has its own model, lightweight, kept in memory once loaded.

Memory: "memoire_go" per voice (default per model: MEMOIRE_GO_DEFAUT). Before loading a model, the child compares the
available memory (vm_stat) to this need and responds 503 {"error": {"type": "memoire"}} without loading. The buffer cache
cache is limited (--cache-limit-go, default 2) and cleared after each load and each generation.

Preemption: as long as the PLI_GEN_DRAPEAU file exists, the child waits between produced chunks (Kokoro, Qwen3-TTS) and
all FRAMES_ENTRE_ATTENTES frames of Drama 3. The number of wait steps is returned in the X-PLI-Waits header.

A single MLX thread: loading, generation, transcription and unloading all run on a single-threaded executor
(Moteur.executer). MLX streams belong to the thread that creates them: a model loaded in one request's HTTP thread and reused
in another's raises "There is no Stream(cpu, N) in current thread". HTTP threads wait for the result;
two requests (including voice and transcription) therefore pass one after the other.

Cancellation: POST /annuler (empty body) cancels the request currently running. The child sees it at the next wait
(between two chunks or frames, during the flag wait, between two loading batches) and responds 499
{"error": {"type": "annulee"}} to that request; /annuler responds 200 {"annulee": true|false}. 499 ("client closed", usage of
nginx) rather than 409: the caller gave up, there is no state conflict. Transcription is interrupted only before
loading and before generate: a generate call is a single block of mlx_audio.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

# PLI 7.7: started with -I from the mlx-audio venv, the child finds pli.compat_keys beside this file
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.isdir(os.path.join(_SRC, "pli")) and _SRC not in sys.path:
    sys.path.append(_SRC)
from pli import compat_keys  # noqa: E402

# PLI 7.7: started with -I from the mlx-audio venv, the child finds pli.compat_keys beside this file
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.isdir(os.path.join(_SRC, "pli")) and _SRC not in sys.path:
    sys.path.append(_SRC)
from pli import compat_keys  # noqa: E402

import numpy as np

DEPOTS = {
    "drama3": "mlx-community/fish-audio-drama-3-4bit",
    "kokoro": "mlx-community/Kokoro-82M-bf16",
}
TTS_MODELS = ("drama3", "kokoro", "qwen3tts", "tiny-voca")
DEFAULT_ASR = "mlx-community/Qwen3-ASR-0.6B-8bit"
# Default voice in code: Kokoro only (no cloned voice, no machine path). The voice catalog (--voix)
# chooses its own by its "defaut" key: {"drama3": NOM, "kokoro": NOM, "*": NOM}; "*" is used when the request
# names neither a voice nor a known synthesis model. A voice can keep old names: "alias": [ANCIEN, ...].
DEFAULT_VOICE = {"kokoro": "kokoro-siwis", "*": "kokoro-siwis"}
DEFAULT_CATALOG = {
    "kokoro-siwis": {"model": "kokoro", "voice": "ff_siwis", "lang_code": "f"},
    "kokoro-en": {"model": "kokoro", "voice": "af_heart", "lang_code": "a"},
    "kokoro-en-m": {"model": "kokoro", "voice": "am_michael", "lang_code": "a"},
}
# Qwen3-ASR compares the language (case-insensitive) to its full names (qwen3_asr.py:935-940): ISO codes are translated here.
LANGUES = {
    "fr": "French", "en": "English", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "nl": "Dutch", "ru": "Russian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "ar": "Arabic",
    "tr": "Turkish", "hi": "Hindi", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "id": "Indonesian", "th": "Thai",
    "vi": "Vietnamese", "ms": "Malay", "fa": "Persian",
}
BODY_LIMIT = 256 * 1024**2
GB = 1024**3
# memory requirement (Go) of the model, measured on an M1 Ultra 64 GB; "memoire_go" in the voice replaces it.
# Drama 3 4 bits: 22.4 GiB of parameters (backbone Qwen3.5-MoE 19.3, tower 1.4, codec 1.75), MLX active 22.4 after
# loading, 23.4 to 24 with transcription, peak 27.5 during a voice, cache 0 (gen5-maudio1 of 11/14/2026): 24.
DEFAULT_MEMORY_GB = {"drama3": 24.0, "kokoro": 3.0, "qwen3tts": 7.0, "tiny-voca": 1.0}
DEFAULT_CACHE_LIMIT_GB = 2.0
# First load: weights evaluated in chunks of this size (Mo) instead of a full model mx.eval
# (mlx_audio/utils.py:449-450, 20 GB at once for Drama 3) ; 0 = original loading.
DEFAULT_LOADING_CHUNK_MB = 1024
MAX_WAIT_S = 600.0                 # a flag never removed does not block the child process forever
WAIT_STEP_S = 0.02
FRAMES_ENTRE_ATTENTES = 8             # Drama 3: a flag wait every 8 frames (about 0.36 s of audio: 22 frames/s measured on 15/11/2026)



def wav_duration(path: str) -> float | None:
    """PLI 7.6.15 (Nicolas 02/12: speed on the audio cards): length in seconds of a WAV input, None for other formats."""

    try:
        with wave.open(path, "rb") as w:
            return round(w.getnframes() / float(w.getframerate()), 2) if w.getframerate() else None
    except (wave.Error, EOFError, OSError):
        return None

def evaluate_by_chunks(mx, model, chunk_bytes: int, entre=None, progress=None) -> int:
    """Evaluates the model's lazy parameters in batches of at most morceau_octets, cache cleared after each batch.

    mx.load is lazy (MLX 0.32: nothing is read before evaluation): load_model(lazy=True) reads no weights,
    and the loading peak no longer exceeds the model plus one batch. To be called in the thread that loaded the model
    (lazy arrays are bound to its stream). entre() is called between two batches (wait for the general's flag).
    progres(done, total) after each batch (total = number of batches, counted first). Returns the number of batches."""

    from mlx.utils import tree_flatten
    parameters = [p for _, p in tree_flatten(model.parameters())]
    total, size = 0, 0
    for p in parameters:                      # same cut as below, only to know how many batches there will be
        size += p.nbytes
        if size >= chunk_bytes:
            total, size = total + 1, 0
    total += 1 if size else 0
    batch: list = []
    size = n = 0
    for p in parameters:
        batch.append(p)
        size += p.nbytes
        if size >= chunk_bytes:
            mx.eval(*batch)
            batch, size, n = [], 0, n + 1
            mx.clear_cache()
            if progress is not None:
                progress(n, total)
            if entre is not None:
                entre()
    if batch:
        mx.eval(*batch)
        n += 1
        mx.clear_cache()
        if progress is not None:
            progress(n, total)
    return n


class ClientError(Exception):
    """Invalid request: response 400."""


class Cancelled(Exception):
    """The current request was cancelled by POST /annuler: response 499."""


class InsufficientMemory(Exception):
    """Available memory lower than the model's need: response 503, nothing is loaded."""


# ---------------------------------------------------------------- memory and flag (copied from supervisor.py: the child is standalone)

def analyser_vm_stat(text: str) -> int:
    """Recoverable memory in bytes according to vm_stat: free + inactive + speculative + purgeable pages."""

    size = re.search(r"page size of (\d+) bytes", text)
    if not size:
        raise ValueError("taille de page absente de vm_stat")
    pages = 0
    for line in text.splitlines():
        m = re.match(r"\s*Pages (free|inactive|speculative|purgeable):\s+(\d+)\.?\s*$", line)
        if m:
            pages += int(m.group(2))
    return pages * int(size.group(1))


def system_available_memory() -> int:
    if shutil.which("vm_stat"):
        output = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10, check=True,
                                env={**os.environ, "LC_ALL": "C"}).stdout
        return analyser_vm_stat(output)
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("unavailable memory unreadable")


def wait_flag(flag: str, *, max_s: float = MAX_WAIT_S, pas: float = WAIT_STEP_S, halt=None) -> int:
    """Waits as long as the flag file exists; returns the number of wait steps (0 if the path is free).
    arret() vrai interrompt l'attente."""

    if not flag:
        return 0
    start, n = time.monotonic(), 0
    while os.path.exists(flag) and time.monotonic() - start < max_s:
        if halt is not None and halt():
            break
        n += 1
        time.sleep(pas)
    return n


# ---------------------------------------------------------------- multipart analysis

def analyser_multipart(content_type: str, body: bytes) -> list[dict]:
    """Parts of a multipart/form-data body: [{"nom", "fichier" (name or None), "type", "donnees"}].

    Written by hand (the cgi module no longer exists in Python 3.13). The content of the parts remains in bytes.
    """

    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.I)
    if not m or "multipart/" not in content_type.lower():
        raise ClientError("multipart/form-data body expected")
    sep = b"--" + (m.group(1) or m.group(2)).encode("latin-1")
    # the delimiter is followed by « -- » (end) or a line break: a content starting the same way does not cut
    chunks = re.split(rb"\r\n" + re.escape(sep) + rb"(?=--|[ \t]*\r\n)", b"\r\n" + body)
    parts = []
    for chunk in chunks[1:]:
        if chunk.startswith(b"--"):            # final delimiter
            break
        chunk = re.sub(rb"^[ \t]+", b"", chunk)
        if not chunk.startswith(b"\r\n"):
            raise ClientError("malformed multipart")
        header, hit, data = chunk[2:].partition(b"\r\n\r\n")
        if not hit:
            raise ClientError("malformed multipart: part without end of headers")
        champs: dict[str, str] = {}
        for line in header.decode("utf-8", "replace").split("\r\n"):
            key, _, val = line.partition(":")
            champs[key.strip().lower()] = val.strip()
        available = champs.get("content-disposition", "")
        name = re.search(r'\bname="([^"]*)"', available)
        file = re.search(r'\bfilename="([^"]*)"', available)
        parts.append({"name": name.group(1) if name else "", "file": file.group(1) if file else None,
                        "type": champs.get("content-type", ""), "data": data})
    return parts


# ---------------------------------------------------------------- WAV

def encoder_wav(audio: np.ndarray, rate: int) -> bytes:
    x = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2")
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return tampon.getvalue()


# ---------------------------------------------------------------- activity (supervisor /health, event log)

# --- Equite (verbatim copy in child_audio.py and child_image.py, which run as scripts; edit pli/server/fairness.py first) ---
class Fairness:
    """Work that keeps yielding ends up working through (Nicolas, 25/11/2026 0 h 43 and 0 h 51).

    Each time the work yields (a video paused for the general model, a background prompt preempted for a foreground
    request) it gains a point. From ``points`` points on it no longer yields at once: it goes on for a time slice, then
    yields; the next slice is twice as long (up to ``tranche_max_s``). A voice (video: PLI_GEN_DRAPEAU_VOIX) and a
    level-1 request (text) always take the place at once. ``<PREFIX>=0`` turns this off.
    """

    def __init__(self, points: int = 3, slice_s: float = 30.0, slice_max_s: float = 600.0, active: bool = True) -> None:
        self.threshold, self.slice_max_s, self.active = max(0, int(points)), float(slice_max_s), bool(active)
        self.points, self.slice_s, self.start = 0, float(slice_s), None
        self.slice_finished = False

    @classmethod
    def from_env(cls, prefix: str = "PLI_GEN_EQUITE") -> "Fairness":
        """PLI_GEN_EQUITE (video) or PLI_EQUITE (text), with _POINTS, _TRANCHE_S and _TRANCHE_MAX_S."""

        env = os.environ
        if prefix == "PLI_EQUITE":
            return cls(int(env.get("PLI_EQUITE_POINTS", "3")), float(env.get("PLI_EQUITE_TRANCHE_S", "30")),
                       float(env.get("PLI_EQUITE_TRANCHE_MAX_S", "600")), env.get("PLI_EQUITE", "1") != "0")
        return cls(int(env.get("PLI_GEN_EQUITE_POINTS", "3")), float(env.get("PLI_GEN_EQUITE_TRANCHE_S", "30")),
                   float(env.get("PLI_GEN_EQUITE_TRANCHE_MAX_S", "600")), env.get("PLI_GEN_EQUITE", "1") != "0")

    def pause_wanted(self, general: bool, voice: bool, paused: bool, now: float) -> bool:
        if voice:
            return True
        if not general:
            self.start, self.slice_finished = None, False
            return False
        if paused:
            return True                                  # paused until the general model is idle
        if not self.active or self.points < self.threshold:
            return True
        if self.start is None:
            self.start = now                       # the job works through this slice
        if now - self.start < self.slice_s:
            return False
        self.slice_finished = True
        return True

    def pause_started(self, voice: bool) -> None:
        if voice:
            return
        self.points += 1
        self.start = None
        if self.slice_finished:                            # a slice was used: the next one is twice as long
            self.slice_s = min(self.slice_s * 2, self.slice_max_s)
            self.slice_finished = False

    def view(self) -> dict:
        return {"points": self.points, "slice_s": round(self.slice_s, 1), "privilege": self.active and self.points >= self.threshold}
# --- end of the Equite copy ---


# --- Activity (verbatim copy in child_audio.py and child_image.py; edit pli/gen/activity.py first) ---
class Activity:
    EVENT_STEP_S = 1.0
    SORTIES = {"chargement": "gen_load_end", "fusion_lora": "gen_lora_end"}
    INPUTS = {"chargement": "gen_load_start", "fusion_lora": "gen_lora_start", "calcule": "gen_start"}

    def __init__(self, family: str, events_path: str | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.family = family
        self.path = os.environ.get("PLI_EVENTS", "").strip() if events_path is None else events_path
        self._h = clock
        self._lock = threading.Lock()
        self._d: dict[str, Any] = {"state": "pret", "task": None, "real_model": None, "model_path": None,
                                   "voice": None, "lora": [], "step": None, "since": clock(), "req": None,
                                   "stt_model": None}           # PLI 7.6: the transcription model held beside the voice
        self._start_request = clock()
        self._start_state = clock()
        self._last_step = 0.0

    def view(self) -> dict[str, Any]:
        with self._lock:
            d = dict(self._d)
            d["lora"] = list(d["lora"])
            d["step"] = dict(d["step"]) if d["step"] else None
            return d

    def request(self, req: str | None, task: str, real_model: str | None = None, model_path: str | None = None,
                lora: Any = (), voice: str | None = None) -> str:
        """A request starts: its task and the model that will work. Returns its identifier."""

        with self._lock:
            req = req or "gen-" + uuid.uuid4().hex[:12]
            self._d.update(req=req, task=task, real_model=real_model, model_path=model_path, voice=voice,
                           lora=list(lora), step=None)
            self._start_request = self._h()
            self._last_step = 0.0
        return req

    def stt(self, name: str | None) -> None:
        """PLI 7.6: the transcription model loaded in the child (None: none); the dashboard shows it as its own card."""

        with self._lock:
            self._d["stt_model"] = name

    def model(self, reel: str | None, path: str | None = None, lora: Any = (), voice: str | None = None) -> None:
        """The model really loaded in the child (None: nothing loaded)."""

        with self._lock:
            self._d.update(real_model=reel, model_path=path, lora=list(lora), voice=voice)

    def state(self, new: str, step: dict[str, Any] | None = None) -> None:
        with self._lock:
            old, now = self._d["state"], self._h()
            duration = now - self._start_state
            if old == new:
                if step is not None:
                    self._d["step"] = step
                return
            self._d.update(state=new, since=now, step=step)
            self._start_state = now
        if old in self.SORTIES:
            self._ev(self.SORTIES[old], duration=duration)
        if new in self.INPUTS:
            self._ev(self.INPUTS[new])

    def step(self, name: str, done: int, total: int | None = None) -> None:
        with self._lock:
            self._d["step"] = {"name": name, "done": int(done), "total": None if total is None else int(total)}
            now = self._h()
            if now - self._last_step < self.EVENT_STEP_S:
                return
            self._last_step = now
        self._ev("gen_step")

    def end(self, job_status: str = "ok", **champs: Any) -> None:
        """The request ends: ok, annulee, refusee or echec (champs: octets, type...)."""

        with self._lock:
            old, now = self._d["state"], self._h()
            state_duration, duration = now - self._start_state, now - self._start_request
            context = dict(self._d)
            self._d.update(state="pret", since=now, step=None, req=None)
            self._start_state = now
        if old in self.SORTIES:
            self._ev(self.SORTIES[old], context, duration=state_duration, interrompu=True)
        action = {"ok": "gen_done", "annulee": "gen_cancelled", "refusee": "gen_refused"}.get(job_status, "gen_failed")
        self._ev(action, context, duration=duration, **champs)

    @contextmanager
    def follow(self, req: str | None, task: str, **model: Any):
        """One request from start to end: the exception that leaves the block decides how it ends (the caller calls
        fin("ok", octets=...) itself when it has the size; otherwise the end of the block does)."""

        self.request(req, task, **model)
        try:
            yield self
        except BaseException as exc:
            if self.view()["req"] is not None:
                name = type(exc).__name__
                if name == "Cancelled":
                    self.end("annulee")
                elif name in ("InsufficientMemory", "ClientError", "RequestError"):
                    self.end("refusee", type=getattr(exc, "type", None) or ("memoire" if name == "InsufficientMemory" else "requete"))
                else:
                    self.end("echec", type=name)
            raise
        else:
            if self.view()["req"] is not None:
                self.end("ok")

    def _ev(self, action: str, context: dict[str, Any] | None = None, **champs: Any) -> None:
        if not self.path:
            return
        try:
            c = context or self.view()
            d: dict[str, Any] = {"t": round(self._h(), 3), "m": c["real_model"] or "", "a": action, "req": c["req"],
                                 "family": self.family, "task": c["task"], "real_model": c["real_model"],
                                 "lora": c["lora"]}
            if action == "gen_step":
                d["step"] = c["step"]
            for key, value in champs.items():
                d[key] = round(value, 3) if isinstance(value, float) else value
            line = json.dumps({k: v for k, v in d.items() if v is not None}, ensure_ascii=False,
                               separators=(",", ":")) + "\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
        except Exception:  # noqa: BLE001 - the log never makes a request fail
            pass
# --- end of Activity ---


def short_path(path: str | None) -> str | None:
    """Short name of a model: a Hugging Face repository as is, a folder of the machine by its last name only."""

    if not path:
        return None
    return os.path.basename(path.rstrip("/")) if path.startswith(("/", "~")) else path


def asr_name(depot: str) -> str:
    """Catalog-like name of a transcription repository: mlx-community/Qwen3-ASR-0.6B-8bit -> qwen3-asr-0.6b."""

    return re.sub(r"-\d+bit$", "", os.path.basename(depot.rstrip("/")).lower())


def request_id(en_tetes) -> str | None:
    """X-PLI-Req header of the supervisor (the identifier of the events), if it looks like one."""

    value = (en_tetes.get("X-PLI-Req") or "").strip()
    return value if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value) else None


# ---------------------------------------------------------------- tiny-voca

class TinyVoca:
    """Child process of the tiny-voca voice (tiny_voca_child.py, onnxruntime on CPU, its own venv). It reloads the model
    itself when the files of the export folder change (re-export by the Shyrka conversation): nothing to restart."""

    def __init__(self, voice: dict) -> None:
        directory = voice.get("directory")
        if not directory:
            raise ClientError(f"voice « {voice['_nom']} » : « dossier » missing for model tiny-voca")
        self.key = (os.path.expanduser(directory), voice.get("python"), int(voice.get("threads", 4)))
        python = os.path.expanduser(voice.get("python") or "~/venvs/tiny-voca/bin/python")
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny_voca_child.py")
        self.proc = subprocess.Popen([python, "-I", script, "--dossier", self.key[0], "--fils", str(self.key[2])],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        ready = self._line()
        if not ready.get("pret"):
            self.close()
            raise RuntimeError(f"tiny-voca : {ready}")

    def _line(self) -> dict:
        raw = self.proc.stdout.readline()
        if not raw:
            raise RuntimeError("tiny-voca : the child process stopped")
        return json.loads(raw)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def synthesis(self, text: str, speed: float):
        try:
            self.proc.stdin.write((json.dumps({"text": text, "speed": speed}) + "\n").encode())
            self.proc.stdin.flush()
            tete = self._line()
            if "error" in tete:
                raise RuntimeError(f"tiny-voca : {tete["error"]}")
            nbytes, n = b"", int(tete["n"]) * 4
            while len(nbytes) < n:
                block = self.proc.stdout.read(n - len(nbytes))
                if not block:
                    raise RuntimeError("tiny-voca : the child process stopped")
                nbytes += block
        except (OSError, ValueError, RuntimeError):
            self.close()
            raise
        return np.frombuffer(nbytes, dtype="<f4").astype(np.float32), int(tete["rate"])

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ---------------------------------------------------------------- moteurs

class Engine:
    """Common base: preemption by the flag, count of waits per request, memory check before loading."""

    simulated = False

    def __init__(self, flag: str = "", available_memory=None) -> None:
        self.flag = flag
        self.available_memory = available_memory or system_available_memory
        self.activity = Activity("audio")       # read by the supervisor (GET /activite) and written to the events
        self._local = threading.local()
        # a single thread for everything MLX does (streams bound to the thread); HTTP threads wait for the result
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self._lock_annulation = threading.Lock()
        self._numero = 0
        self._courante: int | None = None     # number of the request currently running on the MLX thread
        self._cancelled: int | None = None      # number cancelled by /annuler

    def request_start(self) -> None:
        self._local.waits = 0
        self._local.fairness = Fairness.from_env("PLI_GEN_EQUITE")   # PLI 6.1.1: one per request

    def request_waits(self) -> int:
        return getattr(self._local, "waits", 0)

    def executer(self, function, *args):
        """Executes fonction(*args) on the unique MLX thread and waits for its result (exceptions propagate as is).
        Flag waits counted per request are reported to the calling thread (attentes_demande)."""

        def work():
            with self._lock_annulation:
                self._numero += 1
                self._courante = self._numero
            self.request_start()
            try:
                return function(*args), self.request_waits()
            finally:
                with self._lock_annulation:
                    self._courante = self._cancelled = None

        result, waits = self._executor.submit(work).result()
        self._local.waits = waits
        return result

    # PLI 7: memory negotiated with the supervisor (GET /memoire, POST /reduire)
    def memory(self) -> dict[str, int]:
        """Fixed part (loaded weights, MLX active memory) and flexible part (MLX buffer cache) of this child."""

        mx = self._mx_if_loaded()
        if mx is None:
            return {"fixed_bytes": 0, "soft_bytes": 0}
        return {"fixed_bytes": int(mx.get_active_memory()), "soft_bytes": int(mx.get_cache_memory())}

    def reduce(self, nbytes: int) -> dict[str, int]:
        """Gives back the flexible part: the MLX buffer cache, then the transcription model, on the MLX thread and only
        when it is idle (a request running keeps everything; the supervisor then looks elsewhere)."""

        if self._mx_if_loaded() is None or self._courante is not None:
            return {"released_bytes": 0, **self.memory()}
        return self.executer(self._reduce_mlx, int(nbytes))[0]

    def _reduce_mlx(self, nbytes: int) -> dict[str, int]:
        mx = self._mx()
        before = int(mx.get_cache_memory()) + int(mx.get_active_memory())
        mx.clear_cache()
        render = before - int(mx.get_cache_memory()) - int(mx.get_active_memory())
        if nbytes > render and getattr(self, "asr", None) is not None:
            import gc
            self.asr = None                  # kept once loaded (light): it comes back at the next transcription
            self.activity.stt(None)
            gc.collect()
            mx.clear_cache()
        after = int(mx.get_cache_memory()) + int(mx.get_active_memory())
        return {"released_bytes": max(0, before - after), **self.memory()}

    def _mx_if_loaded(self):
        if "mlx.core" not in sys.modules or not hasattr(self, "_mx"):
            return None
        return self._mx()

    def cancel(self) -> bool:
        """Cancels the request currently running; false if there is none (already finished: nothing to do)."""

        with self._lock_annulation:
            if self._courante is None:
                return False
            self._cancelled = self._courante
            return True

    def annulation_requested(self) -> bool:
        with self._lock_annulation:
            return self._cancelled is not None and self._cancelled == self._courante

    def check(self) -> None:
        if self.annulation_requested():
            raise Cancelled("request cancelled")

    def wait(self) -> None:
        self.check()
        e = getattr(self._local, "fairness", None)
        busy = bool(self.flag) and os.path.exists(self.flag)
        if e is not None and busy and not e.pause_wanted(True, False, False, time.monotonic()):
            return                                     # PLI 6.1.1: a long voice that yielded often works through a slice
        if e is not None and busy:
            e.pause_started(False)
        elif e is not None:
            e.pause_wanted(False, False, False, time.monotonic())
        self._local.waits = self.request_waits() + wait_flag(self.flag, halt=self.annulation_requested)
        self.check()

    def check_memory(self, voice: dict) -> None:
        """Raises ErreurMemoire if available memory is below the model's requirement. An unreadable value does not refuse."""

        need = float(voice.get("memory_gb", DEFAULT_MEMORY_GB[voice["model"]])) * GB
        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001
            return
        if free < need:
            raise InsufficientMemory(f"insufficient memory to load {voice['model']} : {free / GB:.1f} GB available, "
                                f"{need / GB:.1f} GB required")


MAX_WORD_LIST = 40       # words
MAX_WORD_CHARS = 40    # characters per word


def word_list(prompt: str) -> list[str] | None:
    """The OpenAI "prompt" of a transcription when it is a list of names (comma or newline separated, no sentence), else None."""
    if not prompt or re.search(r"[.!?;:]\s|[.!?]$", prompt):
        return None
    words = [m.strip() for m in re.split(r"[,\n]", prompt) if m.strip()]
    if len(words) < 2 or len(words) > MAX_WORD_LIST:
        return None
    if any(len(m) > MAX_WORD_CHARS or len(m.split()) > 3 for m in words):
        return None
    return words


class SimEngine(Engine):
    """Replaces mlx_audio : sine wave for the voice (produced in pieces), fixed text for transcription."""

    simulated = True

    def __init__(self, flag: str = "", available_memory=None, chunk_duration: float = 0.0,
                 loading_duration: float = 0.0) -> None:
        super().__init__(flag, available_memory or (lambda: 1 << 50))  # simulated : real memory does not count
        self.chunk_duration, self.loading_duration = chunk_duration, loading_duration
        self.tts_key: str | None = None
        self.loads = 0
        self.fils_utilises: list[int] = []        # threading.get_ident() of each job call (tests)
        self.en_cours = 0
        self.max_en_cours = 0

    def _enter(self) -> None:
        self.fils_utilises.append(threading.get_ident())
        self.en_cours += 1
        self.max_en_cours = max(self.max_en_cours, self.en_cours)

    def synthesis(self, voice: dict, text: str, speed: float, options: dict):
        return self.executer(self._synthesis, voice, text, speed, options)

    def _synthesis(self, voice: dict, text: str, speed: float, options: dict):
        self._enter()
        try:
            return self._sim_synthesis(voice, text)
        finally:
            self.en_cours -= 1

    def _sim_synthesis(self, voice: dict, text: str):
        if self.tts_key != voice["model"]:
            self.tts_key = None                               # the previous one is unloaded before the measure, as in MoteurMlx
            self.check_memory(voice)
            self.activity.state("chargement", {"name": "poids", "done": 0, "total": None})
            time.sleep(self.loading_duration)
            self.tts_key = voice["model"]
            self.loads += 1
        self.activity.state("calcule")
        rate = 24000
        duration = min(5.0, max(0.2, 0.04 * len(text)))
        freq = 220.0 + 40.0 * (sum(map(ord, voice["_nom"])) % 8)
        t = np.arange(int(duration * rate)) / rate
        n = max(1, len(text) // 20)                          # one piece per 20-character chunk
        chunks = []
        for i, part in enumerate(np.array_split(t, n)):
            self.wait()
            time.sleep(self.chunk_duration)
            chunks.append((0.3 * np.sin(2 * np.pi * freq * part)).astype(np.float32))
            self.activity.step("segments", i + 1, n)
        return np.concatenate(chunks), rate

    def transcription(self, path: str, language: str | None, prompt: str | None = None) -> str:
        return self.executer(self._transcription, path, language, prompt)

    def _transcription(self, path: str, language: str | None, prompt: str | None = None) -> str:
        self._enter()
        try:
            self.check()
            self.activity.state("calcule")
            time.sleep(self.chunk_duration)
            self.check()
            if prompt:                                        # simulated: shows how the field reached the model
                words = word_list(prompt)
                return "simulated text [hotwords: " + " | ".join(words) + "]" if words else "simulated text [prompt: " + prompt + "]"
            return "simulated text"
        finally:
            self.en_cours -= 1


class MlxEngine(Engine):
    """Loads mlx_audio models on first request ; only one synthesis model at a time."""

    simulated = False

    def __init__(self, depot_asr: str, flag: str = "", available_memory=None,
                 cache_limit_gb: float = DEFAULT_CACHE_LIMIT_GB,
                 loading_chunk_mb: int = DEFAULT_LOADING_CHUNK_MB) -> None:
        super().__init__(flag, available_memory)
        self.depot_asr = depot_asr
        self.cache_limit_gb = cache_limit_gb
        self.loading_chunk_mb = loading_chunk_mb
        self.loading_batches = 0
        self._limit_set = False
        self.tts_key: tuple | None = None
        self.tts_model = None
        self.asr = None
        self.tiny: TinyVoca | None = None
        self.resident = 0                    # PLI 6.2: bytes of voice weights wired (catalogue « residente »)

    def _mx(self):
        """mlx.core, with the buffer cache limited before any loading (without a limit, it keeps tens of Go)."""

        import mlx.core as mx
        if not self._limit_set:
            if self.cache_limit_gb >= 0:
                mx.set_cache_limit(int(self.cache_limit_gb * GB))
            self._limit_set = True
        return mx

    def _empty(self) -> None:
        gc.collect()
        self._mx().clear_cache()

    # synthesis -------------------------------------------------
    def _depot(self, voice: dict) -> str:
        depot = voice.get("repo") or DEPOTS.get(voice["model"])
        if not depot:
            raise ClientError(f"voice « {voice['_nom']} » : « repo » missing for model {voice['model']}")
        return depot

    def unload_tts(self) -> None:
        if getattr(self, "resident", 0):
            self.resident = keep_resident(self._mx(), False)     # its weights go: nothing stays wired
        self.tts_model = None
        self.tts_key = None
        self._empty()

    def _load_tts(self, voice: dict):
        key = (voice["model"], self._depot(voice))
        if self.tts_key != key:
            if self.tts_model is not None:
                self.unload_tts()
            self.check_memory(voice)
            self.activity.state("chargement", {"name": "poids", "done": 0, "total": None})
            self._mx()                                      # cache limit set before the first loading
            from mlx_audio.tts.utils import load_model     # tts/utils.py:108
            if self.loading_chunk_mb > 0:
                # lazy=True : utils.py:449-450 evaluates nothing ; weights are read here in batches (peak of the first
                # loading : swap +0.7 to 1.4 Go with an mx.eval of all Drama 3, gen5-bench4 from 11/13).
                model = load_model(key[1], lazy=True)
                if voice["model"] == "drama3":
                    self.activity.step("preparation", 0, None)
                    self._preparer_drama3(model, voice)
                self.loading_batches = evaluate_by_chunks(
                    self._mx(), model, self.loading_chunk_mb * 1024**2, entre=self.wait,
                    progress=lambda done, total: self.activity.step("poids", done, total))
            else:
                model = load_model(key[1])
                if voice["model"] == "drama3":
                    self._preparer_drama3(model, voice)
            # utils.py:431-447: the "weights" dict (all safetensors, codec included) remains referenced until the return of
            # load_model and its freed buffers go into the MLX cache. Reloading takes as long as the first
            # loading (23.4 Go of active, gen5-maudio1) : the « 13 Go afterwards » of gen5-audio1 was an RSS, not the active.
            self._empty()
            if voice["model"] == "drama3":
                self._plug_preemption(model)
            self.tts_model = model
            self.tts_key = key
            self.resident = keep_resident(self._mx(), bool(voice.get("resident")))
        return self.tts_model

    @staticmethod
    def _references_drama3(voice: dict) -> tuple[list[str], list[str]]:
        """Paths and texts of the references, as _synthese passes them to generate (same voice cache key)."""

        refs = voice.get("references") or []
        return ([os.path.expanduser(r[0]) for r in refs],
                [open(os.path.expanduser(r[1]), encoding="utf-8").read().strip() for r in refs])

    def _preparer_drama3(self, model, voice: dict) -> None:
        """Before evaluating the backbone and tower weights (bench pli5-drama3-memoire from 11/15 : 29.70 -> 26.46 Go
        of maximum fingerprint with the cache limit, its identical sample-by-sample to the same seeds) :
        1. folded codec kernels evaluated, then weight_v and weight_g replaced by a scalar : only _folded serves
           inference (fish_s1_dac.py:148-164) ; -0.30 Go ;
        2. reference voice encoded by the codec while other weights are not read : the encoding peak
           (about 2.2 Go for 12 s of reference, more with a long reference) no longer adds to the weights ; -2.87 Go.
           drama3.py:198-226 keeps the encoded voice (voice cache, key = samples + text) : the following request does
           not re-encode it. Another Drama 3 voice requested later is encoded with weights loaded, as before."""

        mx = self._mx()
        codec = getattr(model, "codec", None)
        if codec is not None:
            plies = [m for m in codec.modules() if "_folded" in m]
            if plies:
                mx.eval(*[m["_folded"] for m in plies])
                for m in plies:
                    m.weight_v = mx.zeros((1,), dtype=m.weight_v.dtype)
                    m.weight_g = mx.zeros((1,), dtype=m.weight_g.dtype)
            mx.eval(codec.parameters())
            mx.clear_cache()
        paths, texts = self._references_drama3(voice)
        if paths and hasattr(model, "_voice"):
            encoded_voice = model._voice(paths, texts)
            mx.eval([c for _, c in encoded_voice.references])
            mx.clear_cache()

    def _plug_preemption(self, model) -> None:
        """Drama 3 produces its frames in modele._frames (drama3.py:406, called at 505) : a wait every N frames."""

        if not hasattr(model, "_frames"):
            return
        origin = model._frames
        wait = self.wait
        step = self.activity.step

        def _frames(*a, **k):
            for i, trame in enumerate(origin(*a, **k)):
                if i % FRAMES_ENTRE_ATTENTES == 0:
                    wait()
                step("trames", i + 1, None)
                yield trame

        object.__setattr__(model, "_frames", _frames)

    def synthesis(self, voice: dict, text: str, speed: float, options: dict):
        return self.executer(self._synthesis, voice, text, speed, options)

    def _synthesis(self, voice: dict, text: str, speed: float, options: dict):
        self.wait()      # gen5-bench3 : a reload during a general request cost 1k 35 j/s instead of 50
        if voice["model"] == "tiny-voca":
            return self._tiny_synthesis(voice, text, speed)       # CPU child process: the MLX model in memory stays as is
        model = self._load_tts(voice)
        args: dict = {"text": text}
        kind = voice["model"]
        refs = voice.get("references") or []
        if kind == "drama3":
            # fish_drama3/drama3.py:450 : speed != 1 raises ValueError ; voice and lang_code would be ignored
            if speed != 1.0:
                raise ClientError("Drama 3 does not set the speed (speed must be 1)")
            args["ref_audio"], args["ref_text"] = self._references_drama3(voice)
        elif kind == "kokoro":
            # kokoro/kokoro.py:295 : voice, speed, lang_code
            args.update(voice=voice.get("voice"), speed=speed, lang_code=voice.get("lang_code", "a"))
        else:
            # qwen3_tts/qwen3_tts.py:1151 : voice, lang_code, ref_audio, ref_text, speed
            args.update(speed=speed, lang_code=voice.get("lang_code", "auto"))
            if voice.get("voice"):
                args["voice"] = voice["voice"]
            if refs:
                args["ref_audio"] = os.path.expanduser(refs[0][0])
                args["ref_text"] = open(os.path.expanduser(refs[0][1]), encoding="utf-8").read().strip()
        if kind in ("drama3", "qwen3tts"):
            for k in ("temperature", "top_p"):
                if options.get(k) is not None:
                    args[k] = float(options[k])
        chunks, rate = [], 24000
        self.wait()
        self.activity.state("calcule")
        try:
            for r in model.generate(**args):      # GenerationResult : .audio (mx.array), .sample_rate
                chunks.append(np.array(r.audio, dtype=np.float32).reshape(-1))
                rate = r.sample_rate
                if kind != "drama3":               # Drama 3 counts its frames (_brancher_preemption)
                    self.activity.step("segments", len(chunks), None)
                self.wait()                    # entre deux morceaux (Kokoro, Qwen3-TTS, morceaux de texte de Drama 3)
        finally:
            self._empty()
        if not chunks:
            raise RuntimeError("no audio produced")
        return np.concatenate(chunks), rate

    def _tiny_synthesis(self, voice: dict, text: str, speed: float):
        if self.tiny is not None and not self.tiny.alive():
            self.tiny = None
        if self.tiny is None:
            self.check_memory(voice)
            self.activity.state("chargement", {"name": "poids", "done": 0, "total": None})
            self.tiny = TinyVoca(voice)
        self.activity.state("calcule")
        return self.tiny.synthesis(text, speed)

    # transcription --------------------------------------------
    def transcription(self, path: str, language: str | None, prompt: str | None = None) -> str:
        return self.executer(self._transcription, path, language, prompt)

    def _transcription(self, path: str, language: str | None, prompt: str | None = None) -> str:
        self.check()
        if self.asr is None:
            self.activity.state("chargement", {"name": "poids", "done": 0, "total": None})
            self._mx()
            from mlx_audio.stt.utils import load_model as charger_stt     # stt/utils.py:154
            self.asr = charger_stt(self.depot_asr)
            self.activity.stt(asr_name(self.depot_asr))
            self._empty()
        self.check()
        self.activity.state("calcule")
        # qwen3_asr.py:1243 : generate(audio, language=...) returns an STTOutput (.text)
        try:
            # The OpenAI "prompt" field becomes the Qwen3-ASR system_prompt (qwen3_asr.py:1246, _build_prompt:915): context and
            # names to recognise, e.g. the wake word. Without it the call is unchanged.
            if prompt:
                words = word_list(prompt)
                if words:
                    # Short list of names ("PLI, Shyrka, c3po"): hotwords, which mlx-audio folds into the system prompt as one
                    # "a, b, c" line, so the model sees a vocabulary and not a sentence it could repeat in the text.
                    return self.asr.generate(path, language=language, hotwords=words).text.strip()
                return self.asr.generate(path, language=language, system_prompt=prompt).text.strip()
            return self.asr.generate(path, language=language).text.strip()
        finally:
            self._empty()


# ---------------------------------------------------------------- serveur

class Catalog(dict):
    """Voices by name, including aliases (an alias returns its voice entry); ``defaut``: voice by model and « * »."""

    def __init__(self, voice: dict[str, dict] | None = None, default: dict[str, str] | None = None) -> None:
        super().__init__(voice or {})
        self.default = dict(default or {})

    def names(self) -> list[str]:
        """The names of the voices, without the aliases."""

        return sorted(n for n, v in self.items() if v.get("_nom", n) == n)

    def default_voice(self, model: str | None) -> str | None:
        """Voice of a request without « voice »: the requested model's, else « * »; the catalog comes before the code."""

        key = model if model in TTS_MODELS else "*"
        return self.default.get(key) or DEFAULT_VOICE.get(key)


def cap_cable(mx) -> int:
    """The most one process may wire (copied from pli/server/residency.py: this child does not import pli): the kernel's
    iogpu.wired_limit_mb when set, else Metal's recommended working set."""

    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    recommended = int(info.get("max_recommended_working_set_size", 0) or 0)
    try:
        output = subprocess.run(["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True,
                                timeout=5).stdout.strip()
        mb = int(output or 0)
    except (OSError, ValueError, subprocess.SubprocessError):
        mb = 0
    return min(recommended, mb * 1024**2) if mb > 0 else recommended


def keep_resident(mx, wanted: bool) -> int:
    """PLI 6.2 (Nicolas, 25/11/2026 13:47: macOS swapped the router almost whole): a voice marked « residente » in the
    catalogue has its weights wired (mx.set_wired_limit) right after loading, so macOS cannot swap them; another voice
    loaded later unwires them (limit 0). The bytes wired, 0 if none."""

    if not hasattr(mx, "set_wired_limit"):
        return 0
    try:
        if not wanted:
            mx.set_wired_limit(0)
            return 0
        mx.synchronize()
        limit = min(int(mx.get_active_memory()), cap_cable(mx))
        if limit <= 0:
            return 0
        mx.set_wired_limit(limit)
        print(f"[audio] {limit / 2**30:.1f} GiB of voice weights kept resident", flush=True)
        return limit
    except (ValueError, RuntimeError) as exc:     # a limit MLX refuses leaves the voice as it was: unwired
        print(f"[audio] wiring refused: {exc}", flush=True)
        return 0


def load_catalog(path: str | None) -> Catalog:
    """Voice catalog: {"voix": {NOM: {...}}, "defaut": {...}}; an object without « voix » is read as the list of voices."""

    default: dict = {}
    if path is None:
        raw = DEFAULT_CATALOG
    else:
        with open(path, encoding="utf-8") as f:
            data = compat_keys.english(json.load(f), path)
        if isinstance(data, dict) and "voice" in data:
            raw, default = data["voice"], data.get("default") or {}
        else:
            raw = data
    if not isinstance(raw, dict):
        raise ValueError("voice catalog: object expected")
    catalog = Catalog()
    for name, v in raw.items():
        if not isinstance(v, dict) or v.get("model") not in TTS_MODELS:
            raise ValueError(f"voice « {name} »: « modele » must be one of {', '.join(TTS_MODELS)}")
        if "memory_gb" in v and not (isinstance(v["memory_gb"], (int, float)) and v["memory_gb"] > 0):
            raise ValueError(f"voice « {name} »: « memoire_go » must be a positive number of GB")
        catalog[name] = {**v, "_nom": name}
    for name, v in raw.items():
        alias = v.get("alias", [])
        if isinstance(alias, str):
            alias = [alias]
        if not isinstance(alias, list) or not all(isinstance(a, str) and a for a in alias):
            raise ValueError(f"voice « {name} »: « alias » must be a list of names")
        for a in alias:
            if a in catalog:
                raise ValueError(f"voice « {name} »: alias « {a} » is already a voice or alias name")
            catalog[a] = catalog[name]
    if not isinstance(default, dict):
        raise ValueError("voice catalog: « defaut » must be an object {model or *: voice}")
    for key, voice in default.items():
        if key != "*" and key not in TTS_MODELS:
            raise ValueError(f"defaut: unknown key « {key} » (expected: {', '.join(TTS_MODELS)} or *)")
        if voice not in catalog:
            raise ValueError(f"defaut: voice « {voice} » missing from the catalog")
        if key != "*" and catalog[voice]["model"] != key:
            raise ValueError(f"defaut: « {voice} » is a {catalog[voice]['model']} voice, not {key}")
    catalog.default = default
    return catalog


def voice_names(catalog: dict) -> list[str]:
    return catalog.names() if isinstance(catalog, Catalog) else sorted(catalog)


def default_voice(catalog: dict, model: str | None) -> str | None:
    if isinstance(catalog, Catalog):
        return catalog.default_voice(model)
    key = model if model in TTS_MODELS else "*"
    return DEFAULT_VOICE.get(key)


def make_server(port: int, catalog: dict[str, dict], engine, *, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class Manager(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, code: int, body: bytes, type_: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", type_)
            for key, val in (extra or {}).items():
                self.send_header(key, str(val))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def _error(self, code: int, message: str, type_: str = "invalid_request_error") -> None:
            self._json(code, {"error": {"message": message, "type": type_}})

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/activite":
                self._json(200, engine.activity.view())
            elif self.path.split("?", 1)[0] in ("/memory", "/memoire"):
                self._json(200, engine.memory())
            elif self.path.split("?", 1)[0] in ("/health", "/sante"):
                key = getattr(engine, "tts_key", None)        # loaded synthesis model (read by the supervisor)
                self._json(200, {"ok": True, "simulated": engine.simulated, "mlx_audio_imported": "mlx_audio" in sys.modules,
                                 "tts_loaded": key[0] if key else None,
                                 "voice": voice_names(catalog),
                                 "default": {"*": default_voice(catalog, None),
                                            **{m: default_voice(catalog, m) for m in TTS_MODELS
                                               if default_voice(catalog, m)}},
                                 "memory_gb": {n: float(v.get("memory_gb", DEFAULT_MEMORY_GB[v["model"]]))
                                                for n, v in sorted(catalog.items()) if v.get("_nom", n) == n}})
            else:
                self._error(404, "inconnu")

        def _body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length > BODY_LIMIT:
                raise ClientError("body too large")
            return self.rfile.read(length) if length else b""

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                if path == "/v1/audio/speech":
                    self._speech(self._body())
                elif path == "/v1/audio/transcriptions":
                    self._transcriptions(self._body())
                elif path == "/annuler":
                    self._body()
                    self._json(200, {"annulee": engine.cancel()})
                elif path == "/reduire":
                    try:
                        nbytes = int((json.loads(self._body() or b"{}") or {}).get("nbytes") or 0)
                    except (ValueError, TypeError, AttributeError):
                        nbytes = 0
                    self._json(200, engine.reduce(nbytes))
                else:
                    self._error(404, "inconnu")
            except Cancelled as exc:
                self._error(499, str(exc), "annulee")
            except ClientError as exc:
                self._error(400, str(exc))
            except InsufficientMemory as exc:
                self._error(503, str(exc), "memoire")
            except Exception as exc:                       # noqa: BLE001 - any engine failure becomes a 500
                self._error(500, f"{type(exc).__name__}: {exc}", "server_error")

        def _speech(self, body: bytes) -> None:
            try:
                d = compat_keys.english(json.loads(body or b"{}"), warn=False)
            except ValueError:
                raise ClientError("invalid JSON body")
            if not isinstance(d, dict):
                raise ClientError("JSON body: object expected")
            text = d.get("input")
            if not isinstance(text, str) or not text.strip():
                raise ClientError("« input » (non-empty text) is required")
            model = d.get("model")
            voice_name = d.get("voice") or default_voice(catalog, model)
            if not voice_name:
                raise ClientError(f"no default {model} voice: specify « voice », or add "
                                   f"« defaut »: {{\"{model}\": NOM}} to the voice catalog")
            voice = catalog.get(voice_name)
            if voice is None:
                raise ClientError(f"unknown voice « {voice_name} » (available: {', '.join(voice_names(catalog))})")
            if model in TTS_MODELS and model != voice["model"]:
                raise ClientError(f"voice « {voice_name} » is a {voice['model']} voice, not {model}")
            fmt = d.get("response_format") or "wav"
            if fmt not in ("wav", "pcm"):
                raise ClientError("response_format: wav or pcm only")
            try:
                speed = float(d.get("speed") if d.get("speed") is not None else 1.0)
            except (TypeError, ValueError):
                raise ClientError("speed: number expected")
            depot = voice.get("repo") or DEPOTS.get(voice["model"])
            with engine.activity.follow(request_id(self.headers), "synthese", real_model=voice["model"],
                                        model_path=short_path(depot), voice=voice["_nom"]) as act:
                engine.request_start()
                audio, rate = engine.synthesis(voice, text, speed, d)
                attentes = engine.request_waits()
                extra = {"X-PLI-Waits": attentes, "X-PLI-Attentes": attentes}   # 7.7: Waits (Attentes of 7.6 one version)
                if fmt == "pcm":
                    output, type_ = (np.clip(audio, -1, 1) * 32767.0).astype("<i2").tobytes(), "audio/pcm"
                else:
                    output, type_ = encoder_wav(audio, rate), "audio/wav"
                act.end("ok", nbytes=len(output), audio_s=round(len(audio) / float(rate), 2) if rate else None)
            self._send(200, output, type_, extra)

        def _transcriptions(self, body: bytes) -> None:
            parts = analyser_multipart(self.headers.get("Content-Type", ""), body)
            champs = {p["name"]: p for p in parts}
            file = champs.get("file")
            if file is None or not file["data"]:
                raise ClientError("field « file » (audio) is required")
            language = champs.get("language", {}).get("data", b"").decode("utf-8", "replace").strip() or None
            if language:
                language = LANGUES.get(language.lower(), language)
            prompt = champs.get("prompt", {}).get("data", b"").decode("utf-8", "replace").strip()[:2000] or None
            suffix = os.path.splitext(file["file"] or "")[1] or ".wav"
            if not re.fullmatch(r"\.[A-Za-z0-9]{1,8}", suffix):
                suffix = ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(file["data"])
                name = f.name
            depot = getattr(engine, "depot_asr", DEFAULT_ASR)
            try:
                with engine.activity.follow(request_id(self.headers), "transcription",
                                            real_model=asr_name(depot), model_path=short_path(depot)) as act:
                    text = engine.transcription(name, language, prompt)
                    act.end("ok", nbytes=len(text.encode("utf-8")), audio_s=wav_duration(name))
            finally:
                os.unlink(name)
            self._json(200, {"text": text})

    return ThreadingHTTPServer((host, port), Manager)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--voices", "--voice", "--voix", dest="voice", default=None, help="JSON voice catalog (default: built-in voices)")
    p.add_argument("--asr", default=DEFAULT_ASR, help="Hugging Face repository of the transcription model")
    p.add_argument("--simulate", "--simuler", action="store_true", help="dummy models, without importing mlx_audio", dest='simuler')
    p.add_argument("--cache-limit-gb", "--cache-limit-go", dest='cache_limit_gb', type=float, default=DEFAULT_CACHE_LIMIT_GB,
                   help="MLX buffer cache limit in GB (negative: no limit)")
    p.add_argument("--available-memory-gb", "--memoire-disponible-go", dest='available_memory_gb', type=float, default=None,
                   help="imposed available memory (tests); otherwise read with vm_stat")
    p.add_argument("--chunk-duration", "--duree-morceau", dest='chunk_duration', type=float, default=0.0, help="--simuler: dummy duration of a track (s)")
    p.add_argument("--loading-chunk-mb", "--morceau-chargement-mo", dest='loading_chunk_mb', type=int, default=DEFAULT_LOADING_CHUNK_MB,
                   help="first loading of a voice: weights evaluated in batches of N MB (0: a single mx.eval)")
    a = p.parse_args()
    catalog = load_catalog(a.voice)
    flag = os.environ.get("PLI_GEN_DRAPEAU", "")
    memory = (lambda: int(a.available_memory_gb * GB)) if a.available_memory_gb is not None else None
    engine = (SimEngine(flag, memory, chunk_duration=a.chunk_duration) if a.simuler
              else MlxEngine(a.asr, flag, memory, a.cache_limit_gb, a.loading_chunk_mb))
    make_server(a.port, catalog, engine).serve_forever()


if __name__ == "__main__":
    main()
