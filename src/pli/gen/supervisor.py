"""Generation child process supervisor: on-demand launch, HTTP relay, unloading, memory guard, preemption.

Room for the voice assistant during a video (14/11/2026; PLI_GEN_CONFIG video_* keys, all off by
default): parallele_video (the general model allows only N generations at a time while a video job runs, recall
parallele given by memoire_general.brancher), reserve_voix (a video job starts only if memory also covers the
voice; the background returns what is missing to the general model), pause_voix (h3 paused during a voice or transcription).

PLI 5.6.4 (17/11/2026), when a child lacks memory, in this order (the 27B stays loaded as long as memory holds):
1. inactive families are stopped, then the general model frees its cache (as before);
2. room asked of the bench queue (PLI_GEN_CONFIG keys place_fichier and place_attente_s): the supervisor writes
   ``place_fichier`` (JSON: family, missing bytes, since), the queue's probe on the same Mac reads it and the queue
   pauses its shared passages that can resume (--pause reprise); the supervisor waits up to place_attente_s for the
   memory to come back. The file stays while a child launched this way is alive, touched every turn: the queue
   relaunches its passages a few minutes after it is gone;
3. the general model is set aside, if a ``mettre_de_cote`` callback is given: since PLI 5.7, by the generation
   service (gen/service.py), which unloads it whole through llama-swap and loads it again once the child is gone;
4. otherwise 503 « memoire », as before.

PLI 6.1.2 (25/11/2026), PLI_GEN_CONFIG key « pression_mise_de_cote » (off by default): when swap grows past
« pression_echange_mo » (2048 by default, PLI 6.1.3: swap growth alone, whatever the memory available) while a generation
runs next to the general model, the general model is set aside instead of stopping the
child (a video of 25 minutes was lost that way). The child is stopped as before if the set-aside cannot be done (no
callback, general model not loaded, a level 1 text request present, a failed attempt in the last minute). While it is
set aside, text requests wait in the gate; it comes back before the generation ends when text waits for it: at once for
level 1, after the generation's slice for the others (« pression_tranche_s », 120 by default, doubled at each such
return up to « pression_tranche_max_s », 600; back to the start once no generation set it aside any more).
"""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable
from pli import compat_keys

GB = 1024**3
MB = 1024**2
DEFAULT_RESERVE_GB = 6.0
SWAP_FAMILIES = ("audio", "image", "video")   # all families: an increase in swap stops the child process
# PLI 5.8.9: variables of the general model's environment that a child does not inherit (family key « env_removed »
# replaces the list; [] keeps everything). The 27B's larger MLX command buffers (pli-27b.env: 100 ops, 500 MB) raised
# the image child's MLX peak (measure in CHANGELOG 5.8.9).
ENV_RETIRE = {"image": ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")}
# voice need without « memoire_go » in its catalog (copy of fils_audio.MEMOIRE_GO_DEFAUT: the child process is autonomous)
VOICE_NEED_GB = {"drama3": 24.0, "kokoro": 3.0, "qwen3tts": 7.0, "tiny-voca": 1.0}


# PLI 7.8.0: the room wait ends when memory has not come back by ROOM_GAIN bytes for ROOM_STALL_S seconds
ROOM_GAIN = 512 * 1024 * 1024
ROOM_STALL_S = 15.0


@dataclass
class Family:
    """A generation child process: how to launch it, where it listens, its memory cost, when to unload it."""

    name: str
    argv: list[str]                         # child process command (argv list)
    port: int                               # port local (127.0.0.1)
    memory_bytes: int = 0                 # declared need, checked before launch
    unload_delay_s: float = 300.0         # inactivity after which the child process is stopped
    health_delay_s: float = 60.0             # maximum wait for GET /sante at startup
    relay_delay_s: float = 900.0           # maximum wait for the child process response
    health: Callable[[Family], bool] | None = None   # replaces the default GET /sante
    busy: Callable[[Family], bool] | None = None  # replaces reading « occupe » in the /sante response
    watch_swap: bool | None = None  # None: true for all families (FAMILLES_ECHANGE)
    reserve_bytes: int | None = None       # family-specific reserve; None: the supervisor's
    env_removed: tuple[str, ...] | None = None   # PLI 5.8.9: variables removed from the child's environment; None: ENV_RETIRE
    # PLI 7.2 (R4): one rule for keeping the model in memory. « toujours »: never stopped for inactivity, for a text
    # request or by the swap guard (the others give their flexible parts back first); « selon_memoire » (default): the
    # rules as before (delai_decharge_s, set-aside, swap guard); « a_la_demande »: stopped as soon as it is idle.
    keep_rule: str = "selon_memoire"
    stages: int | None = None               # stages kept in memory, for the engines that load by stages (PLI_GEN_ETAGES)


KEEP_RULES = ("toujours", "selon_memoire", "a_la_demande")


def unload_delay(fam: "Family") -> float:
    """Inactivity after which the child is stopped, under its keeping rule (inf: never)."""

    if fam.keep_rule == "toujours":
        return float("inf")
    if fam.keep_rule == "a_la_demande":
        return 0.0
    return float(fam.unload_delay_s)


# PLI 5.8.2 (not numbered yet): what /health says per family and what the event log gets (see gen/activity.py)
ACTIVITY_STATES = ("pret", "chargement", "fusion_lora", "calcule")     # the child's; arrete and demarrage are the supervisor's
ACTIVITY_DELAY_S = 0.4          # GET /activite of a child: it answers from its HTTP threads, a slow one is not waited for
ACTIVITY_VALID_S = 0.15        # a reading is reused for this long (several dashboards polling /health)
ACTIVITY_STALE_S = 30.0       # a child that does not answer: its last reading is still shown up to this age, marked


def task_of(family: str, method: str, path: str) -> str | None:
    """The task a creation request asks for (None for a reading, a cancellation or an unknown route)."""

    if method != "POST":
        return None
    route = path.split("?", 1)[0].rstrip("/")
    return {("audio", "/v1/audio/speech"): "synthese", ("audio", "/v1/audio/transcriptions"): "transcription",
            ("image", "/v1/images/generations"): "image", ("image", "/v1/images/edits"): "retouche",
            ("video", "/v1/videos"): "video"}.get((family, route))


def env_removed(fam: "Family") -> tuple[str, ...]:
    """Variables not passed to the family's child: its « env_removed » key, else ENV_RETIRE."""

    return tuple(fam.env_removed) if fam.env_removed is not None else ENV_RETIRE.get(fam.name, ())


def write_event(path: str, action: str, **champs: Any) -> None:
    """One line of the event file (same format as pli.additions.events.ev: t, m, a, req, then the fields; None left
    out). Nothing of the request's content. A write error is swallowed, never the request."""

    if not path:
        return
    try:
        d: dict[str, Any] = {"t": round(time.time(), 3), "m": champs.pop("m", "") or "", "a": action}
        for key, value in champs.items():
            if value is not None:
                d[key] = round(value, 3) if isinstance(value, float) else value
        line = json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:  # noqa: BLE001
        pass


DISK_READ_FAMILIES = ("video", "image")
DISK_READ_PATHS = {"video": "/v1/videos", "image": "/v1/images/generations"}   # creation routes (POST)
IMAGE_STREAM_MEMORY_GB = 4.0     # copy of fils_image.MEMOIRE_GO_STREAM (the child is standalone): GB needed with disk reads


def read_disk_read(raw: Any) -> dict[str, bool]:
    """PLI 5.8.1: the « lecture_disque » key of the generation config, {"video": true, "image": false}. Absent family =
    the catalogue decides (previous behavior). ValueError on anything else."""

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("PLI_GEN_CONFIG: \"lecture_disque\" must be an object {\"video\": true, \"image\": false}")
    for key, value in raw.items():
        if key not in DISK_READ_FAMILIES:
            raise ValueError(f"PLI_GEN_CONFIG: « lecture_disque »: unknown family « {key} » "
                             f"(expected: {', '.join(DISK_READ_FAMILIES)})")
        if not isinstance(value, bool):
            raise ValueError(f"PLI_GEN_CONFIG: \"lecture_disque.{key}\" must be true or false")
    return dict(raw)


class GenChild:
    """A launched child process, with the reason for its stop if the supervisor stopped it."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.reason: str | None = None
        self.error_type = "fils_arrete"


@dataclass
class State:
    lock: threading.RLock = field(default_factory=threading.RLock)
    gen_child: GenChild | None = None
    running: int = 0
    last_used: float = 0.0
    swap_base: int | None = None
    starting: bool = False                 # read without lock by /health: _lancer holds the lock up to 60 s
    last_use_epoch: float = 0.0
    model: str | None = None               # PLI 5.6.4: model named by the last request relayed (for /health)
    task: str | None = None                # PLI 5.8.2: task of the last creation request relayed (synthese, image...)
    starting_since: float = 0.0           # epoch of the start of the launch (process, room making)
    stop_since: float = 0.0               # epoch of the last stop of the child by the supervisor
    activity: dict[str, Any] | None = None  # last reading of the child's GET /activite
    activity_date: float = 0.0              # monotonic date of that reading


Reply = tuple[int, dict[str, str], bytes]


def analyser_vm_stat(text: str) -> int:
    """Recoverable memory in bytes from vm_stat output: free + inactive + speculative + purgeable pages.

    Format seen on an M1 Ultra 64 GB: first line « Mach Virtual Memory Statistics: (page size of 16384 bytes) », then lines
    « Pages free:      4494. » (number followed by a dot).
    """

    size = re.search(r"page size of (\d+) bytes", text)
    if not size:
        raise ValueError("taille de page absente de vm_stat")
    pages = 0
    for line in text.splitlines():
        m = re.match(r"\s*Pages (free|inactive|speculative|purgeable):\s+(\d+)\.?\s*$", line)
        if m:
            pages += int(m.group(2))
    return pages * int(size.group(1))


def analyser_swapusage(text: str) -> int:
    """Swap used in bytes from « vm.swapusage: total = 2048.00M  used = 522.94M  free = ... ».

    Depending on the system language, a comma replaces the dot (« 522,94M »): both are read.
    """

    m = re.search(r"used\s*=\s*([\d.,]+)\s*([KMGT]?)", text)
    if not m:
        raise ValueError("« used » missing from vm.swapusage")
    value = float(m.group(1).replace(",", "."))
    unite = {"": 1, "K": 1024, "M": MB, "G": GB, "T": 1024 * GB}[m.group(2)]
    return int(value * unite)


def _command(argv: list[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, timeout=10, check=True,
                          env={**os.environ, "LC_ALL": "C"}).stdout


def system_available_memory() -> int:
    """Recoverable memory now: vm_stat on macOS, MemAvailable from /proc/meminfo elsewhere."""

    if shutil.which("vm_stat"):
        return analyser_vm_stat(_command(["vm_stat"]))
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("available memory unreadable")


def system_swap_bytes() -> int:
    """Swap used in bytes (sysctl vm.swapusage on macOS, SwapTotal - SwapFree elsewhere)."""

    if shutil.which("sysctl") and os.uname().sysname == "Darwin":
        return analyser_swapusage(_command(["sysctl", "vm.swapusage"]))
    values: dict[str, int] = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in ("SwapTotal", "SwapFree"):
                values[key] = int(rest.split()[0]) * 1024
    return values["SwapTotal"] - values["SwapFree"]


def _error_type(response: "Reply") -> str | None:
    try:
        d = json.loads(response[2] or b"{}")
        return d.get("error", {}).get("type") if isinstance(d, dict) and isinstance(d.get("error"), dict) else None
    except (ValueError, UnicodeDecodeError):
        return None


def error(code: int, type_: str, message: str, **plus: Any) -> Reply:
    body = json.dumps({"error": {"type": type_, "message": message, **plus}}, ensure_ascii=False).encode()
    return code, {"Content-Type": "application/json"}, body


class Supervisor:
    def __init__(self, families: dict[str, Family], *,
                 available_memory: Callable[[], int] | None = None,
                 swap_bytes: Callable[[], int] | None = None,
                 reserve_bytes: int | None = None,
                 flag: str | None = None,
                 interval_s: float = 1.0,
                 swap_threshold_bytes: int = 64 * MB,
                 swap_available_min_bytes: int | None = None,
                 delay_kill_s: float = 10.0,
                 env: dict[str, str] | None = None,
                 pid_dir: str | None = None,
                 release: Callable[[int], int] | None = None,
                 give_back: Callable[[], None] | None = None,
                 cap: Callable[..., bool] | None = None,
                 delay_remeasure_s: float = 2.0,
                 parallel: Callable[[int | None], None] | None = None,
                 video_parallel: int | None = None,
                 voice_reserve: bool = False,
                 voice_reserve_bytes: int | None = None,
                 pause_voice: bool = False,
                 memory_wait_s: float = 1800.0,
                 delay_need_s: float = 10.0,
                 room_file: str | None = None,
                 room_wait_s: float = 120.0,
                 set_aside: Callable[[int], int] | None = None,
                 disk_read: dict[str, bool] | None = None,
                 disk_read_file: str | None = None,
                 events: str | None = None,
                 pressure: bool = False,
                 pression_slice_s: float = 120.0,
                 pression_slice_max_s: float = 600.0,
                 swap_pressure_bytes: int = 2048 * MB,
                 keep_general: str = "toujours") -> None:
        self.families = dict(families)
        # PLI 5.8.2: event file (PLI_EVENTS by default; "" = none) where each generation request leaves one line per stage
        self.events = os.environ.get("PLI_EVENTS", "").strip() if events is None else events
        # PLI 5.8.1: disk reads of video and image weights, per family, priority over the catalogues. The file is read
        # again when it changes (mtime): the new value applies to the NEXT request, without restart.
        self._read_disk = dict(disk_read or {})
        self._read_file = disk_read_file
        self._read_date: float | None = None
        # room for the voice assistant during a video (see the header); parallele: callback of the general model (memoire_general.brancher)
        self.parallel = parallel
        self.video_parallel = None if video_parallel is None else max(1, int(video_parallel))
        self.voice_reserve = bool(voice_reserve)
        self.voice_reserve_bytes = voice_reserve_bytes
        self.pause_voice = bool(pause_voice)
        self.memory_wait_s = float(memory_wait_s)
        self.delay_need_s = float(delay_need_s)
        self._parallel_reduced = False
        self._last_request = 0.0
        self._liberation_video: threading.Thread | None = None
        self.liberations_video = 0
        self._catalogues: dict[str, tuple[float, Any]] = {}     # path -> (date, content) of child process catalogs
        # general model requirements (provided by gen/general_memory.py): the supervisor does not import the engine
        self.release = release
        self.give_back = give_back
        # PLI 5.6.3 (11/17/2026): caps the general model at what it holds while a child runs, even when nothing had to
        # be freed (night of 11/17: the 27B regrew from 31 to 42 GB during an image, the image child starved, 504)
        self.cap = cap
        # PLI 5.6.4: room asked of the bench queue (file read by its probe), then the general model set aside
        self.room_file = os.path.expanduser(room_file) if room_file else None
        self.room_wait_s = float(room_wait_s)
        self._place: set[str] = set()             # families launched after a room request: the file stays while they live
        self._place_id: str | None = None
        self.places_demandees = 0
        self.set_aside = set_aside
        self.set_asides = 0
        # PLI 6.1.2: set-aside under memory pressure (see the header)
        self.pressure = bool(pressure)
        self.keep_general = keep_general         # PLI 7.2 (R4): PLI_GEN_CONFIG « garde_general »
        self.pression_slice_s = max(1.0, float(pression_slice_s))
        self.pression_slice_max_s = max(self.pression_slice_s, float(pression_slice_max_s))
        self.swap_pressure_bytes = max(MB, int(swap_pressure_bytes))      # PLI 6.1.3: swap growth that sets it aside
        self._pression: dict[str, float] = {}      # family -> time of the set-aside its swap caused (monotonic)
        self._pression_vues: set[str] = set()      # families that caused one since the slice started again
        self._pression_slice = self.pression_slice_s
        self._pression_fil: threading.Thread | None = None
        self._pression_failure = 0.0
        self.mises_de_cote_pression = 0
        self.reductions_souples = 0                # PLI 7: negotiations that freed flexible memory
        self._last_soft: dict[str, float] = {}
        self.retours_pression = 0
        # PLI 5.8 --supervise (set by gen/parent.py, None otherwise: nothing below changes without them):
        # texte_en_attente() = text requests blocked in the gate because the general model is not there;
        # texte_prioritaire() = a level 1 text request is waiting or being served;
        # general_charge() = the general model is loaded (or loading), i.e. a video without streaming must wait for the set-aside
        self.pending_text: Callable[[], int] | None = None
        self.priority_text: Callable[[], bool] | None = None
        # PLI 5.8.2: 1 when the general model itself holds a request for a generation to give memory back (its /health
        # ``retenue_generation``): the idle children are then unloaded as for a text request waiting in the gate
        self.generation_hold: Callable[[], int] | None = None
        self.general_loaded: Callable[[], bool] | None = None
        self.wait_text_s = 600.0              # longest wait of a generation behind level 1 text requests
        if self.room_file:
            self._erase_room()                 # a file left by a server that stopped is not a request
        self.delay_remeasure_s = delay_remeasure_s
        self._liberees: set[str] = set()          # families launched after a general model release
        self._in_launch: set[str] = set()
        self._lock_liberation = threading.Lock()
        self.available_memory = available_memory or system_available_memory
        self.swap_bytes = swap_bytes or system_swap_bytes
        if reserve_bytes is None:
            reserve_bytes = int(float(os.environ.get("PLI_GEN_RESERVE_GO", DEFAULT_RESERVE_GB)) * GB)
        self.reserve_bytes = reserve_bytes
        self.interval_s = interval_s
        self.swap_threshold_bytes = swap_threshold_bytes
        # None: an increase in swap is enough to stop the child process. Otherwise, available memory must also be
        # below this threshold: on the first voice loading, macOS swaps out cold pages while there is still
        # memory available (deployments of 11/13/2026: +3 and +4.8 GB in 11 s, child processes stopped incorrectly)
        self.swap_available_min_bytes = swap_available_min_bytes
        self.delay_kill_s = delay_kill_s
        self.env = env
        self._dir: str | None = None
        if flag is None:
            self._dir = tempfile.mkdtemp(prefix="pli-gen-")
            flag = os.path.join(self._dir, "general.drapeau")
        self.flag = flag
        # set as long as an image or voice request is in progress (including launch): video does not start during this time
        self.flag_others = flag + ".autres"
        self._others = 0
        self._lock_others = threading.Lock()
        self.flag_voice = flag + ".voix"        # a voice or transcription in progress (pause_voix)
        self.flag_video = flag + ".video"      # set by the video child while a job runs (parallele_video)
        self.flag_audio = flag + ".audio"      # the voice is loaded (reserve_voix)
        self.need_file = flag + ".besoin"    # memory missing for the pending video job (reserve_voix)
        self._voice = 0
        self._states = {name: State() for name in self.families}
        if pid_dir is None:
            pid_dir = os.environ.get("PLI_GEN_PIDS") or os.path.join(
                tempfile.gettempdir(), f"pli-gen-pids-{os.getuid()}")
        self.pid_dir = pid_dir
        os.makedirs(self.pid_dir, exist_ok=True)
        self.orphelins_tues = self.clean_orphans()
        self._general = 0
        self._lock_general = threading.Lock()
        self._stop = threading.Event()
        self._fond: threading.Thread | None = None
        self._lock_fond = threading.Lock()

    # preemption: the general model is working, image and video child processes wait between steps

    def general_start(self) -> None:
        with self._lock_general:
            self._general += 1
            if self._general == 1:
                open(self.flag, "w").close()

    def general_end(self) -> None:
        with self._lock_general:
            self._general = max(0, self._general - 1)
            if self._general == 0:
                try:
                    os.unlink(self.flag)
                except FileNotFoundError:
                    pass

    def _count_others(self, pas: int) -> None:
        with self._lock_others:
            self._others = max(0, self._others + pas)
            try:
                if self._others > 0:
                    open(self.flag_others, "w").close()
                else:
                    os.unlink(self.flag_others)
            except FileNotFoundError:
                pass

    def _count_voices(self, pas: int) -> None:
        with self._lock_others:
            self._voice = max(0, self._voice + pas)
            try:
                if self._voice > 0:
                    open(self.flag_voice, "w").close()
                else:
                    os.unlink(self.flag_voice)
            except FileNotFoundError:
                pass

    # need of the requested model (11/15/2026: Krea 2, 29 GB, launched on the family's need, 26 GB, image killed by the
    # swap guard): read from the child process's catalog (option --catalogue or --voix in its argv)

    def _catalog(self, fam: Family) -> Any:
        path = None
        for option in ("--catalog", "--catalogue", "--voices", "--voix"):
            if option in fam.argv[:-1]:
                path = fam.argv[fam.argv.index(option) + 1]
        if not path:
            return None
        try:
            date = os.stat(path).st_mtime
            vu = self._catalogues.get(path)
            if vu is None or vu[0] != date:
                with open(path, encoding="utf-8") as f:
                    vu = (date, compat_keys.english(json.load(f), path))
                self._catalogues[path] = vu
            return vu[1]
        except (OSError, ValueError):
            return None

    def current_disk_read(self) -> dict[str, bool]:
        """The « lecture_disque » key of the config file as it is now (read again if the file changed; a file that
        became unreadable or invalid keeps the last good value)."""

        if self._read_file:
            try:
                date = os.stat(self._read_file).st_mtime
                if date != self._read_date:
                    with open(self._read_file, encoding="utf-8") as f:
                        data = compat_keys.english(json.load(f), self._read_file)
                    self._read_disk = read_disk_read(data.get("disk_read") if isinstance(data, dict) else None)
                    self._read_date = date
            except (OSError, ValueError) as exc:
                print(f"[gen] lecture_disque: config not re-read ({type(exc).__name__}: {exc}), previous value kept",
                      file=sys.stderr, flush=True)
                try:
                    self._read_date = os.stat(self._read_file).st_mtime      # do not complain at every request
                except OSError:
                    pass
        return dict(self._read_disk)

    def _apply_disk_read(self, family: str, method: str, path: str, body: bytes) -> bytes:
        """Writes the config value into the creation body (« lecture_disque_config », soft: a model that cannot read from
        the disk ignores it), unless the family is absent from the key. The request's own « lecture_disque » stays
        stronger: the child process takes it first."""

        if method != "POST" or family not in DISK_READ_PATHS or body[:1] != b"{":
            return body
        if path.split("?", 1)[0].rstrip("/") != DISK_READ_PATHS[family]:
            return body
        value = self.current_disk_read().get(family)
        try:
            d = compat_keys.english(json.loads(body), warn=False)
        except (ValueError, UnicodeDecodeError):
            return body
        if not isinstance(d, dict):
            return body
        if value is None:
            if "disk_read_config" not in d:
                return body
            d.pop("disk_read_config")                      # reserved field: only the supervisor sets it
        else:
            d["disk_read_config"] = value
        return json.dumps(d, ensure_ascii=False).encode("utf-8")

    def request_need(self, fam: Family, method: str, path: str, body: bytes) -> int:
        """Bytes requested by the target model (memoire_go from its catalog); 0 if unknown (keep the family's one)."""

        if method != "POST" or not body:
            return 0
        cat = self._catalog(fam)
        if not isinstance(cat, dict):
            return 0
        try:
            d = compat_keys.english(json.loads(body), warn=False)
        except (ValueError, UnicodeDecodeError):
            return 0                                   # multipart (transcription): family requirement
        if not isinstance(d, dict):
            return 0
        gb = None
        if fam.name == "audio":
            if not path.split("?", 1)[0].rstrip("/").endswith("/speech"):
                return 0
            voice = cat.get("voice") if isinstance(cat.get("voice"), dict) else cat
            default = cat.get("default") if isinstance(cat.get("default"), dict) else {}
            name = d.get("voice") or default.get(str(d.get("model") or "")) or default.get("*")
            entry = voice.get(name) if isinstance(name, str) else None
            if entry is None and isinstance(name, str):
                for v in voice.values():
                    alias = v.get("alias") if isinstance(v, dict) else None
                    if name == alias or (isinstance(alias, list) and name in alias):
                        entry = v
            if isinstance(entry, dict):
                gb = entry.get("memory_gb", VOICE_NEED_GB.get(str(entry.get("model"))))
        else:
            models = cat.get("models") if isinstance(cat.get("models"), dict) else {}
            m = models.get(d.get("model") or cat.get("default"))
            if isinstance(m, dict):
                gb = m.get("memory_gb")
                # PLI 5.8.1: request field > config key (written into the body by the supervisor) > catalogue
                force = d.get("disk_read") if isinstance(d.get("disk_read"), bool) else d.get("disk_read_config")
                if fam.name == "video":
                    stream = force if isinstance(force, bool) else cat.get("ssd_streaming") is not False
                    if not stream:
                        gb = m.get("resident_memory_gb", gb)
                elif fam.name == "image" and path.split("?", 1)[0].rstrip("/") == "/v1/images/edits":
                    gb = m.get("edit_memory_gb", gb)      # PLI 5.8.8: an edit never reads from the disk
                elif fam.name == "image" and m.get("class") == "flux3klein" and not m.get("low_ram") \
                        and m.get("quantize") is None:
                    stream = force if isinstance(force, bool) else bool(m.get("stream_disk", False))
                    if stream:
                        gb = m.get("stream_memory_gb", IMAGE_STREAM_MEMORY_GB)
        try:
            return int(float(gb) * GB) if gb else 0
        except (TypeError, ValueError):
            return 0

    def _gardees(self) -> tuple[str, ...]:
        """Families not to stop to make room: audio as long as the video-voice reserve serves a video."""

        if self.voice_reserve and "audio" in self.families and "video" in self._states and self._alive("video"):
            if os.path.exists(self.flag_video) or self._busy(self.families["video"]):
                return ("audio",)
        return ()

    # PLI 7: memory negotiated with the children

    def memoires(self) -> dict[str, dict[str, int]]:
        """Fixed and flexible parts each running child declares (GET /memoire), for /health and the negotiation."""

        out: dict[str, dict[str, int]] = {}
        for name, fam in self.families.items():
            state = self._states.get(name)
            if state is None or state.gen_child is None or state.gen_child.proc.poll() is not None:
                continue
            d = self._small_json(fam, "GET", "/memoire")
            if isinstance(d, dict):
                out[name] = {k: int(d.get(k) or 0) for k in ("fixed_bytes", "soft_bytes")}
        return out

    def _small_json(self, fam: Family, method: str, path: str, body: dict[str, Any] | None = None,
                    delay_s: float = 3.0) -> Any:
        """A short call to a child (memory negotiation): its JSON, or None (no answer, old child without the route)."""

        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=delay_s)
        try:
            data = json.dumps(body).encode() if body is not None else None
            conn.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
            rep = conn.getresponse()
            raw = rep.read()
            return json.loads(raw) if rep.status == 200 and raw[:1] == b"{" else None
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            conn.close()

    def _read_floor(self) -> None:
        """PLI 7.2 (R4): under the free-memory floor of the long readings (PLI_READ_FLOOR_GB), the running children give
        back their flexible parts (at most once a minute) before the general model has to read one prompt at a time."""

        from pli.server import single_read as read_from
        if read_from.FLOOR_GB <= 0:
            return
        now = time.monotonic()
        if now - self._last_soft.get("_plancher", -1e9) < 60.0:
            return
        m = read_from.memory()
        if m is None or m["free_gb"] >= read_from.FLOOR_GB:
            return
        self._last_soft["_plancher"] = now
        free = int(m["free_gb"] * GB)
        self._reduce_soft(Family(name="_plancher", argv=[], port=0), int(read_from.FLOOR_GB * GB), free)

    def _soft_before_stop(self, fam: Family) -> bool:
        """PLI 7: before the swap guard stops a busy child, the other children give back their flexible parts (at most
        once a minute per family). True if memory is no longer low afterwards: the child is kept."""

        now = time.monotonic()
        if now - self._last_soft.get(fam.name, -1e9) < 60.0:
            return False
        self._last_soft[fam.name] = now
        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001
            return False
        threshold = int(self.swap_available_min_bytes or 0) or (4 * GB)
        self._reduce_soft(fam, free + threshold, free)
        return not self._memory_low()

    def _reduce_soft(self, fam: Family, required: int, free: int) -> int:
        """Asks the other running children to shrink their flexible parts (POST /reduire {"octets": N}: caches, a
        transcription model kept in memory, the next videos read from the disk) before anything is stopped or set aside.
        Returns the memory available after it."""

        manque = required - free
        liberes = 0
        for name, other in self.families.items():
            if name == fam.name or manque - liberes <= 0:
                continue
            state = self._states.get(name)
            if state is None or state.gen_child is None or state.gen_child.proc.poll() is not None:
                continue
            d = self._small_json(other, "POST", "/reduire", {"nbytes": int(manque - liberes)})
            if isinstance(d, dict) and int(d.get("released_bytes") or 0) > 0:
                liberes += int(d["released_bytes"])
                self._ev(name, "memoire_reduite", None, liberes_mo=int(d["released_bytes"]) // MB, for_family=fam.name)
        if liberes <= 0:
            return free
        self.reductions_souples += 1
        start = time.monotonic()
        while True:
            try:
                free = int(self.available_memory())
            except Exception:  # noqa: BLE001
                return free
            if free >= required or time.monotonic() - start >= self.delay_remeasure_s:
                return free
            time.sleep(0.1)

    def _make_room(self, fam: Family, required: int) -> tuple[int, bool]:
        """Stops other inactive families (excluding _gardees) then waits for memory to return (up to 10 s).
        Returns (available memory, at least one family stopped)."""

        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001
            return 0, False
        if free >= required:
            return free, False
        arretees = self._stop_idle(fam, keep=self._gardees())
        if arretees:
            start = time.monotonic()
            while True:
                try:
                    free = int(self.available_memory())
                except Exception:  # noqa: BLE001 - the next measurement will decide
                    break
                if free >= required or time.monotonic() - start >= max(self.delay_remeasure_s, 10.0):
                    break
                time.sleep(0.1)
        return free, bool(arretees)

    # relais

    def relay(self, family: str, method: str, path: str, en_tetes: dict[str, str], body: bytes,
                client_gone: Callable[[], bool] | None = None) -> Reply:
        """Relays the request to the child (see _relayer). An image or voice request raises drapeau_autres for the time of its
        relay: the video child process does not start a job during this time (PLI_GEN_DRAPEAU_AUTRES)."""

        body = self._apply_disk_read(family, method, path, body)
        tracking = None
        task = task_of(family, method, path) if family in self._states else None
        if task is not None:                      # PLI 5.8.2: identifier of the events, passed to the child (X-PLI-Req)
            req = "gen-" + uuid.uuid4().hex[:12]
            en_tetes = {**{k: v for k, v in en_tetes.items() if k.lower() != "x-pli-req"}, "X-PLI-Req": req}
            tracking = (req, task)
            self._states[family].task = task
            self._ev(family, "gen_arrival", tracking, requested_model=self._requested_model(body))
            self._note_origin(req, body)          # PLI 7.8.1: its excerpt in the request history, like a text request
        other = family != "video" and family in self.families
        voice = self.pause_voice and family == "audio" and family in self.families   # h3 paused during voice
        if family in self._states and method == "POST" and body[:1] == b"{":
            try:                                   # PLI 5.6.4: the model the child serves, shown by /health
                name = json.loads(body).get("model")
                if isinstance(name, str) and name:
                    self._states[family].model = name[:80]
            except (ValueError, UnicodeDecodeError, AttributeError):
                pass
        if other:
            self._count_others(+1)
        if voice:
            self._count_voices(+1)
        try:
            return self._relay(family, method, path, en_tetes, body, client_gone, tracking)
        finally:
            if voice:
                self._count_voices(-1)
            if other:
                self._count_others(-1)

    def prewarm(self, family: str) -> bool:
        """PLI 6.2: starts an idle family's child ahead of a request the router saw coming. Never makes room (nothing
        stopped, no set-aside, no cap): the child starts only if it fits as is, and a launch already in hand is left
        alone. True if a child was started."""

        fam = self.families.get(family)
        state = self._states.get(family)
        if fam is None or state is None or not state.lock.acquire(blocking=False):
            return False
        try:
            if state.gen_child is not None and state.gen_child.proc.poll() is None:
                return False
            state.gen_child = None
            self._start_background()
            self._ev(family, "gen_prechauffage", None)
            return self._launch(fam, state, 0, place=False) is None
        except Exception as exc:  # noqa: BLE001 - a warm-up never breaks anything
            print(f"[gen] warm-up of {family}: {type(exc).__name__}: {exc}", flush=True)
            return False
        finally:
            state.lock.release()

    def _ev(self, family: str, action: str, tracking: tuple[str, str] | None, **champs: Any) -> None:
        """An event of the supervisor for a generation request (suivi = (identifier, task)); none for a reading."""

        if tracking is None or not self.events:
            return
        model = champs.get("requested_model")
        write_event(self.events, action, m=model if isinstance(model, str) else "", req=tracking[0],
                         family=family, task=tracking[1], **champs)

    @classmethod
    def _note_origin(cls, req: str, body: bytes) -> None:
        """PLI 7.8.1: a generation request in server/origin.py's history (origin, excerpt of its prompt), so the request
        history shows image, video and voice prompts too, not only the text ones. Memory only, as for text."""

        try:
            from pli.server import origin
            origin.noter(req, None, cls._requested_prompt(body), cls._requested_model(body))
        except Exception:  # noqa: BLE001 - the history never stops a generation
            pass

    @staticmethod
    def _requested_prompt(body: bytes) -> str | None:
        """The text of a JSON generation request (``prompt`` for images and videos, ``input`` for speech), else None."""

        if body[:1] != b"{":
            return None
        try:
            d = compat_keys.english(json.loads(body), warn=False)
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(d, dict):
            return None
        text = d.get("prompt") if isinstance(d.get("prompt"), str) else d.get("input")
        return text if isinstance(text, str) and text.strip() else None

    @staticmethod
    def _requested_model(body: bytes) -> str | None:
        """The model named by a JSON request (a name of the catalogue, at most 80 characters); never anything else of it."""

        if body[:1] != b"{":
            return None
        try:
            d = compat_keys.english(json.loads(body), warn=False)
        except (ValueError, UnicodeDecodeError):
            return None
        name = d.get("model") if isinstance(d, dict) else None
        return name[:80] if isinstance(name, str) and name else None

    def _lost(self, family: str, tracking: tuple[str, str] | None, rep: Reply, refusal: bool = False) -> Reply:
        """A response made by the supervisor (not relayed from the child, which writes its own lines): its event."""

        if tracking is not None:
            type_ = _error_type(rep)
            self._ev(family, "gen_refused" if refusal else "gen_failed", tracking, code=rep[0], type=type_)
        return rep

    def _relay(self, family: str, method: str, path: str, en_tetes: dict[str, str], body: bytes,
                 client_gone: Callable[[], bool] | None = None, tracking: tuple[str, str] | None = None) -> Reply:
        """Relays the request to the child. If the relay gives up (timeout, client gone according to client_parti()), the child
        receives POST /annuler to avoid finishing a job that no one is waiting for. Except for video: its creation
        responds 202 immediately and the job continues without the client; /annuler would target the current job, which may
        be another one's (cancelling a video job goes through DELETE /v1/videos/{id})."""

        fam = self.families.get(family)
        if fam is None:
            return error(404, "famille", f"unknown generation family: {family}")
        state = self._states[family]
        self._start_background()
        need = self.request_need(fam, method, path, body)
        # Only a creation (POST) that does not have the room yet yields to the level 1 texts. A read (GET status, content,
        # list) never asks for the room and answers at once; a generation already admitted (child alive with a job
        # queued or running, whatever its phase) keeps its room: the general model does not come back before it ends.
        if method == "POST" and (state.gen_child is None or fam.name in self._liberees) and not self._admitted(fam, state):
            self._yield_to_texts(fam)
        with state.lock:
            if state.gen_child is not None and state.gen_child.proc.poll() is not None:
                code = state.gen_child.proc.returncode
                reason = state.gen_child.reason or "child process stopped"
                type_ = state.gen_child.error_type
                state.gen_child = None                      # the next call restarts it
                return self._lost(family, tracking, error(502, type_, reason, code_sortie=code))
            if state.gen_child is None:
                refusal = self._launch(fam, state, need, place=method == "POST")
                if refusal is not None:
                    return self._lost(family, tracking, refusal, refusal=True)
            gen_child = state.gen_child
            if state.running == 0:
                state.swap_base = self._read_swap()
            state.running += 1
            state.last_used = time.monotonic()
        if family == "video" and method == "POST" and self.general_loaded is not None:
            en_tetes = self._wait_video_set_aside(fam, en_tetes, need, body)
        stop_standby = threading.Event()
        if client_gone is not None and method == "POST" and family != "video":
            threading.Thread(target=self._watch_client, args=(fam, client_gone, stop_standby), daemon=True).start()
        try:
            response = self._http(fam, method, path, en_tetes, body)
            if response[0] == 503 and method == "POST" and family in ("audio", "image") and _error_type(response) == "memoire":
                # the child process refuses to load the requested model: stop other inactive families and retry once
                reserve = self.reserve_bytes if fam.reserve_bytes is None else fam.reserve_bytes
                _, arretees = self._make_room(fam, max(fam.memory_bytes, need) + reserve)
                if not arretees:
                    # PLI 7.6.13 (02/12/2026, Z-Image 25 GB in an image child started for 12 GB): the same sequence as
                    # the start, lendable annexes (the router) then the 27B's caches, and a new attempt
                    arretees = self._release_for(fam, max(fam.memory_bytes, need) + reserve)
                if arretees:
                    response = self._http(fam, method, path, en_tetes, body)
            return response
        except socket.timeout:
            if family != "video":
                self._cancel_child(fam)
            return self._lost(family, tracking, error(504, "delai", f"child {family} did not respond in time"))
        except (OSError, http.client.HTTPException):
            return self._lost(family, tracking, self._after_failure(state, gen_child))
        finally:
            stop_standby.set()
            with state.lock:
                state.running -= 1
                state.last_used = time.monotonic()
                state.last_use_epoch = time.time()
                state.activity_date = 0.0                 # the next /health asks the child again (the state changed)

    def _admitted(self, fam: Family, state: State) -> bool:
        """A generation of this family is already admitted: its child is alive and has a job queued or running."""

        gen_child = state.gen_child
        return gen_child is not None and gen_child.proc.poll() is None and self._busy(fam)

    def _yield_to_texts(self, fam: Family) -> None:
        """--supervise: a generation that would ask for the room waits while a level 1 text request is waiting (gate
        closed) or being served after it (it is not counted as launching meanwhile, so the general model can come back for that request); it asks
        again once none is left, or after attente_texte_s."""

        f = self.priority_text
        if f is None or self.pending_text is None:
            return
        end = time.monotonic() + self.wait_text_s
        dit = False
        while time.monotonic() < end and not self._stop.is_set():
            try:
                # it yields only if the gate is closed with level 1 waiting when it arrives, then until none is left
                # (a level 1 request being served next to the general model, gate open, does not hold a voice back)
                if not f() or (not dit and int(self.pending_text()) <= 0):
                    return
            except Exception:  # noqa: BLE001 - unreadable gate: the generation goes on
                return
            if not dit:
                print(f"[gen] {fam.name}: a level 1 text request comes first", flush=True)
                dit = True
            time.sleep(0.2)

    def _wait_video_set_aside(self, fam: Family, en_tetes: dict[str, str], need: int,
                                     body: bytes = b"") -> dict[str, str]:
        """--supervise: a video without streaming cannot live next to the general model. It waits for the set-aside
        (the general model is stopped here) instead of being refused with 503 « general_charge »; the header is added
        only if the general model is still loaded after it (set-aside failed), and the child then refuses as before."""

        tetes = {k: v for k, v in en_tetes.items() if k.lower() != "x-pli-general"}
        try:
            if not self.general_loaded() or self.set_aside is None or not self._without_streaming(fam, body):
                return tetes
            required = max(fam.memory_bytes, int(need))
            self._set_aside(fam, required, 0)
            if self.general_loaded():
                tetes["X-PLI-General"] = "charge"
        except Exception as exc:  # noqa: BLE001 - the child decides as before
            print(f"[gen] video: set-aside before the job failed: {type(exc).__name__}: {exc}", flush=True)
        return tetes

    def _without_streaming(self, fam: Family, body: bytes = b"") -> bool:
        # PLI 5.8.1: the job's own choice (request field, else config key) decides before the child's default
        try:
            d = compat_keys.english(json.loads(body), warn=False) if body[:1] == b"{" else {}
        except (ValueError, UnicodeDecodeError):
            d = {}
        if isinstance(d, dict):
            for key in ("disk_read", "disk_read_config"):
                if isinstance(d.get(key), bool):
                    return not d[key]
        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=5.0)
        try:
            conn.request("GET", "/sante")
            rep = conn.getresponse()
            return rep.status == 200 and json.loads(rep.read() or b"{}").get("ssd_streaming") is False
        except (OSError, ValueError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    def cancel(self, family: str) -> bool:
        """The page asks to stop the generation in progress of a family (POST /annuler on its child).

        KeyError for an unknown family; False when nothing runs in it."""

        fam = self.families[family]
        if not self._busy(fam):
            return False
        self._cancel_child(fam)
        return True

    def _cancel_child(self, fam: Family) -> None:
        """POST /annuler on the child (best effort: a failure or a child without this route is ignored)."""

        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=2.0)
        try:
            conn.request("POST", "/annuler")
            conn.getresponse().read()
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()

    def _watch_client(self, fam: Family, client_gone: Callable[[], bool], halt: threading.Event,
                        pas_s: float = 0.5) -> None:
        while not halt.wait(pas_s):
            try:
                gone = bool(client_gone())
            except Exception:  # noqa: BLE001 - unreadable probe: we cut nothing
                return
            if gone:
                self._cancel_child(fam)
                return

    def _after_failure(self, state: State, gen_child: GenChild | None) -> Reply:
        """Connection to the child failed: it is dead (or stopped by us); the next request restarts it."""

        if gen_child is not None:
            try:
                gen_child.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        with state.lock:
            if gen_child is not None and state.gen_child is gen_child and gen_child.proc.poll() is not None:
                state.gen_child = None
        if gen_child is None:
            return error(502, "fils_arrete", "child stopped")
        code = gen_child.proc.poll()
        return error(502, gen_child.error_type, gen_child.reason or "child stopped", code_sortie=code)

    def _http(self, fam: Family, method: str, path: str, en_tetes: dict[str, str], body: bytes) -> Reply:
        # x-pli-general: set by routes.py when the general model is loaded (the video child refuses if it runs without streaming)
        # x-pli-request-origin: who asked and at which level, set by routes.py (PLI 6, gen/media_origin.py)
        pass_ = {k: v for k, v in en_tetes.items()
                 if k.lower() in ("content-type", "accept", "x-pli-general", "x-pli-req", "x-pli-request-origin", "x-pli-origine-demande")}
        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=fam.relay_delay_s)
        try:
            conn.request(method, path, body=body if body else None, headers=pass_)
            rep = conn.getresponse()
            data = rep.read()
            type_ = rep.getheader("Content-Type") or "application/octet-stream"
            return rep.status, {"Content-Type": type_}, data
        finally:
            conn.close()

    # cycle de vie

    def _memory_low(self) -> bool:
        """True if no memory threshold is set, if the measurement fails, or if available memory is below the threshold."""

        if self.swap_available_min_bytes is None:
            return True
        try:
            return int(self.available_memory()) < self.swap_available_min_bytes
        except Exception:  # noqa: BLE001 - measurement impossible: we keep the guard
            return True

    def _read_swap(self) -> int | None:
        try:
            return int(self.swap_bytes())
        except Exception:  # noqa: BLE001 - measurement unavailable: no guard, no stop
            return None

    def _release_for(self, fam: Family, required: int) -> bool:
        """PLI 7.6.13: a child already started refuses a model larger than its family; ``liberer`` (annexes, then the
        27B's caches) for ``requis`` bytes available, then measures again. True if something was given back (retry)."""

        if self.release is None:
            return False
        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001
            return False
        if free >= required:
            return False
        try:
            liberes = int(self.release(required - free))
        except Exception as exc:  # noqa: BLE001
            print(f"[gen] general model release failed: {type(exc).__name__}: {exc}", flush=True)
            return False
        if liberes <= 0:
            return False
        with self._lock_liberation:
            self._liberees.add(fam.name)              # given back by rendre when no child of this family is alive any more
        start = time.monotonic()
        while time.monotonic() - start < self.delay_remeasure_s:
            try:
                if int(self.available_memory()) >= required:
                    break
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.1)
        return True

    def _launch(self, fam: Family, state: State, need: int = 0, place: bool = True) -> Reply | None:
        """Checks memory, starts the child, waits for its health. None if the child is running, otherwise the error response.
        besoin: bytes of the requested model (besoin_demande); the largest of it and the family's counts."""

        with self._lock_liberation:
            self._in_launch.add(fam.name)           # the background does not return the general model during this launch
        state.starting_since = time.time()           # PLI 5.8.2: /health shows « demarrage » from here (room making included)
        try:
            return self._launch_check(fam, state, need, place)
        finally:
            with self._lock_liberation:
                self._in_launch.discard(fam.name)

    def _launch_check(self, fam: Family, state: State, need: int = 0, place: bool = True) -> Reply | None:
        try:
            free = int(self.available_memory())
        except Exception as exc:  # noqa: BLE001
            return error(503, "memoire", f"available memory unreadable: {exc}")
        reserve = self.reserve_bytes if fam.reserve_bytes is None else fam.reserve_bytes
        if fam.name == "video" and self.voice_reserve and "audio" in self.families:
            # the video job waits for video + voice + reserve ("memoire_voix") itself: the child launch does not refuse
            # for a reserve it will obtain while waiting
            reserve = 0
        required = max(fam.memory_bytes, int(need)) + reserve
        if not place:
            # a read (GET) never makes room: nothing stopped, no set-aside, no cap, no wait; the child starts only if
            # it fits as is (the launch of a child still counts its memory, as before)
            if free < required:
                return error(503, "memoire", f"a read does not make room: {free // 2**20} MB available, "
                                              f"{required // 2**20} MB required to start the {fam.name} child")
            return self._start_child(fam, state)
        if free < required:
            # PLI 7 (Nicolas, 25/11/2026 13:45): the flexible parts first (caches of the other children), nothing unloaded
            free = self._reduce_soft(fam, required, free)
        if free < required:
            # first other loaded but inactive families (deployment of 11/13/2026: voice stayed loaded 10 min and
            # image was refused, 15 GB available for 30 required), before taking the general model's memory; audio
            # stays if the video-voice reserve serves a video (_gardees)
            free, _ = self._make_room(fam, required)
        liberes = 0
        if free < required and self.release is not None:
            # the general model first frees memory (buffer cache, checkpoints already on disk), then we remeasure
            try:
                liberes = int(self.release(required - free))
            except Exception as exc:  # noqa: BLE001 - a failed release does not break the request: we measure
                print(f"[gen] general model release failed: {type(exc).__name__}: {exc}", flush=True)
            if liberes > 0:
                with self._lock_liberation:
                    self._liberees.add(fam.name)
                start = time.monotonic()
                while True:
                    try:
                        free = int(self.available_memory())
                    except Exception as exc:  # noqa: BLE001
                        self._give_back_after_refusal(fam)
                        return error(503, "memoire", f"available memory unreadable: {exc}")
                    if free >= required or time.monotonic() - start >= self.delay_remeasure_s:
                        break
                    time.sleep(0.1)
        if free < required and self.room_file and self.room_wait_s > 0:
            free = self._request_room(fam, required, free)
        if free < required and self.set_aside is not None:
            free = self._set_aside(fam, required, free)
            if free >= required:
                liberes = max(liberes, 1)
        if free < required:
            if liberes > 0:
                self._give_back_after_refusal(fam)
            self._room_without(fam)
            return error(503, "memoire",
                          f"insufficient memory to start {fam.name}: {free // MB} MB available, "
                          f"{required // MB} MB required (including {reserve // MB} MB reserve)",
                          available_bytes=free, required_bytes=required, released_bytes=liberes)
        if self.room_file and fam.name in self._place:
            try:
                with self._lock_liberation:
                    self._write_room(fam, required, free, waiting=False)
            except OSError:
                pass
        if liberes == 0 and self.cap is not None:
            try:
                if self.cap(required, free, fam.name):
                    with self._lock_liberation:
                        self._liberees.add(fam.name)      # limits given back by rendre once no such child is alive
            except Exception as exc:  # noqa: BLE001 - a failed cap does not block the launch
                print(f"[gen] general model cap failed: {type(exc).__name__}: {exc}", flush=True)
        return self._start_child(fam, state)

    def _start_child(self, fam: Family, state: State) -> Reply | None:
        argv = self._argv(fam)
        env = {**os.environ, **(self.env or {}), "PLI_GEN_DRAPEAU": self.flag,
               "PLI_GEN_DRAPEAU_AUTRES": self.flag_others}
        for name in env_removed(fam):
            env.pop(name, None)
        if fam.stages is not None:                 # PLI 7.2 (R4): for the engines that load by stages
            env["PLI_GEN_ETAGES"] = str(int(fam.stages))
        if fam.name == "video":
            env.update(self._env_video())
        # its own process group: the stop also reaches grandchildren (h3 launched by the video child)
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        gen_child = GenChild(proc)
        self._write_pid(fam, proc.pid, argv)
        state.activity = None                         # nothing known of this new process yet
        state.starting = True
        try:
            return self._wait_health(fam, state, gen_child)
        finally:
            state.starting = False

    # PLI 5.6.4: room asked of the bench queue, then the general model set aside

    def _write_room(self, fam: Family, required: int, free: int, waiting: bool = True) -> None:
        if self._place_id is None:
            self._place_id = uuid.uuid4().hex[:12]
        data = {"id": self._place_id, "family": fam.name, "required_bytes": int(required), "available_bytes": int(free),
                   "missing_bytes": max(0, int(required) - int(free)), "since": time.time(), "pid": os.getpid(),
                   "waiting": bool(waiting)}      # false: the child has its memory, the request stays for the relaunch only
        temp = self.room_file + ".tmp"
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(temp, self.room_file)

    def _erase_room(self) -> None:
        self._place_id = None
        for path in (self.room_file, self.room_file + ".tmp"):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    def _request_room(self, fam: Family, required: int, free: int) -> int:
        """Writes the room request, waits up to place_attente_s for the memory; the file stays if the child launches."""

        try:
            with self._lock_liberation:
                self._place.add(fam.name)
                self._write_room(fam, required, free)
        except OSError as exc:
            print(f"[gen] room request not written ({self.room_file}): {exc}", flush=True)
            return free
        self.places_demandees += 1
        print(f"[gen] {fam.name}: {free // MB} MB available for {required // MB} MB: room asked of the bench queue, "
              f"up to {self.room_wait_s:.0f} s", flush=True)
        start = time.monotonic()
        # PLI 7.8.0 (05/12/2026): the wait goes on only while memory comes back. With nothing for the bench queue to
        # stop (an empty queue at night), the whole wait was lost before the general model was set aside: 121 s for
        # an image on 04/12. No gain of ROOM_GAIN for ROOM_STALL_S seconds ends the wait.
        best, best_at = free, start
        while time.monotonic() - start < self.room_wait_s and not self._stop.is_set():
            time.sleep(1.0)
            try:
                free = int(self.available_memory())
            except Exception:  # noqa: BLE001 - measured again next second
                continue
            if free >= required:
                print(f"[gen] {fam.name}: room made in {time.monotonic() - start:.0f} s ({free // MB} MB available)",
                      flush=True)
                return free
            if free >= best + ROOM_GAIN:
                best, best_at = free, time.monotonic()
            elif time.monotonic() - best_at >= ROOM_STALL_S:
                print(f"[gen] {fam.name}: no memory came back in {ROOM_STALL_S:.0f} s: wait ended", flush=True)
                break
        print(f"[gen] {fam.name}: still {free // MB} MB for {required // MB} MB after {time.monotonic() - start:.0f} s",
              flush=True)
        return free

    def _room_without(self, fam: Family) -> None:
        """A refused launch no longer needs the room it asked for (the file goes once no family holds it)."""

        if not self.room_file:
            return
        with self._lock_liberation:
            self._place.discard(fam.name)
            if not self._place:
                self._erase_room()

    def _follow_room(self) -> None:
        """Each turn: the request stays (touched) while a child launched with it lives; gone once none does."""

        if not self.room_file:
            return
        with self._lock_liberation:
            for name in list(self._place):
                state = self._states.get(name)
                gen_child = None if state is None else state.gen_child
                if not (state is not None and (state.starting or name in self._in_launch
                                              or (gen_child is not None and gen_child.proc.poll() is None))):
                    self._place.discard(name)
            if not self._place:
                if self._place_id is not None:
                    self._erase_room()
                return
        try:
            os.utime(self.room_file)
        except OSError:
            pass

    def _set_aside(self, fam: Family, required: int, free: int) -> int:
        try:
            liberes = int(self.set_aside(required - free))
        except Exception as exc:  # noqa: BLE001 - a failed set-aside is a refusal, as before
            print(f"[gen] general model not set aside: {type(exc).__name__}: {exc}", flush=True)
            return free
        if liberes <= 0:
            return free
        self.set_asides += 1
        with self._lock_liberation:
            self._liberees.add(fam.name)             # the general model comes back through rendre once no such child lives
        start = time.monotonic()
        while time.monotonic() - start < max(self.delay_remeasure_s, 5.0):
            try:
                free = int(self.available_memory())
            except Exception:  # noqa: BLE001
                break
            if free >= required:
                break
            time.sleep(0.2)
        print(f"[gen] {fam.name}: general model set aside ({liberes // MB} MB), {free // MB} MB available", flush=True)
        return free

    def _voice_reserve(self) -> int:
        """Reserve kept next to the voice: video_reserve_voix_go, otherwise the one requested by the audio launch."""

        if self.voice_reserve_bytes is not None:
            return int(self.voice_reserve_bytes)
        audio = self.families.get("audio")
        if audio is not None and audio.reserve_bytes is not None:
            return int(audio.reserve_bytes)
        return int(self.reserve_bytes)

    def _env_video(self) -> dict[str, str]:
        """Video child variables for the voice assistant's place (empty if keys are off: previous behavior)."""

        plus: dict[str, str] = {}
        if self.video_parallel is not None:
            plus["PLI_GEN_DRAPEAU_VIDEO"] = self.flag_video
        if self.pause_voice:
            plus["PLI_GEN_DRAPEAU_VOIX"] = self.flag_voice
        audio = self.families.get("audio")
        if self.voice_reserve and audio is not None:
            reserve = self._voice_reserve()
            plus.update({"PLI_GEN_VOIX_OCTETS": str(int(audio.memory_bytes) + reserve),
                         "PLI_GEN_VOIX_RESERVE_OCTETS": str(reserve), "PLI_GEN_DRAPEAU_AUDIO": self.flag_audio,
                         "PLI_GEN_BESOIN": self.need_file, "PLI_GEN_ATTENTE_MEMOIRE_S": f"{self.memory_wait_s:g}"})
        return plus

    def _wait_health(self, fam: Family, state: State, gen_child: GenChild) -> Reply | None:
        proc = gen_child.proc
        start = time.monotonic()
        while True:
            if proc.poll() is not None:
                self._erase_pid(fam)
                return error(502, "fils_arrete", "child stopped at startup", code_sortie=proc.returncode)
            try:
                if self._health(fam):
                    break
            except Exception:  # noqa: BLE001 - not ready yet
                pass
            if time.monotonic() - start > fam.health_delay_s:
                self._stop_proc(proc)
                self._erase_pid(fam)
                return error(504, "delai", f"child {fam.name} is not ready after {fam.health_delay_s:g} s")
            time.sleep(0.02)
        state.gen_child = gen_child
        state.last_used = time.monotonic()
        state.last_use_epoch = time.time()
        return None

    def _health(self, fam: Family) -> bool:
        if fam.health is not None:
            return bool(fam.health(fam))
        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=2.0)
        try:
            conn.request("GET", "/sante")
            rep = conn.getresponse()
            rep.read()
            return rep.status == 200
        except OSError:
            return False
        finally:
            conn.close()

    def _busy(self, fam: Family) -> bool:
        """The child works outside any open request (video job in queue): "busy" in its /sante response."""

        if fam.busy is not None:
            try:
                return bool(fam.busy(fam))
            except Exception:  # noqa: BLE001
                return False
        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=2.0)
        try:
            conn.request("GET", "/sante")
            rep = conn.getresponse()
            data = rep.read()
            return rep.status == 200 and bool(json.loads(data or b"{}").get("busy"))
        except (OSError, ValueError, http.client.HTTPException, AttributeError):
            return False
        finally:
            conn.close()

    def _stop_proc(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        self._signaler(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=self.delay_kill_s)
        except subprocess.TimeoutExpired:
            self._signaler(proc, signal.SIGKILL)
            proc.wait()
        self._report_group(proc.pid, signal.SIGKILL)      # a grandchild left alone in the group

    @staticmethod
    def _signaler(proc: subprocess.Popen, sig: int) -> None:
        """Signals the child's group (it is the leader); otherwise, the child alone."""

        try:
            os.killpg(proc.pid, sig)
        except OSError:
            try:
                proc.send_signal(sig)
            except OSError:
                pass

    @staticmethod
    def _report_group(pgid: int, sig: int) -> bool:
        try:
            os.killpg(pgid, sig)
            return True
        except OSError:
            return False

    # PID files: one per family and port, to find children from a previous launch that died without stopping them

    @staticmethod
    def _argv(fam: Family) -> list[str]:
        return [a.replace("{port}", str(fam.port)) for a in fam.argv]

    def _pid_path(self, fam: Family) -> str:
        return os.path.join(self.pid_dir, f"{fam.name}-{fam.port}.pid")

    def _write_pid(self, fam: Family, pid: int, argv: list[str]) -> None:
        with open(self._pid_path(fam), "w", encoding="utf-8") as f:
            json.dump({"pid": pid, "argv": argv}, f)

    def _erase_pid(self, fam: Family) -> None:
        try:
            os.unlink(self._pid_path(fam))
        except FileNotFoundError:
            pass

    @staticmethod
    def _command_line(pid: int) -> str | None:
        """Process command line (ps), None if it no longer exists."""

        try:
            output = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                                    timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return output or None

    def clean_orphans(self) -> list[str]:
        """Stops children left by a previous server launch (died without a clean stop).

        Each PID file gives the group leader and its command. If the leader is alive: we only signal if its command
        line matches the recorded one (a PID reused by another program is left alone). If the leader is dead: its
        PID cannot be reassigned while a group member is alive, so the group (h3 left alone) is stopped.
        """

        tues: list[str] = []
        for fam in self.families.values():
            path = self._pid_path(fam)
            try:
                with open(path, encoding="utf-8") as f:
                    note = compat_keys.english(json.load(f), path, warn=False)
                pid, argv = int(note["pid"]), [str(a) for a in note["argv"]]
            except (OSError, ValueError, KeyError, TypeError):
                self._erase_pid(fam)
                continue
            line = self._command_line(pid)
            # The first word is not compared: on macOS, a venv Python restarts via the system Python
            # (Homebrew), and ps shows that path instead of the recorded argv one.
            if line is None or line.split()[1:] == " ".join(argv).split()[1:]:
                if self._report_group(pid, signal.SIGTERM):
                    end = time.monotonic() + 3.0
                    while time.monotonic() < end and self._report_group(pid, 0):
                        time.sleep(0.05)
                    self._report_group(pid, signal.SIGKILL)
                    tues.append(fam.name)
            self._erase_pid(fam)
        return tues

    def _stop_idle(self, fam: Family, keep: tuple[str, ...] = ()) -> list[str]:
        """Stops children of other families (except guard) running without an ongoing request; returns their names.

        Family lock taken without waiting: a busy family (or one holding the lock) is not touched, nor a
        child working outside any open request (video in queue or in progress: "busy" in /sante)."""

        arretees: list[str] = []
        for name, state in self._states.items():
            if name == fam.name or name in keep or not state.lock.acquire(blocking=False):
                continue
            try:
                gen_child = state.gen_child
                if (gen_child is not None and gen_child.proc.poll() is None and state.running == 0 and not state.starting
                        and not self._busy(self.families[name])):
                    self._stop_child(state, f"stopped to make room for {fam.name}", "place")
                    arretees.append(name)
            finally:
                state.lock.release()
        if arretees:
            print(f"[gen] {', '.join(arretees)} stopped to make room for {fam.name}", flush=True)
        return arretees

    def _stop_child(self, state: State, reason: str | None = None, error_type: str = "fils_arrete") -> None:
        gen_child = state.gen_child
        if gen_child is None:
            return
        gen_child.reason = reason
        gen_child.error_type = error_type
        state.gen_child = None
        state.stop_since = time.time()
        self._stop_proc(gen_child.proc)
        for fam in self.families.values():
            if self._states[fam.name] is state:
                self._erase_pid(fam)

    def _give_back_after_refusal(self, fam: Family) -> None:
        with self._lock_liberation:
            self._in_launch.discard(fam.name)
        self._give_back_if_unused(True)

    def _unload_for_text(self) -> None:
        """--supervise: a text request waits for the general model. The idle generation children that keep it away
        (those launched after a set-aside, whatever their unload delay) are stopped at once; busy ones are not touched."""

        attend = 0
        f = self.pending_text
        if f is not None:
            try:
                attend = int(f())
            except Exception:  # noqa: BLE001
                attend = 0
        if attend <= 0:
            g = self.generation_hold
            if g is None:
                return
            with self._lock_liberation:
                if not any(n not in self._in_launch for n in self._liberees):
                    return                        # no child to unload: no need to ask the general model
            try:
                attend = int(g())
            except Exception:  # noqa: BLE001
                return
            if attend <= 0:
                return
        with self._lock_liberation:
            names = [n for n in self._liberees if n not in self._in_launch]
        arretees: list[str] = []
        for name in names:
            state = self._states[name]
            if not state.lock.acquire(blocking=False):
                continue
            try:
                gen_child = state.gen_child
                if (gen_child is not None and gen_child.proc.poll() is None and state.running == 0 and not state.starting
                        and self.families[name].keep_rule != "toujours" and not self._busy(self.families[name])):
                    self._stop_child(state, "stopped: a text request waits for the general model", "retour_general")
                    arretees.append(name)
            finally:
                state.lock.release()
        if arretees:
            print(f"[gen] {', '.join(arretees)} unloaded now: a request waits for the memory of the idle children", flush=True)

    def _give_back_if_unused(self, refusal: bool = False) -> None:
        """Returns the general model when no child launched after a release is alive or starting (except family lock)."""

        if self.give_back is None:
            return
        self._unload_for_text()
        if self._give_back_for_text():
            return
        with self._lock_liberation:
            if not self._liberees and not refusal:
                return
            for name in self._liberees:
                state = self._states[name]
                gen_child = state.gen_child
                if name in self._in_launch or state.starting or (gen_child is not None and gen_child.proc.poll() is None):
                    return
            self._liberees = set()
            self._pression.clear()
        try:
            self.give_back()
        except Exception as exc:  # noqa: BLE001
            print(f"[gen] general model return failed: {type(exc).__name__}: {exc}", flush=True)

    # PLI 6.1.2: set-aside under memory pressure

    def _aside_pressure(self, fam: Family, growth: int) -> bool:
        """Swap grew past the threshold while ``fam`` runs: sets the general model aside in the background instead of
        stopping the child. True: the child is kept this turn (set-aside started or under way). False: the guard stops
        the child as before."""

        if not self.pressure or self.set_aside is None or self.general_loaded is None:
            return False
        if self.keep_general == "toujours":     # PLI 7.2 (R4): the general model (the 27B) is never set aside
            return False
        worker = self._pression_fil
        if worker is not None and worker.is_alive():
            return True
        if self._pression_failure and time.monotonic() - self._pression_failure < 60.0:
            return False
        try:
            if not self.general_loaded():
                return False
            if self.priority_text is not None and self.priority_text():
                return False
        except Exception:  # noqa: BLE001 - unreadable state: the guard as before
            return False

        def make() -> None:
            before = self.set_asides
            try:
                self._set_aside(fam, max(int(growth), 1), 0)
            except Exception as exc:  # noqa: BLE001 - the background does not die
                print(f"[gen] {fam.name}: set-aside under pressure failed: {type(exc).__name__}: {exc}", flush=True)
            if self.set_asides > before:
                with self._lock_liberation:
                    self._pression[fam.name] = time.monotonic()
                    self._pression_vues.add(fam.name)
                self.mises_de_cote_pression += 1
                self._pression_failure = 0.0
                print(f"[gen] {fam.name}: swap grew by {growth // MB} MB, the general model set aside, the child "
                      f"goes on", flush=True)
                write_event(self.events, "pression_de_cote", family=fam.name, swap_mb=int(growth // MB))
            else:
                self._pression_failure = time.monotonic()

        self._pression_fil = threading.Thread(target=make, name="pli-gen-pression", daemon=True)
        self._pression_fil.start()
        return True

    def _give_back_for_text(self) -> bool:
        """A general model set aside under pressure comes back while the generation still runs if text waits for it:
        at once for level 1, after the slice otherwise (doubled at each return). True if it was given back now."""

        with self._lock_liberation:
            if not self._pression:
                vivantes = [n for n in self._pression_vues
                            if self._states[n].gen_child is not None and self._states[n].gen_child.proc.poll() is None]
                if self._pression_vues and not vivantes:
                    self._pression_vues.clear()
                    self._pression_slice = self.pression_slice_s
                return False
            since = min(self._pression.values())
        try:
            priority = bool(self.priority_text()) if self.priority_text is not None else False
            attend = int(self.pending_text()) if self.pending_text is not None else 0
        except Exception:  # noqa: BLE001 - unreadable gate: the general model comes back with the end of the child
            return False
        waiting = time.monotonic() - since
        if not priority and (attend <= 0 or waiting < self._pression_slice):
            return False
        with self._lock_liberation:
            names = sorted(self._pression)
            self._pression.clear()
            self._liberees -= set(names)
        slice_ = self._pression_slice
        if not priority:
            self._pression_slice = min(self._pression_slice * 2, self.pression_slice_max_s)
        self.retours_pression += 1
        pattern = "level 1" if priority else f"text waits, slice of {slice_:.0f} s over"
        print(f"[gen] general model given back during {', '.join(names)} ({pattern})", flush=True)
        write_event(self.events, "pression_retour", families=",".join(names), level1=priority,
                         slice_s=round(slice_, 1), aside_s=round(waiting, 1))
        try:
            self.give_back()
        except Exception as exc:  # noqa: BLE001
            print(f"[gen] general model return failed: {type(exc).__name__}: {exc}", flush=True)
        return True

    def pressure_view(self) -> dict[str, Any]:
        """For /health and the page: the set-aside under pressure."""

        with self._lock_liberation:
            de_cote = sorted(self._pression)
        return {"active": self.pressure, "aside_for": de_cote, "slice_s": round(self._pression_slice, 1),
                "set_asides": self.mises_de_cote_pression, "returns": self.retours_pression}

    # background: unloading inactive models and monitoring swap

    def _start_background(self) -> None:
        with self._lock_fond:
            if self._fond is None and not self._stop.is_set():
                self._fond = threading.Thread(target=self._loop, name="pli-gen-superviseur", daemon=True)
                self._fond.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sweep()

    # the voice assistant's place during a video (except family lock: _lancer holds it until 60 s)

    def _alive(self, name: str) -> bool:
        state = self._states.get(name)
        gen_child = None if state is None else state.gen_child
        return gen_child is not None and gen_child.proc.poll() is None

    def _follow_video(self) -> None:
        if "video" not in self._states:
            return
        video = self._alive("video")
        if self.video_parallel is not None and self.parallel is not None:
            runs = video and os.path.exists(self.flag_video)
            if runs != self._parallel_reduced:
                try:
                    self.parallel(self.video_parallel if runs else None)
                    self._parallel_reduced = runs
                    print(f"[gen] video {'in progress' if runs else 'finished'}: the general model admits "
                          f"{self.video_parallel if runs else 'its normal number of'} generation(s) at a time",
                          flush=True)
                except Exception as exc:  # noqa: BLE001 - the next loop retries
                    print(f"[gen] general model parallelism not changed: {type(exc).__name__}: {exc}", flush=True)
        if self.voice_reserve and "audio" in self._states:
            self._mark_audio(video)
            if video:
                self._serve_need()

    def _voice_loaded(self) -> bool:
        """The audio child is alive and (if it says so in /sante, "tts_charge") keeps a synthesis model loaded."""

        state = self._states["audio"]
        if not self._alive("audio") or state.starting:
            return False
        fam = self.families["audio"]
        if fam.health is not None:
            return True
        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=2.0)
        try:
            conn.request("GET", "/sante")
            rep = conn.getresponse()
            data = json.loads(rep.read() or b"{}")
            return rep.status == 200 and bool(data.get("tts_loaded", True))
        except (OSError, ValueError, http.client.HTTPException, AttributeError):
            return False
        finally:
            conn.close()

    def _mark_audio(self, video: bool) -> None:
        loaded = video and self._voice_loaded()
        try:
            if loaded:
                open(self.flag_audio, "w").close()
            else:
                os.unlink(self.flag_audio)
        except FileNotFoundError:
            pass

    def _serve_need(self) -> None:
        """The video job waits for the voice's memory: the general model returns what is missing (separate child, once per
        delai_besoin_s), then other inactive families except audio if that is not enough."""

        try:
            if time.time() - os.stat(self.need_file).st_mtime > 5.0:     # the child rewrites it every 0.5 s
                return
            with open(self.need_file, encoding="utf-8") as f:
                manque = int(compat_keys.english(json.load(f), warn=False)["nbytes"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        if manque <= 0 or time.monotonic() - self._last_request < self.delay_need_s:
            return
        if self._liberation_video is not None and self._liberation_video.is_alive():
            return
        self._last_request = time.monotonic()

        def release() -> None:
            render = 0
            if self.release is not None:
                try:
                    render = int(self.release(manque))
                except Exception as exc:  # noqa: BLE001
                    print(f"[gen] general model release failed: {type(exc).__name__}: {exc}", flush=True)
                if render > 0:
                    with self._lock_liberation:
                        self._liberees.add("video")
            self.liberations_video += 1
            print(f"[gen] video waiting for voice memory: {manque // MB} MB missing, the general model returned "
                  f"{render // MB} Mo", flush=True)
            if render < manque:
                self._stop_idle(self.families["video"], keep=("audio",))

        self._liberation_video = threading.Thread(target=release, name="pli-gen-memoire-voix", daemon=True)
        self._liberation_video.start()

    def sweep(self) -> None:
        """A turn: stop child processes inactive for too long, and image or video ones if swap has increased."""

        try:
            self._follow_video()
        except Exception as exc:  # noqa: BLE001 - the background does not die
            print(f"[gen] video tracking failed: {type(exc).__name__}: {exc}", flush=True)
        for name, fam in self.families.items():
            state = self._states[name]
            with state.lock:
                gen_child = state.gen_child
                if gen_child is None:
                    continue
                if gen_child.proc.poll() is not None:
                    continue                                   # dead: the next call reports it
                if state.running == 0:
                    if time.monotonic() - state.last_used > unload_delay(fam):
                        if self._busy(fam):                  # a job is running in the child process (video): it stays
                            state.last_used = time.monotonic()
                            state.last_use_epoch = time.time()
                        else:
                            self._stop_child(state)
                    # PLI 6.1.3: a video job runs with no request open (POST answered at once): the set-aside under
                    # pressure watches the swap of a busy child here too (the swap base is the one of its POST)
                    if self.pressure and state.gen_child is not None and state.swap_base is not None:
                        courant = self._read_swap()
                        if (courant is not None and courant - state.swap_base > self.swap_pressure_bytes
                                and self._busy(fam) and self._aside_pressure(fam, courant - state.swap_base)):
                            state.swap_base = courant
                    continue
                watched = fam.watch_swap
                if watched is None:
                    watched = name in SWAP_FAMILIES
                if not watched:
                    continue
                courant = self._read_swap()
                if courant is None:
                    continue
                if state.swap_base is None:
                    state.swap_base = courant
                    continue
                growth = courant - state.swap_base
                # PLI 6.1.3: the set-aside follows swap growth alone. macOS swaps early to keep memory available (essai of
                # 25/11: swap +13.4 GB, still 8.6 GB available): the low-memory test of the guard below never held.
                if self.pressure and growth > self.swap_pressure_bytes and self._aside_pressure(fam, growth):
                    state.swap_base = courant                # the general model goes, the child stays
                elif growth > self.swap_threshold_bytes and self._memory_low():
                    if self._soft_before_stop(fam):          # PLI 7: the others' flexible parts gave the memory back
                        state.swap_base = courant
                    elif fam.keep_rule == "toujours":               # PLI 7.2 (R4): kept, the growth is only reported
                        state.swap_base = courant
                        self._ev(name, "garde_toujours_echange", None, croissance_mo=int(growth // MB))
                    else:
                        self._stop_child(state, f"child process stopped: swap grew by {growth // MB} MB", "echange")
        self._read_floor()
        self._give_back_if_unused()
        try:
            self._follow_room()
        except Exception as exc:  # noqa: BLE001 - the background does not die
            print(f"[gen] room request tracking failed: {type(exc).__name__}: {exc}", flush=True)

    def child_state(self, family: str) -> dict[str, Any]:
        state = self._states[family]
        with state.lock:
            alive = state.gen_child is not None and state.gen_child.proc.poll() is None
            return {"alive": alive, "pid": state.gen_child.proc.pid if state.gen_child else None, "running": state.running}

    def _read_activity(self, fam: Family, state: State) -> dict[str, Any] | None:
        """GET /activite of the child (what it is doing). None: no answer (child without the route, busy, starting)."""

        now = time.monotonic()
        if state.activity is not None and now - state.activity_date < ACTIVITY_VALID_S:
            return state.activity
        conn = http.client.HTTPConnection("127.0.0.1", fam.port, timeout=ACTIVITY_DELAY_S)
        try:
            conn.request("GET", "/activite")
            rep = conn.getresponse()
            data = rep.read()
            d = json.loads(data or b"{}") if rep.status == 200 else None
        except (OSError, ValueError, http.client.HTTPException):
            return None
        finally:
            conn.close()
        if not isinstance(d, dict) or d.get("state") not in ACTIVITY_STATES:
            return None
        state.activity, state.activity_date = d, now
        return d

    def general_state(self) -> dict[str, Any]:
        """For /health: per family the state, the pid, the last usage and the declared memory, and what the child does.

        The old keys stay (etat, pid, dernier_usage, memoire_octets, modele, actifs). PLI 5.8.2 adds:
        etat also takes chargement (weights), fusion_lora and calcule (arrete, demarrage and pret as before);
        tache (synthese, transcription, image, retouche, video: the request in progress, else the last one);
        modele_reel and modele_chemin (what the child really has loaded, None if nothing), voix (voice of a synthesis),
        lora (names applied), etape ({"nom", "fait", "total"} or None), depuis (epoch of the start of this state);
        activite_age_s if the child did not answer and its last reading (at most 30 s old) is shown.

        No family lock: _lancer holds it during the entire child process startup, and the child is asked from here with
        a short delay, in parallel (a child that does not answer does not hold /health back more than that delay).
        """

        vues: dict[str, dict[str, Any] | None] = {}
        fils_read: list[threading.Thread] = []

        def read(name: str, fam: Family, state: State) -> None:
            try:
                vues[name] = self._read_activity(fam, state)
            except Exception:  # noqa: BLE001 - /health does not fail for a reading
                vues[name] = None

        for name, fam in self.families.items():
            state = self._states[name]
            gen_child = state.gen_child
            if gen_child is not None and gen_child.proc.poll() is None and not state.starting and name not in self._in_launch:
                f = threading.Thread(target=read, args=(name, fam, state), daemon=True)
                f.start()
                fils_read.append(f)
        for f in fils_read:
            f.join(ACTIVITY_DELAY_S + 0.5)
        output: dict[str, Any] = {}
        try:
            reading = self.current_disk_read()
        except Exception:  # noqa: BLE001 - /health does not fail for a reading
            reading = {}
        for name, fam in self.families.items():
            state = self._states[name]
            gen_child = state.gen_child
            alive = gen_child is not None and gen_child.proc.poll() is None
            act = vues.get(name) if alive else None
            age = None
            if alive and act is None and name in vues and state.activity is not None:
                age = time.monotonic() - state.activity_date            # no answer: the last reading, if recent
                if age < ACTIVITY_STALE_S:
                    act = state.activity
            if state.starting or name in self._in_launch:
                state_name, since = "demarrage", state.starting_since or None
            elif alive:
                state_name = act["state"] if act else "pret"
                since = (act or {}).get("since") or state.last_use_epoch or None
            else:
                state_name, since = "arrete", state.stop_since or state.last_use_epoch or None
            child = act if alive and act else {}
            task = state.task if state_name in ("pret", "demarrage", "arrete") else (child.get("task") or state.task)
            output[name] = {"state": state_name, "pid": gen_child.proc.pid if alive else None,
                           "last_used": state.last_use_epoch or None, "memory_bytes": fam.memory_bytes,
                           # PLI 5.6.4: the model of the last request (while the child lives) and the requests in progress
                           "model": state.model if alive else None, "running": state.running,
                           # PLI 5.8.2
                           "task": task or child.get("task"), "real_model": child.get("real_model"),
                           "model_path": child.get("model_path"), "voice": child.get("voice"),
                           "lora": list(child.get("lora") or []), "step": child.get("step"), "since": since,
                           "stt_model": child.get("stt_model"),        # PLI 7.6: the audio child's transcription model
                           # PLI 6.1.1: weights streamed from the disk for this family (configured default; a request may force it)
                           "disk_read": reading.get(name)}
            if age is not None and act is not None:
                output[name]["activity_age_s"] = round(age, 1)
        return output

    def stop(self) -> None:
        """Stops the background and all child processes, removes the flag."""

        self._stop.set()
        if self._fond is not None:
            self._fond.join(5)
        for state in self._states.values():
            with state.lock:
                self._stop_child(state)
        for fam in self.families.values():
            self._erase_pid(fam)
        self._give_back_if_unused()
        if self._parallel_reduced and self.parallel is not None:
            try:
                self.parallel(None)
            except Exception:  # noqa: BLE001 - server shutdown
                pass
            self._parallel_reduced = False
        if self.room_file:
            self._erase_room()
        for path in (self.flag, self.flag_others, self.flag_voice, self.flag_video, self.flag_audio,
                       self.need_file):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
