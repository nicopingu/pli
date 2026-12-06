"""Movements and activity of the models served by one PLI parent (PLI 6, ``--multi`` and ``--supervise``).

Movements: load, unload, set aside (the general model stops, its conversations saved on disk, for a generation) and
resumption, each with its time and duration. A watcher thread of the parent reads, once a second, states that are
already in memory (the gate of the general model, the other models of multi.toml, the generation children of the
supervisor): no HTTP call, no measure, nothing asked of a model. It runs without the page because a movement missed is
lost; it costs one comparison of a few strings a second. The last ``GARDES`` movements are kept in memory, shown by
``/health`` (``mouvements``) and the web page, and written to the event log (``PLI_EVENTS``, action ``model_move``)
when it is on.

Activity: for each model, what it does now (reading the prompt, writing, computing an image, a video or a voice,
loading), for which kind of action (text, image, video, voice, transcription) and on which resource (GPU, Neural
Engine, CPU). Built from the same readings as /health, when /health or the page asks.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any, Callable

KEPT = 200
INTERVAL_S = 1.0

# a model's state in this module's words
STOPPED, LOADING, READY, DE_COTE, RESUME = "arrete", "chargement", "pret", "de_cote", "reprise"


class MovementLog:
    def __init__(self, kept: int = KEPT, clock: Callable[[], float] = time.time) -> None:
        self._l: deque[dict[str, Any]] = deque(maxlen=kept)
        self._lock = threading.Lock()
        self._clock = clock

    def noter(self, model: str, event: str, **champs: Any) -> dict[str, Any]:
        e = {"t": round(self._clock(), 3), "model": model, "event": event,
             **{k: v for k, v in champs.items() if v is not None}}
        with self._lock:
            self._l.append(e)
        try:
            from pli.additions import events

            if events.active():
                events.ev("model_move", model=model, event=event,
                          **{k: v for k, v in champs.items() if v is not None})
        except Exception:  # noqa: BLE001 - the log never stops anything
            pass
        return e

    def derniers(self, n: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._l)[-n:]


class Tracker:
    """Turns successive states into movements: ``observer(nom, etat, kind)`` with this module's states."""

    def __init__(self, log: MovementLog, clock: Callable[[], float] = time.time) -> None:
        self.log = log
        self._clock = clock
        self._state: dict[str, tuple[str, float]] = {}          # model -> (state, since)
        self._aside_since: dict[str, float] = {}

    def observer(self, name: str, state: str, kind: str) -> None:
        now = self._clock()
        before, since = self._state.get(name, (None, now))
        if state == before:
            return
        self._state[name] = (state, now)
        if before is None and state != LOADING:
            return                                              # the first reading: a state, not a movement
        duration = round(now - since, 1) if before is not None else None
        j = self.log
        if state == LOADING:
            j.noter(name, "chargement", genre=kind)
        elif state == READY and before == LOADING:
            j.noter(name, "charge", genre=kind, duration_s=duration)
        elif state == DE_COTE:
            self._aside_since[name] = now
            j.noter(name, "mise_de_cote", genre=kind, after_s=duration)
        elif state == RESUME:
            j.noter(name, "reprise", genre=kind)
        elif state == READY and before == RESUME:
            absent = self._aside_since.pop(name, None)
            j.noter(name, "repris", genre=kind, duration_s=duration,
                    absent_s=round(now - absent, 1) if absent is not None else None)
        elif state == READY and before == DE_COTE:                 # back without a resumption state seen (fast)
            absent = self._aside_since.pop(name, None)
            j.noter(name, "repris", genre=kind, absent_s=round(now - absent, 1) if absent is not None else None)
        elif state == "echec":
            j.noter(name, "echec", genre=kind)
        elif state == STOPPED:
            j.noter(name, "decharge", genre=kind, after_s=duration if before == READY else None)


# readings of the parent -------------------------------------------------------------------------------------------

def parent_states(p: Any) -> dict[str, tuple[str, str]]:
    """model -> (state, kind) from the parent's memory only."""

    from pli.gen import external, gate

    output: dict[str, tuple[str, str]] = {}
    router = getattr(p, "router", None)
    main = router.main_name if router is not None else "general"
    e = p.gate.state
    output[main] = ({gate.STARTING: LOADING, gate.LOADED: READY, gate.DE_COTE: DE_COTE,
                          gate.RESUME: RESUME}.get(e, e), "texte")
    for name, x in (getattr(p, "externes", None) or {}).items():
        output[name] = ({external.STOPPED: STOPPED, external.STARTING: LOADING, external.READY: READY,
                        external.STOP: STOPPED}.get(x.state, x.state), "texte")
    sup = getattr(p, "sup", None)
    for name, state in (getattr(sup, "_states", None) or {}).items():
        gen_child = state.gen_child
        alive = gen_child is not None and gen_child.proc.poll() is None
        output[f"gen:{name}"] = (LOADING if (state.starting or name in getattr(sup, "_in_launch", ()))
                                else READY if alive else STOPPED, name)
    return output


class Watcher:
    """The parent's thread: one reading a second, movements into the journal."""

    def __init__(self, p: Any, interval_s: float = INTERVAL_S) -> None:
        self.p = p
        self.log = MovementLog()
        self.tracking = Tracker(self.log)
        self.interval_s = interval_s
        self._end = threading.Event()
        self._fil: threading.Thread | None = None

    def read(self) -> None:
        try:
            for name, (state, kind) in parent_states(self.p).items():
                self.tracking.observer(name, state, kind)
        except Exception:  # noqa: BLE001 - a reading never stops the parent
            pass

    def start(self) -> None:
        def loop() -> None:
            while not self._end.wait(self.interval_s):
                self.read()

        self.read()
        self._fil = threading.Thread(target=loop, name="pli-mouvements", daemon=True)
        self._fil.start()

    def stop(self) -> None:
        self._end.set()


# activity ---------------------------------------------------------------------------------------------------------

FAMILY_KIND = {"audio": "voix", "image": "image", "video": "video"}


def _ane_text(environ: Any = os.environ) -> bool:
    return any(environ.get(v) == "1" for v in ("PLI_ANE_FFN",))


def family_resource(name: str, view: dict[str, Any]) -> str:
    """The resource a generation child computes on. The voices of tiny-voca (ONNX) run on the CPU; the others, MLX, on
    the GPU."""

    task = str(view.get("task") or "")
    model = " ".join(str(view.get(k) or "") for k in ("model", "real_model", "voice")).lower()
    if name == "audio" and task != "transcription" and ("tiny" in model or "shyrka-mini" in model):
        return "CPU"
    return "GPU"


def external_models(p: Any) -> list[dict[str, Any]]:
    """The other models of multi.toml with llama-swap's state words (ready, starting), for ``activite``."""

    from pli.gen import external

    return [{"model": name, "main": False,
             "state": {external.READY: "ready", external.STARTING: "starting"}.get(x.state, "stopped")}
            for name, x in (getattr(p, "externes", None) or {}).items()]


def activity(health: dict[str, Any], models: list[dict[str, Any]] | None = None,
             environ: Any = os.environ) -> list[dict[str, Any]]:
    """One row per model: ``modele``, ``genre`` (texte, image, video, voix, transcription), ``fait`` (repos, lecture,
    ecriture, calcul, chargement, de_cote, arrete), ``ressource`` (GPU, GPU+ANE, CPU), and counts."""

    lines: list[dict[str, Any]] = []
    request_list = list(health.get("requests") or [])
    reading = sum(1 for r in request_list if r.get("state") == "prefilling")
    write = sum(1 for r in request_list if r.get("state") == "decoding")
    waiting = sum(1 for r in request_list if r.get("state") == "waiting") + int(
        (health.get("general_state") or {}).get("pending") or 0)
    ge = (health.get("general_state") or {}).get("state")
    done = ("de_cote" if ge == "de_cote" else "chargement" if ge in ("demarrage", "reprise")
            else "ecriture" if write else "lecture" if reading else "repos")
    lines.append({"model": health.get("model") or "general", "genre": "texte", "done": done,
                   "resource": "GPU+ANE" if _ane_text(environ) else "GPU",
                   "reading": reading, "write": write, "waiting": waiting})
    for m in models or []:
        if m.get("main"):
            continue
        lines.append({"model": m["model"], "genre": "texte", "resource": "GPU",
                       "done": {"ready": "pret", "starting": "chargement"}.get(m.get("state"), "arrete")})
    for name, view in (health.get("gen") or {}).items():
        view = view or {}
        state = view.get("state")
        task = view.get("task")
        kind = "transcription" if task == "transcription" else FAMILY_KIND.get(name, name)
        done = {"calcule": "calcul", "chargement": "chargement", "fusion_lora": "chargement", "demarrage": "chargement",
                "pret": "repos", "arrete": "arrete"}.get(state, state or "arrete")
        lines.append({"model": view.get("real_model") or view.get("model") or name, "family": name, "genre": kind,
                       "done": done, "resource": family_resource(name, view), "step": view.get("step")})
    return lines
