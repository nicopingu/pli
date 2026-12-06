"""What a generation child is doing, for ``/health`` of the supervisor and for the event log (PLI 5.8.2, not numbered yet).

The child keeps one ``Activite``; the supervisor reads it with ``GET /activite`` (the child's HTTP threads answer while
the MLX thread loads or computes) and the same object writes one line per stage to the event file (``PLI_EVENTS``).

``etat``: ``pret`` (nothing running), ``chargement`` (weights of the model), ``fusion_lora`` (LoRA applied or merged),
``calcule`` (generation). ``etape``: ``{"nom", "fait", "total"}`` or None (``total`` None when it is not known).
Never the text of a request: only names, counts, durations and sizes.

Event actions (fields: t, m, a, req, famille, tache, modele_reel, lora, then the action's own): gen_load_start,
gen_load_end (duree), gen_lora_start, gen_lora_end (duree), gen_start, gen_step (etape, at most one a second),
gen_done (duree, octets), gen_cancelled, gen_failed (type), gen_refused (type). ``gen_arrival`` and the refusals made
before the child (memory, startup) are written by the supervisor.

The child_audio.py and child_image.py children are standalone (``python -I``, other virtual environments): they carry a
verbatim copy of this class between the two ``Activite`` markers; a test compares the three texts.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable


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
