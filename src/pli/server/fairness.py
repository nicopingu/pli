"""PLI 6.1.1: fairness of work that keeps yielding (video against the general model, background prompts)."""

from __future__ import annotations

import os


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
