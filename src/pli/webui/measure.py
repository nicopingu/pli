"""Light measure of the machine for the web page (PLI 6): CPU, GPU and Neural Engine use and power, memory, temperatures.

Read with macmon (github.com/vladkens/macmon, MIT, ``brew install macmon``): no sudo, the same IOReport counters as
powermetrics, about 0.05 s of CPU per sample (measured on c3po, M1 Ultra: ``macmon pipe -s 1`` 0.8 s wall, 0.05 s user).
Chosen on 24/11/2026 against powermetrics (sudo, heavy), aneperf (no licence, Go; it reads the ANE utilization
histogram), SiliconScope (a SwiftUI app with an agent) and neural-monitor (a training logger, no ANE): macmon gives
the ANE power, not an ANE utilization; the page shows the power and calls the ANE active above ``ANE_ACTIF_W``.

The sampler runs only while the page asks: it starts ``macmon pipe -i 1000`` at the first reading and stops it when
no page read for ``ARRET_S``. Without macmon nothing runs and the reading says how to get it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from typing import Any

STOP_S = 15.0
INTERVAL_MS = 1000
ANE_ACTIVE_W = 0.05
PATHS = ("/opt/homebrew/bin/macmon", "/usr/local/bin/macmon")


def find() -> str | None:
    path = shutil.which("macmon")
    if path:
        return path
    import os

    return next((c for c in PATHS if os.access(c, os.X_OK)), None)


def reduce(d: dict[str, Any]) -> dict[str, Any]:
    """The fields of one macmon sample that the page shows (units in the names)."""

    mem = d.get("memory") or {}
    temp = d.get("temp") or {}
    ane_w = float(d.get("ane_power") or 0.0)
    return {
        "cpu_pct": round(100 * float(d.get("cpu_usage_pct") or 0.0), 1),
        "pcpu_pct": round(100 * float(d.get("pcpu_active_ratio") or 0.0), 1),
        "ecpu_pct": round(100 * float(d.get("ecpu_active_ratio") or 0.0), 1),
        "gpu_pct": round(100 * float(d.get("gpu_active_ratio") or 0.0), 1),
        "gpu_mhz": d.get("gpu_freq_mhz"),
        "cpu_w": round(float(d.get("cpu_power") or 0.0), 2), "gpu_w": round(float(d.get("gpu_power") or 0.0), 2),
        "ane_w": round(ane_w, 2), "ane_active": ane_w >= ANE_ACTIVE_W,
        "all_w": round(float(d.get("all_power") or 0.0), 2), "sys_w": round(float(d.get("sys_power") or 0.0), 2),
        "ram_used": mem.get("ram_usage"), "ram_total": mem.get("ram_total"), "swap_used": mem.get("swap_usage"),
        "cpu_c": round(float(temp.get("cpu_temp_avg") or 0.0), 1), "gpu_c": round(float(temp.get("gpu_temp_avg") or 0.0), 1),
        "time": d.get("timestamp"),
    }


class Sampler:
    def __init__(self, path: str | None = None, stop_s: float = STOP_S, interval_ms: int = INTERVAL_MS,
                 clock=time.monotonic) -> None:
        self.path = path
        self.stop_s = stop_s
        self.interval_ms = interval_ms
        self._clock = clock
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._last: dict[str, Any] | None = None
        self._was_read = 0.0
        self.error: str | None = None

    def read(self) -> dict[str, Any]:
        """The last sample (starting the sampler if needed); never waits for macmon."""

        path = self.path or find()
        if not path:
            return {"available": False, "how": "brew install macmon (MIT, no sudo)"}
        with self._lock:
            self._was_read = self._clock()
            if self._proc is None or self._proc.poll() is not None:
                self._launch(path)
            d = self._last
        return {"available": True, "tool": "macmon", "sample": d, "error": self.error}

    def _launch(self, path: str) -> None:            # lock held
        try:
            self._proc = subprocess.Popen([path, "pipe", "-i", str(self.interval_ms)], stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
        except OSError as exc:
            self.error = type(exc).__name__
            self._proc = None
            return
        threading.Thread(target=self._read_output, args=(self._proc,), name="pli-macmon", daemon=True).start()
        threading.Thread(target=self._watch, args=(self._proc,), name="pli-macmon-arret", daemon=True).start()

    def _read_output(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:                      # type: ignore[union-attr]
            try:
                d = reduce(json.loads(line))
            except (ValueError, TypeError, AttributeError):
                continue
            with self._lock:
                self._last = d
                self.error = None

    def _watch(self, proc: subprocess.Popen) -> None:
        """Stops macmon when the page has not read for ``arret_s`` (the page is closed)."""

        while proc.poll() is None:
            time.sleep(min(1.0, self.stop_s / 3))
            with self._lock:
                idle = self._clock() - self._was_read > self.stop_s
            if idle:
                self.stop()
                return

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def runs(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None
