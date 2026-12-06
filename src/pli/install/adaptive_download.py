"""Model downloads whose number of parallel files follows the measured speed (PLI 7.8.0).

Nicolas, 05/12/2026: « rendre le nombre de fils dynamique pour l'adapter sur une médiane ou une moyenne si la vitesse
augmente ou diminue » (64 is his own setting, not a default for everyone).

``Controller`` is a hill climb on the median throughput: it starts at ``start`` files at once, measures the speed once a
second, and after ``window`` readings compares the median at this level with the median of the level before. More than
``gain`` better: one step up (x1.5, at most ``maximum``); more than ``gain`` worse: back to the level before, and no
step up for ``hold`` windows; otherwise it stays. The speed is the growth of the files in the download folder (the
partial files included), so it does not depend on the downloader's own reporting.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import statistics
import threading
import time
from typing import Callable


class Controller:
    def __init__(self, start: int = 8, minimum: int = 2, maximum: int = 64, window: int = 5, gain: float = 0.10,
                 hold: int = 3) -> None:
        self.level, self.minimum, self.maximum = start, minimum, maximum
        self.window, self.gain, self.hold = window, gain, hold
        self.samples: list[float] = []
        self.previous: tuple[int, float] | None = None       # (level, median) of the level before
        self.frozen = 0

    def feed(self, bytes_per_s: float) -> int:
        """One speed reading; returns the number of files to download at once from now on."""

        self.samples.append(bytes_per_s)
        if len(self.samples) < self.window:
            return self.level
        median = statistics.median(self.samples)
        self.samples = []
        if self.frozen:
            self.frozen -= 1
        if self.previous is not None:
            before_level, before = self.previous
            if before and median < before * (1 - self.gain) and before_level != self.level:
                self.level, self.frozen = before_level, self.hold          # worse: back to the level before
                self.previous = (before_level, before)
                return self.level
            if before and median < before * (1 - self.gain):               # same level, the speed fell (network)
                self.level, self.frozen = max(self.minimum, int(self.level / 1.5)), self.hold
                self.previous = (self.level, median)
                return self.level
            if before and median <= before * (1 + self.gain):
                self.previous = (self.level, median)
                return self.level                                          # no clear gain: stay
        self.previous = (self.level, median)
        if not self.frozen and self.level < self.maximum:
            self.level = min(self.maximum, max(self.level + 1, int(self.level * 1.5)))
        return self.level


def folder_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def run(tasks: list[Callable[[], None]], measure: Callable[[], int], workers: str | int = "auto",
        controller: Controller | None = None, interval: float = 1.0,
        on_progress: Callable[[int, int], None] | None = None) -> None:
    """Run ``tasks`` with a number at once that ``controller`` adapts to the growth of ``measure()`` (bytes)."""

    fixed = None if str(workers) == "auto" else max(1, int(workers))
    ctl = controller or Controller()
    target = [fixed or ctl.level]
    lock = threading.Condition()
    active = [0]
    done = threading.Event()

    def guarded(task: Callable[[], None]) -> None:
        with lock:
            while active[0] >= target[0]:
                lock.wait(0.5)
            active[0] += 1
        try:
            task()
        finally:
            with lock:
                active[0] -= 1
                lock.notify_all()

    def watch() -> None:
        last, t_last = measure(), time.monotonic()
        while not done.wait(interval):
            now, t = measure(), time.monotonic()
            speed = max(0.0, (now - last) / max(1e-6, t - t_last))
            last, t_last = now, t
            if on_progress is not None:
                on_progress(now, target[0])
            if fixed is None:
                level = ctl.feed(speed)
                with lock:
                    if level != target[0]:
                        print(f"[pli] download: {level} files at once ({speed / 2**20:.0f} MB/s)", flush=True)
                    target[0] = level
                    lock.notify_all()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(64, len(tasks)))) as pool:
            for f in [pool.submit(guarded, t) for t in tasks]:
                f.result()
    finally:
        done.set()


def download(repo: str, workers: str | int = "auto", cache_dir: str | None = None,
             on_progress: Callable[[int, int, int], None] | None = None) -> str:
    """The files of ``repo`` into the Hugging Face cache (or ``cache_dir``), largest first; returns the snapshot folder."""

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from pli.install import storage

    cache_dir = cache_dir or (str(storage.models_dir()) if storage.models_dir() else None)
    info = HfApi().model_info(repo, files_metadata=True)
    files = sorted(info.siblings or [], key=lambda s: -(s.size or 0))
    from huggingface_hub import constants
    root = Path(cache_dir or constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    total = sum(s.size or 0 for s in files)
    print(f"[pli] download: {repo}, {len(files)} files, {total / 2**30:.1f} GB", flush=True)
    tasks = [lambda f=s.rfilename: hf_hub_download(repo, f, revision=info.sha, cache_dir=cache_dir) for s in files]
    start = folder_bytes(root) if root.exists() else 0
    progress = (lambda done, n: on_progress(max(0, done - start), total, n)) if on_progress else None
    run(tasks, lambda: folder_bytes(root) if root.exists() else 0, workers=workers, on_progress=progress)
    return snapshot_download(repo, revision=info.sha, cache_dir=cache_dir, local_files_only=True)


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "chat_template.jinja", "generation_config.json")


def copy_tokenizer(tokenizer_repo: str, model_repo: str, cache_dir: str | None = None) -> Path:
    """The standard tokenizer of ``tokenizer_repo`` into ``tokenizer-compat/`` of ``model_repo`` (oQ checkpoints ship none)."""

    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(tokenizer_repo, allow_patterns=list(TOKENIZER_FILES), cache_dir=cache_dir))
    dst = Path(snapshot_download(model_repo, cache_dir=cache_dir, local_files_only=True)) / "tokenizer-compat"
    dst.mkdir(exist_ok=True)
    for name in TOKENIZER_FILES:
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
    return dst
