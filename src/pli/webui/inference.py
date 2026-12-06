"""PLI 6: the Inference view, read from the event log (``PLI_EVENTS``).

What each request does now, step by step (queue, loading, reading, writing or computing, done), with its numbers once
done, and the model movements (load, unload, set aside, resume) and prompt snapshots, each to the millisecond.
Only the end of the file is read (``OCTETS`` bytes): the view costs a few milliseconds and never touches a request.
Nothing of the requests' content is in the log, so nothing of it is here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable
from pli import compat_keys

BYTES = 600_000                 # end of the log read at each refresh (about 3,000 events)
WINDOW_S = 1800.0               # requests older than this are left out
N_REQUESTS = 10
N_MOUVEMENTS = 16

FAMILY_KIND = {"image": "image", "video": "video", "audio": "voice"}
TASK_KIND = {"transcription": "listen", "synthese": "voice", "retouche": "image", "image": "image", "video": "video"}

# movements: event -> (icon key, label key). The page draws the icon; r2d2 does the same.
MOUVEMENTS = {"chargement": ("load", "loading"), "charge": ("load", "loaded"), "decharge": ("unload", "unloaded"),
              "mise_de_cote": ("aside", "set_aside"), "reprise": ("reload", "resuming"), "repris": ("reload", "reloaded"),
              "echec": ("fail", "failed")}
INSTANTANES = {"checkpoint": "snapshot", "checkpoint_kept": "snapshot", "system_block_saved": "snapshot_system",
               "spill": "snapshot_disk", "disk_read": "snapshot_read", "checkpoint_evicted": "snapshot_dropped",
               "checkpoint_reduced": "snapshot_reduced"}


def path() -> Path | None:
    p = os.environ.get("PLI_EVENTS", "").strip()
    return Path(p) if p else None


def log_tail(file: Path, nbytes: int = BYTES) -> list[dict[str, Any]]:
    """The last events of the log, oldest first; the first line read may be cut and is dropped."""

    try:
        with open(file, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            raw = f.read()
    except OSError:
        return []
    lines = raw.split(b"\n")
    if size > nbytes:
        lines = lines[1:]
    output = []
    for line in lines:
        if not line.strip():
            continue
        try:
            e = compat_keys.english(json.loads(line), warn=False)
        except ValueError:
            continue
        if isinstance(e, dict) and "a" in e and "t" in e:
            output.append(e)
    return output


MEMORY_REFUSALS = ("memoire", "memory")     # PLI 7.7.2: refusal types of a child that lacks memory
REFUSAL_GIVE_UP_S = 150.0                   # room_wait_s (120 s) and a margin


def _r(x: Any, n: int = 1) -> Any:
    return round(x, n) if isinstance(x, (int, float)) else None


def _text_request(d: dict[str, Any], e: dict[str, Any]) -> None:
    a = e["a"]
    if a == "arrival":
        d.update(kind="text", model=e.get("m"), stage="queue", source=e.get("src"), prompt=e.get("prompt"),
                 history=e.get("history"), max=e.get("max"))
    elif a in ("waiting", "paused"):
        d.setdefault("stage", "queue")
        d["waiting_reason"] = e.get("reason")
    elif a == "prefill_start":
        # PLI 7.6.3: a request whose arrival is before the part of the log read is still a text request: without its
        # kind, the engine's « still there » check never closed it and the dashboard kept its old reading speed
        d.setdefault("kind", "text")
        d.update(stage="read", prompt=e.get("prompt", d.get("prompt")))
    elif a == "vision_start":                  # PLI 7.7.2: the image part encoded before the prompt is read
        d.setdefault("kind", "text")
        d.update(stage="read", step={"name": "vision", "done": 0, "total": e.get("images") or e.get("videos") or 1},
                 vision_tokens=e.get("visual_tokens"), vision_start=e["t"])
    elif a == "vision_end":
        d.pop("step", None)
        d.update(vision_s=_r(e.get("duration"), 2), vision_tokens=e.get("visual_tokens", d.get("vision_tokens")))
    elif a == "lecture":                       # PLI 7.2: one per chunk of a long prompt (server/prompt_fill.py)
        d.setdefault("kind", "text")
        d.update(stage="read", step={"name": "lecture", "done": e.get("tokens_read"), "total": e.get("total")},
                 read_tok_s=_r(e.get("speed")))
    elif a == "prefill_end":
        d.pop("step", None)                    # the reading is over: the step of the reading goes with it
        d.update(stage="write", cached=e.get("cache"), read_s=_r(e.get("duration"), 2))
    elif a == "resume":
        d["stage"] = "write"
    elif a == "done":
        prompt, cache, prefill = e.get("prompt") or 0, e.get("cache") or 0, e.get("prefill") or 0
        tokens_read = max(0, prompt - cache)
        d.update(stage="done", ok=True, prompt=prompt, cached=cache, written=e.get("output"),
                 write_tok_s=_r(e.get("tok_s")), first_token_s=_r(e.get("wait"), 2),
                 read_tok_s=_r(tokens_read / prefill) if prefill and tokens_read else None, end=e["t"])
    elif a == "cancelled":
        d.update(stage="done", ok=False, outcome="cancelled", end=e["t"])


def _gen_request(d: dict[str, Any], e: dict[str, Any]) -> None:
    a = e["a"]
    task = e.get("task")
    if task:
        d["kind"] = TASK_KIND.get(task, FAMILY_KIND.get(e.get("family"), e.get("family")))
        d["task"] = task
        d["family"] = e.get("family")
    if e.get("real_model") or e.get("m"):
        d["model"] = e.get("real_model") or e.get("m") or d.get("model")
    if e.get("lora"):
        d["lora"] = [x.get("name", x) if isinstance(x, dict) else x for x in e["lora"]]
    if a == "gen_arrival":
        d.update(stage="queue", model=e.get("requested_model") or d.get("model"))
    elif a == "gen_load_start":
        d["stage"] = "load"
    elif a == "gen_load_end":
        d.update(stage="compute", load_s=_r(e.get("duration"), 2))
    elif a == "gen_start":
        d["stage"] = "compute"
    elif a == "gen_step":
        d["stage"] = "compute"
        et = e.get("step") or {}
        d["step"] = {"name": et.get("name"), "done": et.get("done"), "total": et.get("total")}
    elif a == "gen_refused" and e.get("type") in MEMORY_REFUSALS:
        # PLI 7.7.2: refused for want of memory, the request waits for room and is served later under the same
        # identifier (05/12/2026: refused at 01:16:00, served at 01:16:22); shown waiting, with why
        d.update(stage="queue", waiting_reason="memory", refused=d.get("refused", 0) + 1, refused_at=e["t"])
    elif a in ("gen_done", "gen_failed", "gen_refused", "gen_cancelled"):
        d.update(stage="done", ok=a == "gen_done", end=e["t"], total_s=_r(e.get("duration")),
                 outcome={"gen_done": "done", "gen_failed": "failed", "gen_refused": "refused",
                          "gen_cancelled": "cancelled"}[a])
        for key, output in (("width", "width"), ("hauteur", "height"), ("steps", "steps"), ("nbytes", "bytes"),
                            ("audio_s", "media_s"), ("seconds", "media_s"), ("size", "size")):
            if e.get(key) is not None:
                d[output] = e[key]
        if d.get("steps") and d.get("total_s"):
            d["s_per_step"] = _r(d["total_s"] / d["steps"], 2)


def view(events: Iterable[dict[str, Any]], now: float, *, window_s: float = WINDOW_S,
        n_requests: int = N_REQUESTS, n_mouvements: int = N_MOUVEMENTS) -> dict[str, Any]:
    requests: dict[str, dict[str, Any]] = {}
    movements: list[dict[str, Any]] = []
    for e in events:
        a, t = e.get("a"), e.get("t")
        if not isinstance(t, (int, float)):
            continue
        if a == "model_move":
            icon, label = MOUVEMENTS.get(e.get("event"), ("other", e.get("event")))
            movements.append({"t": t, "model": (e.get("model") or "").replace("gen:", ""), "kind": e.get("genre"),
                               "icon": icon, "event": label, "s": _r(e.get("duration_s") or e.get("absent_s")
                                                                        or e.get("after_s"))})
            continue
        if a in INSTANTANES:
            movements.append({"t": t, "model": e.get("m"), "kind": "text", "icon": "snapshot", "event": INSTANTANES[a],
                               "tokens": e.get("tokens"), "gib": _r(e.get("gib"), 2), "s": _r(e.get("duration"), 2)})
            continue
        req = e.get("req")
        if not req:
            continue
        if req not in requests:
            if a not in ("arrival", "gen_arrival", "prefill_start", "gen_load_start", "gen_start", "gen_step"):
                continue                                        # its start is before the part of the log read
            requests[req] = {"id": req, "start": t}
        d = requests[req]
        d["last"] = t
        if a.startswith("gen_"):
            _gen_request(d, e)
        else:
            _text_request(d, e)
    # a generation family serves in arrival order: a request still "queued" while a later one of its family has
    # started got no end event (refused by its child before it began) and is left out
    debuts: dict[Any, list[float]] = {}
    for d in requests.values():
        if d.get("family") and d.get("stage") not in (None, "queue"):
            debuts.setdefault(d["family"], []).append(d["start"])
    for d in requests.values():
        if d.get("family") and d.get("stage") == "queue" and any(s > d["start"] for s in debuts.get(d["family"], ())):
            d["stage"] = None
    for d in requests.values():                # PLI 7.7.2: refused for memory and nothing since: given up
        if d.get("stage") == "queue" and d.get("refused") and now - d.get("last", 0) > REFUSAL_GIVE_UP_S:
            d.update(stage="done", ok=False, outcome="refused", end=d["last"])
    keep = [d for d in requests.values() if d.get("stage") and now - d.get("last", 0) <= window_s]
    en_cours = sorted((d for d in keep if d["stage"] != "done"), key=lambda d: d["start"])
    finies = sorted((d for d in keep if d["stage"] == "done"), key=lambda d: -d.get("end", d["last"]))
    for d in en_cours:
        d["age_s"] = _r(now - d["start"])
    for d in finies:
        d["wall_s"] = _r(d.get("end", d["last"]) - d["start"])
    # snapshots come by the dozen per request: keep the last of each kind per model next to the model movements
    vus: set[tuple[Any, Any]] = set()
    retenus = []
    for m in reversed(movements):
        if m["icon"] == "snapshot":
            key = (m["model"], m["event"])
            if key in vus:
                continue
            vus.add(key)
        retenus.append(m)
        if len(retenus) >= n_mouvements:
            break
    return {"requests": (en_cours + finies)[:n_requests], "running": len(en_cours), "movements": retenus,
            "metrics": measures(requests.values())}


def _median(v: list[float]) -> float | None:
    v = sorted(x for x in v if isinstance(x, (int, float)))
    return v[len(v) // 2] if v else None


def measures(requests: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """PLI 7.6 (Nicolas 28/11: prefill, KV, TTFT, TPOT for each model and in total): over the finished text requests of
    the part of the log read, by model and all together. prefill: tokens read a second (median); kv: share of the
    prompts taken from the cache; ttft: seconds to the first token (median); tpot: milliseconds a written token."""

    by: dict[str, list[dict[str, Any]]] = {}
    for d in requests:
        if d.get("kind") == "text" and d.get("stage") == "done" and d.get("ok") and d.get("model"):
            by.setdefault(str(d["model"]), []).append(d)

    def summarize(v: list[dict[str, Any]]) -> dict[str, Any]:
        prompt = sum(int(d.get("prompt") or 0) for d in v)
        cache = sum(int(d.get("cached") or 0) for d in v)
        tpot = [1000.0 / d["write_tok_s"] for d in v if isinstance(d.get("write_tok_s"), (int, float)) and d["write_tok_s"] > 0]
        return {"n": len(v), "prefill_tok_s": _r(_median([d.get("read_tok_s") for d in v])), "prompt_tokens": prompt,
                "cached_tokens": cache, "kv_ratio": _r(cache / prompt, 3) if prompt else None,
                "ttft_s": _r(_median([d.get("first_token_s") for d in v]), 2), "tpot_ms": _r(_median(tpot)),
                "last": max(float(d.get("end", d.get("last", 0)) or 0) for d in v)}

    out = {m: summarize(v) for m, v in by.items()}
    everything = [d for v in by.values() for d in v]
    return {"models": out, "all": summarize(everything) if everything else None, "gen": gen_measures(requests)}


def gen_measures(requests: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """PLI 7.6.15 (Nicolas 02/12: the image, video and audio cards show the model's speed like the text ones): over the
    finished generation requests of the part of the log read, by kind (image, video, voice, listen). total_s: seconds a
    request (median); s_per_step: seconds a step; load_s: loading when there was one; media_s: seconds of sound made or
    heard, or of video made; speed: media seconds per second of work (above 1: faster than real time)."""

    by: dict[str, list[dict[str, Any]]] = {}
    for d in requests:
        if d.get("family") and d.get("stage") == "done" and d.get("ok") and d.get("kind"):
            by.setdefault(str(d["kind"]), []).append(d)
    out: dict[str, Any] = {}
    for kind, v in by.items():
        v.sort(key=lambda d: float(d.get("end", d.get("last", 0)) or 0))
        der = v[-1]
        speed = [d["media_s"] / d["total_s"] for d in v
                   if isinstance(d.get("media_s"), (int, float)) and isinstance(d.get("total_s"), (int, float)) and d["total_s"] > 0]
        out[kind] = {"n": len(v), "total_s": _r(_median([d.get("total_s") for d in v]), 2),
                      "s_per_step": _r(_median([d.get("s_per_step") for d in v]), 2),
                      "load_s": _r(_median([d.get("load_s") for d in v]), 1),
                      "media_s": _r(_median([d.get("media_s") for d in v]), 2),
                      "speed": _r(_median(speed), 2), "model": der.get("model"),
                      "width": der.get("width"), "height": der.get("height"), "steps": der.get("steps"),
                      "size": der.get("size"), "last": float(der.get("end", der.get("last", 0)) or 0)}
    return out


def without_missing(v: dict[str, Any], vivants: set[str], now: float, delay_s: float = 30.0) -> dict[str, Any]:
    """PLI 7.2 (R2): a text request still open in the log but that the engine no longer holds (its client left, or its
    end was not written) for more than ``delai_s`` is closed in the view (stage done, outcome "lost")."""

    for d in v.get("requests") or []:
        if (d.get("kind") == "text" and d.get("stage") not in (None, "done") and d.get("id") not in vivants
                and now - float(d.get("last", 0.0) or 0.0) > delay_s):
            d.update(stage="done", ok=False, outcome="lost", end=d.get("last"))
    v["running"] = sum(1 for d in v.get("requests") or [] if d.get("stage") not in (None, "done"))
    return v


def read(file: Path | None, now: float) -> dict[str, Any]:
    if file is None:
        return {"events_on": False, "requests": [], "running": 0, "movements": []}
    return {"events_on": True, **view(log_tail(file), now)}
