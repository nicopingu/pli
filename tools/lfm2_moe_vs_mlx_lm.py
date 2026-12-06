"""Greedy tokens of a real LFM2-MoE checkpoint: mlx_lm's own forward against PLI's family, solo and sharing rounds.

Loads the checkpoint twice, one after the other and never together (about 8.5 GB each for the 8-bit one), so it must
run through the bench queue. Usage:

    python tools/lfm2_moe_vs_mlx_lm.py MODEL_DIR [--tokens 64] [--json out.json]

Exit code 0 when every prompt's first ``--tokens`` greedy tokens are identical in the three runs (mlx_lm, PLI solo, PLI
with all the prompts in flight together), 1 otherwise; the first differing position of each prompt is printed.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

PROMPTS = (
    "Explain in three sentences how a short convolution differs from self-attention.",
    "Write a Python function that merges overlapping intervals, with a docstring.",
    "Quelle est la capitale de la Lorraine, et pourquoi Metz a-t-elle autant d'histoire ?",
    "List five prime numbers larger than 1000 and check each one.",
    "Summarize this text: " + " ".join(["The ferry stopped for the first time anyone could remember."] * 40),
)


def encode(tokenizer: Any, text: str) -> list[int]:
    """The checkpoint's chat template applied to one user message, as token ids."""

    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
    if isinstance(ids, str):
        ids = tokenizer.encode(ids, add_special_tokens=False)
    return [int(t) for t in ids]


def cut_at_eos(ids: list[int], eos: set[int]) -> list[int]:
    for i, t in enumerate(ids):
        if t in eos:
            return ids[:i]
    return ids


def reference(model: Any, prompts: list[list[int]], count: int) -> list[list[int]]:
    """mlx_lm's greedy tokens, one prompt at a time through ``model(...)`` and its own cache."""

    import mlx.core as mx

    out = []
    for prompt in prompts:
        cache = model.make_cache()
        logits = model(mx.array([prompt], dtype=mx.uint32), cache=cache)[0, -1]
        tokens = []
        for _ in range(count):
            token = int(mx.argmax(logits).item())
            tokens.append(token)
            logits = model(mx.array([[token]], dtype=mx.uint32), cache=cache)[0, -1]
        out.append(tokens)
    return out


def pli(model: Any, prompts: list[list[int]], count: int) -> tuple[list[list[int]], list[list[int]], dict[str, Any]]:
    """PLI's greedy tokens: each prompt alone in a fresh engine, then all together in one."""

    from pli.engine.lane_engine import LaneEngine, LaneStream

    width = int(getattr(model, "exact_width", 1) or 1)

    def engine() -> LaneEngine:
        return LaneEngine(model, max_rows=width, max_draft=max(0, width - 1))

    solo = []
    for prompt in prompts:
        e = engine()
        stream = LaneStream(stream_id="s", prompt_ids=list(prompt), max_new_tokens=count)
        e.add_stream(stream)
        e.run()
        solo.append([int(t) for t in stream.emitted])
    e = engine()
    streams = [LaneStream(stream_id=f"s{i}", prompt_ids=list(p), max_new_tokens=count) for i, p in enumerate(prompts)]
    for stream in streams:
        e.add_stream(stream)
    e.run()
    info = {"exact_width": width, "max_streams": int(getattr(model, "max_streams", 1)),
            "streams_exact": bool(getattr(model, "streams_exact", True)),
            "shared_rounds": sum(1 for r in e.round_stats if r.streams > 1), "rounds": len(e.round_stats)}
    return solo, [[int(t) for t in s.emitted] for s in streams], info


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(ref: list[list[int]], solo: list[list[int]], shared: list[list[int]], eos: set[int]) -> list[dict[str, Any]]:
    rows = []
    for i, (r, s, t) in enumerate(zip(ref, solo, shared)):
        r, s, t = (cut_at_eos(x, eos) for x in (r, s, t))
        rows.append({"prompt": i, "tokens": len(r), "solo_vs_mlx_lm": first_difference(r, s),
                     "shared_vs_mlx_lm": first_difference(r, t), "shared_vs_solo": first_difference(s, t)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(str(args.model_dir))
    prompts = [encode(tokenizer, p) for p in PROMPTS]
    eos = {int(t) for t in (getattr(tokenizer, "eos_token_ids", None) or [])}
    print(f"[lfm2] prompts of {[len(p) for p in prompts]} tokens; eos {sorted(eos)}", flush=True)
    ref = reference(model, prompts, args.tokens)
    del model
    gc.collect()
    mx.clear_cache()
    print(f"[lfm2] mlx_lm done; peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)

    from pli import families

    mx.reset_peak_memory()
    family, _ = families.load(args.model_dir)
    solo, shared, info = pli(family, prompts, args.tokens)
    print(f"[lfm2] PLI done {info}; peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)

    rows = compare(ref, solo, shared, eos)
    for row in rows:
        print(json.dumps(row))
    bad = [r for r in rows if any(r[k] is not None for k in ("solo_vs_mlx_lm", "shared_vs_mlx_lm", "shared_vs_solo"))]
    if args.json:
        args.json.write_text(json.dumps({"info": info, "rows": rows, "ref": ref, "solo": solo, "shared": shared}))
    print("[lfm2] " + ("identical on every prompt" if not bad else f"{len(bad)} prompt(s) differ"), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
