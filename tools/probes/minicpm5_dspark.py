"""essai_dspark.py : famille minicpm5_moe avec le brouillon DSpark, sans serveur : prompt par prefill + absorb, puis
tours « brouillon de 7, vérification en une fenêtre » en glouton ; taux d'acceptation, jetons par tour, vitesse, et
texte identique au décodage d'un jeton à la fois."""
import sys, time
from pathlib import Path
import mlx.core as mx
from pli.families.minicpm5_moe import model as fam

lane, tok = fam.load(Path(sys.argv[1]), check=True, drafter=sys.argv[2])
print("brouillon actif :", lane.dspark is not None, "fenêtre", lane.exact_width, flush=True)
greedy = None


def run(prompt, n_max, draft):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
    cache = lane.make_cache()
    h = lane.prefill(mx.array([ids]), cache)
    lane.absorb_draft_context(h, mx.array(ids[1:], dtype=mx.uint32), cache, start=0)
    pending = int(mx.argmax(lane.head(h[:, -1:])[0, -1]).item())
    out, rounds, acc, t0 = [pending], 0, 0, time.perf_counter()
    drafts = []
    while len(out) < n_max and pending not in (1, 130073):
        window = [pending] + (drafts if draft else [])
        pos = int(cache[0].offset)
        hid = lane.hidden(mx.array(window), cache)
        lg = lane.head(hid)[0]
        pred = [int(t) for t in mx.argmax(lg, axis=-1).tolist()]
        keep = 1
        while keep < len(window) and window[keep] == pred[keep - 1]:
            keep += 1
        acc += keep - 1
        lane.keep_rows(cache, len(window), keep)
        new = window[1:keep] + [pred[keep - 1]]
        out += new
        pending = out[-1]
        rounds += 1
        if draft:
            follow = out[-keep:] if False else [*window[1:keep], pred[keep - 1]]
            d = lane.speculate(cache, mx.array(follow, dtype=mx.uint32), pos, None, start=0)
            drafts = [int(t) for t in lane.settle(cache, keep, d, pos + keep, None, lane.dspark.size).tolist()]
    dt = time.perf_counter() - t0
    return out, rounds, acc, dt


for q in ("Write a Python function that returns the n-th Fibonacci number, iteratively, with a docstring.",
          "Explique en trois phrases pourquoi le ciel est bleu."):
    a, ra, _, da = run(q, 120, False)
    b, rb, acc, db = run(q, 120, True)
    n = min(len(a), len(b))
    print(f"--- {q[:50]}\nmême texte : {a[:n] == b[:n]} ; sans brouillon {len(a)} jetons en {da:.2f} s ({len(a)/da:.1f} j/s) ; "
          f"DSpark {len(b)} jetons en {rb} tours, {acc} brouillons acceptés, {db:.2f} s ({len(b)/db:.1f} j/s)", flush=True)
    print(repr(tok.decode(b))[:200], flush=True)
