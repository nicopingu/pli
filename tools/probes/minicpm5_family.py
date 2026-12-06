"""essai_famille.py (03/12/2026, pli72) : famille PLI minicpm5_moe sur luke. 1) mlx_lm (module de la famille) répond-il
correctement (glouton, sans raisonnement) ; 2) le moteur à voies (hidden + head, pas d'un jeton) donne-t-il les mêmes
jetons ; 3) contrôles de chargement (fenêtres exactes, coûts)."""
import sys, time
from pathlib import Path
import mlx.core as mx
from pli.families.minicpm5_moe import model as fam

d = Path(sys.argv[1])
t0 = time.perf_counter()
lane, tok = fam.load(d, check=False)
print(f"chargé en {time.perf_counter() - t0:.1f} s ; mémoire active {mx.get_active_memory() / 2**30:.1f} Gio", flush=True)
m = lane.model
for q in ("Quelle est la capitale du Portugal ? Réponds en une phrase.",
          "Write a Python function that returns the n-th Fibonacci number, iteratively."):
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
    # référence : forward mlx_lm, glouton
    cache = m.make_cache()
    logits = m(mx.array([ids]), cache=cache)
    ref = []
    t1 = time.perf_counter()
    for _ in range(80):
        t = int(mx.argmax(logits[0, -1]).item())
        ref.append(t)
        if t in (1, 130073):
            break
        logits = m(mx.array([[t]]), cache=cache)
    dt = time.perf_counter() - t1
    print(f"--- {q}\n{tok.decode(ref)!r}\n({len(ref)} jetons, {len(ref) / dt:.1f} jetons/s)", flush=True)
    # moteur à voies : hidden puis head, un jeton à la fois
    c2 = lane.make_cache()
    h = lane.hidden(mx.array(ids), c2)
    out = []
    for _ in range(len(ref)):
        t = int(mx.argmax(lane.head(h[:, -1:])[0, -1]).item())
        out.append(t)
        if t in (1, 130073):
            break
        h = lane.hidden(mx.array([t]), c2)
    print(f"moteur à voies : mêmes jetons {out == ref}", flush=True)
print("contrôles de chargement :", flush=True)
ew, costs = lane.check_windows(tok)
print(f"fenêtre exacte {ew} ; coûts {costs}", flush=True)
