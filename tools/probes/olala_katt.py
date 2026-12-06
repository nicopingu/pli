"""olala_katt.py (03/12/2026, pli72) : attention de K positions en un lancement (metal.K_ATT) contre ligne par ligne,
dans le même processus, à contexte long (N jetons de prompt) : bits identiques à K pas, et durées à chaud."""
import os, sys, time
os.environ.setdefault("OLALA_DETERMINISTIC", "1"); os.environ.setdefault("OLALA_MOE_V3", "0")
from pathlib import Path
import numpy as np
import mlx.core as mx
from pli.families.olala import lane
from pli.families.olala.ovh import metal, model as om
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

olala, tok = lane.load(Path(sys.argv[1]))
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
m = olala.model; bb = m.model


def copy(c):
    if isinstance(c, om.CacheList):
        return om.CacheList(*[copy(x) for x in c.caches])
    if hasattr(c, "cache") and isinstance(c.cache, list):
        n = type(c)(len(c.cache)); n.cache = [None if a is None else mx.array(a) for a in c.cache]; return n
    n = type(c)()
    n.state = tuple(mx.array(x) if isinstance(x, mx.array) else x for x in c.state)
    if hasattr(c, "meta_state"):
        n.meta_state = c.meta_state
    return n


base = tok.encode("Voici une courte note sur la cuisine lorraine : la quiche, la potée et la mirabelle. ")
ids = (base * (N // len(base) + 1))[:N]
c0 = m.make_cache()
out = bb(mx.array([ids]), cache=c0); h = out[0] if isinstance(out, tuple) else out; mx.eval(h)
t = int(mx.argmax(m.lm_head(h[:, -1:].astype(bb.compute_dtype())), axis=-1).item())
# un pas ordinaire pour que les caches aient leur propre tampon (écriture en place possible ensuite)
o = bb(mx.array([[t]]), cache=c0); mx.eval(o[0])
t = int(mx.argmax(metal.head(m.lm_head, o[0]), axis=-1).item())
print(f"contexte {N + 1} jetons", flush=True)


def launched(K, katt, toks, km3=None):
    metal.K_ATT = katt
    metal.K_M3 = katt if km3 is None else km3
    cb = [copy(c) for c in c0]
    # un pas ordinaire sur la copie : tampon propre, puis decode_k en place
    o = bb(mx.array([[toks[0]]]), cache=cb); mx.eval(o[0])
    x = bb.embedding(mx.array([toks[1:K + 1]])).astype(mx.float32)
    kv0 = cb[bb.attn_idx[0]][0]
    pos = om._positions(kv0, 1, K)
    mx.synchronize(); t1 = time.perf_counter()
    r = metal.decode_k(bb, x, cb, pos); mx.eval(r)
    mx.synchronize()
    return np.array(r[0]), (time.perf_counter() - t1) * 1000


toks = [t] * 9
for K in (2, 4, 8):
    a, _ = launched(K, False, toks)
    b, _ = launched(K, True, toks)
    c, _ = launched(K, False, toks, km3=True)
    print(f"K={K} : mêmes bits (att + m3) {bool(np.array_equal(a, b))} ; (m3 seul) {bool(np.array_equal(a, c))}", flush=True)
for K in (1, 2, 4, 8):
    d0, d1 = [], []
    for rep in range(9):
        d0.append(launched(K, False, toks)[1]); d1.append(launched(K, True, toks)[1])
    d0, d1 = sorted(d0[2:]), sorted(d1[2:])
    print(f"K={K} : ligne par ligne {d0[len(d0)//2]:.1f} ms ; attention + pas récurrent en un lancement {d1[len(d1)//2]:.1f} ms", flush=True)
