"""olala_k.py (02/12/2026, pli72) : metal.decode_k (K jetons d'un même flux en un passage) donne-t-il, position par
position, les mêmes bits que K pas de décodage à un jeton ? Même état de départ (prompt lu une fois, caches recopiés),
jetons choisis par le décodage pas à pas (le plus probable). OLALA_ROW_EXACT=1 et OLALA_DETERMINISTIC=1 requis."""
import os, sys, time
os.environ.setdefault("OLALA_DETERMINISTIC", "1"); os.environ.setdefault("OLALA_MOE_V3", "0")
from pathlib import Path
import numpy as np
import mlx.core as mx
from pli.families.olala import lane
from pli.families.olala.ovh import metal, model as om

olala, tok = lane.load(Path(sys.argv[1]))
m = olala.model
bb = m.model


def copy(c):
    if isinstance(c, om.CacheList):
        return om.CacheList(*[copy(x) for x in c.caches])
    if hasattr(c, "cache") and isinstance(c.cache, list):
        n = type(c)(len(c.cache))
        n.cache = [None if a is None else mx.array(a) for a in c.cache]
        return n
    n = type(c)()
    n.state = tuple(mx.array(x) if isinstance(x, mx.array) else x for x in c.state)
    if hasattr(c, "meta_state"):
        n.meta_state = c.meta_state
    return n


ids = tok.encode("Voici une courte note sur la cuisine lorraine : la quiche, la potée et la mirabelle. " * 3)
c0 = m.make_cache()
out = bb(mx.array([ids]), cache=c0)
h = out[0] if isinstance(out, tuple) else out
mx.eval(h)
t = int(mx.argmax(m.lm_head(h[:, -1:].astype(bb.compute_dtype())), axis=-1).item())
for K in (2, 4, 8):
    # référence : K pas à un jeton
    ca = [copy(c) for c in c0]
    toks, ref = [], []
    tk = t
    for k in range(K):
        toks.append(tk)
        o = bb(mx.array([[tk]]), cache=ca)
        assert isinstance(o, tuple), "le pas à un jeton doit prendre le chemin fusionné"
        r = o[0]
        mx.eval(r)
        ref.append(np.array(r[0, 0]))
        tk = int(mx.argmax(metal.head(m.lm_head, r), axis=-1).item())
    # decode_k sur les mêmes K jetons
    cb = [copy(c) for c in c0]
    x = bb.embedding(mx.array([toks])).astype(mx.float32)
    kv0 = cb[bb.attn_idx[0]][0] if bb.attn_idx else None
    pos = om._positions(kv0, 1, K)
    tt = time.perf_counter()
    rk = metal.decode_k(bb, x, cb, pos)
    mx.eval(rk)
    dt = (time.perf_counter() - tt) * 1000
    rk = np.array(rk[0])
    equal = [bool(np.array_equal(rk[k], ref[k])) for k in range(K)]
    ecart = max(float(np.max(np.abs(rk[k] - ref[k]))) for k in range(K))
    print(f"K={K} : identiques {equal} ; écart max {ecart:.3g} ; jetons {toks} ; decode_k {dt:.1f} ms (1er appel compris)", flush=True)

# durées à chaud (médiane de 7 après 2 de chauffe), même départ à chaque fois
print("durées à chaud :", flush=True)
for K in (1, 2, 4, 8):
    seq, fus = [], []
    for rep in range(9):
        ca = [copy(c) for c in c0]; mx.eval([a for c in ca for a in getattr(c, "state", []) if isinstance(a, mx.array)] if False else [])
        mx.synchronize(); t1 = time.perf_counter()
        for k in range(K):
            o = bb(mx.array([[t]]), cache=ca); mx.eval(o[0])
        mx.synchronize(); seq.append((time.perf_counter() - t1) * 1000)
        cb = [copy(c) for c in c0]
        x = bb.embedding(mx.array([[t] * K])).astype(mx.float32)
        kv0 = cb[bb.attn_idx[0]][0] if bb.attn_idx else None
        pos = om._positions(kv0, 1, K)
        mx.synchronize(); t1 = time.perf_counter()
        r = metal.decode_k(bb, x, cb, pos); mx.eval(r)
        mx.synchronize(); fus.append((time.perf_counter() - t1) * 1000)
    seq, fus = sorted(seq[2:]), sorted(fus[2:])
    print(f"K={K} : {K} pas {seq[len(seq)//2]:.1f} ms ; decode_k {fus[len(fus)//2]:.1f} ms", flush=True)
