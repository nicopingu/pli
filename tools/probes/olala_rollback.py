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
K = 4
# jetons du brouillon : les K du décodage glouton
ca = [copy(c) for c in c0]; toks = []; tk = t
for k in range(K):
    toks.append(tk); o = bb(mx.array([[tk]]), cache=ca); tk = int(mx.argmax(metal.head(m.lm_head, o[0]), axis=-1).item())
suite = [1729, 5185, 3375]          # trois jetons quelconques après le retour
def pas(cache, tokens):
    r = []
    for x in tokens:
        o = bb(mx.array([[x]]), cache=cache); mx.eval(o[0]); r.append(np.array(o[0][0, 0]))
    return r
for j in range(K + 1):
    ref_c = [copy(c) for c in c0]
    pas(ref_c, toks[:j]); ref = pas(ref_c, suite)
    cb = [copy(c) for c in c0]
    x = bb.embedding(mx.array([toks])).astype(mx.float32)
    kv0 = cb[bb.attn_idx[0]][0] if bb.attn_idx else None
    et = {}
    mx.eval(metal.decode_k(bb, x, cb, om._positions(kv0, 1, K), states=et))
    metal.rollback(cb, et, j)
    res = pas(cb, suite)
    equal = [bool(np.array_equal(a, b)) for a, b in zip(res, ref)]
    print(f"retour à j={j} : 3 pas suivants identiques {equal} ; écart max {max(float(np.max(np.abs(a-b))) for a,b in zip(res,ref)):.3g}", flush=True)
