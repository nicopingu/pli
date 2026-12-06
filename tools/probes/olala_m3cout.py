"""olala_m3cout.py (03/12/2026) : part du pas récurrent (m3_step ligne par ligne) dans decode_k : durée de K appels
enchaînés de m3_step sur toutes les couches M, comparée à decode_k entier."""
import os, sys, time
os.environ.setdefault("OLALA_DETERMINISTIC", "1"); os.environ.setdefault("OLALA_MOE_V3", "0")
from pathlib import Path
import mlx.core as mx
from pli.families.olala import lane
from pli.families.olala.ovh import metal
olala, tok = lane.load(Path(sys.argv[1]))
bb = olala.model.model
plan = metal._plan(bb)
c0 = olala.model.make_cache()
ids = tok.encode("Une note sur la quiche lorraine. " * 40)
out = bb(mx.array([ids]), cache=c0); mx.eval(out[0] if isinstance(out, tuple) else out)
Ms = [L for L in plan.layers if L["type"] == "M"]
print(f"{len(Ms)} couches M sur {len(plan.layers)}", flush=True)
D = bb.embedding(mx.array([[1]])).shape[-1]
width = {}
for L in Ms:
    o = metal._in_gemv([L["in"]], mx.zeros((1, D), mx.float32), None, None, 0, None, 1, D)
    width[L["li"]] = o[0].shape[1]
def kfus(K):
    outs = []
    for L in Ms:
        H, P, N, R, A, n_static = L["dims"]
        x = mx.zeros((K, width[L["li"]]), mx.float32) + 0.01
        y, s2 = metal.m3_step_k(x, L["prm"]["m3"], c0[L["li"]][0], H, P, N, R, A, n_static)
        outs += [y, s2]
    return outs
for K in (1, 4, 8):
    ds = []
    for rep in range(9):
        mx.synchronize(); t1 = time.perf_counter()
        outs = []
        for L in Ms:
            H, P, N, R, A, n_static = L["dims"]
            st = c0[L["li"]][0]
            x = mx.zeros((K, width[L["li"]]), mx.float32) + 0.01
            for k in range(K):
                y, st = metal.m3_step(x[k:k + 1], L["prm"]["m3"], st, H, P, N, R, A, n_static)
                outs.append(y)
        mx.eval(outs); mx.synchronize()
        ds.append((time.perf_counter() - t1) * 1000)
    ds = sorted(ds[2:])
    dk = []
    for rep in range(9):
        mx.synchronize(); t1 = time.perf_counter(); mx.eval(kfus(K)); mx.synchronize(); dk.append((time.perf_counter() - t1) * 1000)
    dk = sorted(dk[2:])
    print(f"K={K} : m3_step sur les couches M {ds[len(ds)//2]:.2f} ms ; m3_step_k {dk[len(dk)//2]:.2f} ms", flush=True)
