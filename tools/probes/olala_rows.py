"""Olala B0 (02/12/2026, pli72) : les noyaux fusionnés d'Olala donnent-ils à chaque ligne les mêmes bits quel que soit le
nombre de lignes T ? GEMV (bf16, q4, q5, q6, q8, groupes de 64), plusieurs formes, T = 1 à 8, contre T = 1 ligne par ligne."""
import os
os.environ.setdefault("OLALA_DETERMINISTIC", "1"); os.environ.setdefault("OLALA_MOE_V3", "0")
import mlx.core as mx
from pli.families.olala.ovh import metal as M

mx.random.seed(0)
res = []
for (n, k) in ((1024, 2048), (2048, 1024), (256, 4096)):
    w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
    for fmt in ("bf16", 4, 5, 6, 8):
        if fmt == "bf16":
            W = M.W(w)
        else:
            q, s, b = mx.quantize(w, group_size=64, bits=fmt)
            W = M.W(q, s.astype(mx.bfloat16), b.astype(mx.bfloat16), bits=fmt, group_size=64)
        x = mx.random.normal((8, k)).astype(mx.float32)
        summarize = [M.gemv([x[t:t + 1]], [W], T=1)[0] for t in range(8)]
        for T in range(2, 9):
            y = M.gemv([x[:T]], [W], T=T)[0]
            same = all(bool(mx.array_equal(y[t:t + 1], summarize[t]).item()) for t in range(T))
            ecart = max(float(mx.abs(y[t:t + 1] - summarize[t]).max().item()) for t in range(T))
            res.append((n, k, fmt, T, same, ecart))
for r in res:
    print(f"{r[0]}x{r[1]} {str(r[2]):5} T={r[3]} identique={r[4]} ecart_max={r[5]:.3g}")
