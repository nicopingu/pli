"""Écart fusionné / référence, jetons imposés : écart max des logits, marge du premier, KL."""
import sys
from pathlib import Path
import mlx.core as mx, numpy as np
from pli.families.qwen4_exp import model as q4
model, tok = q4.load(Path(sys.argv[1]))
ids = tok.encode("def merge(intervals):\n    intervals = sorted(intervals)\n    out = []")
suite = [int(t) for t in sys.argv[2].split(",")]
def run(fused):
    if not fused:
        f = model.__dict__.pop("fused")
    c = model.make_cache()
    out = [model.head(model.hidden(np.array([ids]), c)[:, -1:])[0, -1]]
    for t in suite[:-1]:
        out.append(model.head(model.hidden(np.array([[t]]), c))[0, -1])
    if not fused:
        model.__dict__["fused"] = f
    return mx.stack(out).astype(mx.float32)
a, b = run(True), run(False)
pa, pb = mx.softmax(a, -1), mx.softmax(b, -1)
kl = (pb * (mx.log(pb + 1e-30) - mx.log(pa + 1e-30))).sum(-1)
srt = mx.sort(b, -1)
print("écart max |logits| par pas :", [round(float(x), 3) for x in mx.abs(a - b).max(-1)])
print("marge top1-top2 (réf.)    :", [round(float(x), 3) for x in (srt[:, -1] - srt[:, -2])])
print("échelle des logits (std)   :", [round(float(x), 2) for x in b.std(-1)] if hasattr(b, "std") else "")
print("KL réf.||fusionné          :", [f"{float(x):.2e}" for x in kl])
