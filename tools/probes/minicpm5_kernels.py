"""essai_noyaux.py : chaque noyau de rows.py contre mlx_lm (écart relatif), une étape à la fois (pour trouver un blocage)."""
import sys, time
from pathlib import Path
import mlx.core as mx
from pli.families.minicpm5_moe import model as fam
from pli.kernels.minicpm5_moe.v1 import rows as R

lane, tok = fam.load(Path(sys.argv[1]), check=False)
m = lane.model
L1 = m.model.layers[1]
x = (mx.random.normal((3, 2048), key=mx.random.key(1)) * 0.3).astype(mx.bfloat16)


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float((mx.abs(a - b).max() / (mx.abs(b).max() + 1e-9)).item())


def step(name, fn):
    t = time.perf_counter(); out = fn(); mx.eval(out); print(f"{name}: {(time.perf_counter()-t)*1000:.1f} ms", flush=True); return out

p = R.Projection([L1.self_attn.q_proj, L1.self_attn.k_proj, L1.self_attn.v_proj])
y = step("qkv", lambda: p(x))
ref = mx.concatenate([L1.self_attn.q_proj(x), L1.self_attn.k_proj(x), L1.self_attn.v_proj(x)], axis=-1)
print("  écart qkv", rel(y, ref), flush=True)
y1 = step("qkv ligne 0 seule", lambda: p(x[:1]))
print("  ligne 0 identique seule / en lot :", bool(mx.array_equal(y1[0], y[0]).item()), flush=True)
e = R.Experts(L1.mlp, m.args)
ye = step("experts", lambda: e(x))
sw = L1.mlp
inds, sc = sw.gate(x)
refe = ((sw.switch_mlp(x, inds) * sc[..., None]).sum(-2) * sw.routed_scaling_factor).astype(x.dtype)
print("  écart experts", rel(ye, refe), flush=True)
ye1 = step("experts ligne 0", lambda: e(x[:1]))
print("  ligne 0 identique :", bool(mx.array_equal(ye1[0], ye[0]).item()), flush=True)
hd = R.Head(m.lm_head.weight)
yh = step("tête", lambda: hd(x))
print("  écart tête", rel(yh, m.lm_head(x)), flush=True)
yh1 = step("tête ligne 0", lambda: hd(x[:1]))
print("  ligne 0 identique :", bool(mx.array_equal(yh1[0], yh[0]).item()), flush=True)
