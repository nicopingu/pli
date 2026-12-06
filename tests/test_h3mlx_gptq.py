"""tools/h3mlx-gptq (PLI 7.6.7) : GPTQ compilé contre l'algorithme de mlx-lm, flip, emballage, aller-retour des H."""

import importlib.machinery
import importlib.util
import json
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    loader = importlib.machinery.SourceFileLoader("h3mlx_gptq", str(ROOT / "tools" / "h3mlx-gptq"))
    spec = importlib.util.spec_from_loader("h3mlx_gptq", loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


g = _tool()


def _problem(R=48, N=256, n=2048, seed=0):
    mx.random.seed(seed)
    M = mx.random.normal((N, N)) * 0.15 + mx.eye(N)
    X = mx.random.normal((n, N)) @ M
    X = X * (1 + 3 * (mx.arange(N) % 7 == 0))          # quelques entrées fortes, comme dans un vrai réseau
    H = X.T @ X
    W = mx.random.normal((R, N)) * 0.02
    mx.eval(H, W)
    return W, H


def _mlx_lm(W, Hinv, bits=4, group_size=64):
    """Boucle de mlx_lm/quant/gptq.py (gptq_quantize), recopiée telle quelle, Hinv donnée."""
    n_bins = 2 ** bits - 1
    W = mx.array(W)
    all_s, all_b = [], []
    for i in range(0, W.shape[-1], group_size):
        j = i + group_size
        Wl = W[..., i:j]
        err = mx.zeros_like(Wl)
        _, scales, biases = mx.quantize(Wl, bits=bits, group_size=group_size)
        all_s.append(scales)
        all_b.append(biases)
        for k in range(group_size):
            k += i
            w = W[..., k:k + 1]
            d = Hinv[k, k]
            q = mx.clip(mx.round((w - biases) / scales), 0.0, n_bins)
            e = (w - (scales * q + biases)) / d
            W[..., k:j] -= e @ Hinv[k:k + 1, k:j]
            err[..., k - i:k - i + 1] = e
            mx.eval(err, W)
        W[..., j:] -= err @ Hinv[i:j, j:]
    S, B = mx.concatenate(all_s, axis=-1), mx.concatenate(all_b, axis=-1)
    Se, Be = mx.repeat(S, group_size, axis=1), mx.repeat(B, group_size, axis=1)
    return mx.clip(mx.round((W - Be) / Se), 0.0, n_bins), S, B


def test_gptq_like_mlx_lm():
    W, H = _problem()
    U = g.inverse_chol(H, 0.01)
    Q, S, B = g.gptq(W, U, echelles_bf16=False)
    Qr, Sr, Br = _mlx_lm(W, U)
    assert mx.allclose(S, Sr, rtol=1e-5, atol=1e-7).item() and mx.allclose(B, Br, rtol=1e-5, atol=1e-7).item()
    assert float(mx.mean((Q != Qr).astype(mx.float32))) < 1e-3


def test_gptq_better_than_rounding_and_flip_does_not_rise():
    W, H = _problem(seed=1)
    ref = float(mx.sum((W @ H) * W))
    wr, sr, br = mx.quantize(W, group_size=64, bits=4)
    e_rtn = g.loss(W, mx.dequantize(wr, sr, br, group_size=64, bits=4), H) / ref
    Q, S, B = g.gptq(W, g.inverse_chol(H, 0.05))
    Se, Be = mx.repeat(S, 64, axis=1), mx.repeat(B, 64, axis=1)
    e_g = g.loss(W, Se * Q + Be, H) / ref
    Q2, rel = g.flip(W, Q, Se, Be, H, 0.05, 256)
    e_f = g.loss(W, Se * Q2 + Be, H) / ref
    assert e_g < 0.8 * e_rtn, (e_g, e_rtn)
    assert e_f <= e_g * (1 + 1e-5), (e_f, e_g)
    assert float(mx.min(Q2)) >= 0 and float(mx.max(Q2)) <= 15


def test_packaging_read_by_mlx():
    W, H = _problem(seed=2)
    Q, S, B = g.gptq(W, g.inverse_chol(H, 0.05))
    w = g.wrap(Q)
    s16, b16 = S.astype(mx.bfloat16), B.astype(mx.bfloat16)
    assert mx.array_equal(g.unpack(w).astype(mx.float32), Q).item()
    read_from = mx.dequantize(w, s16, b16, group_size=64, bits=4).astype(mx.float32)
    expected = mx.repeat(s16.astype(mx.float32), 64, axis=1) * Q + mx.repeat(b16.astype(mx.float32), 64, axis=1)
    assert mx.allclose(read_from, expected, atol=1e-2, rtol=1e-2).item()
    wr, _, _ = mx.quantize(W, group_size=64, bits=4)
    assert w.shape == wr.shape and w.dtype == wr.dtype


def test_h_round_trip(tmp_path):
    g.ACC.clear()
    for lin in g.LINEAIRES:
        a = g.Acc()
        a.H, a.n, a.appels, a.s_max = mx.eye(8) * 2, 10, 2, 7
        g.ACC[f"blocks.3.{lin}"] = a
    g.write_h(tmp_path, list(g.ACC))
    d, meta = g.read_h(tmp_path, "blocks.3")
    assert sorted(d) == sorted(g.LINEAIRES)
    assert meta["mlp.fc2"] == {"lines": 10, "appels": 2, "s_max": 7}
    assert mx.array_equal(d["attn.out_proj"], mx.eye(8) * 2).item()


def test_capture_subsamples():
    g.ACC.clear()
    g.ACC["x"] = g.Acc()
    g.LINES[0] = 16
    x = mx.random.normal((1, 100, 8))
    g.capture("x", x)
    assert g.ACC["x"].n == 16 and g.ACC["x"].s_max == 100 and g.ACC["x"].H.shape == (8, 8)
    g.LINES[0] = 2048
