#!/usr/bin/env python3
"""lfm_gptq.py : GPTQ couche par couche (et, en option, Flip-Refinement de MACaQ) pour la famille LFM2 MoE (lfm2_moe).

Même recette que celle qui a produit Sabi-Noema-MLX-4bit-gptq2 (gptq27.py, 13/11/2026, et flip_mlx.py, 15/11/2026) :
format MLX affine 4 bits, groupes de 64, échelles et biais bf16, donc lu tel quel par mlx-lm et PLI ; hessienne
H = somme x^T x en float32 ; amortissement de 5 % de la diagonale moyenne ; blocs de 64 colonnes, même mise à jour par
colonne que mlx_lm/quant/gptq.py ; chaque couche est calibrée sur les sorties de la couche déjà quantifiée.
Ce qui est propre à la famille : couches convolutives courtes (in_proj, out_proj), attention (q, k, v, out), deux couches
denses, puis des experts : 32 experts par couche, chacun avec ses gate_proj, up_proj, down_proj, donc une hessienne par
expert, accumulée sur les jetons que le routeur lui envoie. Le routeur (feed_forward.gate), les normes, la convolution
depthwise, expert_bias et les embeddings ne sont pas touchés (repris du gabarit 4 bits). Un expert qui reçoit moins de
NMIN jetons de calibrage (hessienne trop pauvre) est arrondi simplement et le journal le dit.

  python lfm_gptq.py quantifier SOURCE CALIB SORTIE [--flip K] [--lam 0.05] [--damp 0.05] [--nmin 2048] [--nseq 256] [--long 1024]
  python lfm_gptq.py assembler GABARIT4 SORTIE DOSSIER_FINAL

SOURCE : dossier MLX (bf16 d'origine de LiquidAI, ou 8 bits) ; CALIB : texte, ou .jsonl de séquences {"ids": [...]}
(tools/lfm_calib.py).  --flip K : après GPTQ, K tours de Flip-Refinement (Huawei CSL, MACaQ, Apache-2.0 ;
llamacpp/refine/macaq_refine_gguf.py, refinement.py) avec échelles et biais figés ; sans --flip : GPTQ seul.
quantifier : reprise automatique (couches/cNN.safetensors, h.safetensors, h.json) ; SIGTERM : arrêt propre après la couche.
assembler : copie GABARIT4 (le 4 bits ordinaire) et n'y remplace que les tenseurs des couches quantifiées."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import signal
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

BITS, GS = 4, 64
NIV = 2 ** BITS - 1
STOP = False


def _stop(*_):
    global STOP
    STOP = True


# ------------------------------------------------------------------ GPTQ (gptq27.py)

def hinv_of(H, damp):
    """Racine triangulaire supérieure de l'inverse de H amortie (même chaîne que mlx_lm/quant/gptq.py)."""
    with mx.stream(mx.cpu):
        n = H.shape[0]
        H = H + mx.eye(n) * (damp * mx.mean(mx.diag(H)) + 1e-10)
        H = mx.linalg.cholesky(H)
        H = mx.linalg.cholesky_inv(H)
        U = mx.linalg.cholesky(H, upper=True)
        mx.eval(U)
    return U


def wrap_gptq(W, scales, biases):
    n_bins = 2 ** BITS - 1
    w = mx.unflatten(W, -1, (scales.shape[-1], -1))
    w = mx.clip(mx.round((w - biases[..., None]) / scales[..., None]), 0.0, n_bins).astype(mx.uint32)
    shifts = mx.power(2, mx.arange(0, 32, BITS, mx.uint32))
    w = mx.unflatten(w, -1, (-1, 32 // BITS))
    return mx.sum(w * shifts, axis=-1).flatten(-2, -1)


def _block(Wb, Hb, s, b):
    """64 colonnes d'un groupe en un appel compilé (Hinv triangulaire supérieure : la mise à jour de la ligne entière
    ne touche pas les colonnes déjà traitées) ; bit pour bit celui de gptq27.py."""
    errs = []
    for k in range(GS):
        w = Wb[:, k:k + 1]
        q = mx.clip(mx.round((w - b) / s), 0.0, 2 ** BITS - 1)
        e = (w - (s * q + b)) / Hb[k, k]
        Wb = Wb - e @ Hb[k:k + 1, :]
        errs.append(e)
    return Wb, mx.concatenate(errs, axis=1)


_bloc_c = mx.compile(_block)


def gptq_matrix(W, Hinv):
    """W (R, N) float32, N multiple de 64 -> (poids uint32 (R, N/8), échelles (R, N/64), biais) en float32."""
    W = mx.array(W)
    sc, bi = [], []
    for i in range(0, W.shape[-1], GS):
        j = i + GS
        _, s, b = mx.quantize(W[..., i:j], bits=BITS, group_size=GS)
        sc.append(s)
        bi.append(b)
        Wb, err = _bloc_c(W[..., i:j], Hinv[i:j, i:j], s, b)
        W[..., i:j] = Wb
        W[..., j:] -= err @ Hinv[i:j, j:]
        mx.eval(W)
    s = mx.concatenate(sc, axis=-1)
    b = mx.concatenate(bi, axis=-1)
    return wrap_gptq(W, s, b), s, b


# ------------------------------------------------------------------ Flip-Refinement (flip_mlx.py)

def unpack(w):
    """uint32 (R, N/8) -> codes (R, N), bits de poids faible d'abord (docstring de mx.quantize)."""
    sh = mx.arange(0, 32, BITS, dtype=mx.uint32)
    q = (w[..., None] >> sh) & NIV
    return q.reshape(w.shape[0], -1)


def wrap(q):
    sh = mx.power(2, mx.arange(0, 32, BITS, dtype=mx.uint32))
    q = q.astype(mx.uint32).reshape(q.shape[0], -1, 32 // BITS)
    return mx.sum(q * sh, axis=-1).astype(mx.uint32)


def loss(Wt, What, H):
    E = Wt - What
    return float(mx.sum((E @ H) * E))


def _round(Q, G, S, Hf, Hd):
    N = Q.shape[1]
    up = 2 * S * G - S * S * Hd
    dn = -2 * S * G - S * S * Hd
    neg = mx.array(-float("inf"), dtype=mx.float32)
    up = mx.where(Q < NIV, up, neg)
    dn = mx.where(Q > 0, dn, neg)
    everything = mx.concatenate([up, dn], axis=1)
    idx = mx.argmax(everything, axis=1)
    best = mx.take_along_axis(everything, idx[:, None], axis=1)[:, 0]
    ok = best > 0
    j = idx % N
    d = mx.where(idx < N, 1.0, -1.0) * ok.astype(mx.float32)
    sj = mx.take_along_axis(S, j[:, None], axis=1)[:, 0]
    D = d * sj
    G = G - D[:, None] * mx.take(Hf, j, axis=0)
    Q = Q + d[:, None] * (mx.arange(N)[None, :] == j[:, None]).astype(mx.float32)
    return Q, G, mx.sum(ok)


_tour_c = mx.compile(_round)


def flip(Wt, Q, S, Bx, H, lam, K, redo=64):
    """Wt cible (R,N) f32 ; Q codes f32 ; S, Bx échelle et biais par élément ; H brute. Rend Q affiné et le relevé.
    Chaque code peut monter ou descendre d'un cran ; à chaque tour, au plus un déplacement par ligne (le meilleur gain)."""
    Hf = H + mx.eye(H.shape[0], dtype=mx.float32) * (lam * mx.mean(mx.diag(H)))
    Hd = mx.diag(Hf)[None, :]
    l0 = loss(Wt, S * Q + Bx, Hf)
    G = (Wt - (S * Q + Bx)) @ Hf
    mx.eval(G, Hf, Hd)
    tours, move = 0, 0
    for t in range(K):
        Q, G, n = _tour_c(Q, G, S, Hf, Hd)
        mx.eval(Q, G, n)
        n = int(n)
        tours = t + 1
        move += n
        if n == 0:
            break
        if (t + 1) % redo == 0:        # recalcul exact de g, contre la dérive
            G = (Wt - (S * Q + Bx)) @ Hf
            mx.eval(G)
    l1 = loss(Wt, S * Q + Bx, Hf)
    if l1 > l0 * (1 + 1e-5):              # garde de refinement.py : l'objectif ne monte pas
        raise RuntimeError(f"l'objectif a monté : {l0} -> {l1}")
    return Q, dict(tours=tours, deplacements=move, objectif_avant=l0, objectif_apres=l1)


# ------------------------------------------------------------------ une matrice

def rel_loss(W, What, H):
    """tr(E H E^T) / tr(W H W^T) : erreur quadratique de sortie sur le calibrage, rapportée à l'énergie de la sortie."""
    E = W - What
    num = float(mx.sum((E @ H) * E))
    den = float(mx.sum((W @ H) * W))
    return num / max(den, 1e-30)


def quantifier_matrix(W, H, damp, flip_k, lam):
    """GPTQ puis, si flip_k > 0, Flip-Refinement. Rend (poids, échelles bf16, biais bf16) et le relevé des pertes."""
    rq, rs, rb = mx.quantize(W, bits=BITS, group_size=GS)
    rel = {"simple": rel_loss(W, mx.dequantize(rq, rs, rb, group_size=GS, bits=BITS), H)}
    Hinv = hinv_of(H, damp)
    w, s, b = gptq_matrix(W, Hinv)
    s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
    mx.eval(w, s, b)
    rel["gptq"] = rel_loss(W, mx.dequantize(w, s, b, group_size=GS, bits=BITS).astype(mx.float32), H)
    if flip_k > 0:
        Q0 = unpack(w).astype(mx.float32)
        S = mx.repeat(s.astype(mx.float32), GS, axis=1)
        Bx = mx.repeat(b.astype(mx.float32), GS, axis=1)
        try:
            Q1, r = flip(W, Q0, S, Bx, H, lam, flip_k)
            w = wrap(Q1)
            mx.eval(w)
            rel["flip"] = rel_loss(W, mx.dequantize(w, s, b, group_size=GS, bits=BITS).astype(mx.float32), H)
            rel["tours"], rel["deplacements"] = r["tours"], r["deplacements"]
        except RuntimeError as e:
            rel["flip_garde"] = str(e)[:80]    # l'objectif a monté : on garde les codes de GPTQ
            rel["flip"] = rel["gptq"]
    return w, s, b, rel


def rounded_simple(W, H, flip_k=0):
    w, s, b = mx.quantize(W, bits=BITS, group_size=GS)
    s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
    rel = {"simple": rel_loss(W, mx.dequantize(w, s, b, group_size=GS, bits=BITS).astype(mx.float32), H) if H is not None else None}
    rel["gptq"] = rel["simple"]
    if flip_k > 0:
        rel["flip"] = rel["simple"]
    rel["arrondi_simple_seul"] = True
    return w, s, b, rel


# ------------------------------------------------------------------ la famille : poids, capteurs, couches

def _switch_classes():
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
    return SwitchLinear, QuantizedSwitchLinear


def f32_weights(m):
    """Poids d'un linéaire ou d'un empilement d'experts, quantifié (8 bits) ou non (bf16), en float32."""
    if hasattr(m, "scales"):
        assert getattr(m, "mode", "affine") == "affine", "seul le format MLX affine est lu"
        return mx.dequantize(m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits).astype(mx.float32)
    return m.weight.astype(mx.float32)


class Sensor(nn.Module):
    """H = somme x^T x (float32) sur les entrées d'un linéaire."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.H = None

    def __call__(self, x, *a, **k):
        xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        G = xf.T @ xf
        self.H = G if self.H is None else self.H + G
        mx.eval(self.H)
        return self.module(x, *a, **k)


class CapteurSwitch(nn.Module):
    """Remplace le SwitchGLU d'un bloc d'experts : une hessienne par expert pour gate_proj et up_proj (entrée x) et pour
    down_proj (entrée silu(gate x) * (up x)), sur les seuls jetons que le routeur envoie à cet expert."""

    def __init__(self, glu):
        super().__init__()
        self.module = glu
        self.E = glu.gate_proj.num_experts
        self.n = np.zeros(self.E, dtype=np.int64)
        self.Hgu = [None] * self.E
        self.Hd = [None] * self.E
        self.Wg = f32_weights(glu.gate_proj)
        self.Wu = f32_weights(glu.up_proj)
        mx.eval(self.Wg, self.Wu)

    def __call__(self, x, indices):
        xf = x.reshape(-1, x.shape[-1])
        ind = np.array(indices.reshape(-1, indices.shape[-1]))
        for e in range(self.E):
            rows = np.nonzero((ind == e).any(axis=1))[0]
            if rows.size == 0:
                continue
            xe = xf[mx.array(rows.astype(np.int32))].astype(mx.float32)
            self.n[e] += rows.size
            a = nn.silu(xe @ self.Wg[e].T) * (xe @ self.Wu[e].T)
            G, D = xe.T @ xe, a.T @ a
            self.Hgu[e] = G if self.Hgu[e] is None else self.Hgu[e] + G
            self.Hd[e] = D if self.Hd[e] is None else self.Hd[e] + D
        mx.eval([h for h in self.Hgu + self.Hd if h is not None])
        return self.module(x, indices)


def layer_targets(layer):
    """(nom relatif, module) des linéaires à quantifier et des empilements d'experts, dans l'ordre du modèle."""
    SwitchLinear, QuantizedSwitchLinear = _switch_classes()
    lins, sws = [], []
    for k, m in tree_flatten(layer.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(m, (SwitchLinear, QuantizedSwitchLinear)):
            sws.append((k, m))
        elif isinstance(m, (nn.Linear, nn.QuantizedLinear)) and not k.endswith("feed_forward.gate"):
            lins.append((k, m))
    return lins, sws


def mask_of(layer, h):
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    return create_attention_mask(h, None) if layer.is_attention_layer else create_ssm_mask(h, None)


def advance(layer, h, B=4):
    sorties = []
    for i in range(0, h.shape[0], B):
        hb = h[i:i + B]
        o = layer(hb, mask=mask_of(layer, hb), cache=None)
        mx.eval(o)
        sorties.append(o)
    return mx.concatenate(sorties, axis=0)


def installer(layer, poids):
    """Remet dans la couche les linéaires et les experts 4 bits (poids = {nom relatif.weight/scales/biases: tableau})."""
    SwitchLinear, QuantizedSwitchLinear = _switch_classes()
    rempl = []
    for n in sorted({k.rsplit(".", 1)[0] for k in poids}):
        w, s, b = poids[f"{n}.weight"], poids[f"{n}.scales"], poids[f"{n}.biases"]
        N = w.shape[-1] * 32 // BITS
        if w.ndim == 3:
            q = QuantizedSwitchLinear(N, w.shape[1], w.shape[0], bias=False, group_size=GS, bits=BITS)
        else:
            q = nn.QuantizedLinear(N, w.shape[0], bias=False, group_size=GS, bits=BITS)
        q.weight, q.scales, q.biases = w, s, b
        rempl.append((n, q))
    layer.update_modules(tree_unflatten(rempl))


def process_layer(layer, h, damp, flip_k, lam, nmin):
    """Une couche : hessiennes sur h, quantification de chaque linéaire et de chaque expert, puis la couche reçoit ses
    poids 4 bits. Rend ({nom: tableau}, relevés, nombres de jetons par expert)."""
    lins, sws = layer_targets(layer)
    caps = {k: Sensor(m) for k, m in lins}
    layer.update_modules(tree_unflatten(list(caps.items())))
    capsw = None
    if sws:
        glu = layer.feed_forward.switch_mlp
        capsw = CapteurSwitch(glu)
        layer.feed_forward.switch_mlp = capsw
    advance(layer, h)
    layer.update_modules(tree_unflatten([(k, m) for k, m in lins]))
    if capsw is not None:
        layer.feed_forward.switch_mlp = glu
    new, releves = {}, {}
    for k, m in lins:
        W = f32_weights(m)
        w, s, b, rel = quantifier_matrix(W, caps[k].H, damp, flip_k, lam)
        new.update({f"{k}.weight": w, f"{k}.scales": s, f"{k}.biases": b})
        releves[k] = rel
        caps[k].H = None
    comptes = None
    if capsw is not None:
        comptes = [int(x) for x in capsw.n]
        for name, hs, mod in (("gate_proj", capsw.Hgu, glu.gate_proj), ("up_proj", capsw.Hgu, glu.up_proj),
                             ("down_proj", capsw.Hd, glu.down_proj)):
            Wall = f32_weights(mod)
            ws, ss, bs, rels = [], [], [], []
            for e in range(capsw.E):
                H = hs[e]
                if H is None or capsw.n[e] < nmin:
                    w, s, b, rel = rounded_simple(Wall[e], H, flip_k)
                else:
                    w, s, b, rel = quantifier_matrix(Wall[e], H, damp, flip_k, lam)
                ws.append(w); ss.append(s); bs.append(b); rels.append(rel)
            k = f"feed_forward.switch_mlp.{name}"
            new.update({f"{k}.weight": mx.stack(ws), f"{k}.scales": mx.stack(ss), f"{k}.biases": mx.stack(bs)})
            releves[k] = {"experts": e + 1, "arrondi_simple_seul": sum(1 for r in rels if r.get("arrondi_simple_seul")),
                          **{c: float(np.mean([r[c] for r in rels if r.get(c) is not None])) for c in ("simple", "gptq", "flip") if any(r.get(c) is not None for r in rels)},
                          "flip_garde": sum(1 for r in rels if "flip_garde" in r)}
            del Wall
        capsw.Hgu = capsw.Hd = None
    mx.eval(list(new.values()))
    installer(layer, new)
    return new, releves, comptes


# ------------------------------------------------------------------ séquence complète

def quantize_model(model, seqs, output, damp=0.05, flip_k=0, lam=0.05, nmin=2048, resume=True, limit_layers=None):
    """model : lfm2_moe.Model (source bf16 ou 8 bits, chargée paresseusement) ; seqs : liste de listes de jetons de même longueur."""
    t0 = time.time()
    tm = model.model
    layers = tm.layers
    os.makedirs(f"{output}/couches", exist_ok=True)
    X = mx.array(seqs)
    fh = f"{output}/h.safetensors"
    depart = 0
    if resume and os.path.exists(fh) and os.path.exists(f"{output}/h.json"):
        depart = json.load(open(f"{output}/h.json"))["prochaine"]
        h = mx.load(fh)["h"]
        for c in range(depart):
            installer(layers[c], mx.load(f"{output}/couches/c{c:02d}.safetensors"))
        print(f"reprise à la couche {depart}", flush=True)
    else:
        h = mx.concatenate([tm.embed_tokens(X[i:i + 16]).astype(mx.bfloat16) for i in range(0, X.shape[0], 16)], axis=0)
        mx.eval(h)
    log = open(f"{output}/journal.jsonl", "a")
    end = len(layers) if limit_layers is None else limit_layers
    for c in range(depart, end):
        tc = time.time()
        layer = layers[c]
        new, releves, comptes = process_layer(layer, h, damp, flip_k, lam, nmin)
        mx.save_safetensors(f"{output}/couches/c{c:02d}.safetensors", new)
        h = advance(layer, h).astype(mx.bfloat16)
        mx.save_safetensors(f"{output}/h.tmp.safetensors", {"h": h})
        os.replace(f"{output}/h.tmp.safetensors", fh)
        json.dump({"prochaine": c + 1}, open(f"{output}/h.json", "w"))
        moy = {c_: float(np.mean([r[c_] for r in releves.values() if c_ in r])) for c_ in ("simple", "gptq", "flip") if any(c_ in r for r in releves.values())}
        line = {"layer": c, "type": "attention" if layer.is_attention_layer else "conv", "moe": comptes is not None,
                 "s": round(time.time() - tc, 1), "perte_moyenne": moy, "jetons_par_expert": comptes,
                 "detail": releves, "pic_gio": mx.get_peak_memory() / 2 ** 30}
        log.write(json.dumps(line) + "\n")
        log.flush()
        txt = " ".join(f"{k} {v:.5f}" for k, v in moy.items())
        extra = f" experts {min(comptes)}..{max(comptes)} jetons" if comptes else ""
        print(f"couche {c:2d} {line['type'][:4]} {line['s']:6.1f}s perte relative {txt}{extra} pic {line['pic_gio']:.1f} Gio", flush=True)
        if STOP:
            print("arrêt demandé : reprise possible", flush=True)
            sys.exit(143)
    json.dump({"damp": damp, "flip": flip_k, "lambda": lam, "nmin": nmin, "nseq": len(seqs), "long": len(seqs[0]),
               "bits": BITS, "group_size": GS, "seconds": round(time.time() - t0)}, open(f"{output}/recette.json", "w"), indent=1)
    print(f"fin quantification {time.time() - t0:.0f}s", flush=True)


def load_sequences(path, tok, nseq, long):
    if path.endswith(".jsonl"):
        seqs = [json.loads(l)["ids"] for l in open(path, encoding="utf-8") if l.strip()]
        assert len(seqs) >= nseq and all(len(s) == long for s in seqs[:nseq]), f"séquences : {len(seqs)} de {len(seqs[0])} jetons"
        return seqs[:nseq]
    ids = tok.encode(open(path, encoding="utf-8").read())
    assert len(ids) >= nseq * long, f"calibrage trop court : {len(ids)} jetons pour {nseq * long}"
    return [ids[i * long:(i + 1) * long] for i in range(nseq)]


def assembler(template, output, final):
    """Copie GABARIT et n'y remplace que les tenseurs quantifiés (même nom, même forme, même type : sinon erreur)."""
    if os.path.exists(final):
        shutil.rmtree(final)
    shutil.copytree(template, final, ignore=shutil.ignore_patterns(".cache", ".git"))
    new = {}
    for f in sorted(glob.glob(f"{output}/couches/c*.safetensors")):
        c = int(re.search(r"c(\d+)\.safetensors", f).group(1))
        for k, v in mx.load(f).items():
            new[f"model.layers.{c}.{k}"] = v
    vus = 0
    for file in sorted(glob.glob(f"{final}/*.safetensors")):
        d = mx.load(file)
        changed = False
        for k in list(d):
            if k in new:
                assert d[k].shape == new[k].shape and d[k].dtype == new[k].dtype, (k, d[k].shape, new[k].shape, d[k].dtype, new[k].dtype)
                d[k] = new[k]
                vus += 1
                changed = True
        if changed:
            mx.save_safetensors(file + ".tmp.safetensors", d, metadata={"format": "mlx"})
            del d
            os.replace(file + ".tmp.safetensors", file)
    if os.path.exists(f"{output}/recette.json"):
        shutil.copy(f"{output}/recette.json", f"{final}/gptq-recette.json")
    print(f"assemblé : {vus} tenseurs remplacés sur {len(new)}", flush=True)
    assert vus == len(new), "tenseurs non retrouvés dans le gabarit"
    return vus


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("quantifier")
    q.add_argument("source"); q.add_argument("calib"); q.add_argument("output")
    q.add_argument("--flip", type=int, default=0, help="tours de Flip-Refinement (0 : GPTQ seul)")
    q.add_argument("--lam", type=float, default=0.05)
    q.add_argument("--damp", type=float, default=0.05)
    q.add_argument("--nmin", type=int, default=2048)
    q.add_argument("--nseq", type=int, default=256)
    q.add_argument("--long", type=int, default=1024)
    q.add_argument("--couches", dest='layers', type=int, default=None, help="n'en faire que les N premières (essai)")
    a = sp.add_parser("assembler")
    a.add_argument("template"); a.add_argument("output"); a.add_argument("final")
    args = p.parse_args(argv)
    if args.cmd == "assembler":
        assembler(args.template, args.output, args.final)
        return
    signal.signal(signal.SIGTERM, _stop)
    from mlx_lm import load
    model, tok = load(args.source, lazy=True)
    seqs = load_sequences(args.calib, tok, args.nseq, args.long)
    print(f"source {args.source} ; calibrage {len(seqs)} x {len(seqs[0])} jetons ; amortissement {args.damp} ; flip {args.flip} ; nmin {args.nmin}", flush=True)
    quantize_model(model, seqs, args.output, args.damp, args.flip, args.lam, args.nmin, limit_layers=args.layers)


if __name__ == "__main__":
    main()
