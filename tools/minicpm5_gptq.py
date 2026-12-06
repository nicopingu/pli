#!/usr/bin/env python3
"""minicpm5_gptq.py : GPTQ couche par couche et Flip-Refinement de MACaQ pour MiniCPM5 MoE (minicpm5_moe :
openbmb/MiniCPM5-15B-A2.5B), sur le moteur de tools/lfm_gptq.py (hessiennes, GPTQ, Flip, arrondi simple, calibrage),
comme tools/q35moe_gptq.py pour Qwen3.5/3.8 MoE.

Forme de la famille (pli.families.minicpm5_moe.model, enregistrée auprès de mlx_lm) : 28 couches d'attention à porte
(self_attn : q, k, v, o), une première couche dense (mlp : gate, up, down), puis 27 MoE de 160 experts de 512
(switch_mlp, une hessienne par expert sur les jetons que le routeur lui envoie) et un expert partagé (shared_experts :
linéaires ordinaires). Le routeur (mlp.gate, float32), l'embedding et la tête restent en bf16.

  python minicpm5_gptq.py gabarit SOURCE GABARIT          # arrondi simple 4 bits, groupes de 64, échelles bf16
  python minicpm5_gptq.py quantifier SOURCE GABARIT CALIB SORTIE [--flip K] [--lam 0.05] [--damp 0.05] [--nmin 512]
                                     [--nseq 256] [--long 1024] [--couches N]
  python minicpm5_gptq.py assembler GABARIT SORTIE DOSSIER_FINAL

SOURCE : les poids bf16 du dépôt (experts un par un, empilés par le sanitize de la famille)."""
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lfm_gptq as L  # noqa: E402

BITS, GS = L.BITS, L.GS
PREFIX = "model.layers"
STOP = False


def _stop(*_):
    global STOP
    STOP = True


def load(source, lazy=True):
    from pli.families.minicpm5_moe import model as fam

    fam.register()
    from mlx_lm import load

    return load(source, lazy=lazy, tokenizer_config={"trust_remote_code": False})


def a_quantifier(path, module):
    """Les linéaires des couches (attention, MLP dense, experts, expert partagé) ; ni routeur, ni embedding, ni tête."""
    SwitchLinear, _ = L._switch_classes()
    return path.startswith("model.layers.") and isinstance(module, (nn.Linear, SwitchLinear))


def template(source, output):
    from mlx_lm.utils import save_config, save_model

    model, tok = load(source, lazy=False)
    nn.quantize(model, group_size=GS, bits=BITS, class_predicate=a_quantifier)
    os.makedirs(output, exist_ok=True)
    save_model(output, model, donate_model=True)
    cfg = json.load(open(f"{source}/config.json"))
    cfg["quantization"] = {"group_size": GS, "bits": BITS, "mode": "affine"}
    cfg.pop("quantization_config", None)
    save_config(cfg, config_path=f"{output}/config.json")
    for f in os.listdir(source):
        if f.endswith((".json", ".jinja", ".txt", ".model")) and f not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(f"{source}/{f}", f"{output}/{f}")
    print(f"gabarit écrit : {output}", flush=True)


def quantized_names(gab):
    names = set()
    for f in glob.glob(f"{gab}/*.safetensors"):
        for k in mx.load(f):
            if k.endswith(".scales"):
                names.add(k[:-len(".scales")])
    return names


def layer_targets(layer, c, quantifies):
    SwitchLinear, QuantizedSwitchLinear = L._switch_classes()
    lins, sws = [], []
    for k, m in tree_flatten(layer.leaf_modules(), is_leaf=nn.Module.is_module):
        if quantifies is not None and f"{PREFIX}.{c}.{k}" not in quantifies:
            continue
        if isinstance(m, (SwitchLinear, QuantizedSwitchLinear)):
            sws.append((k, m))
        elif isinstance(m, (nn.Linear, nn.QuantizedLinear)):
            lins.append((k, m))
    return lins, sws


def advance(layer, h, B=4):
    from mlx_lm.models.base import create_attention_mask

    sorties = []
    for i in range(0, h.shape[0], B):
        hb = h[i:i + B]
        o = layer(hb, mask=create_attention_mask(hb, None), cache=None)
        mx.eval(o)
        sorties.append(o)
    return mx.concatenate(sorties, axis=0)


def process_layer(layer, c, h, damp, flip_k, lam, nmin, quantifies):
    lins, sws = layer_targets(layer, c, quantifies)
    caps = {k: L.Sensor(m) for k, m in lins}
    layer.update_modules(tree_unflatten(list(caps.items())))
    capsw = None
    if sws:
        glu = layer.mlp.switch_mlp
        capsw = L.CapteurSwitch(glu)
        layer.mlp.switch_mlp = capsw
    advance(layer, h)
    layer.update_modules(tree_unflatten([(k, m) for k, m in lins]))
    if capsw is not None:
        layer.mlp.switch_mlp = glu
    new, releves = {}, {}
    for k, m in lins:
        w, s, b, rel = L.quantifier_matrix(L.f32_weights(m), caps[k].H, damp, flip_k, lam)
        new.update({f"{k}.weight": w, f"{k}.scales": s, f"{k}.biases": b})
        releves[k] = rel
        caps[k].H = None
    comptes = None
    if capsw is not None:
        comptes = [int(x) for x in capsw.n]
        for name, hs, mod in (("gate_proj", capsw.Hgu, glu.gate_proj), ("up_proj", capsw.Hgu, glu.up_proj),
                             ("down_proj", capsw.Hd, glu.down_proj)):
            Wall = L.f32_weights(mod)
            ws, ss, bs, rels = [], [], [], []
            for e in range(capsw.E):
                H = hs[e]
                if H is None or capsw.n[e] < nmin:
                    w, s, b, rel = L.rounded_simple(Wall[e], H, flip_k)
                else:
                    w, s, b, rel = L.quantifier_matrix(Wall[e], H, damp, flip_k, lam)
                ws.append(w); ss.append(s); bs.append(b); rels.append(rel)
                if e % 32 == 31:
                    mx.eval(ws, ss, bs)
            k = f"mlp.switch_mlp.{name}"
            new.update({f"{k}.weight": mx.stack(ws), f"{k}.scales": mx.stack(ss), f"{k}.biases": mx.stack(bs)})
            releves[k] = {"experts": capsw.E, "arrondi_simple_seul": sum(1 for r in rels if r.get("arrondi_simple_seul")),
                          **{c_: float(np.mean([r[c_] for r in rels if r.get(c_) is not None]))
                             for c_ in ("simple", "gptq", "flip") if any(r.get(c_) is not None for r in rels)}}
            del Wall
        capsw.Hgu = capsw.Hd = None
    mx.eval(list(new.values()))
    L.installer(layer, new)
    return new, releves, comptes


def quantize_model(model, seqs, output, quantifies, damp=0.05, flip_k=0, lam=0.05, nmin=512, resume=True,
                      limit_layers=None):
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
            L.installer(layers[c], mx.load(f"{output}/couches/c{c:02d}.safetensors"))
        print(f"reprise à la couche {depart}", flush=True)
    else:
        h = mx.concatenate([tm.embed_tokens(X[i:i + 16]).astype(mx.bfloat16) for i in range(0, X.shape[0], 16)], axis=0)
        mx.eval(h)
    log = open(f"{output}/journal.jsonl", "a")
    end = len(layers) if limit_layers is None else limit_layers
    for c in range(depart, end):
        tc = time.time()
        layer = layers[c]
        new, releves, comptes = process_layer(layer, c, h, damp, flip_k, lam, nmin, quantifies)
        mx.save_safetensors(f"{output}/couches/c{c:02d}.safetensors", new)
        h = advance(layer, h).astype(mx.bfloat16)
        mx.save_safetensors(f"{output}/h.tmp.safetensors", {"h": h})
        os.replace(f"{output}/h.tmp.safetensors", fh)
        json.dump({"prochaine": c + 1}, open(f"{output}/h.json", "w"))
        moy = {c_: float(np.mean([r[c_] for r in releves.values() if c_ in r])) for c_ in ("simple", "gptq", "flip")
               if any(c_ in r for r in releves.values())}
        line = {"layer": c, "type": "dense" if comptes is None else "moe", "s": round(time.time() - tc, 1),
                 "perte_moyenne": moy, "jetons_par_expert": comptes, "detail": releves,
                 "pic_gio": mx.get_peak_memory() / 2 ** 30}
        log.write(json.dumps(line) + "\n")
        log.flush()
        txt = " ".join(f"{k} {v:.5f}" for k, v in moy.items())
        extra = f" experts {min(comptes)}..{max(comptes)} jetons" if comptes else ""
        print(f"couche {c:2d} {line['type']:5s} {line['s']:6.1f}s perte relative {txt}{extra} pic {line['pic_gio']:.1f} Gio",
              flush=True)
        mx.clear_cache()
        if STOP:
            print("arrêt demandé : reprise possible", flush=True)
            sys.exit(143)
    json.dump({"damp": damp, "flip": flip_k, "lambda": lam, "nmin": nmin, "nseq": len(seqs), "long": len(seqs[0]),
               "bits": BITS, "group_size": GS, "seconds": round(time.time() - t0)}, open(f"{output}/recette.json", "w"),
              indent=1)
    print(f"fin quantification {time.time() - t0:.0f}s", flush=True)


def assembler(gab, output, final):
    """Copie GABARIT et n'y remplace que les tenseurs quantifiés (même nom, même forme, même type : sinon erreur)."""
    if os.path.exists(final):
        shutil.rmtree(final)
    shutil.copytree(gab, final, ignore=shutil.ignore_patterns(".cache", ".git"))
    new = {}
    for f in sorted(glob.glob(f"{output}/couches/c*.safetensors")):
        c = int(re.search(r"c(\d+)\.safetensors", f).group(1))
        for k, v in mx.load(f).items():
            new[f"{PREFIX}.{c}.{k}"] = v
    vus = 0
    for file in sorted(glob.glob(f"{final}/*.safetensors")):
        d = mx.load(file)
        changed = False
        for k in list(d):
            if k in new:
                assert d[k].shape == new[k].shape and d[k].dtype == new[k].dtype, \
                    (k, d[k].shape, new[k].shape, d[k].dtype, new[k].dtype)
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
    g = sp.add_parser("gabarit")
    g.add_argument("source"); g.add_argument("template")
    q = sp.add_parser("quantifier")
    q.add_argument("source"); q.add_argument("template"); q.add_argument("calib"); q.add_argument("output")
    q.add_argument("--flip", type=int, default=0)
    q.add_argument("--lam", type=float, default=0.05)
    q.add_argument("--damp", type=float, default=0.05)
    q.add_argument("--nmin", type=int, default=512, help="jetons de calibrage au moins par expert pour le GPTQ")
    q.add_argument("--nseq", type=int, default=256)
    q.add_argument("--long", type=int, default=1024)
    q.add_argument("--couches", dest='layers', type=int, default=None)
    a = sp.add_parser("assembler")
    a.add_argument("template"); a.add_argument("output"); a.add_argument("final")
    args = p.parse_args(argv)
    if args.cmd == "gabarit":
        template(args.source, args.template)
        return
    if args.cmd == "assembler":
        assembler(args.template, args.output, args.final)
        return
    signal.signal(signal.SIGTERM, _stop)
    model, tok = load(args.source, lazy=True)
    quantifies = None if args.template == "-" else quantized_names(args.template)
    seqs = L.load_sequences(args.calib, tok, args.nseq, args.long)
    print(f"source {args.source} ; gabarit {args.template} ({'tous' if quantifies is None else len(quantifies)} linéaires "
          f"quantifiés) ; calibrage {len(seqs)} x {len(seqs[0])} jetons ; amortissement {args.damp} ; flip {args.flip} ; "
          f"nmin {args.nmin}", flush=True)
    quantize_model(model, seqs, args.output, quantifies, args.damp, args.flip, args.lam, args.nmin,
                      limit_layers=args.layers)


if __name__ == "__main__":
    main()
