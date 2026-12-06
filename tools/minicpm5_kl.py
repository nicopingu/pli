#!/usr/bin/env python3
"""minicpm5_kl.py: how faithful a quantization of MiniCPM5 MoE is to its bf16 weights (taken from lfm_kl.py, branch lfm-gptq).

  python minicpm5_kl.py ref REF_DIR TEXT.txt OUTPUT [--ntok 8192] [--prompts FILE.json]
  python minicpm5_kl.py test MODEL_DIR OUTPUT NAME

ref: stores (float32, on disk) the reference model's log-probabilities on NTOK tokens of the text, in chunks of 1,024 tokens
starting with the start token. test: KL(reference || model) divergence over the whole vocabulary, mean per token, share of the
tokens whose first choice is the reference's, and log-likelihood of the true next token (perplexity). --prompts: JSON list of
raw prompts (router); for those only the last position is kept (the token after '{"route": "'): KL and same first choice.
Results (7.8.1): result-NAME.json with English keys (kl_mean, same_token_pct, same_token_prompts)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np

LONG = 1024


def chunks(tok, text, ntok):
    bos = [int(tok.bos_token_id)]
    ids = tok.encode(open(text, encoding="utf-8").read(), add_special_tokens=False)
    n = ntok // LONG
    assert len(ids) >= n * (LONG - 1), f"text too short: {len(ids)} tokens"
    return [bos + ids[i * (LONG - 1):(i + 1) * (LONG - 1)] for i in range(n)]


def measures(r, q, targets=None):
    """r, q: log-probabilities (n, V) of the reference and of the model. Returns (sum of KL(r||q), number of same choices,
    sum of -log q of the true next token and of -log r, when targets (n-1 true tokens) are given)."""
    kl = float(np.sum(np.exp(r) * (r - q)))
    mem = int(np.sum(np.argmax(r, -1) == np.argmax(q, -1)))
    if targets is None:
        return kl, mem, None, None
    i = np.arange(len(targets))
    return kl, mem, -float(np.sum(q[i, targets])), -float(np.sum(r[i, targets]))


def load(directory):
    from pli.families.minicpm5_moe import model as fam

    fam.register()
    from mlx_lm import load

    return load(directory, tokenizer_config={"trust_remote_code": False})


def logp(model, ids):
    lg = model(mx.array([ids])).astype(mx.float32)[0]
    r = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    mx.eval(r)
    return r


def ref(directory, text, output, ntok, prompts=None):
    model, tok = load(directory)
    os.makedirs(output, exist_ok=True)
    if prompts:
        seqs = [tok.encode(p, add_special_tokens=False) for p in json.load(open(prompts))]
        last = np.stack([np.array(logp(model, s)[-1]) for s in seqs])
        np.save(f"{output}/ref-prompts.npy", last)
        json.dump({"prompts": prompts, "n": len(seqs)}, open(f"{output}/meta-prompts.json", "w"))
        print(f"reference prompts: {len(seqs)}", flush=True)
        return
    seqs = chunks(tok, text, ntok)
    arr = np.lib.format.open_memmap(f"{output}/ref-{len(seqs)}x{LONG}.npy", mode="w+", dtype=np.float32, shape=(len(seqs), LONG, model.args.vocab_size))
    for i, s in enumerate(seqs):
        arr[i] = np.array(logp(model, s))
    arr.flush()
    json.dump({"ids": seqs}, open(f"{output}/ids.json", "w"))
    print(f"reference {text}: {len(seqs)} x {LONG} tokens", flush=True)


def test(directory, output, name):
    model, tok = load(directory)
    res = {"model": directory, "name": name}
    if os.path.exists(f"{output}/ids.json"):
        seqs = json.load(open(f"{output}/ids.json"))["ids"]
        R = np.load(f"{output}/ref-{len(seqs)}x{LONG}.npy", mmap_mode="r")
        kl, mem, nll, nll_ref, n, n2 = 0.0, 0, 0.0, 0.0, 0, 0
        for i, s in enumerate(seqs):
            q = np.array(logp(model, s))
            r = np.array(R[i])
            k, m, a, b = measures(r, q, np.array(s[1:]))   # the last position has no true next token
            kl += k; mem += m; nll += a; nll_ref += b
            n += LONG
            n2 += LONG - 1
        res.update(kl_mean=kl / n, same_token_pct=100 * mem / n, ppl=float(np.exp(nll / n2)), ppl_ref=float(np.exp(nll_ref / n2)), tokens=n)
    if os.path.exists(f"{output}/ref-prompts.npy"):
        meta = json.load(open(f"{output}/meta-prompts.json"))
        R = np.load(f"{output}/ref-prompts.npy")
        seqs = [tok.encode(p, add_special_tokens=False) for p in json.load(open(meta["prompts"]))]
        q = np.stack([np.array(logp(model, s)[-1]) for s in seqs])
        res.update(kl_prompts=float(np.mean(np.sum(np.exp(R) * (R - q), axis=-1))), same_token_prompts=int(np.sum(np.argmax(R, -1) == np.argmax(q, -1))), n_prompts=len(seqs))
    json.dump(res, open(f"{output}/result-{name}.json", "w"), indent=1)
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("ref"); r.add_argument("directory"); r.add_argument("text"); r.add_argument("output")
    r.add_argument("--ntok", type=int, default=8192); r.add_argument("--prompts")
    t = sp.add_parser("test"); t.add_argument("directory"); t.add_argument("output"); t.add_argument("name")
    a = p.parse_args()
    ref(a.directory, a.text, a.output, a.ntok, a.prompts) if a.cmd == "ref" else test(a.directory, a.output, a.name)
