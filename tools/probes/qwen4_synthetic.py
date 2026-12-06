"""qwen4_synthetique.py (03/12/2026, pli72) : PLI est-il prêt pour Qwen4 ? Construit un petit point de contrôle Qwen4
aléatoire (dense « qwen4 » ou MoE « qwen4_moe ») aux formes réelles par couche mais à 4 couches (3 Gated DeltaNet, 1
attention indexée), 4 bits groupes de 32 comme les conversions MLX, au format des poids de transformers
(model.language_model.*), avec un tokenizer emprunté ; puis le charge par la famille qwen4_exp de PLI (branche qwen4),
décode quelques jetons par le décodage fusionné, compare au chemin de référence (modules mlx) et vérifie les fenêtres.

  python qwen4_synthetique.py dense|moe DOSSIER TOKENIZER_DIR"""
import json, shutil, sys, time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

kind, out, tokdir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
tok_cfg = json.loads((tokdir / "config.json").read_text())
vocab = int(tok_cfg.get("vocab_size") or (tok_cfg.get("text_config") or {}).get("vocab_size"))
text = {
    "model_type": "qwen4_text" if kind == "dense" else "qwen4_moe_text",
    "vocab_size": vocab, "hidden_size": 2048, "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"},
    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "hidden_act": "silu", "hc_count": 4, "hc_lowrank": 320,
    "indexer_kv_heads": 1, "indexer_head_dim": 256, "indexer_budget": 2048, "indexer_compress_ratio": 4,
    "eos_token_id": tok_cfg.get("eos_token_id", 1),
}
if kind == "dense":
    text.update(intermediate_size=6144, indexer_n_heads=16)
else:
    text.update(num_experts=64, num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512,
                indexer_n_heads=4, norm_topk_prob=True)
if kind == "exp":                                      # témoin : le même MoE sous le type déjà servi (qwen4_exp)
    text["model_type"] = "qwen4_exp"
config = {"model_type": {"dense": "qwen4", "moe": "qwen4_moe", "exp": "qwen4_exp"}[kind], "text_config": text,
          "architectures": ["Qwen4ForConditionalGeneration" if kind == "dense" else "Qwen4MoeForConditionalGeneration"],
          "eos_token_id": text["eos_token_id"], "tie_word_embeddings": False,
          "quantization": {"group_size": 32, "bits": 4, "mode": "affine"}}

from pli.families.qwen4_exp import model as q4
from pli.families.qwen4_exp.model_layers import Config
from mlx_lm.models.switch_layers import SwitchLinear

if not (out / "config.json").is_file():
    cfg = Config.from_dict(config)
    mx.random.seed(7)
    m = q4.Qwen4Exp(cfg)
    # poids aléatoires d'amplitude raisonnable
    params = []
    for k, v in tree_flatten(m.parameters()):
        if k.endswith("A_log"):
            params.append((k, mx.log(mx.random.uniform(1, 16, v.shape))))
        elif k.endswith("dt_bias"):
            params.append((k, mx.ones(v.shape)))
        elif "norm" in k:                              # normes : valeurs initiales du module (centrées 0, gatées 1)
            continue
        else:
            fan = v.shape[-1] if v.ndim >= 2 else 1
            params.append((k, (mx.random.normal(v.shape) * (0.6 / max(1, fan) ** 0.5)).astype(mx.bfloat16)))
    m.load_weights(params, strict=False)

    def quantifiable(p, mod):                        # comme mlx_lm.convert : tout, sauf les routeurs (bf16)
        return (hasattr(mod, "to_quantized") and not p.endswith("mlp.gate") and not p.endswith("shared_expert_gate")
                and mod.weight.shape[-1] % 32 == 0)
    nn.quantize(m, group_size=32, bits=4, class_predicate=quantifiable)
    out.mkdir(parents=True, exist_ok=True)
    w = {}
    for k, v in tree_flatten(m.parameters()):
        name = ("model.language_model." + k[len("model."):]) if k.startswith("model.") else k      # transformers' layout
        w[name] = v
    mx.save_safetensors(str(out / "model.safetensors"), w, metadata={"format": "mlx"})
    (out / "config.json").write_text(json.dumps(config, indent=1))
    # Qwen4 : le tokenizer dans tokenizer-compat/, le gabarit à la racine
    (out / "tokenizer-compat").mkdir(exist_ok=True)
    for f in tokdir.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("special_tokens_map.json", "vocab.json", "merges.txt"):
            shutil.copy(f, out / "tokenizer-compat" / f.name)
    if (tokdir / "chat_template.jinja").is_file():
        shutil.copy(tokdir / "chat_template.jinja", out / "chat_template.jinja")
    print(f"point de contrôle écrit : {out} ({sum(v.nbytes for v in w.values()) / 2**30:.2f} Gio)", flush=True)

t0 = time.perf_counter()
model, tok = q4.load(out)
print(f"chargé en {time.perf_counter() - t0:.1f} s ; décodage fusionné {'fused' in model.__dict__} ; "
      f"couches {[type(l.mlp).__name__ for l in model.layers]}", flush=True)
ids = tok.encode("def merge(intervals):\n    intervals = sorted(intervals)\n    out = []")
cache = model.make_cache()
h = model.hidden(np.array([ids]), cache)
lg = model.head(h[:, -1:])
mx.eval(lg)
nxt = int(mx.argmax(lg[0, -1]).item())
toks = [nxt]
for _ in range(6):                                     # pas d'un jeton : décodage fusionné
    h = model.hidden(np.array([[toks[-1]]]), cache)
    toks.append(int(mx.argmax(model.head(h)[0, -1]).item()))
print("jetons (fusionné) :", toks, flush=True)
# référence : les modules mlx sans le décodage fusionné, même suite de jetons
fused = model.__dict__.pop("fused")
c2 = model.make_cache()
h2 = model.hidden(np.array([ids]), c2)
ref = [int(mx.argmax(model.head(h2[:, -1:])[0, -1]).item())]
for t in toks[:-1]:
    hr = model.hidden(np.array([[t]]), c2)
    ref.append(int(mx.argmax(model.head(hr)[0, -1]).item()))
print("jetons (référence) :", ref, "; mêmes :", ref == toks, flush=True)
model.__dict__["fused"] = fused
# fenêtre de 4 lignes contre 4 pas d'un jeton (bits)
c3, c4 = model.make_cache(), model.make_cache()
mx.eval(model.hidden(np.array([ids]), c3), model.hidden(np.array([ids]), c4))
serial = []
for t in toks[:4]:
    serial.append(model.head(model.hidden(np.array([[t]]), c3))[0, -1])
win = model.head(model.hidden(np.array([toks[:4]]), c4))[0]
print("fenêtre de 4 identique aux pas :", [bool(mx.array_equal(win[i], serial[i]).item()) for i in range(4)], flush=True)
