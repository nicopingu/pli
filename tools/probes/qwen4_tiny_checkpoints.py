"""Petits Qwen4 aléatoires de transformers (optimum-intel-internal-testing) lus par PLI (branche qwen4) : noms des
poids, configuration, tokenizer et gabarit ; décodage par les modules MLX (les noyaux fusionnés veulent des têtes de 128)."""
import sys, json
from pathlib import Path
import mlx.core as mx, numpy as np
from mlx.utils import tree_flatten
from pli.families.qwen4_exp import model as q4
from pli.families.qwen4_exp.model_layers import Config
from pli.families.tokenizer import load_tokenizer

d = Path(sys.argv[1])
cfg = Config.from_dict(json.loads((d / "config.json").read_text()))
print("config :", cfg.num_experts, cfg.intermediate_size, cfg.output_gate_type, cfg.indexer_n_heads, cfg.indexer_head_dim,
      cfg.partial_rotary_factor if hasattr(cfg, "partial_rotary_factor") else "")
w = mx.load(str(d / "model.safetensors"))
print("poids :", len(w), sorted({k.split(".")[0] + "." + k.split(".")[1] for k in w})[:6])
s, extras = q4.sanitize(dict(w))
m = q4.Qwen4Exp(cfg)
attendus = {k for k, _ in tree_flatten(m.parameters())}
tokens_read = set(s)
print("manquants :", sorted(attendus - tokens_read)[:8], len(attendus - tokens_read))
print("en trop   :", sorted(tokens_read - attendus)[:8], len(tokens_read - attendus))
tok = load_tokenizer(d)
msgs = [{"role": "user", "content": "bonjour"}]
for kw in ({"enable_thinking": False}, {"enable_thinking": True}):
    t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    print(kw, repr(t[-40:]))
ids = tok.encode("Bonjour, Qwen4 !")
print("jetons :", ids[:12], "->", repr(tok.decode(ids)))
