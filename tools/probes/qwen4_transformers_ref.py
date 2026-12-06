"""Qwen4 : logits de PLI (branche qwen4, modules MLX) contre transformers (commit 4906c77, fusionné le 03/12/2026) sur
les petits points de contrôle aléatoires d'optimum-intel, en float32."""
import sys, json
from pathlib import Path
import numpy as np

d = Path(sys.argv[1]); qui = sys.argv[2]
ids = [78768, 11, 1167, 16451, 19, 729, 220, 1234, 5678, 99, 4242, 17]
if qui == "tf":
    import torch, transformers
    cfg = json.loads((d / "config.json").read_text())
    cls = transformers.Qwen4MoeForCausalLM if cfg["model_type"] == "qwen4_moe" else transformers.Qwen4ForCausalLM
    m = cls.from_pretrained(d, dtype=torch.float32, use_kernels=False).eval()
    with torch.no_grad():
        out = m(torch.tensor([ids])).logits[0].float().numpy()
    np.save(sys.argv[3], out)
    print("transformers :", out.shape, cls.__name__)
else:
    import mlx.core as mx
    from pli.families.qwen4_exp import model as q4
    from pli.families.qwen4_exp.model_layers import Config
    from mlx.utils import tree_flatten
    cfg = Config.from_dict(json.loads((d / "config.json").read_text()))
    m = q4.Qwen4Exp(cfg)
    w, _ = q4.sanitize(dict(mx.load(str(d / "model.safetensors"))))
    m.load_weights(list(w.items()))
    try:
        mod, _ = q4.load(d)
        cache = mod.make_cache()
        h = mod.hidden(np.array([ids]), cache)
        lg = mod.head(h)[0].astype(mx.float32)
        voie = "q4.load"
    except Exception as e:
        print("q4.load :", type(e).__name__, str(e)[:160])
        lg = m(mx.array([ids]), m.make_cache())[0].astype(mx.float32)
        voie = "module"
    ref = np.load(sys.argv[3])
    a = np.array(lg)
    print(voie, "écart max", float(np.abs(a - ref).max()), "échelle", float(np.abs(ref).max()),
          "argmax identiques", int((a.argmax(-1) == ref.argmax(-1)).sum()), "/", len(ids))
