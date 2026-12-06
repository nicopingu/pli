"""LFM3 port check: a tiny random LFM3 in transformers (the checkpoint's own modeling_lfm3.py) against PLI's MLX port, same
weights in float32, same prompt; then the lane engine against the port. Run on c3po with PYTHONPATH=src."""
import sys, importlib.util, json
import numpy as np, torch, mlx.core as mx

D = sys.argv[1]  # folder with modeling_lfm3.py and configuration_lfm3.py
sys.path.insert(0, D)
import types
pkg = types.ModuleType("lfm3ref"); pkg.__path__ = [D]; sys.modules["lfm3ref"] = pkg
def imp(name):
    spec = importlib.util.spec_from_file_location(f"lfm3ref.{name}", f"{D}/{name}.py"); m = importlib.util.module_from_spec(spec)
    sys.modules[f"lfm3ref.{name}"] = m; spec.loader.exec_module(m); return m
cfgm = imp("configuration_lfm3"); imp("lfm3_conv"); modm = imp("modeling_lfm3")
kinds = ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"]
cfg = cfgm.Lfm3Config(hidden_size=64, num_hidden_layers=len(kinds), num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      intermediate_size=96, vocab_size=300, norm_eps=1e-5, conv_L_cache=7, conv_bias=False, layer_types=kinds,
                      sliding_window=5, use_sandwich_norm=True, tie_word_embeddings=True, max_position_embeddings=4096, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                      rope_parameters={"full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                                       "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}})
cfg._attn_implementation = "eager"
torch.manual_seed(0)
ref = modm.Lfm3ForCausalLM(cfg).float().eval()
with torch.no_grad():
    for n, p in ref.named_parameters():
        if "norm" in n: p.add_(0.1 * torch.randn_like(p))       # norms not all ones: they must matter
from pli.families.lfm3 import model as M
args = M.ModelArgs.from_dict(json.loads(cfg.to_json_string()))
mm = M.Model(args)
w = {k: mx.array(v.detach().numpy()) for k, v in ref.state_dict().items() if k != "lm_head.weight"}
mm.load_weights(list(mm.sanitize(w).items()), strict=True)
mx.eval(mm.parameters())
ids = [5, 17, 42, 7, 99, 3, 250, 11, 13, 200, 8, 77, 31, 64]
with torch.no_grad():
    t = ref(torch.tensor([ids])).logits[0].numpy()
m = np.array(mm(mx.array([ids]), mm.make_cache())[0])
print("prompt, max |torch - mlx| :", float(np.abs(t - m).max()), "ref scale", float(np.abs(t).max()))
# decode step by step through the cache vs the full prompt
c = mm.make_cache(); rows = [np.array(mm(mx.array([[i]]), c)[0, -1]) for i in ids]
print("one row at a time vs prompt, max diff :", float(np.abs(np.stack(rows) - m).max()))
lane = M.Lfm3(mm, check=True)
print("lane exact width", lane.exact_width, "streams exact", lane.streams_exact)
ok = float(np.abs(t - m).max()) < 1e-3 and float(np.abs(np.stack(rows) - m).max()) < 1e-3
print("OK" if ok else "ECART")
