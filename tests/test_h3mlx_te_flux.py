"""PLI 7.6.9: the h3mlx text encoder read layer by layer gives the resident encoder's output, bit for bit."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from pli.gen.h3mlx import te_flux


class _Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a = nn.Linear(d, 2 * d)
        self.b = nn.Linear(2 * d, d)
        self.norm = nn.RMSNorm(d)

    def __call__(self, h, mask=None, cache=None, pos=None, emb=None):
        return h + self.b(nn.silu(self.a(self.norm(h))))


class _Pile(nn.Module):
    def __init__(self, v=50, d=16, n=4):
        super().__init__()
        self.embed_tokens = nn.Embedding(v, d)
        self.layers = [_Layer(d) for _ in range(n)]

    def __call__(self, ids):
        h = self.embed_tokens(ids)
        for c in self.layers:
            h = c(h, None, None, None, None)
        return h


def test_layers_read_at_the_call_give_the_same_output(tmp_path):
    mx.random.seed(3)
    ref = _Pile()
    ref.set_dtype(mx.bfloat16)
    mx.eval(ref.parameters())
    poids = {te_flux.PREFIX + k: v for k, v in tree_flatten(ref.parameters())}
    poids["lm_head.weight"] = mx.zeros((2, 2))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), poids)
    ids = mx.array([[1, 7, 9, 3, 42]])
    expected = ref(ids)
    mx.random.seed(99)
    read_from = _Pile()                                  # other (lazy) weights: only the file can make it right
    r = te_flux.enable(read_from, tmp_path)
    assert r["modules"] == 1 + 4
    for _ in range(2):                            # a second call reads again (images: the embedding is called twice)
        output = read_from(ids)
        mx.eval(output)
        assert mx.array_equal(output, expected).item()
    assert all(a.size == 1 for _, a in tree_flatten(read_from.layers[0].module.parameters()))
    te_flux.close(read_from)
