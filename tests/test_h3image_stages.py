"""PLI 7.6 (lot 6): MiniMax-H3-Image by stages, the first blocks kept, the others read at each step."""

from __future__ import annotations

import types

from pli.gen import h3image_stages


class _Mx:
    def eval(self, *a):
        pass


def _paquet():
    tokens_read = []

    class DiT:
        def __init__(self, root, stream=None, dtype=None, quantize=None):
            self.stream = stream
            self._resident = None if stream else ["tout"]

        def _load_block(self, i):
            tokens_read.append(i)
            return {"block": i}

        def block(self, i):
            return self._resident[0] if self._resident else self._load_block(i)

    return types.SimpleNamespace(DiT=DiT, arrays=lambda b: [b]), tokens_read


def test_first_blocks_kept_others_read_each_step():
    mod, tokens_read = _paquet()
    with h3image_stages.by_stages(mod, 2, _Mx()) as n:
        assert n == 2
        d = mod.DiT("x")
        assert d.stream is True
        for _ in range(3):                              # three denoising steps over 4 blocks
            for i in range(4):
                assert d.block(i) == {"block": i}
    assert tokens_read.count(0) == 1 and tokens_read.count(1) == 1     # kept: read once
    assert tokens_read.count(2) == 3 and tokens_read.count(3) == 3     # streamed: read at each step
    d2 = mod.DiT("x")                                   # after the generation: the package as before
    assert d2.stream is None and d2.block(0) == "tout"


def test_residents_for_a_budget(tmp_path):
    b = tmp_path / "blocks"
    b.mkdir()
    for i in range(5):
        (b / f"{i:02d}.safetensors").write_bytes(b"x" * 400_000_000)
    assert h3image_stages.residents_for(str(tmp_path), 2.0, margin_gb=0.5) == 3
    assert h3image_stages.residents_for(str(tmp_path), 0.2) == 0
