"""MiniMax-H3-Image by stages (h3image class of child_image.py), PLI 7.6 (lot 6, Nicolas 26/11: « moteur image H3 chargé
par étages selon le réglage, la mémoire libre ou la demande »; 28/11 11 h 36: « oui »).

The DiT of minimax_h3_mlx keeps its 50 blocks in memory for a quantized tier (4-bit: 0.2 GB a block, 10 GB) and can
read them from the disk one at a time (``stream=True``: the next block is read while the current one computes). Here,
for the time of a generation, the DiT keeps its first ``residents`` blocks once read and reads the others at each
step: 0 = every block read at each step (about 1.5 GB of blocks in memory), 50 = all kept (the package's own resident
mode, the default of fils_image). Same computation: only where the weights sit changes.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

NB_BLOCKS = 50


def residents_for(dit_dir: str, memory_gb: float, margin_gb: float = 1.0) -> int:
    """How many blocks, from the first, fit in ``memoire_go`` GB (their files' sizes), keeping ``marge_go`` free."""

    rest, n = (float(memory_gb) - margin_gb) * 1e9, 0
    for i in range(NB_BLOCKS):
        try:
            o = os.path.getsize(os.path.join(dit_dir, "blocks", f"{i:02d}.safetensors"))
        except OSError:
            break
        if o > rest:
            break
        rest -= o
        n += 1
    return n


@contextlib.contextmanager
def by_stages(dit_module: Any, residents: int, mx: Any):
    """For the time of a generation: the DiT reads its blocks from the disk and keeps the first ``residents``."""

    residents = max(0, min(int(residents), NB_BLOCKS))
    DiT = dit_module.DiT
    init0, bloc0 = DiT.__init__, DiT.block

    def __init__(self, root, *args, **kwargs):
        kwargs["stream"] = True                      # the package's own reading, block by block
        init0(self, root, *args, **kwargs)
        self._pli_kept = {}

    def block(self, i):
        if i >= residents:
            return self._load_block(i)               # read again at each step (LoRA attached by h3image_lora)
        b = self._pli_kept.get(i)
        if b is None:
            b = self._load_block(i)
            mx.eval(dit_module.arrays(b))
            self._pli_kept[i] = b
        return b

    DiT.__init__, DiT.block = __init__, block
    try:
        yield residents
    finally:
        DiT.__init__, DiT.block = init0, bloc0
