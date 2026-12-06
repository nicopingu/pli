"""Olala on the lane engine: OVHcloud's model (``ovh/model.py``) over one stream's rows, its own caches, one row a round.

Decoding takes the fork's fused one-token path (its residual stays in float32 and the head reads it as is); a prompt
chunk takes the layer-by-layer path and its head reads the activations in the compute dtype, as the fork's ``Model`` does.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import mlx.core as mx

from pli.families.mlx_lane import MlxLaneModel


def _env() -> None:
    """Before the fork's kernels are imported (they read these once). Its MoE v3 kernel asks for more threads a group than
    M1 GPUs have (« Thread group size … > 384 »); deterministic MoE sums keep a stream's replies reproducible."""

    os.environ.setdefault("OLALA_DETERMINISTIC", "1")
    try:
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                               timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        brand = ""
    if "M1" in brand:
        os.environ.setdefault("OLALA_MOE_V3", "0")


def _exact_check() -> bool:
    """02/12/2026 (pli72): verification windows through metal.decode_k (K tokens of one stream in one pass, the same bits
    as K steps) when OLALA_ROW_EXACT=1 and the deterministic mode are on; otherwise one row a round, as before."""
    return os.environ.get("OLALA_ROW_EXACT") == "1" and os.environ.get("OLALA_DETERMINISTIC") == "1"


class Olala(MlxLaneModel):
    NAME = "olala"
    fused_rows = 1
    batch_rows = 1
    max_streams = 1

    def __init__(self, model: Any, **kw: Any) -> None:
        self.backbone = model.model
        self._fused = False
        self._states: dict[int, Any] = {}           # id of a stream's cache list -> decode_k states of its last window
        if _exact_check():
            self.fused_rows = 8
        super().__init__(model, **kw)

    def make_cache(self) -> list[Any]:
        return self.model.make_cache()

    def _forward(self, tokens: mx.array, streams: list[tuple[list[Any], int]], history: bool) -> mx.array:
        if len(streams) != 1:
            raise NotImplementedError("Olala runs one stream a forward")
        cache = streams[0][0]
        K = int(tokens.shape[0])
        if history and K > 1 and _exact_check() and self._window_possible(cache):
            from pli.families.olala.ovh import metal
            from pli.families.olala.ovh import model as om

            bb = self.backbone
            x = bb.embedding(tokens[None]).astype(mx.float32)
            kv0 = cache[bb.attn_idx[0]][0] if bb.attn_idx else None
            states: dict = {}
            out = metal.decode_k(bb, x, cache, om._positions(kv0, 1, K), states=states)
            self._states[id(cache)] = states
            self._fused = True
            return out
        self._states.pop(id(cache), None)
        out = self.backbone(tokens[None], cache=cache)
        self._fused = isinstance(out, tuple)
        return out[0] if self._fused else out

    def check_streams(self, tokenizer: Any = None) -> bool:
        """Olala runs one stream a forward: the base then keeps max_streams = 1."""
        return False

    def _window_possible(self, cache: list[Any]) -> bool:
        """decode_k needs the full attention cache (not the factored one of M3 and later) and the fused decode."""
        bb = self.backbone
        if not bb.attn_idx:
            return True
        return "Factored" not in type(cache[bb.attn_idx[0]][0]).__name__

    def head(self, hidden: mx.array) -> mx.array:
        if self._fused and hidden.shape[1] == 1:
            from pli.families.olala.ovh import metal

            return metal.head(self.model.lm_head, hidden)
        if self._fused and hidden.shape[0] == 1 and _exact_check():     # a decode_k window: K rows, one stream
            from pli.families.olala.ovh import metal

            K = int(hidden.shape[1])
            return metal.head(self.model.lm_head, hidden.reshape(K, 1, -1)).reshape(1, K, -1)
        return self.model.lm_head(hidden.astype(self.backbone.compute_dtype()))

    def keep_rows(self, cache: list[Any], rows: int, keep: Any) -> None:
        states = self._states.pop(id(cache), None)
        kept = self._kept(keep)
        if states is not None and states.get("K") == int(rows):
            if kept < int(rows):
                from pli.families.olala.ovh import metal

                metal.rollback(cache, states, kept)
            return
        if kept < int(rows):
            raise NotImplementedError("Olala keeps whole windows only (its Mamba state has no rollback here)")


def register() -> None:
    _env()
    from pli.families.olala.ovh import register as reg

    reg()


def load(model_dir: Path, *, check: bool = True) -> tuple[Olala, Any]:
    register()
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(model_dir))
    return Olala(model, check=check, tokenizer=tokenizer), tokenizer
