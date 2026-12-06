"""PLI 7.6 (Nicolas 28/11: « inkling n'est pas un modèle moe ? »): which routed experts Inkling 2 uses, layer by layer,
on real traffic. First step toward keeping only the experts it uses often in memory (Magnitude's idea: rank the
experts by expected use); this file only counts, the computation is unchanged.

On with ``PLI_EXPERT_STATS=FILE`` (env of ``pli serve``): every call of a routed-expert layer adds its choices to a
counter kept on the GPU (one array of 128 per layer), decoding rows apart from prompt rows; the counters are written
to FILE as JSON at most once a minute and when the process exits.

PLI 7.6.7 (28/11 12 h 29: the first version stopped Inkling: ``mx.async_eval`` was called inside the compiled stages
that run decode and verify windows). The vendored layer runs its MLP inside ``mx.compile`` for inputs of up to
``_COMPILED_MAX_TOKENS`` tokens a row: a Python side effect there runs once, at tracing, and its arrays are tracers.
So the decoding counter of each layer is handed to that layer's compiled MLP stage as an implicit input and output
(``mx.compile(..., inputs=state, outputs=state)``, the way MLX carries its random state): the addition is part of the
compiled graph, evaluated with the step, nothing is evaluated by hand. Longer prompt chunks run eager, where the
counter is added and scheduled with ``mx.async_eval`` as before.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
import weakref
from typing import Any

DECODE_LINES = 16        # a call with this many rows or fewer is decoding (one row, or a draft's verify window)
INTERVAL_S = 15.0


class Counter:
    def __init__(self, path: str, n_experts: int) -> None:
        self.path, self.n = os.path.expanduser(path), int(n_experts)
        self.decoding: dict[str, Any] = {}
        self.reading: dict[str, Any] = {}
        self.states: dict[str, list] = {}           # compiled decoding counters: one-element lists (implicit outputs)
        self.appels = {"decodage": 0, "lecture": 0}
        self.lines = {"decodage": 0, "lecture": 0}
        self._t = 0.0                            # the first call writes the file
        self._lock = threading.Lock()
        self.start = time.time()
        self._vue: dict[str, Any] | None = None  # the last view, read on the engine thread (the arrays live there)

    def summarize(self, inds: Any) -> Any:
        import mlx.core as mx
        return mx.zeros((self.n,), dtype=mx.int32).at[inds.reshape(-1).astype(mx.int32)].add(1)

    def noter(self, layer: str, inds: Any, lines: int) -> None:
        """Eager call (not traced): add its choices and schedule the addition."""
        import mlx.core as mx
        summarize = self.summarize(inds)
        kind = "decodage" if lines <= DECODE_LINES else "lecture"
        d = self.decoding if kind == "decodage" else self.reading
        d[layer] = d[layer] + summarize if layer in d else summarize
        mx.async_eval(d[layer])          # evaluated with the forward: the chain stays one addition long
        self.count(kind, lines)

    def count(self, kind: str, lines: int) -> None:
        self.appels[kind] += 1
        self.lines[kind] += int(lines)
        if time.monotonic() - self._t >= INTERVAL_S:
            self.write()

    def _decoding(self, c: str) -> Any:
        a = self.decoding.get(c)
        e = self.states.get(c)
        if e is not None:
            a = e[0] if a is None else a + e[0]
        return a

    def view(self) -> dict[str, Any]:
        import numpy as np
        layers = sorted(set(self.decoding) | set(self.reading) | set(self.states), key=lambda c: (len(c), c))
        output = {}
        for c in layers:
            d = self._decoding(c)
            output[c] = {"decoding": np.array(d).tolist() if d is not None else None,
                         "prompt": np.array(self.reading[c]).tolist() if c in self.reading else None}
        return {"since": self.start, "time": time.time(), "experts": self.n, "decoding_rows_max": DECODE_LINES,
                "calls": dict(self.appels), "rows": dict(self.lines), "layers": output}

    def write(self) -> None:
        """On the engine thread (from ``compter``): reads the counters and writes the file."""
        with self._lock:
            self._t = time.monotonic()
            try:
                self._vue = self.view()
                self._set(self._vue)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[pli] expert counts not written: {type(exc).__name__}: {exc}", flush=True)

    def write_end(self) -> None:
        """At exit (another thread, where the engine's GPU stream does not exist: reading an array there stops the
        process, 29/11 ink-stats): the last view read on the engine thread, at most ``INTERVALLE_S`` old."""
        with self._lock:
            if self._vue is not None:
                try:
                    self._set(dict(self._vue, time=time.time()))
                except OSError as exc:
                    print(f"[pli] expert counts not written: {type(exc).__name__}: {exc}", flush=True)

    def _set(self, view: dict[str, Any]) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(view, f)
        os.replace(tmp, self.path)


_TRACE = threading.local()


def _en_trace() -> bool:
    return getattr(_TRACE, "n", 0) > 0


def installer(model: Any, path: str) -> Counter:
    """Counts the routing of every Inkling2MoE layer of ``model`` (their ``route`` is wrapped, same computation)."""

    import mlx.core as mx

    from pli.families.inkling2.omlx import model as om

    moes = {id(m): name for name, m in model.named_modules() if isinstance(m, om.Inkling2MoE)}
    if not moes:
        raise RuntimeError("PLI_EXPERT_STATS: no routed-expert layer found in the model")
    first = next(m for _, m in model.named_modules() if isinstance(m, om.Inkling2MoE))
    counter = Counter(path, int(first.router_weight.shape[0]))
    par_moe: dict[int, list] = {}
    layers = [(name, m) for name, m in model.named_modules() if isinstance(m, om.Inkling2Layer)]
    for name, layer in layers:
        state = [mx.zeros((counter.n,), dtype=mx.int32)]
        mx.eval(state)                     # made here, read by the engine thread: no pending work on this thread's stream
        counter.states[moes[id(layer.mlp)]] = state
        par_moe[id(layer.mlp)] = state
        proxy = weakref.proxy(layer)

        def stage(*a, _c=proxy):
            _TRACE.n = getattr(_TRACE, "n", 0) + 1          # this body runs only while MLX traces the stage
            try:
                return om.Inkling2Layer._post(_c, *a)
            finally:
                _TRACE.n -= 1
        # the vendored layer's own compiled stages (same function, same tracing rule), now carrying the counter
        layer._post_compiled = mx.compile(stage, inputs=state, outputs=state)
        layer._post_exact = mx.compile(stage, inputs=state, outputs=state)

    origin_route = om.Inkling2MoE.route

    def route(self, x, *a, **k):
        # route() is where both the eager and the compiled MLP choose their experts (oMLX e72868d calls it from
        # Inkling2MoE.__call__, 158bfe29 from Inkling2MoE.unreduced)
        inds, w = origin_route(self, x, *a, **k)
        state = par_moe.get(id(self))
        if state is not None:
            if _en_trace():
                state[0] = state[0] + counter.summarize(inds)      # traced: an implicit output of the compiled stage
            else:
                lines = 1
                for d in x.shape[:-1]:
                    lines *= int(d)
                counter.noter(moes[id(self)], inds, lines)
        return inds, w

    origin_layer = om.Inkling2Layer.__call__
    premiere = layers[0][1] if layers else None

    def layer_call(self, h, *a, **k):
        output = origin_layer(self, h, *a, **k)
        if self is premiere and h.shape[1] <= om._COMPILED_MAX_TOKENS:
            counter.count("decodage", int(h.shape[0] * h.shape[1]))     # eager calls count themselves in noter
        return output

    route.pli_origin = origin_route
    layer_call.pli_origin = origin_layer
    om.Inkling2MoE.route = route
    om.Inkling2Layer.__call__ = layer_call
    atexit.register(counter.write_end)
    print(f"[pli] expert counts of {len(moes)} layers written to {counter.path} (PLI_EXPERT_STATS)", flush=True)
    return counter
