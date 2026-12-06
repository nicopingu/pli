"""MiniCPM5 MoE decode rows with one-row bits: every row of a window (or of several streams) gets exactly the logits a
one-token step gives it, so drafted tokens can be verified in one forward.

Row-independent kernels (each row's arithmetic in a fixed order, whatever the row count): the 4-bit projections (MLX's
qmv loop, ``nemotron.lightning.v1.rows``, with the checkpoint's float32 scales and offsets, or bf16 ones), the router (float32),
the expert selection (sigmoid, correction bias, top k with ties to the lower id, renormalised), the experts (SwiGLU,
then the weighted sum over the slots in order) and the bf16 head. Norms, RoPE and element-wise ops are MLX's (per row);
attention runs row by row through MLX's one-query kernel on the key prefix that row sees, as a one-token step does.
"""

from __future__ import annotations

from typing import Any, Sequence

import mlx.core as mx

from pli.kernels import threads
from pli.kernels.nemotron.lightning.v1.rows import HEADER as _BF16_HEADER

MAX_ROWS = 16
RPS = 4

# MLX's qmv loop with float32 group scales and offsets (the checkpoint's)
HEADER = _BF16_HEADER.replace("const device bfloat* sc, const device bfloat* bi,",
                              "const device float* sc, const device float* bi,")
assert HEADER != _BF16_HEADER

_QMV = r"""
  const uint lane = thread_index_in_simdgroup;
  const int r = int(thread_position_in_threadgroup.x) / 32;
  const int row0 = int(thread_position_in_grid.y) * RPS;
  float acc[RPS];
  tf_rowdot<K, GS, RPS>((const device uint8_t*)W + size_t(row0) * (K / 2), S + size_t(row0) * (K / GS),
                        B + size_t(row0) * (K / GS), X + size_t(r) * K, lane, acc);
  if (lane == 0)
    for (int j = 0; j < RPS; j++) OUT[size_t(r) * N + row0 + j] = bfloat(acc[j]);
"""

# pair p = row TOPK + slot: SwiGLU of the slot's expert, bf16(silu(gate) * up) in float32
_GATEUP = r"""
  const uint lane = thread_index_in_simdgroup;
  const int p = int(threadgroup_position_in_grid.z);
  const int r = p / TOPK;
  const int row0 = (int(threadgroup_position_in_grid.y) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  const size_t e = size_t(IDX[p]);
  float ag[RPS], au[RPS];
  tf_rowdot<K, GS, RPS>((const device uint8_t*)GW + (e * N + row0) * (K / 2), GSC + (e * N + row0) * (K / GS),
                        GBI + (e * N + row0) * (K / GS), X + size_t(r) * K, lane, ag);
  tf_rowdot<K, GS, RPS>((const device uint8_t*)UW + (e * N + row0) * (K / 2), USC + (e * N + row0) * (K / GS),
                        UBI + (e * N + row0) * (K / GS), X + size_t(r) * K, lane, au);
  if (lane == 0)
    for (int j = 0; j < RPS; j++) {
      const float g = ag[j];
      ACT[size_t(p) * N + row0 + j] = bfloat(g / (1.0f + metal::exp(-g)) * au[j]);
    }
"""

# row r, outputs d0..: sum over the slots in order of weight * (act_slot . W_down[expert]), times SCALE, as bf16
_DOWN = r"""
  const uint lane = thread_index_in_simdgroup;
  const int r = int(threadgroup_position_in_grid.z);
  const int d0 = (int(threadgroup_position_in_grid.y) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  float tot[RPS];
  for (int j = 0; j < RPS; j++) tot[j] = 0.0f;
  for (int k = 0; k < TOPK; k++) {
    const size_t e = size_t(IDX[r * TOPK + k]);
    const float w = WT[r * TOPK + k];
    float acc[RPS];
    tf_rowdot<NI, GS, RPS>((const device uint8_t*)DW + (e * D + d0) * (NI / 2), DSC + (e * D + d0) * (NI / GS),
                           DBI + (e * D + d0) * (NI / GS), ACT + size_t(r * TOPK + k) * NI, lane, acc);
    for (int j = 0; j < RPS; j++) tot[j] += acc[j] * w;
  }
  if (lane == 0)
    for (int j = 0; j < RPS; j++) OUT[size_t(r) * D + d0 + j] = bfloat(tot[j] * SCALE);
"""

# float32 router logits: simdgroup r (its input row) times RPS expert rows of the bf16 weight
_ROUTER = r"""
  const uint lane = thread_index_in_simdgroup;
  const int r = int(thread_position_in_threadgroup.x) / 32;
  const int e0 = int(thread_position_in_grid.y) * RPS;
  float acc[RPS];
  for (int j = 0; j < RPS; j++) acc[j] = 0.0f;
  for (int i = int(lane); i < K; i += 32) {
    const float xv = float(X[size_t(r) * K + i]);
    for (int j = 0; j < RPS; j++) acc[j] = fma(xv, float(W[size_t(e0 + j) * K + i]), acc[j]);
  }
  for (int j = 0; j < RPS; j++) {
    const float s = simd_sum(acc[j]);
    if (lane == 0) OUT[size_t(r) * NE + e0 + j] = s;
  }
"""

# one simdgroup a row: sigmoid scores, top K of score + correction bias (ties to the lower id), the picked sigmoid
# scores renormalised over the K (summed best first)
_ROUTE = r"""
  const uint lane = thread_index_in_simdgroup;
  const int r = int(threadgroup_position_in_grid.x);
  constexpr int PL = (NE + 31) / 32;
  float sel[PL], prob[PL];
  for (int j = 0; j < PL; j++) {
    const int e = int(lane) + 32 * j;
    if (e < NE) {
      const float s = 1.0f / (1.0f + metal::exp(-L[size_t(r) * NE + e]));
      prob[j] = s;
      sel[j] = s + BIAS[e];
    } else { prob[j] = 0.0f; sel[j] = -INFINITY; }
  }
  float picked[TOPK];
  int ids[TOPK];
  for (int k = 0; k < TOPK; k++) {
    float best = -INFINITY, bp = 0.0f;
    int be = 1 << 20;
    for (int j = 0; j < PL; j++)
      if (sel[j] > best) { best = sel[j]; be = int(lane) + 32 * j; bp = prob[j]; }
    const float top = simd_max(best);
    const int winner = simd_min(best == top ? be : (1 << 20));
    const float pw = simd_shuffle(bp, ushort(winner % 32));
    for (int j = 0; j < PL; j++)
      if (int(lane) + 32 * j == winner) sel[j] = -INFINITY;
    picked[k] = pw;
    ids[k] = winner;
  }
  if (lane == 0) {
    float total = 0.0f;
    for (int k = 0; k < TOPK; k++) total += picked[k];
    for (int k = 0; k < TOPK; k++) {
      IDX[r * TOPK + k] = uint(ids[k]);
      WT[r * TOPK + k] = NORM ? picked[k] / total : picked[k];
    }
  }
"""

# bf16 head: simdgroup r (its input row) times RPS vocabulary rows, float32 logits
_HEAD = r"""
  const uint lane = thread_index_in_simdgroup;
  const int r = int(thread_position_in_threadgroup.x) / 32;
  const int v0 = int(thread_position_in_grid.y) * RPS;
  float acc[RPS];
  for (int j = 0; j < RPS; j++) acc[j] = 0.0f;
  for (int i = int(lane) * 8; i < K; i += 256) {
    float xv[8];
    for (int u = 0; u < 8; u++) xv[u] = float(X[size_t(r) * K + i + u]);
    for (int j = 0; j < RPS; j++) {
      const device bfloat* w = W + size_t(v0 + j) * K + i;
      float a = acc[j];
      for (int u = 0; u < 8; u++) a = fma(xv[u], float(w[u]), a);
      acc[j] = a;
    }
  }
  for (int j = 0; j < RPS; j++) {
    const float s = simd_sum(acc[j]);
    if (lane == 0) OUT[size_t(r) * V + v0 + j] = s;
  }
"""

_kernels: dict[Any, Any] = {}


def _kernel(key: tuple, body: str, consts: tuple, inputs: list[str], outputs: list[str], reserve: int,
            scales: Any = mx.float32) -> Any:
    """``scales``: the dtype of the group scales and offsets the kernel reads (the checkpoint's float32, or bf16)."""

    key = key + (str(scales),)
    k = _kernels.get(key)
    if k is None:
        source = "".join(f"  constexpr {'float' if isinstance(v, float) else 'int'} {n} = {v!r};\n"
                         for n, v in consts) + body
        header = _BF16_HEADER if scales == mx.bfloat16 else HEADER
        k = _kernels[key] = mx.fast.metal_kernel(
            name=f"minicpm5_{key[0]}_{abs(hash(key)) % 10**12}", input_names=inputs, output_names=outputs,
            source=source, header=header + threads.reserve(reserve))
    return k


def _check_scales(l: Any) -> None:
    if l.scales.dtype not in (mx.float32, mx.bfloat16) or l.biases.dtype != l.scales.dtype:
        raise ValueError("MiniCPM5 rows: float32 or bf16 group scales and offsets")


def _chunks(x: mx.array, fn: Any) -> mx.array:
    rows = int(x.shape[0])
    if rows <= MAX_ROWS:
        return fn(x)
    return mx.concatenate([fn(x[i:i + MAX_ROWS]) for i in range(0, rows, MAX_ROWS)])


class Projection:
    """4-bit linears reading one input, stacked along the output: rows [R, K] bf16 -> [R, N] bf16."""

    def __init__(self, linears: Sequence[Any]) -> None:
        for l in linears:
            if int(l.bits) != 4 or getattr(l, "mode", "affine") != "affine":
                raise ValueError("MiniCPM5 rows: affine 4-bit weights")
            _check_scales(l)
        if len({l.scales.dtype for l in linears}) != 1:
            raise ValueError("MiniCPM5 rows: one scale dtype a projection")
        self.group = int(linears[0].group_size)
        if any(int(l.group_size) != self.group for l in linears):
            raise ValueError("MiniCPM5 rows: one group size a projection")
        cat = (lambda xs: mx.concatenate(xs) if len(xs) > 1 else xs[0])
        self.weight = cat([l.weight for l in linears])
        self.scales = cat([l.scales for l in linears])
        self.biases = cat([l.biases for l in linears])
        if len(linears) > 1:
            mx.eval(self.weight, self.scales, self.biases)
        self.n, self.k = int(self.weight.shape[0]), int(self.weight.shape[1]) * 8
        self.cuts, at = [], 0
        for l in linears[:-1]:
            at += int(l.weight.shape[0])
            self.cuts.append(at)
        if self.n % (2 * RPS) or self.k % 64 or self.group not in (32, 64, 128):
            raise ValueError(f"MiniCPM5 rows: N {self.n} / K {self.k} / group {self.group} outside the qmv loop")

    def __call__(self, x: mx.array) -> mx.array:
        def run(x2: mx.array) -> mx.array:
            rows = int(x2.shape[0])
            k = _kernel(("qmv", self.k, self.n, self.group), _QMV,
                        (("K", self.k), ("N", self.n), ("GS", self.group), ("RPS", RPS)),
                        ["X", "W", "S", "B"], ["OUT"], 32 * MAX_ROWS, self.scales.dtype)
            return k(inputs=[x2, self.weight, self.scales, self.biases], grid=(32 * rows, self.n // RPS, 1),
                     threadgroup=(32 * rows, 2 if rows <= 8 else 1, 1), output_shapes=[(rows, self.n)],
                     output_dtypes=[mx.bfloat16])[0]
        return _chunks(x, run)

    def split(self, y: mx.array) -> list[mx.array]:
        return mx.split(y, self.cuts, axis=-1) if self.cuts else [y]


class Experts:
    """The routed experts of one MoE layer: router, selection, SwiGLU experts and their weighted sum."""

    SG = 2

    def __init__(self, moe: Any, args: Any) -> None:
        sw = moe.switch_mlp
        for l in (sw.gate_proj, sw.up_proj, sw.down_proj):
            if int(l.bits) != 4:
                raise ValueError("MiniCPM5 rows: 4-bit experts")
            _check_scales(l)
        self.gate, self.up, self.down = sw.gate_proj, sw.up_proj, sw.down_proj
        self.group = int(sw.gate_proj.group_size)
        self.router = moe.gate.weight
        self.bias = moe.gate.e_score_correction_bias.astype(mx.float32)
        mx.eval(self.bias)
        self.top_k = int(args.num_experts_per_tok)
        self.experts = int(args.n_routed_experts)
        self.norm = bool(args.norm_topk_prob)
        self.scale = float(moe.routed_scaling_factor)
        self.inner = int(sw.gate_proj.weight.shape[1])
        self.dims = int(args.hidden_size)
        if getattr(args, "n_group", 1) != 1:
            raise ValueError("MiniCPM5 rows: grouped routing (n_group > 1) not covered")

    def __call__(self, x: mx.array) -> mx.array:
        return _chunks(x, self._run)

    def _run(self, x: mx.array) -> mx.array:
        rows, K, NE, TK = int(x.shape[0]), self.dims, self.experts, self.top_k
        router = _kernel(("router", K, NE), _ROUTER, (("K", K), ("NE", NE), ("RPS", RPS)), ["X", "W"], ["OUT"],
                         32 * MAX_ROWS)
        logits = router(inputs=[x, self.router], grid=(32 * rows, NE // RPS, 1), threadgroup=(32 * rows, 1, 1),
                        output_shapes=[(rows, NE)], output_dtypes=[mx.float32])[0]
        route = _kernel(("route", NE, TK, self.norm), _ROUTE, (("NE", NE), ("TOPK", TK), ("NORM", int(self.norm))),
                        ["L", "BIAS"], ["IDX", "WT"], 32)
        ids, wts = route(inputs=[logits, self.bias], grid=(32 * rows, 1, 1), threadgroup=(32, 1, 1),
                         output_shapes=[(rows * TK,), (rows * TK,)], output_dtypes=[mx.uint32, mx.float32])
        N, SG = self.inner, self.SG
        gateup = _kernel(("gateup", K, N, TK, self.group), _GATEUP,
                         (("K", K), ("N", N), ("TOPK", TK), ("GS", self.group), ("SG", SG), ("RPS", RPS)),
                         ["X", "IDX", "GW", "GSC", "GBI", "UW", "USC", "UBI"], ["ACT"], 32 * SG, self.gate.scales.dtype)
        g, u = self.gate, self.up
        act = gateup(inputs=[x, ids, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases],
                     grid=(32 * SG, N // (SG * RPS), rows * TK), threadgroup=(32 * SG, 1, 1),
                     output_shapes=[(rows * TK, N)], output_dtypes=[mx.bfloat16])[0]
        D = self.dims
        down = _kernel(("down", N, D, TK, self.group, self.scale), _DOWN,
                       (("NI", N), ("D", D), ("TOPK", TK), ("GS", self.group), ("SG", SG), ("RPS", RPS),
                        ("SCALE", self.scale)),
                       ["ACT", "IDX", "WT", "DW", "DSC", "DBI"], ["OUT"], 32 * SG, self.down.scales.dtype)
        d = self.down
        return down(inputs=[act, ids, wts, d.weight, d.scales, d.biases],
                    grid=(32 * SG, D // (SG * RPS), rows), threadgroup=(32 * SG, 1, 1),
                    output_shapes=[(rows, D)], output_dtypes=[mx.bfloat16])[0]


class Head:
    """The bf16 output head: rows [R, D] -> float32 logits [R, V]."""

    RPS = 8

    def __init__(self, weight: mx.array) -> None:
        if weight.dtype != mx.bfloat16:
            raise ValueError("MiniCPM5 rows: a bf16 head")
        self.weight = weight
        self.v, self.k = int(weight.shape[0]), int(weight.shape[1])
        if self.v % self.RPS or self.k % 256:
            raise ValueError("MiniCPM5 rows: head sizes outside the kernel")

    def __call__(self, x: mx.array) -> mx.array:
        def run(x2: mx.array) -> mx.array:
            rows = int(x2.shape[0])
            k = _kernel(("head", self.k, self.v), _HEAD, (("K", self.k), ("V", self.v), ("RPS", self.RPS)),
                        ["X", "W"], ["OUT"], 32 * MAX_ROWS)
            return k(inputs=[x2, self.weight], grid=(32 * rows, self.v // self.RPS, 1), threadgroup=(32 * rows, 1, 1),
                     output_shapes=[(rows, self.v)], output_dtypes=[mx.float32])[0]
        return _chunks(x, run)


class RowDecode:
    """The decode forward over one or more streams' rows, each row with a one-token step's bits. ``taps``: layers
    whose output rows [N, D] go into ``tapped`` (a drafter's inputs), when ``tapped`` is a list."""

    taps: tuple[int, ...] = ()
    tapped: list[Any] | None = None

    def __init__(self, model: Any) -> None:
        args = model.args
        self.args = args
        self.backbone = model.model
        self.layers = self.backbone.layers
        self.eps = float(args.rms_norm_eps)
        self.qkv, self.o, self.mlp_in, self.mlp_out, self.experts = [], [], [], [], []
        for layer in self.layers:
            a = layer.self_attn
            self.qkv.append(Projection([a.q_proj, a.k_proj, a.v_proj]))
            self.o.append(Projection([a.o_proj]))
            mlp = getattr(layer.mlp, "shared_experts", None) or layer.mlp
            self.mlp_in.append(Projection([mlp.gate_proj, mlp.up_proj]))
            self.mlp_out.append(Projection([mlp.down_proj]))
            self.experts.append(Experts(layer.mlp, args) if hasattr(layer.mlp, "switch_mlp") else None)
        if args.tie_word_embeddings:
            raise ValueError("MiniCPM5 rows: an untied head")
        self.head = Head(model.lm_head.weight)

    def __call__(self, tokens: mx.array, streams: list[tuple[list[Any], int]]) -> mx.array:
        """Final-normed hidden rows [1, N, D] of every stream's rows (in order), each advancing its own caches."""

        tokens = tokens.reshape(-1)
        n = int(tokens.shape[0])
        h = self.backbone.embed_tokens(tokens)                       # [N, D] bf16
        bounds, at = [], 0
        for _, rows in streams:
            bounds.append((at, at + rows))
            at += rows
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            x = mx.fast.rms_norm(h, layer.input_layernorm.weight, self.eps)
            q2, k, v = self.qkv[i].split(self.qkv[i](x))
            H, KV, Dh = a.n_heads, a.n_kv_heads, a.head_dim
            q2 = q2.reshape(n, H, 2 * Dh if a.gated else Dh)
            if a.gated:
                q, gate = mx.split(q2, 2, axis=-1)
            else:
                q, gate = q2, None
            k = k.reshape(n, KV, Dh)
            v = v.reshape(n, KV, Dh)
            outs = []
            for (cache, rows), (s, e) in zip(streams, bounds):
                c = cache[i]
                off = int(c.offset)
                qs = a.rope(q[s:e].transpose(1, 0, 2)[None], offset=off)          # [1, H, rows, Dh]
                ks = a.rope(k[s:e].transpose(1, 0, 2)[None], offset=off)
                vs = v[s:e].transpose(1, 0, 2)[None]
                keys, values = c.update_and_fetch(ks, vs)
                for r in range(rows):
                    o = mx.fast.scaled_dot_product_attention(qs[:, :, r:r + 1], keys[..., :off + r + 1, :],
                                                             values[..., :off + r + 1, :], scale=a.scale)
                    outs.append(o[0, :, 0])                                          # [H, Dh]
            o = mx.stack(outs)                                                       # [N, H, Dh]
            if gate is not None:
                o = o * mx.sigmoid(gate)
            h = h + self.o[i](o.reshape(n, -1))
            x = mx.fast.rms_norm(h, layer.post_attention_layernorm.weight, self.eps)
            g, u = self.mlp_in[i].split(self.mlp_in[i](x))
            y = self.mlp_out[i](_swiglu(g, u))
            if self.experts[i] is not None:
                y = self.experts[i](x) + y
            h = h + y
            if self.tapped is not None and i in self.taps:
                self.tapped[self.taps.index(i)] = h
        return mx.fast.rms_norm(h, self.backbone.norm.weight, self.eps)[None]


def _swiglu(gate: mx.array, up: mx.array) -> mx.array:
    from mlx_lm.models.activations import swiglu

    return swiglu(gate, up)


__all__ = ["Experts", "Head", "Projection", "RowDecode"]
