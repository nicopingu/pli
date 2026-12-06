"""MLX's few-row products with each row's one-row bits (pli.kernels.mlx_rows) and its input sums (mlx_sums)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from pli.kernels import mlx_rows, mlx_sums  # noqa: E402

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _rows_equal(many: mx.array, one: mx.array) -> bool:
    return bool(mx.array_equal(many, one).item())


@needs_metal
@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_rows_keep_one_row_bits_on_a_large_layer(bits):
    mx.random.seed(1)
    q = mx.quantize((0.05 * mx.random.normal((2048, 2048))).astype(mx.bfloat16), group_size=64, bits=bits)
    for rows in (2, 3, 4, 5, 8, 12, 16):
        x = mx.random.normal((1, rows, 2048)).astype(mx.bfloat16)
        many = mlx_rows.matmul(x, q[0], q[1], q[2], group_size=64, bits=bits)
        one = mx.concatenate([mx.quantized_matmul(x[:, r:r + 1], *q, transpose=True, group_size=64, bits=bits)
                              for r in range(rows)], axis=1)
        assert _rows_equal(many, one), rows


@needs_metal
def test_dense_rows_keep_one_row_bits():
    mx.random.seed(2)
    w = (0.05 * mx.random.normal((192, 64))).astype(mx.bfloat16)
    b = mx.random.normal((192,)).astype(mx.bfloat16)
    for rows in range(2, 17):
        x = mx.random.normal((1, rows, 64)).astype(mx.bfloat16)
        assert _rows_equal(mlx_rows.dense(x, w), mx.concatenate([x[:, r:r + 1] @ w.T for r in range(rows)], axis=1))
        assert _rows_equal(mlx_rows.dense(x, w, b),
                           mx.concatenate([mx.addmm(b, x[:, r:r + 1], w.T) for r in range(rows)], axis=1))


def test_exact_rows_swaps_linear_layers_and_keeps_their_one_row_call():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(64, 32)
            self.b = nn.QuantizedLinear(512, 512, group_size=64, bits=4)

    net = Net()
    x = mx.random.normal((1, 1, 64))
    before = net.a(x)
    changed = mlx_rows.exact_rows(net)
    assert changed >= 1 and isinstance(net.a, nn.Linear) and type(net.a) is not nn.Linear
    assert _rows_equal(net.a(x), before)
    if mlx_rows.ENABLED:
        assert type(net.b) is not nn.QuantizedLinear


def test_chunk_follows_the_gpu():
    assert mlx_rows.chunk("mxfp4") == 1
    if mlx_rows.GEN and mlx_rows.GEN < 15:
        assert mlx_rows.chunk() == (3 if mlx_rows.ULTRA else 2)


def test_adapt_rewrites_bf16_runs_only_when_mlx_sums_in_fp32(monkeypatch):
    run = "sum += float(bfloat(float(bfloat(float(bfloat(float(a) + float(b))) + float(c))) + float(d)));"
    run8 = mlx_sums._RUN8_OLD
    monkeypatch.setattr(mlx_sums, "FLOAT_XSUM", True)
    assert mlx_sums.adapt(run) == "sum += (float(a) + float(b) + float(c) + float(d));"
    assert mlx_sums.adapt("x[0]" + run.replace("float(a)", "float(x[0])")).count("float(x[0]) + float(b)") == 1
    assert mlx_sums.adapt(run8) == mlx_sums._RUN8_NEW
    monkeypatch.setattr(mlx_sums, "FLOAT_XSUM", False)
    assert mlx_sums.adapt(run) == run


def test_float_sums_follow_the_installed_mlx():
    version = tuple(int(p) for p in mx.__version__.split(".")[:3] if p.isdigit())
    import os
    if os.environ.get("PLI_MLX_FLOAT_XSUM") in ("0", "1"):
        pytest.skip("forced")
    assert mlx_sums.FLOAT_XSUM == (version >= (0, 32, 4))
