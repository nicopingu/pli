"""PLI 7.6.6: h3.c's starting noise in the MLX video engine (gen/h3mlx/rng_h3c.py)."""

import numpy as np

from pli.gen.h3mlx.rng_h3c import audio_noise, normals, video_noise

# h3_rng_fill_normal(seed 42), first values, from h3.c's own functions compiled (tools: rng_ref.c in the 28/11 notes)
H3C_42 = np.array([-1.068774, 0.20213464, 0.35837454, 1.0920949], dtype=np.float32)


def test_first_normals_are_h3c_s():
    assert np.allclose(normals(42, 4), H3C_42, atol=1e-6)


def test_odd_counts_and_layouts():
    assert normals(7, 5).shape == (5,) and np.array_equal(normals(7, 5), normals(7, 6)[:5])
    v = video_noise(3, 4, 2, 3, 5)
    assert v.shape == (1, 4, 2, 3, 5) and np.array_equal(v.reshape(-1), normals(3, 120))
    a = audio_noise(3, 32, 10)
    lat = normals(3, 32 * 2 * 10).reshape(32, 2, 10)
    assert a.shape == (20, 32) and a[10 + 4, 7] == lat[7, 1, 4]       # row stream 1, frame 4, channel 7
