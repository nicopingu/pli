"""PLI 7.6.6 (Nicolas 28/11: « développer celui pour PLI en mélangeant le meilleur des 2 »): h3.c's noise in the MLX engine.

h3.c draws its starting noise with a PCG32 generator (h3_host.c: h3_rng_seed, h3_rng_u32) turned into normals by
Box-Muller in double precision (h3_rng_normal: cos then sin of each pair), one generator per modality, both seeded with
the request's seed (h3.c:1572). The same seed then gives the same clip in both engines, and their outputs can be
compared step by step. Vectorized: the k-th state of the LCG is A^k s0 + inc (A^(k-1) + ... + 1), mod 2^64.
"""

from __future__ import annotations

import numpy as np

_A = np.uint64(6364136223846793005)
_K = 0x9E3779B97F4A7C15
_M64 = (1 << 64) - 1


def _states(seed: int, count: int) -> np.ndarray:
    """The ``count`` states h3_rng_u32 reads after h3_rng_seed(seed), as uint64."""

    seed &= _M64
    inc = ((seed << 1) | 1) & _M64
    a = int(_A)
    state = inc                                   # h3_rng_u32 from state 0
    state = (state + (seed ^ _K)) & _M64
    state = (state * a + inc) & _M64              # the second h3_rng_u32: s0 is the state the first draw reads
    with np.errstate(over="ignore"):
        powers = np.empty(count, dtype=np.uint64)
        if count:
            powers[0] = 1
            if count > 1:
                powers[1:] = np.cumprod(np.full(count - 1, _A, dtype=np.uint64), dtype=np.uint64)
        sums = np.zeros(count, dtype=np.uint64)
        if count > 1:
            sums[1:] = np.cumsum(powers[:-1], dtype=np.uint64)
        return powers * np.uint64(state) + sums * np.uint64(inc)


def _u32(old: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        shifted = (((old >> np.uint64(18)) ^ old) >> np.uint64(27)).astype(np.uint32)
        rot = (old >> np.uint64(59)).astype(np.uint32)
        return (shifted >> rot) | (shifted << ((np.uint32(32) - rot) & np.uint32(31)))


def normals(seed: int, count: int) -> np.ndarray:
    """h3_rng_fill_normal(seed, count) as float32."""

    pairs = (count + 1) // 2
    u = _u32(_states(seed, 2 * pairs)).astype(np.float64)
    u1 = (u[0::2] + 1.0) / 4294967297.0
    u2 = (u[1::2] + 0.5) / 4294967296.0
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * 3.14159265358979323846 * u2
    out = np.empty(2 * pairs, dtype=np.float32)
    out[0::2] = (radius * np.cos(angle)).astype(np.float32)
    out[1::2] = (radius * np.sin(angle)).astype(np.float32)
    return out[:count]


def video_noise(seed: int, channels: int, frames: int, height: int, width: int) -> np.ndarray:
    """The latent noise [1, C, F, H, W] h3.c starts from (its layout is channel, frame, row, column)."""

    return normals(seed, channels * frames * height * width).reshape(1, channels, frames, height, width)


def audio_noise(seed: int, channels: int, frames: int, streams: int = 2) -> np.ndarray:
    """h3.c's audio noise as the MLX engine's rows [streams * frames, channels]: h3.c draws [channel][stream][frame] and
    packs rows stream, then frame, then channel (h3_dit_pack_audio)."""

    lat = normals(seed, channels * streams * frames).reshape(channels, streams, frames)
    return np.ascontiguousarray(lat.transpose(1, 2, 0).reshape(streams * frames, channels))
