"""PLI 7.6.6 (Nicolas 28/11 : « reprendre de h3.c ce qui l'accélère ») : h3.c's reuse of the denoiser (--reuse).

h3.c (h3_dit.c: h3_dit_reuse_schedule, extrapolation_ratio, extrapolate_velocity) evaluates the DiT only at the first
and last steps and every N steps; at the others, the velocity is extended in a straight line from the last two
evaluated, by each modality's sigma (video and audio have their own sigmas), the ratio bounded to [-2, 2]. At 20 steps:
20, 11 or 8 evaluations for --reuse 1, 2 or 3. With a single evaluation behind, the velocity is taken as it is.
"""

from __future__ import annotations


def selection(steps: int, interval: int) -> list[bool]:
    """The steps at which the DiT is evaluated (h3_dit_reuse_schedule)."""

    if steps < 1 or not 1 <= interval <= 32:
        raise ValueError(f"reuse : {interval} hors de 1..32 ou {steps} pas")
    return [interval == 1 or s == 0 or s == steps - 1 or s % interval == 0 for s in range(steps)]


def rapport(sigma: float, sigma_last: float, sigma_before: float | None) -> float:
    """h3.c's extrapolation_ratio: (sigma - dernier) / (dernier - avant), bounded to [-2, 2]; 0 without avant."""

    if sigma_before is None:
        return 0.0
    d = sigma_last - sigma_before
    r = (sigma - sigma_last) / d if d != 0.0 else 0.0
    return max(-2.0, min(2.0, r))


def prolonger(last, before, r: float):
    """extrapolate_velocity: dernier + r (dernier - avant); ``avant`` None: the last velocity as it is."""

    return last if before is None else last + r * (last - before)
