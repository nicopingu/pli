"""presence_penalty and repetition_penalty (PLI 7.6.10), exact with drafts: each row sees its own path's tokens.

A stream's penalised tokens are the ones it already holds (``emitted``, plus the prompt for repetition) and, for a
verify row, the window tokens on that row's path. A drafted row therefore draws from the logits the serial run would
have drawn from once the drafts before it were accepted, so drafted output stays equal to the serial reference.

- presence_penalty (OpenAI and vLLM meaning): the reply's tokens only, ``logit - presence``.
- repetition_penalty (Hugging Face and vLLM meaning): prompt and reply, ``logit / r`` when positive, ``logit * r``
  otherwise.

Repetition is applied first, then presence (vLLM's order). The rows are changed on the GPU, in float32, before the
draw picks its candidates, then cast back to the logits' dtype: a penalised token can leave the top-k and another
enter it, exactly as in a serial run. A stream with no penalty takes none of this path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

PRESENCE_LIMIT = 2.0        # OpenAI's range for presence_penalty: [-2, 2]


@dataclass(frozen=True)
class Penalties:
    presence: float = 0.0
    repetition: float = 1.0

    @property
    def active(self) -> bool:
        return self.presence != 0.0 or self.repetition != 1.0

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> "Penalties | None":
        """The request's (or the model's) penalties, None when they change nothing."""

        presence = float(options.get("presence_penalty") or 0.0)
        repetition = options.get("repetition_penalty")
        repetition = 1.0 if repetition is None else float(repetition)
        found = cls(presence=presence, repetition=repetition)
        return found if found.active else None


class PenaltyState:
    """One stream's penalised tokens on the GPU, grown as the stream commits (one per stream, never shared)."""

    def __init__(self, penalties: Penalties) -> None:
        self.penalties = penalties
        self._reply = None          # [V] float32: 1 where the reply holds the token
        self._all = None            # [V] float32: 1 where the prompt or the reply holds it (repetition only)
        self._folded = 0            # how many of ``stream.emitted`` the masks hold

    def _masks(self, stream: Any, vocab: int) -> None:
        import mlx.core as mx

        if self._reply is None or int(self._reply.shape[0]) != vocab:
            self._reply = mx.zeros((vocab,), dtype=mx.float32)
            self._folded = 0
            if self.penalties.repetition != 1.0:
                self._all = mx.zeros((vocab,), dtype=mx.float32)
                prompt = [int(t) for t in stream.prompt_ids if 0 <= int(t) < vocab]
                if prompt:
                    self._all[mx.array(prompt, dtype=mx.int32)] = 1.0
        new = [int(t) for t in stream.emitted[self._folded:] if 0 <= int(t) < vocab]
        self._folded = len(stream.emitted)
        if new:
            at = mx.array(new, dtype=mx.int32)
            self._reply[at] = 1.0
            if self._all is not None:
                self._all[at] = 1.0

    def apply(self, logits: Any, stream: Any, tokens: Any = None, parents: Sequence[int] | None = None) -> Any:
        """Penalise logits [R, V] (or [1, V] / [V]): row r also counts ``tokens`` on its path (``parents``: each row's
        parent row, -1 for the root; None: a chain). ``tokens`` are the rows' input tokens (a GPU array is fine)."""

        import mlx.core as mx

        shape = logits.shape
        rows_v = logits.reshape(-1, shape[-1])
        rows, vocab = int(rows_v.shape[0]), int(rows_v.shape[1])
        self._masks(stream, vocab)
        pairs_r: list[int] = []
        pairs_j: list[int] = []
        if tokens is not None and rows > 0:
            parent = list(parents) if parents is not None else [-1, *range(rows - 1)]
            for r in range(rows):
                j = r
                while j >= 0:                     # the row's own input token and every ancestor's
                    pairs_r.append(r)
                    pairs_j.append(j)
                    j = parent[j]
        path = None
        if pairs_r:
            tok = mx.array(tokens).reshape(-1).astype(mx.int32)[mx.array(pairs_j, dtype=mx.int32)]
            path = (mx.array(pairs_r, dtype=mx.int32), tok)

        def widened(base: Any) -> Any:
            m = mx.repeat(base[None], rows, axis=0)
            if path is not None:
                m[path[0], path[1]] = 1.0
            return m

        out = rows_v.astype(mx.float32)
        p = self.penalties
        if p.repetition != 1.0:
            seen = widened(self._all) > 0
            out = mx.where(seen, mx.where(out > 0, out / p.repetition, out * p.repetition), out)
        if p.presence != 0.0:
            out = out - p.presence * widened(self._reply)
        return out.astype(logits.dtype).reshape(shape)


def check(options: dict[str, Any]) -> None:
    """Raise ValueError for out-of-range penalties (the HTTP layer turns it into a 400)."""

    presence = options.get("presence_penalty")
    if presence is not None and not -PRESENCE_LIMIT <= float(presence) <= PRESENCE_LIMIT:
        raise ValueError("presence_penalty must be between -2 and 2, or null")
    repetition = options.get("repetition_penalty")
    if repetition is not None and not float(repetition) > 0.0:
        raise ValueError("repetition_penalty must be above 0, or null")


__all__ = ["Penalties", "PenaltyState", "check"]
