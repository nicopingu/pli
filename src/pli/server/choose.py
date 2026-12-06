"""``POST /v1/pli/choose`` (``/v1/pli/choisir`` of 7.6 kept for gen/guard.py): choose among a few options without writing text (PLI decision, 18/11/2026).

The server reads the probabilities of the FIRST token of each option after the primer (the prompt, plus
``prefixe_sortie``). One forward pass (a prefill whose last row is read, like ``/v1/decisions``) is enough when the
options' first tokens all differ. Otherwise the tree of the options' tokens is built:

- a run of tokens every option of a node shares is appended to the prompt without being read (probability 1);
- a node where the options split is read in ONE forward pass over ``primer + path``;
- an option's probability is the product of the conditional probabilities, renormalized among the node's options,
  along its path; the tokens of an option after its last split are not read.

Passes = number of split nodes (1 for two routes such as "reponse" and "tache").
An option whose tokens begin another one's ("re" and "reponse") cannot be told apart by reading tokens: refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pli.server.errors import RequestError

MAX_OPTIONS = 32
MIN_OPTIONS = 2
MAX_LENGTH_OPTION = 200          # characters
MAX_PREFIX = 20_000               # characters of prefixe_sortie


@dataclass
class ChoicePass:
    """One forward pass: read, after ``primer + chemin``, the tokens ``jetons`` (one per group of options)."""

    path: list[int]
    tokens: list[int]
    groupes: list[list[int]]          # indices of the options under each token read
    parent: int = -1                  # index of the previous split pass (-1: the root)
    via: int = -1                     # position of the parent's token that leads here


def read_body(body: dict[str, Any]) -> tuple[list[str], str, float]:
    """Options, text forced before the choice, and the probabilities' temperature (``temperature_probas``, 1 by default).

    The ``temperature`` field of a completions body is NOT read: it is the sampling one, which this route does not use
    (Shyrka sends 0)."""

    options = body.get("options")
    if not isinstance(options, list) or not options:
        raise RequestError("options must be a list of strings")
    if len(options) > MAX_OPTIONS:
        raise RequestError(f"too many options: {len(options)}, at most {MAX_OPTIONS}")
    if len(options) < MIN_OPTIONS:
        raise RequestError(f"at least {MIN_OPTIONS} options are needed")
    vues: set[str] = set()
    for rang, option in enumerate(options):
        if not isinstance(option, str):
            raise RequestError(f"option {rang} is not a string")
        if not option.strip():
            raise RequestError(f"option {rang} is empty")
        if len(option) > MAX_LENGTH_OPTION:
            raise RequestError(f"option {rang} is longer than {MAX_LENGTH_OPTION} characters")
        if option in vues:
            raise RequestError(f"option {option!r} is a duplicate")
        vues.add(option)
    prefix = body.get("output_prefix")
    if prefix is None:
        prefix = ""
    if not isinstance(prefix, str):
        raise RequestError("prefixe_sortie must be a string")
    if len(prefix) > MAX_PREFIX:
        raise RequestError(f"prefixe_sortie is longer than {MAX_PREFIX} characters")
    t = body.get("temperature_probas", 1.0)
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
        raise RequestError("temperature_probas must be a number above 0")
    return list(options), prefix, float(t)


def check_sequences(options: list[str], sequences: list[list[int]]) -> None:
    """Every option has at least one token, none begins another one, none duplicates another one."""

    for option, seq in zip(options, sequences):
        if not seq:
            raise RequestError(f"option {option!r} gives no token")
    vues = {tuple(seq): i for i, seq in enumerate(sequences)}
    for i, seq in enumerate(sequences):
        for n in range(1, len(seq) + 1):
            other = vues.get(tuple(seq[:n]))
            if other is not None and other != i:
                if n == len(seq) and len(sequences[other]) == n:
                    raise RequestError(f"options {options[other]!r} and {options[i]!r} give the same tokens")
                raise RequestError(
                    f"option {options[other]!r} begins {options[i]!r} in tokens: "
                    "reading tokens cannot tell them apart")


def plan(sequences: list[list[int]]) -> list[ChoicePass]:
    """The passes to make, in order: the root first, then each split, depth first."""

    passes: list[ChoicePass] = []

    def lower(indices: list[int], depth: int, path: list[int], parent: int, via: int) -> None:
        groupes: dict[int, list[int]] = {}
        for i in indices:
            groupes.setdefault(sequences[i][depth], []).append(i)
        if len(groupes) == 1:                     # a shared run: appended to the prompt, not read
            (token,) = groupes
            lower(indices, depth + 1, path + [token], parent, via)
            return
        passes.append(ChoicePass(list(path), list(groupes), list(groupes.values()), parent, via))
        moi = len(passes) - 1
        for position, (token, membres) in enumerate(groupes.items()):
            if len(membres) > 1:
                lower(membres, depth + 1, path + [token], moi, position)

    lower(list(range(len(sequences))), 0, [], -1, -1)
    return passes


def _softmax(logits: list[float], temperature: float) -> list[float]:
    peak = max(logits)
    poids = [math.exp((x - peak) / temperature) for x in logits]
    total = math.fsum(poids)
    return [p / total for p in poids]


@dataclass
class Result:
    probabilities: list[float]
    choice: int
    tokens_read: list[dict[str, Any]] = field(default_factory=list)


def compute(options: list[str], passes: list[ChoicePass], lectures: list[tuple[list[float], float]],
             temperature: float = 1.0, text_token: Any = None) -> Result:
    """The options' probabilities. ``lectures[i]``: the logits of ``passes[i]``'s tokens and the vocabulary's logsumexp."""

    if len(lectures) != len(passes):
        raise ValueError("one reading per pass")
    probas = [0.0] * len(options)
    reached = [1.0] * len(passes)
    conditionnelles: list[list[float]] = []
    tokens_read = []
    for i, (pass_, (logits, lse)) in enumerate(zip(passes, lectures)):
        if pass_.parent >= 0:
            reached[i] = reached[pass_.parent] * conditionnelles[pass_.parent][pass_.via]
        cond = _softmax(logits, temperature)
        conditionnelles.append(cond)
        for position, membres in enumerate(pass_.groupes):
            if len(membres) == 1:
                probas[membres[0]] = reached[i] * cond[position]
        tokens_read.append({
            "path": list(pass_.path),
            "tokens": [{
                "id": token,
                **({"text": text_token(token)} if text_token else {}),
                "options": [options[m] for m in pass_.groupes[p]],
                "logprob": logits[p] - lse,
                "probability": cond[p],
            } for p, token in enumerate(pass_.tokens)],
            "masse": math.fsum(math.exp(x - lse) for x in logits),
        })
    best = max(range(len(options)), key=lambda k: (probas[k], -k))
    return Result(probas, best, tokens_read)
