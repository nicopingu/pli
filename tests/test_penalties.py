"""presence_penalty and repetition_penalty (PLI 7.6.10): drafted, tree, copied and shared rounds give the serial reply.

The fake model's logits put 10 on ``after(token)`` and 9 on its neighbour, so a penalty on an already seen token flips
the draw: a row that forgot the drafts on its path would draw differently from the serial run.
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from test_family_streams import V, StreamsModel, TreeModel  # noqa: E402

from pli.engine.exact_sampling import Sampling  # noqa: E402
from pli.engine.lane_engine import LaneEngine, LaneStream  # noqa: E402
from pli.engine.penalties import Penalties, PenaltyState, check  # noqa: E402
from pli.server.errors import RequestError  # noqa: E402
from pli.server.request_options import RequestOptions, parse_numbers  # noqa: E402


def nxt(token: int) -> int:
    """A short cycle (tokens 0 to 16), so replies come back to tokens they already hold."""

    return (3 * int(token) + 1) % 17


def alt(token: int) -> int:
    return (nxt(token) + 5) % 17


def row_logits(token: int) -> np.ndarray:
    row = np.zeros(V, dtype=np.float32)
    row[nxt(token)] = 10.0
    row[alt(token)] = 9.0
    return row


class Close:
    """Mixin: two close candidates a row instead of one; the head drafts the likeliest, wrong every ``wrong_every``."""

    def _guess(self, token):
        self.calls += 1
        guess = nxt(token)
        return (guess + 1) % 17 if self.wrong_every and self.calls % self.wrong_every == 0 else guess

    def head(self, hidden):
        tokens = np.array(hidden).reshape(-1).astype(np.int64)
        return mx.array(np.stack([row_logits(int(t)) for t in tokens])[None])


class CloseModel(Close, StreamsModel):
    pass


class CloseTree(Close, TreeModel):
    pass


def penalised(row: np.ndarray, prompt: list[int], reply: list[int], p: Penalties) -> np.ndarray:
    out = row.astype(np.float32).copy()
    if p.repetition != 1.0:
        for t in set(prompt) | set(reply):
            out[t] = out[t] / p.repetition if out[t] > 0 else out[t] * p.repetition
    if p.presence:
        for t in set(reply):
            out[t] -= p.presence
    return out


def serial(prompt: list[int], max_new: int, p: Penalties, rule=None) -> list[int]:
    """The greedy reply by hand."""

    rule = rule or row_logits
    out: list[int] = []
    while len(out) < max_new:
        last = out[-1] if out else prompt[-1]
        out.append(int(np.argmax(penalised(rule(last), prompt, out, p))))
    return out


def stutter_logits(token: int) -> np.ndarray:
    """The likeliest next token is the same one: only a penalty on the token just drawn moves the reply on."""

    row = np.zeros(V, dtype=np.float32)
    row[int(token) % 17] = 10.0
    row[(int(token) + 1) % 17] = 9.0
    return row


class Stutter(Close, StreamsModel):
    def _guess(self, token):
        self.calls += 1
        return int(token) % 17

    def head(self, hidden):
        tokens = np.array(hidden).reshape(-1).astype(np.int64)
        return mx.array(np.stack([stutter_logits(int(t)) for t in tokens])[None])


class ReplyProposer:
    last_match = 1 << 30

    def __init__(self, prompt, reply):
        self.prompt, self.reply = len(prompt), reply

    def propose(self, context, max_draft):
        at = len(context) - self.prompt
        return list(self.reply[at:at + max_draft])


def stream(name, prompt, max_new, p, *, drafts=True, reply=None, sampling=None):
    return LaneStream(stream_id=name, prompt_ids=list(prompt), max_new_tokens=max_new, drafts=drafts,
                      proposer=ReplyProposer(prompt, reply) if reply is not None and drafts else None,
                      sampling=sampling, penalties=PenaltyState(p) if p is not None else None)


def run(model, streams):
    engine = LaneEngine(model)
    for s in streams:
        engine.add_stream(s)
    while engine.active_count:
        engine.step()
    return engine


PENALTIES = [Penalties(presence=1.5), Penalties(repetition=1.25), Penalties(presence=0.7, repetition=1.2)]
PROMPTS = [[3, 14, 15], [8, 2], [40, 41, 42, 43]]


@pytest.mark.parametrize("p", PENALTIES)
@pytest.mark.parametrize("model", [CloseModel, CloseTree])
@pytest.mark.parametrize("copies", [False, True])
@pytest.mark.parametrize("gpu", [False, True])
def test_drafted_tree_copied_and_shared_rounds_give_the_serial_reply(p, model, copies, gpu):
    wants = [serial(prompt, 30, p) for prompt in PROMPTS]
    assert wants != [serial(prompt, 30, Penalties()) for prompt in PROMPTS]     # the penalty changes the replies
    for drafts in (True, False):
        alone = []
        for i, prompt in enumerate(PROMPTS):
            s = stream(f"s{i}", prompt, 30, p, drafts=drafts, reply=wants[i] if copies else None)
            run(model(wrong_every=3, gpu_tokens=gpu), [s])
            alone.append(s.emitted)
        assert alone == wants, drafts
        together = [stream(f"s{i}", prompt, 30, p, drafts=drafts, reply=wants[i] if copies else None)
                    for i, prompt in enumerate(PROMPTS)]
        run(model(wrong_every=3, gpu_tokens=gpu), together)
        assert [s.emitted for s in together] == wants, drafts


def test_copied_drafts_are_accepted_whole_with_a_penalty():
    """Every copied draft matches: a row that ignored the drafts before it would reject them."""

    p = Penalties(presence=1.5)
    want = serial([3, 14, 15], 30, p)
    s = stream("s", [3, 14, 15], 30, p, reply=want)
    engine = run(CloseModel(head=False), [s])
    assert s.emitted == want and max(r.rows for r in engine.round_stats) > 2 and s.accepted == s.drafted > 0


@pytest.mark.parametrize("gpu", [False, True])
def test_sampled_drafted_equals_sampled_serial(gpu):
    p = Penalties(presence=1.5, repetition=1.1)
    for seed in range(4):
        got = []
        for drafts in (True, False):
            s = stream("s", [8, 2], 40, p, drafts=drafts, sampling=Sampling(seed=seed, temperature=1.0, top_k=5))
            run(CloseModel(wrong_every=2, gpu_tokens=gpu), [s])
            got.append(s.emitted)
        assert got[0] == got[1], seed


def test_a_stream_without_penalty_beside_one_with_is_unchanged():
    plain = stream("plain", [8, 2], 25, None)
    shaped = stream("p", [3, 14, 15], 25, Penalties(presence=1.5))
    run(CloseModel(wrong_every=3), [shaped, plain])
    assert plain.emitted == serial([8, 2], 25, Penalties()) and plain.penalties is None
    assert shaped.emitted == serial([3, 14, 15], 25, Penalties(presence=1.5))


def test_the_rows_see_their_own_path():
    state = PenaltyState(Penalties(presence=2.0))

    class S:
        prompt_ids = [1]
        emitted = [5]

    logits = mx.zeros((4, 10), dtype=mx.bfloat16)
    tokens = mx.array([5, 6, 7, 8], dtype=mx.uint32)
    out = np.array(state.apply(logits, S, tokens, [-1, 0, 0, 2]).astype(mx.float32))
    seen = [{5}, {5, 6}, {5, 7}, {5, 7, 8}]                 # row 3's path is 0, 2, 3
    for r in range(4):
        assert {int(t) for t in np.nonzero(out[r])[0]} == seen[r]
        assert all(out[r, t] == -2.0 for t in seen[r])


def test_repetition_divides_positive_and_multiplies_negative():
    state = PenaltyState(Penalties(repetition=2.0))

    class S:
        prompt_ids = [0]
        emitted = [1]

    logits = mx.array([[4.0, -4.0, 4.0]], dtype=mx.float32)
    assert np.array(state.apply(logits, S)).tolist() == [[2.0, -8.0, 4.0]]


def test_neutral_penalties_are_none_and_bad_ones_are_refused():
    assert Penalties.from_options({}) is None
    assert Penalties.from_options({"presence_penalty": 0, "repetition_penalty": 1.0}) is None
    assert Penalties.from_options({"presence_penalty": 1.5}) == Penalties(presence=1.5)
    with pytest.raises(ValueError):
        check({"presence_penalty": 2.5})
    with pytest.raises(ValueError):
        check({"repetition_penalty": 0})
    with pytest.raises(RequestError, match="presence_penalty"):
        parse_numbers({"presence_penalty": 3})
    with pytest.raises(RequestError, match="repetition_penalty"):
        parse_numbers({"repetition_penalty": -1})
    assert parse_numbers({"presence_penalty": "1.5"})["presence_penalty"] == 1.5


def test_the_request_s_penalty_wins_over_the_model_s():
    options = RequestOptions()
    options.default_sampling = {"temperature": 0.7, "presence_penalty": 1.5}
    assert options._resolve_penalties({}) == Penalties(presence=1.5)
    assert options._resolve_penalties({"presence_penalty": 0}) is None
    assert options._resolve_penalties({"repetition_penalty": 1.05}) == Penalties(presence=1.5, repetition=1.05)


@pytest.mark.parametrize("copies", [False, True])
@pytest.mark.parametrize("sampled", [False, True])
def test_pipelined_steps_count_the_token_still_in_flight(copies, sampled):
    """No draft head and GPU tokens: each step is queued before the token it follows lands (and copied windows
    alternate with queued steps); the reply is the serial one."""

    p = Penalties(presence=1.5, repetition=1.1)
    for prompt in PROMPTS:
        want = serial(prompt, 30, p, stutter_logits)
        assert want != serial(prompt, 30, Penalties(), stutter_logits)
        got = []
        for drafts in (True, False):
            sampling = Sampling(seed=len(prompt), temperature=1.0, top_k=5) if sampled else None
            s = stream("s", prompt, 30, p, drafts=drafts, reply=want if copies and not sampled else None,
                       sampling=sampling)
            engine = run(Stutter(head=False, gpu_tokens=True), [s])
            assert engine.pipelined
            got.append(s.emitted)
        assert got[0] == got[1]
        if not sampled:
            assert got[0] == want


def test_the_http_server_passes_the_penalties_to_the_app():
    """The bug of the first real essai (01/12): the HTTP layer kept only listed sampling fields."""

    from tests.test_request_reasoning import SamplingApp
    from tests.test_server_openai_compat import post_json, serve_fake

    app = SamplingApp()
    http = serve_fake(app)
    try:
        payload = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.7,
                   "presence_penalty": 1.5, "repetition_penalty": 1.05}
        assert post_json(http, "/v1/chat/completions", payload)[0] == 200
        assert app.sampling["presence_penalty"] == 1.5 and app.sampling["repetition_penalty"] == 1.05
        assert post_json(http, "/v1/chat/completions", {**payload, "presence_penalty": 3})[0] == 400
    finally:
        http.shutdown()
        http.server_close()


def test_the_responses_api_passes_the_penalties():
    from pli.server import responses_translate

    assert {"presence_penalty", "repetition_penalty"} <= set(responses_translate.PASSED)
