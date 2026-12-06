"""LFM2-MoE as a lane family on tiny random checkpoints: mlx_lm's logits and greedy tokens, windows, rollback, streams."""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.lfm2_moe")

from lfm2_moe_tiny import TINY, VARIANTS, KnownReply, tiny_model, tokens  # noqa: E402
from pli.engine.lane_engine import LaneEngine, LaneStream  # noqa: E402
from pli.families.lfm2_moe.cache import ConvStateCache  # noqa: E402
from pli.families.lfm2_moe.model import Lfm2Moe  # noqa: E402

copy = LaneEngine.copy_single_cache
# a bf16 logit moves by about 2^-8 of its size between two summation orders
TOLERANCE = 0.05


@pytest.fixture(scope="module", params=VARIANTS)
def reference(request):
    return tiny_model(request.param)


@pytest.fixture(scope="module")
def family(reference):
    model = Lfm2Moe(reference, check=False)
    model.exact_width, model.window_costs = model.check_windows(widest=16)
    return model


def ref_logits(ref, ids, cache=None):
    cache = cache if cache is not None else ref.make_cache()
    out = ref(mx.array([ids], dtype=mx.uint32), cache=cache)
    mx.eval(out)
    return out[0], cache


def ref_greedy(ref, prompt, n):
    logits, cache = ref_logits(ref, prompt)
    out = []
    for _ in range(n):
        token = int(mx.argmax(logits[-1]).item())
        out.append(token)
        logits, _ = ref_logits(ref, [token], cache)
    return out


def gap(a, b) -> float:
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def prefilled(model, n, seed=3):
    cache = model.make_cache()
    mx.eval(model.prefill(mx.array([tokens(n, seed)], dtype=mx.uint32), cache), *[a for c in cache for a in c.state])
    return cache


def steps(model, cache, window):
    out = []
    for token in window:
        logits = model.head(model.hidden(mx.array([[token]], dtype=mx.uint32), cache))
        mx.eval(logits)
        out.append(logits[0, -1])
    return out


def test_the_package_is_discovered_and_the_cache_kinds_follow_the_layers(family):
    from pli.families import families

    assert families()["lfm2_moe"].lanes
    cache = family.make_cache()
    assert [type(c) is ConvStateCache for c in cache] == [t == "conv" for t in TINY["layer_types"]]


def test_a_prompt_gives_mlx_lms_logits_and_caches(reference, family):
    prompt = tokens(40)
    want, ref_cache = ref_logits(reference, prompt)
    cache = family.make_cache()
    got = family.head(family.prefill(mx.array([prompt], dtype=mx.uint32), cache))[0]
    mx.eval(got)
    assert mx.array_equal(got, want).item()          # the same operations on the same shapes: the same bits
    for mine, theirs in zip(cache, ref_cache):
        if isinstance(mine, ConvStateCache):
            assert mx.array_equal(mine.conv, theirs[0]).item()
        else:
            assert mine.offset == theirs.offset == len(prompt)


def test_serial_greedy_tokens_equal_mlx_lm(reference, family):
    prompt = tokens(33, seed=8)
    want = ref_greedy(reference, prompt, 24)
    cache = family.make_cache()
    logits = family.head(family.prefill(mx.array([prompt], dtype=mx.uint32), cache))[0, -1]
    got, worst = [], 0.0
    ref_logit, ref_cache = ref_logits(reference, prompt)
    for _ in range(24):
        token = int(mx.argmax(logits).item())
        got.append(token)
        logits = family.head(family.hidden(mx.array([[token]], dtype=mx.uint32), cache))[0, -1]
        ref_logit, ref_cache = ref_logits(reference, [token], ref_cache)
        worst = max(worst, gap(logits, ref_logit[-1]))
    assert got == want
    assert worst == 0.0, worst


@pytest.mark.parametrize("prompt", [5, 40])
def test_windows_match_one_row_steps_closely_and_pick_the_same_tokens(family, prompt):
    base = prefilled(family, prompt)
    window = tokens(12, seed=5)
    serial = steps(family, copy(base), window)
    for width in range(2, len(window) + 1):
        logits = family.head(family.hidden(mx.array([window[:width]], dtype=mx.uint32), copy(base)))[0]
        mx.eval(logits)
        scale = max(float(mx.max(mx.abs(s)).item()) for s in serial)
        for i in range(width):
            assert gap(logits[i], serial[i]) <= TOLERANCE * scale, (width, i)
            assert int(mx.argmax(logits[i]).item()) == int(mx.argmax(serial[i]).item()), (width, i)


def test_windows_up_to_the_checked_width_are_bit_exact(family):
    base = prefilled(family, 30)
    window = tokens(16, seed=5)
    serial = steps(family, copy(base), window)
    for width in range(2, family.exact_width + 1):
        logits = family.head(family.hidden(mx.array([window[:width]], dtype=mx.uint32), copy(base)))[0]
        assert all(mx.array_equal(logits[i], serial[i]).item() for i in range(width))


def test_rollback_restores_the_convolution_and_attention_state(family):
    base = prefilled(family, 21)
    window = tokens(10, seed=5)
    serial = steps(family, copy(base), window)
    work = copy(base)
    mx.eval(family.hidden(mx.array([window[:3] + tokens(5, seed=9)], dtype=mx.uint32), work))
    family.keep_rows(work, 8, 3)
    assert {c.offset for c in work} == {21 + 3}
    after = steps(family, work, window[3:])
    exact = family.exact_width >= 8
    for got, want in zip(after, serial[3:]):
        assert (mx.array_equal(got, want).item() if exact else gap(got, want) <= TOLERANCE * 10)
        assert int(mx.argmax(got).item()) == int(mx.argmax(want).item())
    # a window kept whole, passed as a chain's path, then one kept to a single row
    whole = copy(base)
    mx.eval(family.hidden(mx.array([window[:4]], dtype=mx.uint32), whole))
    family.keep_rows(whole, 4, [0, 1, 2, 3])
    assert {c.offset for c in whole} == {25}
    one = copy(base)
    mx.eval(family.hidden(mx.array([window[:4]], dtype=mx.uint32), one))
    family.keep_rows(one, 4, 1)
    assert all(c.conv.shape == (1, 2, TINY["hidden_size"]) for c in one if isinstance(c, ConvStateCache))


def test_streams_keep_their_own_convolution_state(family):
    a, b = prefilled(family, 17, seed=1), prefilled(family, 17, seed=2)
    mx.eval(family.hidden(mx.array([[9, 10, 11]], dtype=mx.uint32), a))
    clone = copy(b)
    conv_b = [c.conv for c in b if isinstance(c, ConvStateCache)]
    assert all(mx.array_equal(x.conv, y).item() for x, y in zip((c for c in clone if isinstance(c, ConvStateCache)), conv_b))
    assert not any(x is y for x, y in zip(a, b))


def test_a_shared_forward_equals_each_stream_alone(family):
    bases = [prefilled(family, n, seed=n) for n in (9, 31, 18)]
    lengths, keeps = [4, 1, 3], [2, 1, 3]
    windows = [tokens(n, seed=50 + i) for i, n in enumerate(lengths)]
    follows = [[tokens(1, seed=70 + i)[0]] for i in range(3)]
    alone, together = [copy(b) for b in bases], [copy(b) for b in bases]
    for step, wins in enumerate((windows, follows)):
        singles = []
        for b, cache in enumerate(alone):
            logits = family.head(family.hidden(mx.array([wins[b]], dtype=mx.uint32), cache))[0]
            mx.eval(logits)
            singles.append(logits)
            if step == 0:
                family.keep_rows(cache, len(wins[b]), keeps[b])
        joint = family.head(family.hidden_rows([list(w) for w in wins], together))[0]
        mx.eval(joint)
        at = 0
        for b, w in enumerate(wins):
            part = joint[at:at + len(w)]
            scale = float(mx.max(mx.abs(singles[b])).item())
            assert gap(part, singles[b]) <= TOLERANCE * scale, (step, b)
            assert [int(t) for t in mx.argmax(part, axis=-1).tolist()] == [
                int(t) for t in mx.argmax(singles[b], axis=-1).tolist()], (step, b)
            at += len(w)
        if step == 0:
            family.keep_rows_streams(together, lengths, keeps)
    assert [[c.offset for c in cache] for cache in together] == [[c.offset for c in cache] for cache in alone]


def test_the_checked_width_is_not_vacuous(family):
    assert family.exact_width >= 2


def test_load_time_checks_run_on_a_tiny_model(reference):
    model = Lfm2Moe(reference, check=True)
    assert 1 <= model.exact_width <= 16 and model.window_costs
    assert model.streams_exact in (True, False)
    model.release_rounds()
    assert all(c.hist is None for c in prefilled(model, 4) if isinstance(c, ConvStateCache))


def _reply(model, prompt, n, *, proposer=None, cache=None, cached=0, engine=None):
    width = int(model.exact_width)
    engine = engine or LaneEngine(model, max_rows=width, max_draft=max(0, width - 1))
    stream = LaneStream(stream_id="s", prompt_ids=list(prompt), max_new_tokens=n, proposer=proposer,
                        drafts=proposer is not None)
    engine.add_stream(stream, cache=cache, cached_tokens=cached)
    engine.run()
    return list(stream.emitted), engine


def test_the_engine_gives_mlx_lms_greedy_tokens(reference, family):
    prompt = tokens(70, seed=11)
    want = ref_greedy(reference, prompt, 30)
    assert _reply(family, prompt, 30)[0] == want


def test_drafted_replies_equal_serial_ones(reference, family):
    if family.exact_width < 3:
        pytest.skip("no window wider than 2 rows is exact here: nothing to draft with")
    prompt = tokens(50, seed=12)
    serial, _ = _reply(family, prompt, 40)
    assert serial == ref_greedy(reference, prompt, 40)
    drafted, engine = _reply(family, prompt, 40, proposer=KnownReply(prompt + serial))
    assert drafted == serial
    assert engine.drafted > 0 and 0 < engine.accepted < engine.drafted


def test_pipelined_one_token_rounds_equal_synchronous_ones(family):
    prompt = tokens(30, seed=4)
    ahead, _ = _reply(family, prompt, 24)
    family.gpu_tokens = False
    try:
        synchronous, _ = _reply(family, prompt, 24)
    finally:
        family.gpu_tokens = True
    assert ahead == synchronous


def test_concurrent_streams_emit_what_mlx_lm_emits_alone(reference, family):
    prompts = [tokens(n, seed=30 + n) for n in (25, 80, 60, 9)]
    want = [ref_greedy(reference, p, 20) for p in prompts]
    width = int(family.exact_width)
    engine = LaneEngine(family, max_rows=width, max_draft=max(0, width - 1))
    streams = []
    for i, (p, w) in enumerate(zip(prompts, want)):
        proposer = KnownReply(p + w, good=(3, 0, 7)) if i % 2 == 0 and width >= 3 else None
        stream = LaneStream(stream_id=f"s{i}", prompt_ids=list(p), max_new_tokens=20, proposer=proposer,
                            drafts=proposer is not None)
        engine.add_stream(stream)
        streams.append(stream)
    engine.run()
    assert [list(s.emitted) for s in streams] == want
    assert engine.family_streams == (width >= 2)
    if engine.family_streams:
        assert any(r.streams > 1 for r in engine.round_stats)      # rounds shared by several streams


def test_a_snapshot_resumes_the_conversation(reference, family, monkeypatch, tmp_path):
    from pli.engine.prefill_plan import PrefillPlan
    from pli.engine.prefix_snapshots import load_snapshot, save_snapshot

    monkeypatch.setattr(LaneEngine, "prefill_plan", PrefillPlan(64))
    first = tokens(150, seed=40)
    reply, _ = _reply(family, first, 12)
    engine = LaneEngine(family, max_rows=int(family.exact_width), max_draft=max(0, int(family.exact_width) - 1),
                        retain_finished_caches=True)
    stream = LaneStream(stream_id="a", prompt_ids=list(first), max_new_tokens=12)
    engine.add_stream(stream, checkpoints_at=(len(first),))
    engine.run()
    (at, checkpoint), = [(len(t), c) for t, c in stream.history_checkpoints]
    follow = first + reply + tokens(20, seed=41)
    fresh, _ = _reply(family, follow, 16)
    assert fresh == ref_greedy(reference, follow, 16)
    assert _reply(family, follow, 16, cache=copy(checkpoint), cached=at)[0] == fresh
    path = save_snapshot(tmp_path, "lfm2-test", first[:at], checkpoint)
    loaded_tokens, loaded = load_snapshot(path, "lfm2-test")
    assert loaded_tokens == first[:at]
    assert _reply(family, follow, 16, cache=family.adopt_cache(loaded), cached=at)[0] == fresh


def test_attention_layers_grow_and_convolution_layers_are_fixed(family):
    from pli.server.memory_budget import CacheMemory

    short, long = prefilled(family, 100), prefilled(family, 400)
    small, big = CacheMemory.from_cache(short), CacheMemory.from_cache(long)
    attention = sum(1 for kind in TINY["layer_types"] if kind == "full_attention")
    per_position = attention * 2 * TINY["num_key_value_heads"] * (TINY["hidden_size"] // TINY["num_attention_heads"]) * 2
    assert big.bytes_per_token in (per_position, 2 * per_position)
    assert small.fixed_bytes == big.fixed_bytes             # the convolution states do not grow with the prompt


def test_check_refuses_a_layer_kind_it_does_not_run(tmp_path):
    from pli.families.lfm2_moe import check

    good = {"model_type": "lfm2_moe", "num_hidden_layers": 3, "layer_types": ["conv", "full_attention", "conv"]}
    (tmp_path / "config.json").write_text(json.dumps(good))
    check(tmp_path)
    for bad in ({**good, "layer_types": ["conv", "sliding", "conv"]}, {**good, "layer_types": ["conv"] * 3},
                {**good, "num_hidden_layers": 5}, {k: v for k, v in good.items() if k != "layer_types"}):
        (tmp_path / "config.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            check(tmp_path)


def test_forward_runs_on_another_thread(family):
    import threading

    errors: list[BaseException] = []

    def work():
        try:
            cache = family.make_cache()
            mx.eval(family.prefill(mx.array([tokens(6)], dtype=mx.uint32), cache))
            mx.eval(family.head(family.hidden(mx.array([[7]], dtype=mx.uint32), cache)))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert not errors


def test_the_real_checkpoint_comparison_script_works_on_a_tiny_model(reference, family):
    """The script's functions on token ids, so the queued run on the real checkpoint only changes the weights."""

    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "tools" / "lfm2_moe_vs_mlx_lm.py"
    spec = importlib.util.spec_from_file_location("lfm2_moe_vs_mlx_lm", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    prompts = [tokens(n, seed=60 + n) for n in (12, 45, 90)]
    ref = script.reference(reference, prompts, 16)
    solo, shared, info = script.pli(family, prompts, 16)
    rows = script.compare(ref, solo, shared, set())
    assert all(r["solo_vs_mlx_lm"] is None and r["shared_vs_mlx_lm"] is None and r["shared_vs_solo"] is None
               for r in rows), rows
    assert info["shared_rounds"] > 0
