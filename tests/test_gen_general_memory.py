"""The general model frees memory before a heavy child process (PLI 5, behind PLI_GEN=1): fake engine, fake disk, no model."""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import pli
from pli.gen import general_memory
from pli.gen.general_memory import GeneralMemory
from pli.gen.supervisor import GB, Family, Supervisor
from pli.server.checkpoints import CheckpointStore

SRC = str(Path(pli.__file__).resolve().parent.parent)
JSON = {"Content-Type": "application/json"}
U = 4 * GB


class Layer:
    def __init__(self, nbytes, live=0):
        self.nbytes, self.pli_live = nbytes, live


class FauxMLX:
    """active: bytes of live arrays; cache: free buffers that clear_cache returns."""

    def __init__(self, active=0, cache=0):
        self.active, self.cache = active, cache
        self.limit, self.cache_limit = 100 * GB, 8 * GB
        self.appels = []

    def get_active_memory(self):
        return self.active

    def get_cache_memory(self):
        return self.cache

    def clear_cache(self):
        self.appels.append("clear_cache")
        self.cache = 0

    def set_memory_limit(self, n):
        old, self.limit = self.limit, n
        return old

    def set_cache_limit(self, n):
        old, self.cache_limit = self.cache_limit, n
        return old


class FauxStore(CheckpointStore):
    """A real checkpoint store; an eviction returns its bytes to the fake MLX once the write is done."""

    def __init__(self, mlx, **kw):
        super().__init__(10, copy_fn=lambda c: c, sizer=lambda cache: sum(i.nbytes for i in cache), **kw)
        self.mlx = mlx
        self.written = []
        self.on_evict = self._write

    def _write(self, entry):
        self.written.append(entry.tokens[0])
        return True

    def evict_oldest(self, **kw):
        entry = super().evict_oldest(**kw)
        if entry is not None:
            self.mlx.active -= entry.nbytes
        return entry


def conversation(store, mlx, n, nbytes=U, live=0, pinned=False):
    mlx.active += nbytes
    store.insert([n, n, n], [Layer(nbytes, live)], last_prompt=[n, n, n, 9], pinned=pinned)


def memory(mlx, store, *, bus=None, **kw):
    kw.setdefault("on_engine", lambda fn, timeout: fn(None))
    kw.setdefault("can_write", lambda entry: True)
    return GeneralMemory(store=store, runtime=mlx, **kw)


def everyone(n=3, **kw):
    mlx = FauxMLX(active=15 * GB)                              # the weights
    store = FauxStore(mlx, **kw)
    for i in range(1, n + 1):                                  # 1 is the oldest
        conversation(store, mlx, i)
    return mlx, store


def test_checkpoints_evicted_oldest_to_newest_and_written():
    mlx, store = everyone(3)
    m = memory(mlx, store)
    assert m.release_for_gen(2 * U - 1) == 2 * U
    assert store.written == [1, 2]                              # oldest first, written before being lost
    assert [e.tokens[0] for e in store._entries] == [3]


def test_buffer_cache_emptied_first_and_may_suffice():
    mlx, store = everyone(2)
    mlx.cache = 3 * GB
    m = memory(mlx, store)
    assert m.release_for_gen(2 * GB) == 3 * GB
    assert mlx.appels[0] == "clear_cache" and store.written == [] and len(store) == 2


def test_a_checkpoint_in_progress_is_not_touched():
    mlx, store = everyone(0)
    conversation(store, mlx, 1, live=1)                        # the oldest is read by a request
    conversation(store, mlx, 2)
    conversation(store, mlx, 3)
    m = memory(mlx, store)
    assert m.release_for_gen(U) == U
    assert store.written == [2]
    assert sorted(e.tokens[0] for e in store._entries) == [1, 3]


def test_an_unwritable_checkpoint_is_kept():
    mlx, store = everyone(2)
    m = memory(mlx, store, can_write=lambda entry: False)  # larger than the disk ceiling
    assert m.release_for_gen(U) == 0
    assert len(store) == 2 and store.written == [] and not m.lowered()


def test_without_possible_write_no_checkpoint_is_lost():
    mlx, store = everyone(2)
    store.on_evict = None                                      # --spill-gib 0: eviction would discard the checkpoint
    assert memory(mlx, store).release_for_gen(U) == 0
    assert len(store) == 2


def test_a_checkpoint_continued_by_a_newer_one_leaves_without_write():
    mlx = FauxMLX(active=15 * GB)
    store = FauxStore(mlx)
    store.on_evict = None
    mlx.active += 2 * U
    store.insert([1, 2], [Layer(U)], last_prompt=[1, 2, 3])
    store.insert([1, 2, 3], [Layer(U)], last_prompt=[1, 2, 3, 4])   # the newest contains the state of the first
    assert memory(mlx, store).release_for_gen(U) == U
    assert [e.tokens for e in store._entries] == [[1, 2, 3]]


def test_pinned_system_blocks_stay():
    mlx, store = everyone(0)
    conversation(store, mlx, 1, pinned=True)
    conversation(store, mlx, 2)
    assert memory(mlx, store).release_for_gen(10 * U) == U
    assert [e.tokens[0] for e in store._entries] == [1]


def test_limit_is_lowered_then_restored():
    mlx, store = everyone(3)
    budget = SimpleNamespace(budget=50 * GB)
    m = memory(mlx, store, prompt_memory=budget)
    render = m.release_for_gen(2 * U)
    assert render == 2 * U
    assert mlx.limit == 100 * GB - render and mlx.cache_limit == 2 * GB  # cache gardé au général (2 Go par défaut, PLI_GEN_CACHE_GO)
    assert budget.budget == 50 * GB - render
    assert m.lowered()
    m.give_back_after_gen()
    assert (mlx.limit, mlx.cache_limit, budget.budget) == (100 * GB, 8 * GB, 50 * GB) and not m.lowered()
    m.give_back_after_gen()                                       # a second return changes nothing
    assert (mlx.limit, mlx.cache_limit, budget.budget) == (100 * GB, 8 * GB, 50 * GB)


def test_two_releases_add_up_and_are_given_back_at_once():
    mlx, store = everyone(3)
    m = memory(mlx, store)
    m.release_for_gen(U)
    m.release_for_gen(U)
    assert mlx.limit == 100 * GB - 2 * U
    m.give_back_after_gen()
    assert mlx.limit == 100 * GB and mlx.cache_limit == 8 * GB


def test_limit_never_goes_below_used_memory_plus_margin():
    mlx, store = everyone(1)
    mlx.limit = 20 * GB
    m = memory(mlx, store, margin_bytes=2 * GB)
    m.release_for_gen(U)
    assert mlx.limit >= mlx.active + 2 * GB


def test_engine_busy_nothing_touched_and_late_call_does_nothing():
    mlx, store = everyone(3)
    en_file = []

    def busy(fn, timeout):
        en_file.append(fn)
        raise TimeoutError

    m = memory(mlx, store, on_engine=busy)
    assert m.release_for_gen(U) == 0
    assert en_file[0](None) == 0                               # the engine frees up later: the abandoned call is null
    assert len(store) == 3 and not m.lowered() and mlx.limit == 100 * GB


def test_without_checkpoint_store_only_cache_is_given_back():
    mlx = FauxMLX(active=15 * GB, cache=2 * GB)
    assert memory(mlx, None).release_for_gen(10 * GB) == 2 * GB


def test_waits_for_writes_to_end_before_measuring():
    mlx, store = everyone(2)
    vu = []
    m = memory(mlx, store, wait_writes=lambda delay: vu.append((delay, len(store))) or True)
    m.release_for_gen(U)
    assert vu and vu[0][1] == 1


# --- superviseur ---------------------------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def image(nbytes=10 * GB):
    return Family(name="image", argv=[sys.executable, "-m", "pli.gen.child_sim", "--port", "{port}"],
                   port=free_port(), health_delay_s=20, memory_bytes=nbytes, unload_delay_s=0.3)


@pytest.fixture
def factory():
    done_items = []

    def make(fam, **kw):
        kw.setdefault("swap_bytes", lambda: 0)
        kw.setdefault("reserve_bytes", 6 * GB)
        kw.setdefault("delay_kill_s", 3.0)
        kw.setdefault("delay_remeasure_s", 0.0)
        kw.setdefault("env", {"PYTHONPATH": SRC})
        sup = Supervisor({fam.name: fam}, **kw)
        done_items.append(sup)
        return sup

    yield make
    for sup in done_items:
        sup.stop()


def call(sup):
    return sup.relay("image", "POST", "/v1/images/generations", JSON, b"{}")


def test_supervisor_releases_before_launch_then_gives_back_on_stop(factory):
    free = [12 * GB]                                          # 16 Go requis
    requests, rendus = [], []

    def release(nbytes):
        requests.append(nbytes)
        free[0] += 5 * GB
        return 5 * GB

    sup = factory(image(), available_memory=lambda: free[0], release=release, give_back=lambda: rendus.append(1),
                   interval_s=0.05)
    assert call(sup)[0] == 200
    assert requests == [4 * GB]                                # need - available + reserve
    assert rendus == []                                        # the child is alive: the general model stays lowered
    proc = sup._states["image"].gen_child.proc
    deadline = time.monotonic() + 10
    while not rendus and time.monotonic() < deadline:
        time.sleep(0.05)                                       # unloaded after 0.3 s of inactivity
    assert proc.poll() is not None and rendus == [1]


def test_503_if_still_insufficient_after_release_and_general_is_given_back(factory):
    rendus = []
    sup = factory(image(), available_memory=lambda: 12 * GB, release=lambda nbytes: 1 * GB,
                   give_back=lambda: rendus.append(1))
    code, _, body = call(sup)
    error = json.loads(body)["error"]
    assert code == 503 and error["type"] == "memoire" and error["released_bytes"] == 1 * GB
    assert sup._states["image"].gen_child is None and rendus == [1]


def test_503_without_giving_back_when_release_gives_back_nothing(factory):
    rendus = []
    sup = factory(image(), available_memory=lambda: 12 * GB, release=lambda nbytes: 0,
                   give_back=lambda: rendus.append(1))
    assert call(sup)[0] == 503 and rendus == []


def test_no_release_when_memory_suffices(factory):
    appels = []
    sup = factory(image(), available_memory=lambda: 64 * GB, release=lambda o: appels.append(o) or 0)
    assert call(sup)[0] == 200 and appels == []


def test_a_failed_release_gives_503_without_exception(factory):
    def casse(nbytes):
        raise RuntimeError("engine stopped")

    sup = factory(image(), available_memory=lambda: 12 * GB, release=casse)
    assert call(sup)[0] == 503


def test_without_callbacks_behavior_is_as_before(factory):
    sup = factory(image(), available_memory=lambda: 12 * GB)
    assert call(sup)[0] == 503 and sup.release is None and sup.give_back is None


def test_without_pli_gen_nothing_is_hooked_up(monkeypatch):
    from pli.server.http import make_handler

    monkeypatch.delenv("PLI_GEN", raising=False)
    appels = []
    monkeypatch.setattr(general_memory, "plug", lambda *a: appels.append(a))
    app = SimpleNamespace(scheduler=SimpleNamespace())
    make_handler(app)
    assert appels == [] and not hasattr(app, "gen")


def test_hook_up_links_both_callbacks_to_general_engine():
    mlx, store = everyone(2)
    sup = SimpleNamespace()
    vues = []
    app = SimpleNamespace(
        checkpoints=store, spill_writer=None, spill_bytes=10 * U,
        prompt_memory=SimpleNamespace(runtime=mlx, budget=40 * GB, release_freed=lambda: vues.append("tampons")),
        scheduler=SimpleNamespace(on_engine=lambda fn, timeout: fn(None), engine=SimpleNamespace()))
    m = general_memory.plug(sup, app)
    assert sup.release == m.release_for_gen and sup.give_back == m.give_back_after_gen
    assert sup.release(U) == U and vues and store.written == [1]
    sup.give_back()
    assert mlx.limit == 100 * GB and app.prompt_memory.budget == 40 * GB


# --- PLI 5.6.3 (11/17/2026): cap while a child runs, even when nothing had to be freed


def test_cap_empties_cache_and_freezes_general_memory_then_gives_back():
    mlx, store = everyone(2)                                      # 15 Go de poids + 2 x 4 Go de conversations
    mlx.cache = 3 * GB
    budget = SimpleNamespace(budget=40 * GB)
    m = memory(mlx, store, prompt_memory=budget, margin_bytes=2 * GB)
    assert m.cap_for_gen() is True and m.lowered()
    used = 15 * GB + 2 * U
    assert mlx.cache == 0 and mlx.cache_limit == 2 * GB       # cache vidé, 2 Go laissés au général
    assert mlx.limit == used + 2 * GB + 2 * GB             # ce qu'il tient + marge + cache gardé
    assert budget.budget == mlx.limit and len(store) == 2     # aucune conversation évincée
    m.give_back_after_gen()
    assert (mlx.limit, mlx.cache_limit, budget.budget) == (100 * GB, 8 * GB, 40 * GB) and not m.lowered()


def test_cap_never_raises_a_lower_limit():
    mlx, store = everyone(1)
    mlx.limit = 10 * GB
    m = memory(mlx, store)
    assert m.cap_for_gen() is True and mlx.limit == 10 * GB
    m.give_back_after_gen()
    assert mlx.limit == 10 * GB


def test_after_a_release_cap_keeps_its_limits():
    mlx, store = everyone(3)
    m = memory(mlx, store)
    m.release_for_gen(U)
    limit = mlx.limit
    assert m.cap_for_gen() is True and mlx.limit == limit


def test_engine_busy_cap_touches_nothing():
    mlx, store = everyone(2)

    def busy(fn, timeout):
        raise TimeoutError

    m = memory(mlx, store, on_engine=busy)
    assert m.cap_for_gen() is False and not m.lowered() and mlx.limit == 100 * GB


def test_supervisor_caps_at_launch_then_gives_back_on_stop(factory):
    plafonds, rendus, liberations = [], [], []
    sup = factory(image(), available_memory=lambda: 64 * GB, release=lambda o: liberations.append(o) or 0,
                   give_back=lambda: rendus.append(1), cap=lambda *a: plafonds.append(1) or True, interval_s=0.05)
    assert call(sup)[0] == 200
    assert plafonds == [1] and liberations == [] and rendus == []
    proc = sup._states["image"].gen_child.proc
    deadline = time.monotonic() + 10
    while not rendus and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None and rendus == [1]


def test_a_failed_cap_does_not_prevent_launch(factory):
    def casse(*a):
        raise RuntimeError("engine stopped")

    sup = factory(image(), available_memory=lambda: 64 * GB, cap=casse)
    assert call(sup)[0] == 200


def test_hook_up_also_links_cap():
    mlx, store = everyone(2)
    sup = SimpleNamespace()
    app = SimpleNamespace(
        checkpoints=store, spill_writer=None, spill_bytes=10 * U,
        prompt_memory=SimpleNamespace(runtime=mlx, budget=40 * GB, release_freed=lambda: None),
        scheduler=SimpleNamespace(on_engine=lambda fn, timeout: fn(None), engine=SimpleNamespace()))
    m = general_memory.plug(sup, app)
    assert sup.cap == m.cap_for_gen and m.delay_engine_s == 60.0
    assert sup.cap() is True
    sup.give_back()
    assert mlx.limit == 100 * GB and app.prompt_memory.budget == 40 * GB
