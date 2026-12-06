"""PLI 7.6.6: a copied cache owns the caches of an mlx_lm CacheList (Olala: a checkpoint shared them with the stream)."""

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from pli.engine.lane_engine import LaneEngine


def test_cache_list_entries_are_copied():
    kv, sc = KVCache(), ArraysCache(2)
    kv.update_and_fetch(mx.ones((1, 1, 3, 4)), mx.ones((1, 1, 3, 4)))
    sc[0] = mx.zeros((1, 4))
    original = [CacheList(kv, sc), ArraysCache(1)]
    copy = LaneEngine.copy_single_cache(original)
    assert copy[0].caches[0] is not kv and copy[0].caches[1] is not sc
    copy[0].caches[1][0] = mx.ones((1, 4))
    copy[0].caches[0].update_and_fetch(mx.ones((1, 1, 1, 4)), mx.ones((1, 1, 1, 4)))
    assert float(sc[0].sum()) == 0.0 and kv.offset == 3
