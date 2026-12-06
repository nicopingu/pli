"""PLI 7.2 (R4): one rule for keeping a model in memory (garde = toujours | selon_memoire | a_la_demande, étages)."""

import math

import pytest

from pli.gen import config
from pli.gen.supervisor import KEEP_RULES, Family, Supervisor, unload_delay


def fam(**kw):
    return Family(name="image", argv=["x"], port=1, **kw)


def test_unload_delay_per_rule():
    assert math.isinf(unload_delay(fam(keep_rule="toujours", unload_delay_s=300)))
    assert unload_delay(fam(keep_rule="a_la_demande", unload_delay_s=300)) == 0.0
    assert unload_delay(fam(keep_rule="selon_memoire", unload_delay_s=300)) == 300.0
    assert unload_delay(fam()) == 300.0                       # default: the rules as before
    assert KEEP_RULES == ("toujours", "selon_memoire", "a_la_demande")


def test_config_reads_guard_and_stages():
    d = {"families": {"image": {"argv": ["x"], "port": 1, "garde": "toujours", "stages": 3},
                      "audio": {"argv": ["x"], "port": 2}}}
    f = config.families_from(d)
    assert f["image"].keep_rule == "toujours" and f["image"].stages == 3
    assert f["audio"].keep_rule == "selon_memoire" and f["audio"].stages is None


@pytest.mark.parametrize("key,value", [("garde", "jamais"), ("etages", 0), ("etages", "2"), ("etages", True)])
def test_config_refuses_unknown_rule(key, value):
    with pytest.raises(ValueError):
        config.families_from({"families": {"image": {"argv": ["x"], "port": 1, key: value}}})


def test_general_model_never_set_aside_under_pressure():
    appels = []
    sup = Supervisor({"image": fam()}, available_memory=lambda: 64 * 2**30, swap_bytes=lambda: 0,
                      reserve_bytes=0, pressure=True, set_aside=lambda n: appels.append(n) or n)
    sup.general_loaded = lambda: True
    try:
        assert sup.keep_general == "toujours"
        assert sup._aside_pressure(sup.families["image"], 4 * 2**30) is False
        assert appels == []
    finally:
        sup.stop()
