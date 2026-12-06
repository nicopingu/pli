"""PLI 7.8.0: pli recommend (models that fit this Mac, by category) and downloads that adapt their parallel files."""

import re
import threading

from pli.install import adaptive_download as ad
from pli.install import recommend as rc


def plan(ram, use="server", disk=2500.0):
    return rc.plan(rc.Machine("test", ram, disk, 500.0), use, rc.load_catalog())


def by_cat(choices):
    return {c.category: c for c in choices}


def test_catalog_is_well_formed():
    cat = rc.load_catalog()
    ids = [m["id"] for m in cat["models"]]
    assert len(ids) == len(set(ids))
    for m in cat["models"]:
        assert m["category"] in cat["categories"]
        assert m["repos"] and all(re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", r) for r in m["repos"])
        assert m["memory_gb"] > 0


def test_a_64_gb_server_gets_qwen4_whole_and_an_image_model_on_demand():
    choices, notes, budget = plan(64)
    c = by_cat(choices)
    assert budget == 48 and c["text"].model == "qwen4-35b-a3b" and c["text"].variant == "full"
    assert "image" in c and "on demand" in c["image"].why
    assert sum(x.memory_gb for x in choices if x.category != "image") <= budget


def test_a_32_gb_server_gets_the_low_memory_variant_on_a_fast_disk_only():
    c = by_cat(plan(32)[0])
    assert c["text"].model == "qwen4-35b-a3b" and c["text"].variant == "low_memory" and "--ple-on-ssd" in c["text"].args
    choices, notes, _ = plan(32, disk=400.0)
    assert by_cat(choices)["text"].model != "qwen4-35b-a3b"
    assert any("too slow" in n for n in notes)


def test_a_workstation_keeps_half_the_memory_for_the_apps():
    assert plan(64, "workstation")[2] == 32
    assert by_cat(plan(16, "workstation")[0])["text"].memory_gb <= 8


def test_the_router_only_in_front_of_a_slow_text_model():
    cat = rc.load_catalog()
    choices, _, _ = rc.plan(rc.Machine("t", 64, 2500.0, 500.0), "server", cat, categories=("text", "router"))
    assert "router" not in by_cat(choices)                        # Qwen4 is fast: no router
    for m in cat["models"]:
        if m["id"] == "qwen4-35b-a3b":
            m["memory_gb"] = 999.0; m.pop("options", None)
    choices, _, _ = rc.plan(rc.Machine("t", 64, 2500.0, 500.0), "server", cat, categories=("text", "router"))
    assert by_cat(choices)["text"].model == "qwen3.8-27b" and by_cat(choices)["router"].category == "router"


def test_the_controller_climbs_while_the_median_rises_and_steps_back_when_it_falls():
    ctl = ad.Controller(start=8, window=3)
    levels = []
    for _ in range(60):
        level = ctl.level
        levels.append(ctl.feed(min(level, 24) * 10 - max(0, level - 24) * 5))
    assert max(levels) > 24 and levels[-1] in (24, 27) and min(levels) == 8


def test_the_controller_lowers_when_the_network_slows():
    ctl, cap = ad.Controller(start=8, window=3), [240.0]
    for i in range(90):
        if i == 45:
            cap[0] = 60.0
        ctl.feed(min(ctl.level * 10.0, cap[0]))
    assert ctl.level < 40


def test_run_never_exceeds_a_fixed_number_of_files_at_once():
    lock, active, peak = threading.Lock(), [0], [0]

    def task():
        with lock:
            active[0] += 1; peak[0] = max(peak[0], active[0])
        threading.Event().wait(0.02)
        with lock:
            active[0] -= 1

    ad.run([task] * 20, lambda: 0, workers=3, interval=0.01)
    assert peak[0] <= 3
