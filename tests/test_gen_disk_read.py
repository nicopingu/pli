"""PLI 5.8.1: disk reads of video and image weights, on / off (request field, « lecture_disque » config key, catalogue)."""

from __future__ import annotations

import json
import os
import sys

import pytest

from pli.gen import child_image, child_video
from pli.gen.supervisor import GB, Family, Supervisor, read_disk_read


# ---------------------------------------------------------------- config key

def test_config_key_is_validated():
    assert read_disk_read(None) == {}
    assert read_disk_read({"video": True, "image": False}) == {"video": True, "image": False}
    assert read_disk_read({"image": True}) == {"image": True}
    for mauvais in ([], {"audio": True}, {"video": "oui"}, {"video": 1}, "oui"):
        with pytest.raises(ValueError):
            read_disk_read(mauvais)


# ---------------------------------------------------------------- image

def cat_image(**flux):
    return child_image.validate_catalog({
        "default": "flux3klein",
        "models": {"flux3klein": {"class": "flux3klein", "path": "/x/f", "steps": 4, "memory_gb": 12, **flux},
                    "qwen21": {"class": "qwen21", "path": "/x/q", "steps": 4}}})


def plan(cat, **request):
    return child_image.resolve({"prompt": "a cat", **request}, cat)


def test_image_with_nothing_catalog_decides():
    assert plan(cat_image()).stream is False
    assert plan(cat_image(stream_disk=True)).stream is True
    assert plan(cat_image(stream_disk=False)).stream is False


def test_image_config_overrides_catalog():
    assert plan(cat_image(stream_disk=False), disk_read_config=True).stream is True
    assert plan(cat_image(stream_disk=True), disk_read_config=False).stream is False


def test_image_request_overrides_config():
    cat = cat_image()
    assert plan(cat, disk_read=False, disk_read_config=True).stream is False
    assert plan(cat, disk_read=True, disk_read_config=False).stream is True


def test_image_a_model_that_cannot_read_the_disk():
    cat = cat_image()
    assert plan(cat, model="qwen21", disk_read_config=True).stream is False       # config: ignored
    assert plan(cat, model="qwen21", disk_read=False).stream is False
    with pytest.raises(child_image.RequestError) as e:
        plan(cat, model="qwen21", disk_read=True)                                   # request: refused
    assert e.value.code == 400


def test_image_non_boolean_value_refused():
    with pytest.raises(child_image.RequestError) as e:
        plan(cat_image(), disk_read="oui")
    assert e.value.code == 400


def test_image_mode_is_part_of_loading_key():
    cat = cat_image()
    assert plan(cat).key != plan(cat, disk_read=True).key
    assert plan(cat, disk_read=True).key == plan(cat, disk_read_config=True).key


def test_image_in_memory_that_does_not_fit_is_cleanly_refused():
    cat = cat_image(stream_memory_gb=3)
    m = child_image.SimEngine(cat, "", available_memory=lambda: 6 * GB)
    with pytest.raises(child_image.RequestError) as e:
        m.generate(plan(cat, disk_read=False))                  # 12 GB needed, 6 available
    assert e.value.code == 503 and e.value.type == "memoire"
    png, infos = m.generate(plan(cat, disk_read=True))          # 3 GB needed
    assert png and infos["disk_read"] is True


def test_image_memory_gb_stream_is_validated():
    with pytest.raises(ValueError):
        cat_image(stream_memory_gb=-1)
    assert child_image.need_gb(cat_image(), "flux3klein", True) == child_image.STREAM_MEMORY_GB


# ---------------------------------------------------------------- video

def video_engine(tmp_path, free_gb, **kw):
    return child_video.Engine("", "", str(tmp_path / "s"), simuler=True, available_memory=lambda: int(free_gb * GB), **kw)


def test_video_request_chooses_disk_or_memory(tmp_path):
    m = video_engine(tmp_path, 60)
    try:
        assert m.create({"prompt": "x"}).params["ssd_streaming"] is True                          # catalogue (default true)
        assert m.create({"prompt": "x", "disk_read": False}).params["ssd_streaming"] is False
        assert m.create({"prompt": "x", "disk_read_config": False}).params["ssd_streaming"] is False
        t = m.create({"prompt": "x", "disk_read": True, "disk_read_config": False})
        assert t.params["ssd_streaming"] is True                                                 # request stronger than config
    finally:
        m.stop()


def test_video_in_memory_that_does_not_fit_is_refused(tmp_path):
    m = video_engine(tmp_path, 20)
    try:
        with pytest.raises(child_video.RequestError) as e:
            m.create({"prompt": "x", "disk_read": False})
        assert e.value.code == 503 and e.value.type == "memoire"
        with pytest.raises(child_video.RequestError) as e:
            m.create({"prompt": "x", "disk_read": "non"})
        assert e.value.code == 400
        assert m.create({"prompt": "x", "disk_read": True}).params["ssd_streaming"] is True
    finally:
        m.stop()


# ---------------------------------------------------------------- supervisor: key written into the body, hot reading

def sup_with(tmp_path, key, families=("video", "image"), cat_image_json=None):
    config = tmp_path / "pli-gen.json"
    data = {"families": {}}
    if key is not None:
        data["disk_read"] = key
    config.write_text(json.dumps(data))
    fams = {}
    for name in families:
        argv = [sys.executable, "-c", "pass"]
        if name == "image" and cat_image_json:
            path = tmp_path / "catalogue-image.json"
            path.write_text(json.dumps(cat_image_json))
            argv += ["--catalogue", str(path)]
        fams[name] = Family(name=name, argv=argv, port=1)
    return Supervisor(fams, available_memory=lambda: 64 * GB, swap_bytes=lambda: 0, reserve_bytes=0,
                       disk_read=read_disk_read(key), disk_read_file=str(config)), config


def body(sup, family, path, obj, method="POST"):
    output = sup._apply_disk_read(family, method, path, json.dumps(obj).encode())
    return json.loads(output)


def test_supervisor_writes_config_value_at_creation(tmp_path):
    sup, _ = sup_with(tmp_path, {"video": True, "image": False})
    try:
        assert body(sup, "video", "/v1/videos", {"prompt": "x"})["disk_read_config"] is True
        assert body(sup, "image", "/v1/images/generations", {"prompt": "x"})["disk_read_config"] is False
        # the request's own choice is left alone
        assert body(sup, "video", "/v1/videos", {"prompt": "x", "disk_read": False})["disk_read"] is False
        # only the creation routes, only POST
        assert "disk_read_config" not in body(sup, "video", "/v1/videos/abc", {"prompt": "x"})
        assert "disk_read_config" not in body(sup, "video", "/v1/videos", {"prompt": "x"}, method="GET")
    finally:
        sup.stop()


def test_family_absent_from_key_or_key_absent_body_unchanged(tmp_path):
    sup, _ = sup_with(tmp_path, {"video": True})
    try:
        raw = b'{"prompt": "x"}'
        assert sup._apply_disk_read("image", "POST", "/v1/images/generations", raw) is raw
        # a client cannot set the reserved field itself
        assert "disk_read_config" not in body(sup, "image", "/v1/images/generations",
                                                    {"prompt": "x", "disk_read_config": True})
    finally:
        sup.stop()
    sup, _ = sup_with(tmp_path, None)
    try:
        assert sup._apply_disk_read("video", "POST", "/v1/videos", raw) is raw
    finally:
        sup.stop()


def test_config_changed_applies_without_restart(tmp_path):
    sup, config = sup_with(tmp_path, {"video": True})
    try:
        assert body(sup, "video", "/v1/videos", {"prompt": "x"})["disk_read_config"] is True
        config.write_text(json.dumps({"families": {}, "disk_read": {"video": False}}))
        os.utime(config, (1, 2_000_000_000))
        assert body(sup, "video", "/v1/videos", {"prompt": "x"})["disk_read_config"] is False
        config.write_text(json.dumps({"families": {}}))
        os.utime(config, (1, 2_000_000_001))
        assert "disk_read_config" not in body(sup, "video", "/v1/videos", {"prompt": "x"})
        config.write_text("{ pas du json")                       # invalid file: the last good value is kept
        os.utime(config, (1, 2_000_000_002))
        assert sup.current_disk_read() == {}
        config.write_text(json.dumps({"families": {}, "disk_read": {"video": "oui"}}))
        os.utime(config, (1, 2_000_000_003))
        assert sup.current_disk_read() == {}
    finally:
        sup.stop()


def test_memory_need_follows_chosen_mode(tmp_path):
    cat = {"default": "flux3klein", "models": {"flux3klein": {"class": "flux3klein", "path": "/x", "memory_gb": 12}}}
    sup, _ = sup_with(tmp_path, {"image": True}, cat_image_json=cat)
    try:
        fam = sup.families["image"]
        route = "/v1/images/generations"
        with_ = sup._apply_disk_read("image", "POST", route, b'{"prompt": "x"}')
        assert sup.request_need(fam, "POST", route, with_) == int(child_image.STREAM_MEMORY_GB * GB)
        no_model = json.dumps({"prompt": "x", "disk_read": False}).encode()
        assert sup.request_need(fam, "POST", route, no_model) == 12 * GB
        assert sup.request_need(fam, "POST", route, b'{"prompt": "x"}') == 12 * GB      # no key written: the catalogue
    finally:
        sup.stop()


def test_without_streaming_follows_request_choice(tmp_path):
    sup, _ = sup_with(tmp_path, {"video": True})
    try:
        fam = sup.families["video"]
        assert sup._without_streaming(fam, b'{"lecture_disque": false}') is True
        assert sup._without_streaming(fam, b'{"lecture_disque_config": true}') is False
        assert sup._without_streaming(fam, b'{"lecture_disque": true, "lecture_disque_config": false}') is False
    finally:
        sup.stop()
