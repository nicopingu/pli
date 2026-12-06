"""PLI 6: who asked for a media, kept in the .json next to each image and video (gen/media_origin.py)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path

from pli.gen import child_image, media_origin
from pli.server import priority
from tests.test_gen_video import make_app, wait_status, config, env, server  # noqa: F401 - fixtures


class Headers(dict):
    def get(self, k, d=None):
        for key, v in self.items():
            if key.lower() == k.lower():
                return v
        return d


def test_describe_source_label_and_level():
    d = media_origin.describe(Headers({"X-PLI-Source": "banc-gen5", "X-PLI-Priorite": "3"}))
    assert d == {"source": "banc-gen5", "label": "banc-gen5", "level": 3}
    d = media_origin.describe(Headers({"X-Shyrka": "1"}))
    assert d["source"] is None and d["label"] == "Shyrka" and d["level"] == 1
    d = media_origin.describe(Headers({"User-Agent": "x"}), {"priority": 1})
    assert d["level"] == 1                                   # the body's priority wins
    assert media_origin.describe(Headers({}))["level"] == priority.DEFAULT


def test_header_round_trip_with_accents():
    d = {"source": "Hermes · téléphone", "label": "Hermes · téléphone", "level": 2}
    value = media_origin.header(d)
    value.encode("latin-1")                                  # passes as an HTTP header
    assert media_origin.read(Headers({media_origin.HEADER: value})) == d
    assert child_image._origin(Headers({media_origin.HEADER: value})) == d     # the copy of the image child


def test_read_refuses_wrong_values():
    for raw in ("", "pas-du-json", "%5B1%5D", "x" * 3000):
        assert media_origin.read(Headers({media_origin.HEADER: raw})) is None
        assert child_image._origin(Headers({media_origin.HEADER: raw})) is None
    d = media_origin.read(Headers({media_origin.HEADER: media_origin.header({"source": 5, "level": 9})}))
    assert d == {"source": None, "label": "", "level": None}


def test_image_kept_with_its_origin(tmp_path):
    origin = {"source": "hermes", "label": "hermes", "level": 2}
    path = child_image.keep_output(str(tmp_path), b"\x89PNG", {"model": "krea", "seed": 1, "image": "b64"}, {"x": 1},
                                      origin=origin)
    meta = json.loads(Path(path[:-4] + ".json").read_text())
    assert meta["origin"] == origin and "image" not in meta["request"]
    path = child_image.keep_output(str(tmp_path), b"\x89PNG", {"model": "krea", "seed": 1}, {})
    assert json.loads(Path(path[:-4] + ".json").read_text())["origin"] is None


def test_video_end_to_end_origin_set_by_parent(config, env):
    with server(make_app()) as port:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        fake = media_origin.header({"source": "usurpe", "label": "usurpe", "level": 1})
        c.request("POST", "/v1/videos", body=json.dumps({"prompt": "a hummingbird"}).encode(),
                  headers={"Content-Type": "application/json", "X-PLI-Source": "banc-video", "X-PLI-Priorite": "3",
                           media_origin.HEADER: fake})
        cree = json.loads(c.getresponse().read())
        c.close()
        wait_status(port, cree["id"], {"completed"})
        meta = json.loads((env / "sorties" / (cree["id"] + ".json")).read_text())
        assert meta["origin"] == {"source": "banc-video", "label": "banc-video", "level": 3}
