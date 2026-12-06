"""Body of POST /v1/images/edits (PLI 5.8.8): OpenAI multipart form -> JSON, guard and memory need of an edit."""

from __future__ import annotations

import base64
import json
import uuid

import pytest

from pli.gen import child_image, guard, edit_body
from tests.test_gen_http import make_app, config, request, server  # noqa: F401  (config : fixture)

PNG = child_image.png_uni(16, 16, (1, 2, 3))


def form(champs: dict[str, str], files: list[tuple[str, str, bytes]]) -> tuple[bytes, str]:
    limit = uuid.uuid4().hex
    chunks = []
    for name, value in champs.items():
        chunks.append(f'--{limit}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, file, nbytes in files:
        chunks.append(f'--{limit}\r\nContent-Disposition: form-data; name="{name}"; filename="{file}"\r\n'
                        f'Content-Type: image/png\r\n\r\n'.encode() + nbytes + b"\r\n")
    chunks.append(f"--{limit}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={limit}"


def test_openai_form_to_json():
    body, type_ = form({"prompt": "la même scène, de nuit", "model": "qwen21", "size": "1024x1024", "seed": "42",
                               "steps": "20", "guidance": "4.5", "strength": "0.7", "n": "1", "disk_read": "false",
                               "lora": '[{"nom": "a", "force": 0.5}]'},
                              [("image", "a.png", PNG), ("image[]", "b.png", PNG), ("mask", "m.png", PNG)])
    d = json.loads(edit_body.multipart_to_json(body, type_))
    assert d["prompt"] == "la même scène, de nuit" and d["model"] == "qwen21" and d["size"] == "1024x1024"
    assert (d["seed"], d["steps"], d["guidance"], d["strength"], d["n"], d["disk_read"]) == (42, 20, 4.5, 0.7, 1, False)
    assert d["lora"] == [{"nom": "a", "force": 0.5}]
    assert [base64.b64decode(x) for x in d["image"]] == [PNG, PNG] and base64.b64decode(d["mask"]) == PNG
    body, type_ = form({"prompt": "x", "lora": "a, b"}, [("image", "a.png", PNG)])
    assert json.loads(edit_body.multipart_to_json(body, type_))["lora"] == ["a", "b"]


@pytest.mark.parametrize("champs,files", [
    ({"seed": "quarante"}, []), ({"guidance": "beaucoup"}, []), ({"disk_read": "peut-être"}, []),
    ({"lora": "[pas du json"}, []), ({}, [("prompt", "p.txt", b"x")]), ({}, [("mask", "a.png", PNG), ("mask", "b.png", PNG)]),
])
def test_form_unreadable(champs, files):
    body, type_ = form({"prompt": "x", **champs}, [("image", "a.png", PNG), *files])
    with pytest.raises(ValueError):
        edit_body.multipart_to_json(body, type_)
    with pytest.raises(ValueError):
        edit_body.multipart_to_json(b"rien", "multipart/form-data")       # without boundary


def test_http_edit_multipart_guard_and_relay(monkeypatch, config):  # noqa: F811
    monkeypatch.setenv("PLI_GEN", "1")
    with server(make_app()) as port:
        body, type_ = form({"prompt": "teen girl on a beach"}, [("image", "a.png", PNG)])
        code, _, rep = request(port, "/v1/images/edits", body, {"Content-Type": type_})
        assert code == 400 and json.loads(rep)["error"]["type"] == "garde"          # the guard reads the edit prompt
        body, type_ = form({"prompt": "la même scène, de nuit"}, [("image", "a.png", PNG)])
        assert request(port, "/v1/images/edits", body, {"Content-Type": type_})[0] == 200
        body, type_ = form({"prompt": "x", "seed": "?"}, [("image", "a.png", PNG)])
        code, _, rep = request(port, "/v1/images/edits", body, {"Content-Type": type_})
        assert code == 400 and "seed" in json.loads(rep)["error"]["message"]


def test_edit_guard_json_ignores_images():
    body = json.dumps({"prompt": "un chat", "image": [base64.b64encode(b"teen " * 10).decode()],
                        "mask": "data:image/png;base64,AAAA"}).encode()
    assert not guard.Guard().check("image", body, "application/json").refuse
    assert guard.Guard().check("image", json.dumps({"prompt": "enfant de 8 ans", "image": "AAAA"}).encode()).refuse


def test_memory_need_of_an_edit(tmp_path):
    from tests.test_gen_disk_read import sup_with
    cat = {"default": "flux3klein", "models": {
        "flux3klein": {"class": "flux3klein", "path": "/x", "memory_gb": 12, "stream_disk": True},
        "qwen21": {"class": "qwen21", "path": "/x", "memory_gb": 23, "edit_memory_gb": 27}}}
    sup, _ = sup_with(tmp_path, {}, cat_image_json=cat)
    try:
        fam = sup.families["image"]
        gb = 1024**3
        assert sup.request_need(fam, "POST", "/v1/images/generations", b'{"prompt": "x"}') == 4 * gb      # disk reads
        assert sup.request_need(fam, "POST", "/v1/images/edits", b'{"prompt": "x"}') == 12 * gb          # never
        assert sup.request_need(fam, "POST", "/v1/images/edits", b'{"prompt": "x", "model": "qwen21"}') == 27 * gb
        assert sup.request_need(fam, "POST", "/v1/images/generations", b'{"prompt": "x", "model": "qwen21"}') == 23 * gb
    finally:
        sup.stop()
