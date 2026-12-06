"""Body of POST /v1/images/edits (PLI 5.8.8): the OpenAI multipart form turned into the JSON the image child reads.

OpenAI sends the edit as multipart/form-data: ``image`` (one file, or several ``image`` / ``image[]`` parts), ``mask``
(optional file), ``prompt``, ``model``, ``size``, ``n``, ``response_format``. PLI adds the fields of its generation route:
``seed``, ``steps``, ``guidance``, ``negative_prompt``, ``strength``, ``lora``, ``lecture_disque``. The main process turns the
form into one JSON object before the guard and the supervisor (so the guard, the memory need of the model and the
model shown by /v1/health read the same body as for a generation); the files become base64 strings: ``image`` a list,
``mask`` a string. A JSON body is passed as is (``image`` a base64 string or data URL, or a list of them).

Form values are text: the numeric and boolean fields are converted here, ``lora`` is JSON (a list, as in the JSON route)
or names separated by commas. An unreadable form is a ValueError (400).
"""

from __future__ import annotations

import base64
import json
from email.parser import BytesParser
from email.policy import default as _policy
from typing import Any

ENTIERS = frozenset({"seed", "steps", "n"})
REELS = frozenset({"guidance", "strength"})
BOOLEENS = frozenset({"disk_read"})
IMAGE_FILES = ("image", "image[]", "images", "images[]")


def is_multipart(content_type: str) -> bool:
    return "multipart/form-data" in (content_type or "").lower()


def _value(name: str, text: str) -> Any:
    t = text.strip()
    if name in ENTIERS:
        try:
            return int(t)
        except ValueError:
            raise ValueError(f"{name}: integer expected, got {t[:40]!r}") from None
    if name in REELS:
        try:
            return float(t)
        except ValueError:
            raise ValueError(f"{name}: number expected, got {t[:40]!r}") from None
    if name in BOOLEENS:
        if t.lower() in ("true", "1", "oui", "yes"):
            return True
        if t.lower() in ("false", "0", "non", "no"):
            return False
        raise ValueError(f"{name}: true or false expected, got {t[:40]!r}")
    if name == "lora":
        if t[:1] in ("[", "{"):
            try:
                v = json.loads(t)
            except ValueError:
                raise ValueError("lora: unreadable JSON") from None
            return v if isinstance(v, list) else [v]
        return [x.strip() for x in t.split(",") if x.strip()]
    return text


def multipart_to_json(body: bytes, content_type: str) -> bytes:
    """The multipart form of an edit as a JSON object (UTF-8 bytes). ValueError if the form is unreadable."""

    raw = b"Content-Type: " + content_type.encode("latin-1", "replace") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    try:
        message = BytesParser(policy=_policy).parsebytes(raw)
        parts = list(message.iter_parts()) if message.is_multipart() else []
    except Exception as exc:  # noqa: BLE001 - any parser failure is a bad request
        raise ValueError(f"multipart form unreadable ({type(exc).__name__})") from None
    if not parts:
        raise ValueError("multipart form without parts (boundary missing or wrong)")
    d: dict[str, Any] = {}
    images: list[str] = []
    for part in parts:
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        loaded = part.get_payload(decode=True) or b""
        if name in IMAGE_FILES:
            if loaded:
                images.append(base64.b64encode(loaded).decode("ascii"))
            continue
        if name in ("mask", "mask[]"):
            if loaded:
                if "mask" in d:
                    raise ValueError("mask: one file only")
                d["mask"] = base64.b64encode(loaded).decode("ascii")
            continue
        if part.get_filename() is not None:
            raise ValueError(f"{name}: unexpected file (files: image, mask)")
        d[name] = _value(name, loaded.decode("utf-8", "replace"))
    if images:
        d["image"] = images
    return json.dumps(d, ensure_ascii=False).encode("utf-8")


__all__ = ["is_multipart", "multipart_to_json"]
