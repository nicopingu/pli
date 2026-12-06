"""PLI 7: search of LoRA and models (Civitai public API, Hugging Face), for the library and the expert view.

Civitai: ``GET https://civitai.com/api/v1/models`` with the documented parameters only (developer.civitai.com, Public
REST API: ``query``, ``types``, ``sort``, ``limit``, ``nsfw``, ``page``); the base model is not a documented filter, so
it is checked on each version's ``baseModel``. A key (``CIVITAI_API_KEY``) is sent as ``Authorization: Bearer`` when
set: some creators require it to download. Hugging Face: ``HfApi.list_models`` (search, filter, pipeline_tag, sort).

Every result goes through the library's age rule (gen/lora_bibliotheque.verifier_regle_age): a result whose name,
description or tags evoke a minor or an age change is dropped, never shown. Presets (strength, steps, guidance) are
read from what the page states (Civitai trained words, a « strength 0.8 » or « weight 0.8 » in the description); they
are proposals marked with their source, never applied without the person.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Callable

CIVITAI = "https://civitai.com/api/v1/models"
TYPES_CIVITAI = ("Checkpoint", "TextualInversion", "Hypernetwork", "AestheticGradient", "LORA", "Controlnet", "Poses")
HF_TASKS = {"texte": "text-generation", "code": "text-generation", "image": "text-to-image",
             "voix": "text-to-speech", "video": "text-to-video", "transcription": "automatic-speech-recognition"}
RE_FORCE = re.compile(r"\b(?:strength|weight|force)\s*(?:of|:|=|at)?\s*(0(?:[.,]\d+)?|1(?:[.,]0+)?)\b", re.I)
RE_PAS = re.compile(r"\b(\d{1,3})\s*(?:steps|pas)\b", re.I)
RE_GUIDANCE = re.compile(r"\b(?:cfg|guidance)\s*(?:scale)?\s*(?:of|:|=)?\s*(\d{1,2}(?:[.,]\d+)?)\b", re.I)


def _text(html: Any) -> str:
    return re.sub(r"<[^>]+>", " ", str(html or ""))


def presets(description: str) -> dict[str, Any]:
    """Strength, steps and guidance a page states in words, as proposals (None when the page says nothing)."""

    t = _text(description)
    out: dict[str, Any] = {}
    if (m := RE_FORCE.search(t)):
        out["force"] = float(m.group(1).replace(",", "."))
    if (m := RE_PAS.search(t)):
        out["pas"] = int(m.group(1))
    if (m := RE_GUIDANCE.search(t)):
        out["guidage"] = float(m.group(1).replace(",", "."))
    return out


def _age_ok(name: str, *texts: Any) -> bool:
    from pli.gen.lora_library import check_age_rule
    try:
        check_age_rule(name, *texts)
        return True
    except ValueError:
        return False


def _get_json(url: str, en_tetes: dict[str, str], delay_s: float) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "pli", **en_tetes})
    with urllib.request.urlopen(req, timeout=delay_s) as r:  # https Civitai or Hugging Face API URL; nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        return json.loads(r.read())


def civitai(request: str, *, type_: str = "LORA", base: str | None = None, nsfw: bool | None = False, limit: int = 20,
            get: Callable[[str, dict[str, str], float], Any] = _get_json, delay_s: float = 20.0) -> list[dict[str, Any]]:
    if type_ not in TYPES_CIVITAI:
        raise ValueError(f"type {type_!r}: one of {', '.join(TYPES_CIVITAI)}")
    params: dict[str, Any] = {"query": request, "types": type_, "sort": "Most Downloaded", "limit": max(1, min(100, limit))}
    if nsfw is not None:
        params["nsfw"] = "true" if nsfw else "false"
    key = os.environ.get("CIVITAI_API_KEY", "").strip()
    data = get(f"{CIVITAI}?{urllib.parse.urlencode(params)}", {"Authorization": f"Bearer {key}"} if key else {},
                      delay_s)
    out = []
    for it in (data or {}).get("items") or []:
        versions = it.get("modelVersions") or []
        if base:
            versions = [v for v in versions if base.lower() in str(v.get("baseModel") or "").lower()]
            if not versions:
                continue
        v = versions[0] if versions else {}
        name = str(it.get("name") or "")
        if nsfw is False and it.get("nsfw"):                     # PLI 7.0.1: NSFW hidden unless asked (expert view)
            continue
        if not _age_ok(name, name, _text(it.get("description")), it.get("tags") or [], v.get("trainedWords") or []):
            continue
        file = next((f for f in v.get("files") or [] if f.get("primary")), (v.get("files") or [None])[0]) or {}
        out.append({"source": "civitai", "id": it.get("id"), "version": v.get("id"), "name": name, "type": it.get("type"),
                    "base": v.get("baseModel"), "nsfw": bool(it.get("nsfw")),
                    "url": f"https://civitai.com/models/{it.get('id')}",
                    "download": v.get("downloadUrl"), "size_bytes": int(float(file.get("sizeKB") or file.get("sizeKb") or 0) * 1024),
                    "trigger_words": v.get("trainedWords") or [],
                    "downloads": (it.get("stats") or {}).get("downloadCount"),
                    "presets": presets(it.get("description") or ""), "presets_source": "description de la page"})
    return out


NSFW_HF = ("not-for-all-audiences", "nsfw")                  # Hugging Face tags of adult repositories


def huggingface(request: str, *, task: str | None = None, filter_: str | None = None, limit: int = 20,
                api: Any = None, nsfw: bool = False) -> list[dict[str, Any]]:
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    kw: dict[str, Any] = {"search": request or None, "sort": "downloads", "limit": max(1, min(100, limit))}
    if task:
        kw["pipeline_tag"] = HF_TASKS.get(task, task)
    if filter_:
        kw["filter"] = filter_
    out = []
    for m in api.list_models(**kw):
        name = str(getattr(m, "id", "") or getattr(m, "modelId", ""))
        tags = list(getattr(m, "tags", None) or [])
        if not name or not _age_ok(name, name, tags):
            continue
        if not nsfw and any(t in NSFW_HF for t in tags):
            continue
        out.append({"source": "huggingface", "id": name, "name": name, "type": getattr(m, "pipeline_tag", None),
                    "base": next((t.split(":", 1)[1] for t in tags if t.startswith("base_model:") and t.count(":") == 1), None),
                    "url": f"https://huggingface.co/{name}", "downloads": getattr(m, "downloads", None),
                    "mlx": "mlx" in tags, "gguf": "gguf" in tags, "lora": "lora" in tags})
    return out


def search(request: str, *, source: str = "tout", type_: str = "LORA", base: str | None = None,
             task: str | None = None, limit: int = 20, nsfw: bool = False) -> dict[str, Any]:
    """Both sources (an unreachable one is reported, the other still answers). PLI 7.0.1 (Nicolas 26/11/2026): NSFW
    results are hidden by default and shown with ``nsfw`` (the expert view's switch, « pli lora search --nsfw »); the age
    rule applies to every result either way: nothing that evokes a minor is ever shown."""

    out: dict[str, Any] = {"results": [], "errors": {}}
    if source in ("tout", "civitai") and (task in (None, "image", "video")):
        try:
            out["results"] += civitai(request, type_=type_, base=base, limit=limit, nsfw=None if nsfw else False)
        except Exception as exc:  # noqa: BLE001 - one source down does not hide the other
            out["errors"]["civitai"] = f"{type(exc).__name__}: {exc}"
    if source in ("tout", "huggingface", "hf"):
        try:
            out["results"] += huggingface(request, task=task, filter_="lora" if type_ == "LORA" and task is None else None,
                                            limit=limit, nsfw=nsfw)
        except Exception as exc:  # noqa: BLE001
            out["errors"]["huggingface"] = f"{type(exc).__name__}: {exc}"
    return out
