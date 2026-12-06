"""PLI 6.2, lot 4: ``pli models add NAME-OR-LINK``: what a novice needs to know before a download, then the download.

Before anything is written: the architecture (``model_type`` of its config.json) and whether a PLI family serves it,
the format (MLX safetensors, GGUF, other: then a conversion is needed), the licence, the size of the files, the room
on the disk of the models folder (PLI_MODELS_DIR, else the Hugging Face cache) with its free margin, and whether the
weights fit the memory this Mac gives the GPU (Metal's recommended working set, minus what is in use now, with 15 %
for the caches). The person then confirms (``--yes`` answers for them). The download uses few connections:
PLI_DOWNLOAD_CONNECTIONS (2 by default: the Freebox of c3po restarts under heavy load).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

GB = 1024**3


def connections(env: dict[str, str] | None = None) -> int:
    try:
        return max(1, min(16, int((os.environ if env is None else env).get("PLI_DOWNLOAD_CONNECTIONS", "2"))))
    except ValueError:
        return 2


def examiner(repo: str, api: Any = None, read_config: Any = None) -> dict[str, Any]:
    """Facts about a Hugging Face repo, from its page (no weight downloaded): size, format, licence, architecture."""

    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.model_info(repo, files_metadata=True)
    files = [(s.rfilename, int(getattr(s, "size", 0) or 0)) for s in (getattr(info, "siblings", None) or [])]
    poids = [(n, t) for n, t in files if n.endswith((".safetensors", ".gguf", ".bin", ".pth", ".pt"))]
    tags = list(getattr(info, "tags", None) or [])
    carte = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    license = (carte.get("license") if isinstance(carte, dict) else getattr(carte, "license", None)) or next(
        (t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    config: dict[str, Any] = {}
    if any(n == "config.json" for n, _ in files):
        try:
            if read_config is not None:
                config = read_config(repo)
            else:
                from huggingface_hub import hf_hub_download
                config = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
        except Exception:  # noqa: BLE001 - a repo without a readable config is reported as such
            config = {}
    if any(n.endswith(".gguf") for n, _ in poids):
        format_ = "gguf"
    elif "mlx" in tags or "quantization" in config or (config.get("quantization_config") or {}).get("quant_method") == "mlx":
        format_ = "mlx"
    elif any(n.endswith(".safetensors") for n, _ in poids):
        format_ = "safetensors"
    else:
        format_ = "autre"
    type_ = config.get("model_type") or (config.get("text_config") or {}).get("model_type")
    return {"repo": repo, "size_bytes": sum(t for _, t in poids), "files": len(files), "format": format_,
            "licence": license, "model_type": type_, "gated": bool(getattr(info, "gated", False)), "tags": tags}


def family_of(model_type: str | None) -> str | None:
    if not model_type:
        return None
    from pli import families
    f = families.families().get(model_type)
    return f.title if f is not None else None


def free_gpu_memory() -> int | None:
    try:
        import mlx.core as mx
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        cap = int(info.get("max_recommended_working_set_size", 0) or 0)
    except Exception:  # noqa: BLE001
        return None
    try:
        from pli.gen.supervisor import system_available_memory
        return min(cap, int(system_available_memory()))
    except Exception:  # noqa: BLE001
        return cap


def verdict(e: dict[str, Any], *, directory: Path, free_gpu: int | None) -> list[tuple[str, bool, str]]:
    """(check, ok, detail) lines; a check that fails does not forbid the download, it tells what to expect."""

    from pli.install import storage
    lines = []
    family = family_of(e["model_type"])
    lines.append(("architecture", family is not None,
                   f"{e['model_type'] or 'unknown'}: " + (f"served by PLI ({family})" if family else
                                                          "no PLI family serves it (a generation model may still be used by its catalogue)")))
    lines.append(("format", e["format"] == "mlx",
                   {"mlx": "MLX, ready", "gguf": "GGUF: PLI serves MLX; llama.cpp reads it, or convert it",
                    "safetensors": "safetensors not converted to MLX: a conversion is needed (mlx_lm.convert), "
                                   "about the download time again on this Mac",
                    "autre": "no weights PLI reads"}[e["format"]]))
    lines.append(("licence", e["licence"] is not None, e["licence"] or "none declared: read the page before using it"))
    place = storage.room_for(directory, e["size_bytes"])
    lines.append(("disk", place, f"{e['size_bytes'] / GB:.1f} GB into {directory}" + ("" if place else
                   " : not enough room with the free margin (pli disques proposes another disk)")))
    if free_gpu is not None:
        fits = e["size_bytes"] * 1.15 <= free_gpu
        lines.append(("memory", fits, f"{e['size_bytes'] / GB:.1f} GB of weights + 15 % for {free_gpu / GB:.1f} GB "
                       "the GPU can take now" + ("" if fits else ": it will not fit beside what runs now")))
    if e["gated"]:
        lines.append(("access", False, "gated: accept its terms on the page and log in (hf auth login) first"))
    return lines


def command(a: argparse.Namespace) -> int:
    from pli import hub
    from pli.install import storage
    try:
        repo = hub.links_to_repos([a.target])[0]
    except ValueError as exc:
        print(f"pli: {exc}", file=sys.stderr)
        return 1
    e = examiner(repo)
    directory = storage.models_dir() or Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache" / "huggingface" / "hub")
    lines = verdict(e, directory=directory, free_gpu=free_gpu_memory())
    if a.json:
        print(json.dumps({"examen": e, "checks": [{"check": c, "ok": ok, "detail": d} for c, ok, d in lines]},
                         ensure_ascii=False, indent=1))
        return 0
    print(f"{repo}: {e['files']} files, {e['size_bytes'] / GB:.1f} GB")
    for c, ok, d in lines:
        print(f"  {'ok ' if ok else '!! '} {c:12} {d}")
    if a.check:
        return 0
    if not a.yes:
        try:
            if input("download it? [y/N] ").strip().lower() not in ("y", "yes", "o", "oui"):
                return 1
        except EOFError:
            return 1
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo, cache_dir=storage.models_dir(), max_workers=connections())
    print(f"downloaded: {path}  (serve it with: pli serve {path})")
    return 0


def register(models_parser: argparse.ArgumentParser) -> None:
    """``pli models add`` under the existing ``pli models`` (which still lists the families without argument)."""

    sous = models_parser.add_subparsers(dest="models_action")
    p = sous.add_parser("add", help="check a model (architecture, format, licence, disk, memory) then download it")
    p.add_argument("target", help="repo id or Hugging Face link")
    p.add_argument("--check", action="store_true", help="only the checks, no download")
    p.add_argument("--yes", "-y", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=command)
