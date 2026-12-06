"""Resolve local model directories or Hugging Face snapshots, downloading missing weights when requested."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
MOVED_ORG = "Vontra"           # the Hugging Face org TensorFold moved its models out of on 2 Oct 2026


def is_repo_id(name: str) -> bool:
    """``owner/name`` that is not an existing local path."""

    return bool(_REPO_ID.match(str(name))) and not Path(str(name)).expanduser().exists()


# PLI (24/11/2026), taken from Rapid-MLX 1.0.2: a pasted Hugging Face page link names its model.
_LINK = re.compile(r"^https?://(?:www\.)?(?:huggingface\.co|hf\.co|hf-mirror\.com)/(?P<path>[^?#]*)(?:[?#].*)?$")
_NOT_MODELS = ("datasets", "spaces", "collections", "docs", "models", "papers", "organizations", "settings", "api")


def repo_from_link(text: str) -> str | None:
    """``owner/name`` for a Hugging Face model link, None for anything that is not a Hugging Face link.

    Read: ``https://huggingface.co/owner/name`` (also hf.co and hf-mirror.com, http or https, with or without www),
    with ``/tree/main``, ``/blob/main/FILE`` or ``/resolve/main/FILE`` for a file at the top of the repository, and
    with a query or an anchor (``#NVIDIA``), which are dropped. Refused with the reason (ValueError): a dataset, a
    Space or another page that is not a model, another revision than main (PLI downloads main), and a subfolder of
    the repository (PLI loads a model from the top of its repository, not from ``q8/`` or ``bf16/``).
    """

    found = _LINK.match(str(text).strip())
    if found is None:
        return None
    parts = [part for part in found.group("path").split("/") if part]
    if len(parts) < 2 or parts[0] in _NOT_MODELS:
        raise ValueError(f"{text} is not a Hugging Face model page (owner/name)")
    repo = f"{parts[0]}/{parts[1]}"
    if not _REPO_ID.match(repo):
        raise ValueError(f"{text}: {repo} is not a Hugging Face repo id (owner/name)")
    rest = parts[2:]
    if not rest:
        return repo
    kind, revision, inside = rest[0], (rest[1] if len(rest) > 1 else "main"), rest[2:]
    if kind not in ("tree", "blob", "resolve") or revision != "main":
        raise ValueError(f"{text}: PLI reads a model page or its main branch, not {'/'.join(rest)}")
    if kind == "tree" and inside:
        raise ValueError(f"{text}: {repo} keeps this model in the subfolder {'/'.join(inside)}, and PLI loads a "
                         f"model from the top of its repository only; download it with huggingface-cli and give "
                         f"PLI the folder")
    if kind in ("blob", "resolve") and len(inside) > 1:
        raise ValueError(f"{text}: this file is in the subfolder {'/'.join(inside[:-1])} of {repo}, and PLI loads a "
                         f"model from the top of its repository only")
    return repo


def links_to_repos(argv: list[str]) -> list[str]:
    """``argv`` with every Hugging Face model link replaced by its ``owner/name``, each one said on stderr."""

    import sys

    out = []
    for arg in argv:
        repo = repo_from_link(arg)
        if repo is not None:
            print(f"[pli] Hugging Face link read as {repo}", file=sys.stderr)
        out.append(arg if repo is None else repo)
    return out


def cache_names(repo_id: str) -> list[str]:
    """Where ``repo_id`` can be cached: under its own org, then under the org it moved out of."""

    if not repo_id.startswith("TensorFold/"):
        return [repo_id]
    return [repo_id, f"{MOVED_ORG}/{repo_id.split('/', 1)[1]}"]


def cached(repo_id: str, *, cache_dir: Any = None) -> Path | None:
    """Use the cached snapshot, falling back to the newest config-bearing snapshot when refs/main is absent.

    A ``TensorFold/<name>`` id also reads an older ``models--Vontra--<name>`` cache: the org moved, the old
    names redirect on Hugging Face, and caches downloaded before the move kept their old folder names.
    """

    from huggingface_hub import snapshot_download

    if cache_dir is None:
        from pli.install.storage import models_dir
        clean = models_dir()                      # PLI 7: the models folder chosen by the person, read first
        if clean is not None:
            hit = cached(repo_id, cache_dir=clean)
            if hit is not None:
                return hit
        from huggingface_hub import constants

        cache_dir = constants.HF_HUB_CACHE
    for name in cache_names(repo_id):
        try:
            return Path(snapshot_download(name, local_files_only=True, cache_dir=cache_dir))
        except Exception:  # noqa: BLE001 - not cached, or cached without a ref: look at the snapshots themselves
            pass
        snapshots = Path(cache_dir) / f"models--{name.replace('/', '--')}" / "snapshots"
        found = [s for s in snapshots.glob("*") if (s / "config.json").is_file()] if snapshots.is_dir() else []
        if found:
            return max(found, key=lambda s: s.stat().st_mtime)
    return None


def pull(repo_id: str, *, cache_dir: Any = None) -> Path:
    """Download (or finish downloading) a repo into the cache; returns its snapshot directory."""

    from huggingface_hub import snapshot_download

    if cache_dir is None:
        from pli.install.storage import models_dir
        cache_dir = models_dir()                  # PLI 7: PLI_MODELS_DIR when set, else the Hugging Face cache
    print(f"[pli] downloading {repo_id} from Hugging Face" + (f" into {cache_dir}" if cache_dir else ""), flush=True)
    return Path(snapshot_download(repo_id, cache_dir=cache_dir))


def _cached_weights_complete(snapshot: Path, *, required_files: tuple[str, ...] = ()) -> bool:
    """Require complete weights before serving because Hugging Face also returns partial local snapshots."""

    if not all((snapshot / name).is_file() for name in required_files):
        return False

    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text())["weight_map"]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        try:
            files = set(weight_map.values())
        except TypeError:
            return False
        return all(isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts
                   and (snapshot / name).is_file() for name in files)

    shards = list(snapshot.glob("model-*-of-*.safetensors"))
    if shards:
        matches = [re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", path.name) for path in shards]
        if not all(matches):
            return False
        totals = {int(match.group(2)) for match in matches}
        if len(totals) != 1:
            return False
        total = totals.pop()
        return len(shards) == total and {int(match.group(1)) for match in matches} == set(range(1, total + 1))

    return (snapshot / "model.safetensors").is_file()


def resolve(name: str, *, download: bool = True, cache_dir: Any = None,
            required_files: tuple[str, ...] = ()) -> Path:
    """A model directory for ``name``: the directory itself, or a repo id's snapshot (downloaded if needed)."""

    path = Path(str(name)).expanduser()
    if path.is_dir():
        return path
    if not is_repo_id(str(name)):
        raise FileNotFoundError(f"{name} is neither a directory nor a Hugging Face repo id (owner/name)")
    found = cached(str(name), cache_dir=cache_dir)
    if found is not None and (found / "config.json").is_file() and (
        not download or _cached_weights_complete(found, required_files=required_files)
    ):
        return found
    if not download:
        raise FileNotFoundError(f"{name} is not in the Hugging Face cache; run: pli pull {name}")
    downloaded = pull(str(name), cache_dir=cache_dir)
    if required_files and not _cached_weights_complete(downloaded, required_files=required_files):
        raise FileNotFoundError(f"{name} is missing required files: {', '.join(required_files)}")
    return downloaded


def size_of(directory: Path) -> int:
    """Bytes of the files under ``directory`` (following the cache's symlinks)."""

    return sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file())
