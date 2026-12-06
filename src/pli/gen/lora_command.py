"""``pli lora``: the downloadable LoRA library (list, show, get, pin, unpin, gc, add).

They load no model and do not import MLX. The cache, its cap and the catalogues come from ~/.config/pli/lora.json
(``--reglages FILE`` reads another one); see gen/lora_library.py and docs/usage-expert.md, « LoRA library ».
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

from pli.gen import lora_library as L

GB = L.GB


def _gb(nbytes: float) -> str:
    return f"{nbytes / GB:.2f} GB" if nbytes >= GB / 10 else f"{nbytes / 1024 / 1024:.0f} MB"


def _open(args: argparse.Namespace) -> L.Library:
    r = L.read_settings(getattr(args, "settings", None))
    if not r.directory:
        raise ValueError("no HOME: the LoRA library needs a home directory")
    return L.Library(r)


def _progress() -> Any:
    last = [0.0]

    def f(done: int, total: int) -> None:
        if time.monotonic() - last[0] >= 0.5 or done >= total:
            last[0] = time.monotonic()
            print(f"\r  {_gb(done)} of {_gb(total)} ({100 * done // max(total, 1)} %)", end="", file=sys.stderr, flush=True)
            if done >= total:
                print(file=sys.stderr)
    return f


def cmd_list(args: argparse.Namespace) -> int:
    b = _open(args)
    pinned_list = b.pinned_list()
    lines = []
    for name, e in sorted(b.entries.items()):
        if args.type and e.type != args.type:
            continue
        lines.append({"name": name, "type": e.type, "base": list(e.base), "size": e.size, "state": b.text_state(name),
                       "pinned": name in pinned_list, "license": e.license, "acceptation": e.acceptation,
                       "accepted": b.accepted(name), "origin": "shipped" if e.origin == L.CATALOG_LIVRE else e.origin})
    if args.json:
        print(json.dumps({"directory": b.r.directory, "cache_go": b.r.cache_gb, "lora": lines}, indent=1, ensure_ascii=False))
        return 0
    if not lines:
        print("no LoRA in the catalogue")
        return 0
    print(f"{'NAME':<22} {'TYPE':<6} {'BASE':<12} {'SIZE':>9}  {'STATE':<8} LICENCE")
    for x in lines:
        marque = " pinned" if x["pinned"] else ""
        license = x["license"] + ("" if not x["acceptation"] else " (accepted)" if x["accepted"] else " (to accept)")
        print(f"{x['name']:<22} {x['type']:<6} {','.join(x['base']):<12} {_gb(x['size']):>9}  {x['state'] + marque:<8} {license}")
    total = sum(b.nbytes(n) for n in b.cached_names())
    print(f"\ncache: {_gb(total)} of {b.r.cache_gb:g} GB in {b.r.directory}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    b = _open(args)
    e = b._entry(args.name)
    sources = [f"hf:{s['hf']}@{s.get('revision', 'main')}" if "hf" in s else s["url"] if "url" in s else "magnet (aria2c)"
               for s in e.sources]
    lines = [("name", e.name), ("type", e.type), ("base models", ", ".join(e.base)), ("file", e.file),
              ("size", f"{e.size} bytes ({_gb(e.size)})"), ("sha256", e.sha256), ("sources", "\n    ".join(sources)),
              ("licence", e.license + (f"  {e.license_url}" if e.license_url else "")),
              ("state", b.text_state(args.name) + (" pinned" if args.name in b.pinned_list() else "")),
              ("path", b.path(args.name)), ("default strength", f"{e.force:g}")]
    if e.acceptation:
        lines.append(("licence accepted", "yes" if b.accepted(args.name) else f"no: pli lora get {e.name} --accept-license"))
    if e.second_opinion:
        lines.append(("notice", e.second_opinion))
    if e.defaults:
        lines.append(("defaults", ", ".join(f"{k}={v}" for k, v in e.defaults.items())))
    if e.trigger_words:
        lines.append(("trigger words", ", ".join(e.trigger_words)))
    if e.type == "video":
        lines.append(("video mode", e.mode))
    if e.description:
        lines.append(("about", e.description))
    if e.limits:
        lines.append(("limits", e.limits))
    for key, v in lines:
        print(f"{key + ':':<18} {v}")
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    b = _open(args)
    for name in args.names:
        e = b._entry(name)
        if e.acceptation and not b.accepted(name) and not args.accept_license:
            print(f"{name}: licence {e.license}" + (f" ({e.license_url})" if e.license_url else ""), file=sys.stderr)
            if e.second_opinion:
                print(f"  {e.second_opinion}", file=sys.stderr)
        try:
            already = b.present(name)
            path = b.assurer(name, _progress(), accept=args.accept_license)
            if args.verify and not b.check(name):
                raise L.LibraryError(f"{name}: the cached file does not match its SHA-256: delete {os.path.dirname(path)}", 502)
        except L.LibraryError as exc:
            print(f"pli: {exc.message}", file=sys.stderr)
            return 1
        print(f"{name}: {'already cached' if already else 'downloaded'}, SHA-256 verified" + (" again" if already and args.verify else "")
              + f"\n  {path}")
    return 0


def cmd_pin(args: argparse.Namespace) -> int:
    b = _open(args)
    for name in args.names:
        b.pin(name, args.command_lora == "pin")
        print(f"{name}: {'pinned: never evicted' if args.command_lora == 'pin' else 'unpinned'}")
    return 0


def cmd_gc(args: argparse.Namespace) -> int:
    b = _open(args)
    names, rest = b.gc(args.limit_gb, args.all, args.dry_run)
    for n in names:
        print(f"{'would remove' if args.dry_run else 'removed'}: {n}")
    print(f"cache: {_gb(rest)} left in {b.r.directory}" + (f" ({len(b.pinned_list())} pinned)" if b.pinned_list() else ""))
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    r = L.read_settings(args.settings)
    if not r.directory:
        raise ValueError("no HOME: the LoRA library needs a home directory")
    if args.sha256 or args.size or args.license:
        if not (args.sha256 and args.size and args.license):
            raise ValueError("--sha256, --size and --license go together (or give none, and they are read from the Hugging Face page)")
        info: dict[str, Any] = {"sha256": args.sha256, "size": args.size, "license": args.license, "revision": "", "tags": []}
    else:
        try:
            info = L.info_hf(args.hf, args.file, args.revision or "", r)
        except L.LibraryError as exc:
            print(f"pli: {exc.message}", file=sys.stderr)
            return 1
        if not info["sha256"]:
            raise ValueError(f"{args.file} is not an LFS file on the page: it has no SHA-256 to check against (give --sha256, --size, --license)")
    L.check_age_rule(args.name, info.get("tags", []))
    revision = args.revision or info.get("revision") or ""
    source: dict[str, Any] = {"hf": args.hf}
    if revision:
        source["revision"] = revision
    sources: list[dict[str, Any]] = [source] + ([{"magnet": args.magnet}] if args.magnet else [])
    license = info["license"] or "none declared"
    raw: dict[str, Any] = {"type": args.type, "base": [x for x in args.base.split(",") if x], "file": args.file,
                            "sha256": info["sha256"], "size": info["size"], "sources": sources, "license": license,
                            "acceptation": license.lower() not in L.LICENCES_LIBRES}
    if args.license_url:
        raw["license_url"] = args.license_url
    if args.force is not None:
        raw["force"] = args.force
    if args.trigger:
        raw["trigger_words"] = args.trigger
    if args.description:
        raw["description"] = args.description
    path = L.add_to_user_catalog(r, args.name, raw, args.replace)
    print(f"{args.name}: added to {path} ({_gb(info['size'])}, licence {license}"
          + ("; accept it with pli lora get --accept-license" if raw["acceptation"] else "") + ")")
    print(f"  download: pli lora get {args.name}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """PLI 7: LoRA (or models) on Civitai and Hugging Face; add one with « pli lora add » afterwards."""

    from pli.gen import lora_search
    r = lora_search.search(args.request, source=args.source, type_=args.type_civitai, base=args.base,
                           task=args.task, limit=args.limit, nsfw=args.nsfw)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0 if r["results"] or not r["errors"] else 1
    for x in r["results"]:
        pr = ", ".join(f"{k} {v}" for k, v in (x.get("presets") or {}).items())
        print(f"{x['source']:11} {str(x['name'])[:48]:48} {str(x.get('base') or '-')[:18]:18} "
              f"{str(x.get('downloads') or '-'):>9}  {x['url']}" + (f"  [{pr}]" if pr else ""))
        if x.get("trigger_words"):
            print(f"{'':11} trigger: {', '.join(map(str, x['trigger_words']))[:100]}")
    for source, error in r["errors"].items():
        print(f"pli: {source} unreachable: {error}", file=sys.stderr)
    return 0 if r["results"] or not r["errors"] else 1


def run(args: argparse.Namespace) -> int:
    try:
        return args.function(args)
    except L.LibraryError as exc:
        print(f"pli: {exc.message}", file=sys.stderr)
        return 1


def register(commands: argparse._SubParsersAction) -> None:
    p = commands.add_parser("lora", help="the downloadable LoRA library: list, show, get, pin, unpin, gc, add, search",
                            description="LoRA downloaded on demand into a cache with a cap (least recently used first, "
                                        "pinned ones never evicted). See docs/usage-expert.md, « LoRA library ».")
    p.add_argument("--settings", "--reglages", dest='settings', default=None, metavar="FILE", help="settings file (default ~/.config/pli/lora.json)")
    sous = p.add_subparsers(dest="command_lora", required=True)

    def command(name: str, aide: str, function: Any) -> argparse.ArgumentParser:
        s = sous.add_parser(name, help=aide)
        s.set_defaults(function=function)
        return s

    s = command("list", "the catalogue with the state of each LoRA in the cache", cmd_list)
    s.add_argument("--type", choices=L.TYPES, default=None)
    s.add_argument("--json", action="store_true")
    s = command("show", "everything about one LoRA: sources, licence, trigger words, limits", cmd_show)
    s.add_argument("name")
    s = command("get", "download LoRA now (SHA-256 checked) instead of at the first request", cmd_get)
    s.add_argument("names", nargs="+", metavar="nom")
    s.add_argument("--accept-license", action="store_true",
                   help="you read the licence and accept it (required once for the LoRA that carry one)")
    s.add_argument("--verify", action="store_true", help="also read the cached file again and compare its SHA-256")
    for name, aide in (("pin", "never evict these LoRA"), ("unpin", "let these LoRA be evicted again")):
        s = command(name, aide, cmd_pin)
        s.add_argument("names", nargs="+", metavar="nom")
    s = command("gc", "evict the least recently used LoRA until the cache is under its cap", cmd_gc)
    s.add_argument("--limit-gb", "--limit-go", type=float, default=None, metavar="GB", help="another cap for this run", dest='limit_gb')
    s.add_argument("--all", action="store_true", help="empty the cache (pinned LoRA stay)")
    s.add_argument("--dry-run", action="store_true", help="only say what would be removed")
    s = command("search", "search LoRA (or models) on Civitai and Hugging Face (results under the age rule)", cmd_search)
    s.add_argument("request", help="words to search")
    s.add_argument("--source", choices=("tout", "civitai", "huggingface"), default="tout")
    s.add_argument("--type", dest="type_civitai", default="LORA", help="Civitai type (LORA, Checkpoint...)")
    s.add_argument("--base", default=None, help="base model as Civitai names it (e.g. Flux.1 D, SDXL 1.0)")
    s.add_argument("--task", "--tache", dest='task', default=None, help="models of Hugging Face for a task: texte, code, image, voix, video")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--nsfw", action="store_true", help="also show NSFW results (hidden by default; the age rule always applies)")
    s.add_argument("--json", action="store_true")
    s = command("add", "add a LoRA of Hugging Face to your own catalogue (size, SHA-256 and licence read from its page)",
                 cmd_add)
    s.add_argument("name", help="the name requests will use (lowercase letters, digits, . _ -)")
    s.add_argument("--hf", required=True, metavar="OWNER/REPO")
    s.add_argument("--file", required=True, metavar="PATH", help="the file in the repository")
    s.add_argument("--type", required=True, choices=L.TYPES)
    s.add_argument("--base", required=True, metavar="MODEL[,MODEL]", help="model names of the generation catalogue it fits")
    s.add_argument("--revision", default=None, help="commit, tag or branch (default: the current commit of the page)")
    s.add_argument("--magnet", default=None, help="a backup magnet link (a Pirate Face torrent of the repository)")
    s.add_argument("--sha256", default=None)
    s.add_argument("--size", type=int, default=None, help="bytes")
    s.add_argument("--license", default=None)
    s.add_argument("--licence-url", dest='license_url', default=None)
    s.add_argument("--force", type=float, default=None, help="default strength")
    s.add_argument("--trigger", action="append", default=[], help="a trigger word (repeatable)")
    s.add_argument("--description", default=None)
    s.add_argument("--replace", action="store_true", help="replace an entry of the same name in your catalogue")
    p.set_defaults(func=run)
