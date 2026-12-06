"""Load local or Hugging Face models and serve them through their family kernels at an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from pli import __version__
from pli import cli_args
from pli.server import stacks, thinking_notes
from pli.server.memory_budget import MEMORY_FRACTION
from pli.serve_options import check as _check_serve_options
from pli.serve_options import vision_options as _vision_options
from pli.install.commands import COMMANDS as _INSTALL_COMMANDS
from pli.config.commands import NAMES as _CONFIG_COMMANDS

COMMANDS = ("serve", "pull", "models", "info", "update", "service", "tui", "plan", "lora", "web", "web-password", *_INSTALL_COMMANDS,
            *_CONFIG_COMMANDS)


def build_parser() -> argparse.ArgumentParser:
    """The ``pli`` parser with this module's subcommand handlers."""

    return cli_args.build_parser({"serve": cmd_serve, "pull": cmd_pull, "models": cmd_models,
                                  "update": cmd_update, "info": cmd_info, "plan": cmd_plan, "web": cmd_web,
                                  "web-password": cmd_web_password})


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:                                  # `pli` alone: the page when a server answers here, else a short help
        try:                                      # PLI 6.2 (lot 3): the novice's one command after install.sh
            from pli.install import commands as _install
            port = _install._port(_install.read_conf())
            if _install._health(port):
                url = f"http://127.0.0.1:{port}/ui"
                print(f"PLI answers on port {port}: {url}")
                if sys.platform == "darwin" and sys.stdout.isatty():
                    subprocess.run(["/usr/bin/open", url], check=False)
                return 0
        except Exception:  # noqa: BLE001 - no setup yet: the help says what to do
            pass
        print(cli_args.SHORT_HELP)
        return 0
    if argv[0] == "bench":                        # every option goes to the bench, --help included
        from pli.install.commands import bench

        return bench(argv[1:])
    from pli import style as _style

    _style.mode()                                 # PLI 6: PLI_CLI_STYLE read, then out of the environment (never in a key)
    # PLI (24/11/2026): a pasted Hugging Face link is its owner/name (serve, pull, info, plan, --drafter...)
    from pli import hub as _hub

    try:
        argv = _hub.links_to_repos(argv)
    except ValueError as exc:
        print(f"pli: {exc}", file=sys.stderr)
        return 1
    # ``pli MODEL ...`` is ``pli serve MODEL ...``
    if argv and not argv[0].startswith("-") and argv[0] not in COMMANDS:
        from pli import hub

        if Path(argv[0]).expanduser().is_dir() or hub.is_repo_id(argv[0]):
            argv = ["serve", *argv]
    parser = build_parser()
    prepared = None
    serve_argv: list[str] | None = None
    if argv and argv[0] == "serve":
        from pli import webui

        from pli.webui import restart as _restart

        if _restart.LAUNCH_ENV is None:
            _restart.LAUNCH_ENV = dict(os.environ)    # PLI 6: before pli.toml enters the environment (a reload starts from it)
        argv = webui.default_config(argv)              # PLI 6: --web alone loads ~/.config/pli/pli.toml if it exists
        argv = webui.prepare_launch(argv)          # PLI 6, --web only: admin password asked at the terminal, API key generated
        # PLI (15/11/2026): pli.toml, --famille.reglage and the names drawn from the keys become the usual PLI_*
        # variables and options here, before the profile and before any kernel import (docs/reglages.md). Without
        # them, argv and the environment are left as they are.
        from pli.config import settings

        try:
            prepared = settings.preparer(argv)
        except (FileNotFoundError, ValueError) as exc:
            print(f"pli: {exc}", file=sys.stderr)
            return 1
        argv = prepared.argv
        from pli import webui

        line_dests = webui.dests_of_line(parser, argv) if "--web" in argv else set()
        serve_argv = list(argv)                   # PLI 5.8: what --supervise gives the child process
        if prepared.defaults:
            serve_parser(parser).set_defaults(**prepared.defaults)
    args = parser.parse_args(argv)
    args.serve_argv = serve_argv                  # None unless the command line is "pli serve ..." (parent.run checks)
    if prepared is not None:
        args.settings_file = prepared.file           # PLI 6: the file the web page reads and writes
        args.line_dests = line_dests
    try:
        if prepared is not None:
            prepared.announce()
        _profile(args)
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError) as exc:
        print(f"pli: {exc}", file=sys.stderr)
        return 1


def serve_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The ``serve`` subcommand's parser."""

    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return commands.choices["serve"]


def _profile(args: argparse.Namespace) -> None:
    """``--profile`` (or PLI_PROFILE): PLI_* settings set before any kernel import."""

    name = getattr(args, "profile", None) or os.environ.get("PLI_PROFILE", "")
    if not name or not getattr(args, "model", None):
        return
    from pli.additions import profiles

    try:
        folder = _config_dir(args.model)
    except FileNotFoundError:
        folder = None
    read = profiles.apply(name, profiles.model_type_of(folder))
    print(f"[pli] profile {name}: {', '.join(read) or 'no file'}", flush=True)


def _config_dir(model: str) -> Path:
    """Resolve config.json without downloading weights so family compatibility checks run first."""

    from pli import hub

    path = Path(model).expanduser()
    if path.is_dir():
        return path
    if not hub.is_repo_id(model):
        raise FileNotFoundError(f"{model} is neither a directory nor a Hugging Face repo id (owner/name)")
    found = hub.cached(model)
    if found is not None and (found / "config.json").is_file():
        return found
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(model, "config.json")).parent


def cmd_web(args: argparse.Namespace) -> int:
    """``pli web``: the settings page alone, no model loaded (PLI 6, docs/web-ui.md)."""

    from pli.webui import launcher

    return launcher.run(args)


def cmd_web_password(args: argparse.Namespace) -> int:
    """``pli web-password``: sets the web page's admin password in the settings file, asked at the terminal (PLI 6)."""

    from pli.webui import launcher

    return launcher.password(args)


def cmd_pull(args: argparse.Namespace) -> int:
    from pli import families, hub

    for repo in args.repos:
        if not hub.is_repo_id(repo):
            raise ValueError(f"{repo} is not a Hugging Face repo id (owner/name)")
        config = _config_dir(repo)
        try:
            family = families.detect(config)
        except ValueError:
            family = None          # a draft model, for example
        if family is not None:
            settings = families.read_config(config)
            readable = [b for b in families.backends_of(family)
                        if families.quant_method(settings) in families.readable_quants(family, b)]
            if not readable:
                families.require_readable(family, settings, families.backends_of(family)[0])
            _note_untested(family, repo)
            check = getattr(family.package, "check", None)
            if check is not None:
                check(config)
        path = hub.pull(repo)
        required_files = getattr(family.package, "REQUIRED_FILES", {}).get(repo, ()) if family is not None else ()
        if required_files and not hub._cached_weights_complete(path, required_files=required_files):
            raise FileNotFoundError(f"{repo} is missing required files: {', '.join(required_files)}")
        what = f"{family.title} ({family.model_type})" if family is not None else "no model family (a draft model?)"
        print(f"{repo}: {hub.size_of(path) / 1e9:.1f} GB in {path} [{what}]")
        if required_files:
            print(f"[pli] required model files ready: {', '.join(required_files)}")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    from pli import update

    return update.update(check_only=bool(args.check), force=bool(args.force))


def cmd_models(args: argparse.Namespace) -> int:
    from pli import families

    for kind, family in sorted(families.families().items()):
        package = family.package
        print(f"{family.title} ({kind}; {_engines(family)})")
        kernel_package = getattr(package, "KERNEL_PACKAGE", "")
        if kernel_package:
            print(f"  kernels  {kernel_package.removeprefix('pli.kernels.').replace('.', '/')}")
        for repo in getattr(package, "MODELS", ()):
            print(f"  model    {repo}")
        drafter = getattr(package, "DRAFTER", "")
        if drafter:
            print(f"  drafter  {drafter}")
    return 0


def _engines(family: Any) -> str:
    """Which engine serves a family: MLX (its lane or serial engine)."""

    found = []
    if hasattr(family.package, "load"):
        found.append(f"MLX {'lane engine' if family.lanes else 'serial engine'}")
    return ", ".join(found) or "no engine"


def cmd_info(args: argparse.Namespace) -> int:
    from pli import families

    directory = _config_dir(args.model)
    config = families.read_config(directory)
    text = config.get("text_config", config)
    family = families.detect(directory)
    print(f"model_type   {family.model_type}")
    print(f"family       {family.title} ({family.module})")
    print(f"engine       {_engines(family)}")
    kernel_package = getattr(family.package, "KERNEL_PACKAGE", "")
    if kernel_package:
        print(f"kernels      {kernel_package.removeprefix('pli.kernels.').replace('.', '/')}")
    for key in ("num_hidden_layers", "hidden_size", "num_experts", "num_experts_per_tok", "n_routed_experts",
                "vocab_size", "max_position_embeddings"):
        if key in text:
            print(f"{key:12s} {text[key]}" if len(key) <= 12 else f"{key} {text[key]}")
    print(f"quantization {families.describe_quantization(config)}")
    readers = [b for b in families.backends_of(family)
               if families.quant_method(config) in families.readable_quants(family, b)]
    if readers:
        print("runs on      Apple Silicon (MLX)")
    else:
        print(f"runs on      not yet: no {family.title} engine reads these weights. {families.OWN_MODEL_HELP}")
    generation = _generation_config(directory)
    if generation:
        print(f"sampling     {generation}")
    check = getattr(family.package, "check", None)
    if check is not None:
        check(directory)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Estimate local checkpoint weights without loading a model."""

    from pli.cli_plan import cmd_plan as plan

    return plan(args)


def _generation_config(model_dir: Path) -> dict[str, Any]:
    path = Path(model_dir) / "generation_config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    sampling = {k: config[k] for k in ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "repetition_penalty")
                if config.get(k) is not None}
    if config.get("do_sample") is False:
        sampling["temperature"] = 0.0
    elif config.get("do_sample") is True and "temperature" not in sampling:
        sampling["temperature"] = 1.0
    return sampling


def _model_context(model_dir: Path) -> int:
    from pli.families import read_config

    config = read_config(model_dir)
    text = config.get("text_config") or config
    limit = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    return int(limit) if isinstance(limit, int) and limit > 0 else 0


def _drafter(family: Any, choice: str, backend: str = "mlx") -> str:
    """The draft model directory for ``--drafter`` (auto: the family's draft model if it has been pulled)."""

    from pli import hub

    if choice in ("", "none"):
        return ""
    if choice != "auto":
        return str(hub.resolve(choice))
    repo = getattr(family.package, "DRAFTER", "")
    if not repo:
        return ""
    found = hub.cached(repo)
    if found is None or not hub._cached_weights_complete(found):
        print(f"[pli] no draft model: `pli pull {repo}` once to draft with it", flush=True)
        return ""
    return str(found)


def _note_untested(family: Any, model: str) -> None:
    """Explain that an unlisted Hugging Face checkpoint runs when its storage format matches the family kernels."""

    from pli import families, hub

    tested = tuple(getattr(family.package, "MODELS", ())) + tuple(filter(None, [getattr(family.package, "DRAFTER", "")]))
    if hub.is_repo_id(model) and model not in tested:
        print(f"[pli] note: {model} is not a checkpoint PLI is tested with ({', '.join(tested) or 'none'}). "
              f"It runs when its format matches what the {family.title} kernels read: replies stay exact to serial "
              f"decoding, speed and quality are unmeasured. {families.OWN_MODEL_HELP}", flush=True)


def _backend(choice: str, family: Any) -> str:
    """mlx: PLI runs on Apple Silicon only."""

    if sys.platform != "darwin":
        raise ValueError("PLI runs on Apple Silicon (macOS, MLX) only")
    if not hasattr(family.package, "load"):
        raise ValueError(f"{family.title} has no MLX engine in PLI")
    return "mlx"


# a resume point begins a prompt chunk when at least this many tokens follow the last chunk start
MIN_CHUNK = 256


def _parallel(value: Any) -> int:
    """``--parallel``: "auto" is up to 8 requests at once; a number caps it."""

    if str(value).strip().lower() == "auto":
        return 8
    try:
        return max(1, int(value))
    except ValueError:
        raise SystemExit(f"--parallel takes a number or auto, not {value!r}") from None


def cmd_serve(args: argparse.Namespace) -> int:
    from pli.server.authentication import configure

    args.auth = configure(args)
    from pli.server import host_guard
    args.host_guard = host_guard.configure(args)
    # PLI 5.8: this process is the parent, the model runs as its child; the child (GEN_PARENT_PID, not a PLI_* name:
    # those enter the checkpoint key) never becomes a parent, whatever pli.toml or the environment say
    if (getattr(args, "supervise", False) or getattr(args, "multi", None)) and not os.environ.get("GEN_PARENT_PID"):
        if getattr(args, "multi", None):              # PLI 6: also runs the other models and answers llama-swap's routes
            from pli.gen import multi

            return multi.run(args)
        from pli.gen import parent

        return parent.run(args)
    from pli import families, hub

    if not args.no_update_check:
        from pli import update

        update.check_in_background()
        news = update.first_run_notice()
        if news:
            print(news, flush=True)
    config_dir = _config_dir(args.model)
    family = families.detect(config_dir)
    if args.ssd_experts is not None and (args.ssd_experts <= 0 or not hasattr(family.package, "expert_bytes")):
        raise ValueError(f"--ssd-experts takes a positive GiB count for a family that streams experts; "
                         f"{family.title} does not")
    if args.ple_on_ssd and not hasattr(family.package, "ple_bytes"):
        raise ValueError(f"--ple-on-ssd: {family.title} has no n-gram (PLE) tables to read from SSD")
    backend = _backend(args.backend, family)
    from pli.additions import banner
    print(banner.text(__version__), flush=True)
    _check_serve_options(args, family, backend, config_dir)
    families.require_readable(family, families.read_config(config_dir), backend)
    _note_untested(family, args.model)
    required_files = getattr(family.package, "REQUIRED_FILES", {}).get(args.model, ())
    native_context = _model_context(config_dir)
    context = native_context if args.context is None else int(args.context)
    if context < 0:
        raise ValueError("--context must be 0 or a positive token count")
    if native_context and context > native_context:
        raise ValueError(f"--context {context} exceeds this model's {native_context}-token window")
    check = getattr(family.package, "check", None)
    if check is not None:
        check(config_dir)                        # refuse an unsupported checkpoint before downloading its weights
    needs_full_snapshot = hub.is_repo_id(args.model) and not hub._cached_weights_complete(
        config_dir, required_files=required_files)
    model_dir = hub.resolve(args.model, required_files=required_files)
    if needs_full_snapshot and check is not None:
        check(model_dir)                         # checks that need the complete index, such as an MTP head

    stacks.start()          # `kill -USR1 <pid>` prints every thread's Python stack: where a silent server waits
    for key, value in getattr(family.package, "MLX_ENV", {}).items():
        os.environ.setdefault(key, value)       # before MLX starts: it reads them once
    import mlx.core as mx

    from pli.server.memory_budget import PROCESS_BYTES, budget_ceiling, configure_mlx, model_fraction, raise_hint

    fraction = model_fraction(family.package)
    memory_limit = configure_mlx(mx, int(float(args.mlx_cache_gib) * 1024**3), fraction=fraction)
    gib = 1024**3
    note = f" ({fraction:.0%} of RAM, this model's allowance)" if fraction > MEMORY_FRACTION else ""
    ceiling = budget_ceiling(mx)
    more = f"; PLI_MEMORY_LIMIT_GB can raise it to {ceiling / gib:.1f}" if ceiling > memory_limit + gib else ""
    print(f"[pli] memory budget {memory_limit / gib:.1f} GiB{note}: MLX's buffers up to "
          f"{(memory_limit - PROCESS_BYTES) / gib:.1f} GiB, {PROCESS_BYTES / gib:.0f} GiB for the rest of the process"
          f"{more}", flush=True)
    checkpoint = sum(path.stat().st_size for path in Path(model_dir).glob("*.safetensors"))
    estimate = getattr(family.package, "weight_bytes", None)
    weights = checkpoint if estimate is None else estimate(model_dir, ple_on_ssd=args.ple_on_ssd)
    if args.ssd_experts is not None:
        weights += int(args.ssd_experts * gib) - family.package.expert_bytes(model_dir)   # the pool, not the stacks
    if weights < checkpoint:
        print(f"[pli] weights: {weights / gib:.1f} GiB resident, "
              f"{(checkpoint - weights) / gib:.1f} GiB file-backed", flush=True)
    if weights >= memory_limit - PROCESS_BYTES:
        stream = ("stream its routed experts from SSD with --ssd-experts GIB (slower), "
                  if args.ssd_experts is None and hasattr(family.package, "expert_bytes") else "")
        hint = raise_hint(weights + PROCESS_BYTES, ceiling)
        raise ValueError(f"{family.title}'s weights ({weights / gib:.1f} GiB) do not fit this server's "
                         f"{memory_limit / gib:.1f} GiB memory budget. {hint or 'Serve it'} on a Mac with more memory, "
                         f"{stream}or use a smaller or more quantized checkpoint")
    return _serve_mlx(args, family, model_dir, context, required_files, memory_limit, fraction)


def weights_residency(args: argparse.Namespace, family: Any, model_dir: Path) -> dict[str, Any]:
    """PLI 7.3 (Nicolas 27/11/2026, the dashboard): how the weights are held. ``memory``: all of them in memory;
    ``ssd_experts``: the routed experts streamed from the SSD through a pool (``--ssd-experts``); ``partial``: some
    weights left file-backed (``--ple-on-ssd``). GiB of the checkpoint and of what stays resident."""

    gib = 2 ** 30
    total = sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))
    resident, mode = total, "memory"
    ssd = getattr(args, "ssd_experts", None)
    if ssd is not None and hasattr(family.package, "expert_bytes"):
        resident, mode = total - family.package.expert_bytes(model_dir) + int(float(ssd) * gib), "ssd_experts"
    elif getattr(args, "ple_on_ssd", False) and hasattr(family.package, "weight_bytes"):
        resident, mode = family.package.weight_bytes(model_dir, ple_on_ssd=True), "partial"
    return {"mode": mode, "total_gib": round(total / gib, 2), "resident_gib": round(min(resident, total) / gib, 2)}


def _serve_mlx(args: argparse.Namespace, family: Any, model_dir: Path, context: int,
               required_files: Any, memory_limit: int, fraction: float = MEMORY_FRACTION) -> int:
    import mlx.core as mx
    from pli import families, hub
    from pli.engine.lane_engine import LaneEngine
    from pli.engine.prefill_plan import PrefillPlan, message_markers

    started = time.perf_counter()
    drafter = "" if args.no_drafts else _drafter(family, args.drafter)
    parallel = _parallel(args.parallel)
    options: dict[str, Any] = {"lane_kernels": args.lane_kernels, "drafter": drafter,
                               "drafter_bits": args.drafter_bits, "parallel": parallel}
    options.update(_vision_options(args))
    if args.mtp_drafts is not None:
        options["mtp_drafts"] = int(args.mtp_drafts)
    if args.ple_on_ssd:
        options["ple_on_ssd"] = True
    if args.ssd_experts is not None:
        options["ssd_experts"] = float(args.ssd_experts)
    served = args.name or (args.model.rstrip("/").split("/")[-1] if hub.is_repo_id(args.model) else model_dir.name)
    from pli.server import startup_cache
    startup_cache.configure(model_dir, drafter, mode=args.startup_cache)  # PLI 5.6.3: startup measurements on disk (off by default)
    print(f"[pli] loading {served}: {family.title} ({family.model_type})", flush=True)
    model, tokenizer = family.package.load(model_dir, **options)
    from pli.additions import lora_text            # PLI 7.6.12: text LoRA served without fusion (PLI_LORA_TEXT)
    if lora_text.folder():
        root = getattr(model, "core", None) or model
        done = lora_text.attach(root, lora_text.folder())
        print(f"[pli] text LoRA {lora_text.folder()}: {done['adapted']} modules adapted (scale {done['scale']:g})"
              + (f", {len(done['missing'])} not found: {', '.join(done['missing'][:4])}" if done["missing"] else "")
              + (f", {len(done['refused'])} refused (rotated rows, PLI_XF): {', '.join(done['refused'][:4])}"
                 if done["refused"] else ""),
              flush=True)
    engine_kwargs = dict(getattr(family.package, "engine_settings", lambda m: {})(model))
    if required_files:
        print(f"[pli] {family.title} MTP head: "
              f"{'active' if not args.no_drafts and getattr(model, 'mtp', None) is not None else 'inactive'}",
              flush=True)
    from pli.engine import prefill_step
    from pli.server.memory_budget import PROCESS_BYTES
    from pli.server.prompt_memory import probe_tokens
    from pli.server.residency import unwire, wire_resident

    getattr(model, "release_rounds", lambda: None)()       # load-time checks' rows go before the weights are wired
    wired = wire_resident(mx, memory_limit - PROCESS_BYTES)
    print(f"[pli] {wired / 1024**3:.1f} GiB of weights kept resident", flush=True)
    # prompt chunks start where replies begin too, so a follow-up resumes where its latest reply began
    openers, assistant = message_markers(tokenizer)
    steps = engine_kwargs.pop("prefill_steps", None) or (LaneEngine.prefill_step,)
    step = prefill_step.choose(lambda grid: LaneEngine(model, prefill_plan=PrefillPlan(grid)), steps,
                               memory_limit - PROCESS_BYTES, probe_tokens(tokenizer), context)
    plan = PrefillPlan(step, openers, MIN_CHUNK, assistant)
    print(f"[pli] prompt chunks of up to {step:,} tokens, cut at replies {plan.min_chunk:,}+ tokens apart",
          flush=True)

    from pli.server.app import ChatApp
    from pli.server.http import Server, make_handler

    engine_factory = functools.partial(LaneEngine, prefill_plan=plan,        # every family decodes through lanes
                                       prefill_pass=max(1, int(args.prefill_pass)),
                                       pass_cache=int(float(args.pass_cache_gib) * 1024**3))
    sampling = _generation_config(model_dir)
    model_sampling = dict(sampling)                    # PLI 6: what the model alone asks for (web page: reset)
    for key, value in (("temperature", args.temperature), ("top_p", args.top_p), ("top_k", args.top_k),
                       ("min_p", args.min_p), ("presence_penalty", getattr(args, "presence_penalty", None)),
                       ("repetition_penalty", getattr(args, "repetition_penalty", None))):
        if value is not None:
            sampling[key] = value
    snapshot_dir = None if str(args.snapshot_dir).lower() == "none" else Path(args.snapshot_dir).expanduser()
    from importlib.metadata import version

    resolve_prefill = getattr(model, "resolve_prefill_identity", None)
    if resolve_prefill is not None:
        resolve_prefill()  # the prefill mode's self-check runs at startup, before any snapshot key
    # Both libraries, the active prompt kernels and how prompts are cut determine a snapshot's bits.
    # PLI 4.2.0: with the code in the key (PLI_CODE_KEY=1) the release number leaves it (pli/code_key.py release_part).
    from pli.additions import code_key as _ck
    model_id = (f"{model_dir.resolve()}|mlx={mx.__version__}|mlx_lm={version('mlx-lm')}"
                f"|kernels={families.kernel_version(family, model)}"
                f"|prefill={plan.name}" + _ck.release_part(__version__))
    # PLI (13/10/2026): the PLI_* settings change the bits of a snapshot (attm, f16...): their fingerprint enters the key, so that a
    # conversation saved under other settings is not resumed with a mixed computation. PLI_SNAPSHOT_SETTINGS=0 = original.
    if os.environ.get("PLI_SNAPSHOT_SETTINGS", "1") == "1":
        # PLI (KVD5): PLI_CHECKPOINT_BITS and PLI_CHECKPOINT_GROUP stay out of the fingerprint, carried by "|points=..." (nothing when off);
        # settings that never change a checkpoint's bits stay out too (pli/code_key.py SETTINGS_EXCLUDED)
        model_id += "|pli=" + _ck.settings_fingerprint()
    from pli.additions import checkpoint_bits as _cb
    model_id += _cb.key_suffix()
    # PLI (10/11/2026): the sources of PLI and of the prompt path enter the key (pli/code_key.py). PLI_CODE_KEY=0 = previous key.
    model_id += _ck.suffix()
    gib = args.prompt_cache_gib
    if gib is None:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        gib = min(16.0, ram / 8 / 1024**3)
    budget = int(float(gib) * 1024**3)
    app = ChatApp(
        model,
        tokenizer,
        served_name=served, model_aliases=list(args.alias),
        engine_factory=engine_factory, lanes=parallel,
        memory_fraction=fraction if parallel > 1 else None,
        max_rows=int(engine_kwargs.get("max_rows", 16)), max_draft=int(engine_kwargs.get("max_draft", 32)),
        default_max_tokens=int(args.max_tokens),
        context_window=context,
        enable_thinking=bool(args.thinking),
        reasoning_effort=args.reasoning_effort,
        thinking_budget=int(args.thinking_budget),
        default_sampling=sampling,
        max_snapshots=int(args.max_snapshots),
        checkpoint_slots=0 if budget <= 0 else args.checkpoint_slots,
        checkpoint_budget_bytes=budget if budget > 0 else None,
        spill_bytes=int(float(args.spill_gib) * 1024**3),
        memory_budget_bytes=memory_limit,
        fit_context=args.context is None,
        use_proposer=not args.no_drafts,
        snapshot_dir=snapshot_dir, model_id=model_id, model_dir=model_dir,
        decode_share=0.25 if args.decode_share is None else float(args.decode_share),
        grow_checkpoints=args.prompt_cache_gib is None,
        vision_max_images=getattr(args, "vision_max_images", None),
        fit_wait_s=90.0, fit_step_s=5.0,          # PLI (15/11/2026): a window that does not fit waits for the machine
    )
    if app.context_fitted:
        print(f"[pli] context window {app.context_window:,} tokens: the most one request can use in the "
              f"{memory_limit / 1024**3:.1f} GiB memory budget and still keep its prompt for the next turn (the "
              f"model's window is {context:,}); have clients compact before it", flush=True)
    kept = getattr(getattr(app, "prompt_memory", None), "resumable", None)
    if kept is not None and not app.context_fitted and (not app.context_window or kept < app.context_window):
        print(f"[pli] requests up to {kept:,} tokens keep their prompt for the next turn in the "
              f"{memory_limit / 1024**3:.1f} GiB memory budget; a longer one is served, and its next turn prefills "
              "again", flush=True)
    hook = getattr(family.package, "setup", None)
    if hook is not None:
        hook(app, model, **options)
    from pli.server.checkpoint_info import describe as describe_checkpoint

    # PLI (04/11/2026): what is served (weights, draft, MTP head, version), once at startup, for /health and /v1/models
    try:
        app.checkpoint = describe_checkpoint(model_dir, drafter=drafter, model=model)
        if app.checkpoint is not None:
            app.checkpoint["weights"] = weights_residency(args, family, model_dir)
    except Exception as exc:  # noqa: BLE001 - a failed description must never stop the service from starting
        print(f"[pli] checkpoint field of /health unavailable: {type(exc).__name__}: {exc}", flush=True)
        app.checkpoint = None
    app.auth = getattr(args, "auth", None)
    app.host_guard = getattr(args, "host_guard", None)
    note = thinking_notes.startup(model_dir, bool(args.thinking))
    if note:
        print(note, flush=True)
    from pli import webui

    webui.start(app, args, model_sampling)             # PLI 6: [runtime] of the file, and the page with --web
    server = Server((args.host, int(args.port)), make_handler(app))  # type: ignore[arg-type]
    try:                                               # PLI 7: PLI_TLS_PORT (pli mobile), off by default
        from pli import pairing
        pairing.start_tls(server, args.host)
    except Exception as exc:  # noqa: BLE001 - the plain port still serves
        print(f"[pli] TLS listener not started: {type(exc).__name__}: {exc}", flush=True)
    if startup_cache.summary():
        print(startup_cache.summary(), flush=True)
    shown = "greedy" if float(sampling.get("temperature", 0.0) or 0.0) <= 0 else ", ".join(
        f"{k} {v}" for k, v in sampling.items())
    print(f"[pli] serving {served} at http://{args.host}:{args.port}/v1 "
          f"(sampling: {shown}; drafts: {'off' if args.no_drafts else 'on'}; "
          f"context: {app.context_window or 'unlimited'}; loaded in {time.perf_counter() - started:.1f}s)", flush=True)

    def _terminate(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt      # the cleanup below runs (a plain SIGTERM would skip it)

    signal.signal(signal.SIGTERM, _terminate)
    from pli.server import live

    line = live.start(app)      # connections and decode/prefill tok/s on one line, in a terminal only
    try:
        from contextlib import nullcontext
        with app.auth.signals() if app.auth is not None else nullcontext():
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if line is not None:
            line.stop()
        server.server_close()
        if getattr(app, "gen", None) is not None:      # PLI_GEN=1 : the generation children go before the model
            app.gen.stop()
        app.close()        # the engine thread saves the newest conversations as it stops
        unwire(mx)
    from pli import webui

    webui.restart_if_requested(app)         # PLI 6: a reload confirmed on the page starts the same command again (only with --web)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
