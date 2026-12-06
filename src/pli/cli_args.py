"""Argument parser for the pli command."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from pli import __version__

SHORT_HELP = f"""PLI {__version__}: fast, exact LLM decoding on Apple Silicon behind an OpenAI-compatible endpoint.

  pli setup            check this Mac, download the models (it asks first), install and start the service
  pli serve MODEL      serve a model in this terminal, e.g. pli serve mlx-community/Qwen3.8-27B-4bit
  pli status           is the service running, is the server answering
  pli bench            run the public bench suite against the local server

Also: pli start, stop, restart, logs, uninstall; pli pull, models, info, plan, service, tui;
pli config:list, config:get, config:set, config:check, config:explain (settings by family, pli.toml).
pli lora list, show, get, pin, unpin, gc, add (the downloadable LoRA library for images and video).
pli --help lists every command; pli COMMAND --help gives its options."""



def _snapshots_dir() -> Path:
    """PLI 7: PLI_SNAPSHOTS_DIR when set (install/storage.py), else the folder used so far."""

    from pli.install.storage import snapshots_dir
    from pli.engine.prefix_snapshots import DEFAULT_DIR

    return snapshots_dir(DEFAULT_DIR)

def build_parser(handlers: dict[str, Callable[[argparse.Namespace], int]]) -> argparse.ArgumentParser:
    """The ``pli`` parser, each subcommand bound to ``handlers[name]``."""

    parser = argparse.ArgumentParser(
        prog="pli",
        description="Fast, exact LLM decoding on Apple Silicon behind an OpenAI-compatible endpoint.",
    )
    parser.add_argument("--version", action="version", version=f"PLI {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="serve a model at an OpenAI-compatible endpoint",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    serve.add_argument("model", help="a Hugging Face repo id (downloaded on first use) or a model directory")
    endpoint = serve.add_argument_group("endpoint")
    endpoint.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: every interface)")
    endpoint.add_argument("--port", type=int, default=8080, help="port to listen on (default: %(default)s)")
    endpoint.add_argument("--supervise", action="store_true",
                          help="PLI 5.8: keep this address in a parent process and run the model as its child, so that PLI "
                               "itself sets the model aside for an image, voice or video generation and brings it back "
                               "(needs PLI_GEN=1 and a \"service\" key in PLI_GEN_CONFIG; docs/usage-expert.md)")
    endpoint.add_argument("--multi", default=None, metavar="CONFIG.toml",
                          help="PLI 6: take the place of llama-swap on this address: the parent of --supervise (implied) also runs "
                               "the other models named in CONFIG.toml (the router model), routes by model name and alias, "
                               "checks the API key on every route and answers /running, /unload and /upstream/<model>/... "
                               "(docs/without-llama-swap.md)")
    endpoint.add_argument("--supervise-idle-timeout", type=float, default=1800.0, metavar="SECONDS",
                          help="with --supervise: longest silence of the model process while a request is answered "
                               "(per read, not a total: long generations and streams are fine); then the request is "
                               "cut (504) and its place in the gate is given back; 0 = no limit. The model sends "
                               "nothing during a prefill, so keep it above the longest prefill")
    endpoint.add_argument("--name", default="", help="model id clients ask for (default: the model's name)")
    endpoint.add_argument("--alias", action="append", default=[], help="another model id to answer to")
    endpoint.add_argument("--api-key", action="append", default=[], help="require this API key; repeat for more keys")
    endpoint.add_argument("--api-key-file", help="restricted key file, one key or label: key per line; # comments")
    endpoint.add_argument("--metrics-open", action="store_true", help="allow metrics without an API key")
    endpoint.add_argument("--web", action="store_true",
                          help="serve the settings and monitoring page at /ui (changes need the page's token; "
                               "see docs/web-ui.md)")
    endpoint.add_argument("--web-token-file", default=None, metavar="FILE",
                          help="with --web, the file holding the page's token (default: ~/.config/pli/web-token, "
                               "created on first use)")
    endpoint.add_argument("--vision", action="store_true",
                          help="enable image input for supported GLM and Qwen vision checkpoints")
    endpoint.add_argument("--vision-urls", action="store_true",
                          help="with --vision, accept public HTTP(S) image URLs (default: data URLs only)")
    endpoint.add_argument("--vision-max-images", type=int, default=None,
                          help="with --vision, maximum images across the full request history (default: 4); "
                               "byte, pixel and visual-token limits still apply")

    generation = serve.add_argument_group("generation (requests can override each of these)")
    generation.add_argument("--context", type=int, default=None,
                            help="prompt plus reply window (default: model config; 0: remove the metadata cap)")
    generation.add_argument("--max-tokens", type=int, default=4096,
                            help="reply tokens when a request does not say")
    generation.add_argument("--temperature", type=float, default=None,
                            help="0 decodes greedily (default: the model's generation_config.json, else 0)")
    generation.add_argument("--top-p", type=float, default=None, help="(default: the model's generation config)")
    generation.add_argument("--top-k", type=int, default=None, help="(default: the model's generation config)")
    generation.add_argument("--min-p", type=float, default=None,
                            help="keep tokens at least this share of the likeliest one's probability (default: the "
                                 "model's generation config, else 0: off)")
    generation.add_argument("--presence-penalty", type=float, default=None,
                            help="subtract this from the logit of every token the reply already holds (default: the "
                                 "model's generation config, else 0: off)")
    generation.add_argument("--repetition-penalty", type=float, default=None,
                            help="divide (multiply when negative) the logit of every token of the prompt or the reply "
                                 "(default: the model's generation config, else 1: off)")
    generation.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                            help="open a think block when the chat template supports it")
    generation.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default=None,
                            help="default effort when a request omits one. An unnamed level maps to the nearest "
                                 "level the template names, and a tie takes the higher one. This flag uses that "
                                 "rule. xhigh stays xhigh, so GLM-5.3 renders it as Max")
    generation.add_argument("--thinking-budget", type=int, default=0,
                            help="most thinking tokens before the server closes the think block (0: no limit)")

    speed = serve.add_argument_group("drafting and caches")
    speed.add_argument("--no-drafts", action="store_true",
                       help="one token a round: the serial reference (same output, slower)")
    speed.add_argument("--drafter", default="auto",
                       help="a draft model (repo id or directory); auto: the family's draft model when it has been "
                            "pulled; none: no draft model")
    speed.add_argument("--drafter-bits", type=int, default=4, help="quantize the draft model's linears (0: bf16)")
    speed.add_argument("--mtp-drafts", type=int, default=None,
                       help="most MTP drafts a round (Qwen3.8 Flash Next: 3; Qwen3.6 MoE: 4, each round's depth, plain "
                            "included, from measured costs); 0: no MTP drafts")
    speed.add_argument("--lane-kernels", choices=("auto", "on", "off"), default="auto",
                       help="lane kernels for Qwen3.8 dense (auto: on GPUs with tensor units)")
    speed.add_argument("--prompt-cache-gib", type=float, default=None,
                       help="memory for cached conversation prefixes (0: off; default on a Mac: what the weights, a "
                            "whole-window request and a shared round leave idle, at least an eighth of RAM up to 16)")
    speed.add_argument("--checkpoint-slots", type=int, default=None,
                       help="cached conversation prefixes kept in memory (default: 3 per parallel lane, at least 8); "
                            "with long conversations this, not --prompt-cache-gib, is usually the limit")
    speed.add_argument("--spill-gib", type=float, default=0.0,
                       help="write evicted conversation prefixes to disk, up to this many GiB, and read them back on "
                            "demand instead of prefilling again (0: off; needs --snapshot-dir)")
    speed.add_argument("--snapshot-dir", default=str(_snapshots_dir()),
                       help="where system-block and conversation snapshots are kept ('none': in memory only)")
    speed.add_argument("--startup-cache", choices=("off", "on", "remeasure"), default="off",
                       help="keep the startup measurements (window check, memory probes) on disk and read them back at the "
                            "next start with the same weights, code and settings ('remeasure': measure and rewrite)")
    speed.add_argument("--max-snapshots", type=int, default=3, help="system-block snapshots loaded at start")
    speed.add_argument("--parallel", default="auto",
                       help="requests decoded together, their windows sharing each round's forward: a number, or "
                            "auto (up to 8, each started only while the projected memory fits the budget)")
    speed.add_argument("--decode-share", type=float, default=None, help="Mac: while prompts prefill, running replies "
                       "keep moving for this share of each chunk's time, and a new prompt starts at the next chunk "
                       "(default 0.25; 0: whole prompts first, in order, as 0.3.6.2)")
    speed.add_argument("--prefill-pass", type=int, default=8, help="Mac: prompt chunks one forward takes while a "
                       "prompt fills alone, for models with a prompt pass (1: one chunk a forward, as 0.5.0)")
    speed.add_argument("--pass-cache-gib", type=float, default=16.0, help="Mac: MLX's cache of freed buffers during "
                       "such a pass, where the memory budget has room (at most --mlx-cache-gib: no change)")
    speed.add_argument("--mlx-cache-gib", type=float, default=8.0, help="MLX's cache of freed buffers")
    speed.add_argument("--ssd-experts", type=float, default=None, metavar="GIB",
                       help="stream routed experts from the checkpoint into a GPU pool of this many GiB, for models "
                            "past the memory budget (the rest stays resident; output is the resident model's)")
    speed.add_argument("--ple-on-ssd", action="store_true",
                       help="Flash Next: read the n-gram (PLE) tables from the checkpoint on SSD at each lookup "
                            "instead of holding them in memory. A trade: a few percent of decode speed for about "
                            "40 GiB less at peak (the tables are 29.8 GiB); a 128 GB Mac needs it")

    speed.add_argument("--no-update-check", action="store_true",
                       help="kept for compatibility: PLI never asks GitHub for a newer release (also PLI_NO_UPDATE_CHECK=1)")

    serve.add_argument("--profile", default=None, metavar="NAME",
                       help="machine profile of PLI_* settings (e.g. m1-ultra; also PLI_PROFILE); "
                            "variables already in the environment win")
    serve.add_argument("--config", default=None, metavar="FILE",
                       help="pli.toml: PLI settings by family (also PLI_CONFIG; read only when named). Any setting can "
                            "also be given as --family.setting VALUE; see pli config:list and docs/reglages.md")
    serve.add_argument("--backend", choices=("auto", "mlx"), default="auto",
                       help="MLX on Apple Silicon (the only backend PLI has; kept for compatibility)")
    serve.set_defaults(func=handlers["serve"])

    pull = commands.add_parser("pull", help="download models (or draft models) from Hugging Face")
    pull.add_argument("repos", nargs="+", help="repo ids, e.g. TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP")
    pull.set_defaults(func=handlers["pull"])

    models = commands.add_parser("models", help="list the model families and the checkpoints they are tested with; "
                                                "pli models add NAME-OR-LINK checks a model then downloads it")
    models.set_defaults(func=handlers["models"])
    from pli.install import add_models
    add_models.register(models)                  # PLI 6.2 (lot 4): pli models add

    update = commands.add_parser("update", help="disabled in PLI: update with git pull and pip install (see RUNBOOK.md)")
    update.add_argument("--check", action="store_true", help="kept for compatibility (pli update is disabled)")
    update.add_argument("--force", action="store_true", help="kept for compatibility (pli update is disabled)")
    update.set_defaults(func=handlers["update"])

    info = commands.add_parser("info", help="show which family serves a model (reads its config.json only)")
    info.add_argument("model", help="a Hugging Face repo id or a model directory")
    info.set_defaults(func=handlers["info"])
    from pli.control.cli import register

    register(commands)
    from pli.install.commands import register as register_install

    register_install(commands)
    from pli.config.commands import register as register_config

    register_config(commands)
    from pli.gen.lora_command import register as register_lora

    register_lora(commands)

    web = commands.add_parser("web", help="the settings and monitoring page alone, with no model loaded: choose the model "
                                          "from the memory of this machine, then load it (see docs/web-ui.md)")
    web.add_argument("--host", default=None, help="address to listen on (default: reseau.host of the settings file, else 127.0.0.1)")
    web.add_argument("--port", type=int, default=None, help="port (default: reseau.port of the settings file, else 8080)")
    web.add_argument("--config", default=None, metavar="FILE", help="the settings file (also PLI_CONFIG; default ~/.config/pli/pli.toml)")
    web.add_argument("--web-token-file", default=None, metavar="FILE", help="the first-start token file (default ~/.config/pli/web-token)")
    web.set_defaults(func=handlers.get("web", lambda a: 0))

    wp = commands.add_parser("web-password", help="set or change the web page's admin password, asked twice at the "
                                                  "terminal (hidden); a running PLI takes it at the next request")
    wp.add_argument("--config", default=None, metavar="FILE", help="the settings file (also PLI_CONFIG; default ~/.config/pli/pli.toml)")
    wp.set_defaults(func=handlers.get("web-password", lambda a: 0))

    plan = commands.add_parser("plan",
                               help="estimate local checkpoint weights against MLX budgets without loading a model")
    plan.add_argument("model", help="a local model directory or already cached Hugging Face repo id")
    plan.add_argument("--memory-gb", type=float, default=None, metavar="GIB",
                      help="also check this explicit budget, as PLI_MEMORY_LIMIT_GB would set it")
    plan.add_argument("--ram", type=int, action="append", default=[], metavar="GIB",
                      help="also estimate this RAM class under the current GPU ceiling (repeatable)")
    plan.set_defaults(func=handlers["plan"])
    return parser
