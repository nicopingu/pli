"""The "Connection" block: what a client needs to talk to this server, one snippet per harness.

The key is never part of a snippet: they carry ``<KEY>`` and the page swaps it in when the person clicks to reveal it.
PLI keeps only digests of its API keys (server/authentication.py), so it cannot show them: the key shown is the one
the person stored on this page (``[ui] client_key``, in the settings file, mode 0600), if the server asks for keys.
The Hermes block follows the ``model:`` table of a real Hermes config (provider, base_url, api_mode, key_env); the
generic dsh block is not confirmed (``confirmed`` false) until its real settings are checked.

PLI 0.7.88 (06/12/2026): with several models (``--multi``) the Hermes block is the whole setup that runs on r2d2 since
that morning: ``pli-auto`` as the main model, the light model (the router) as the fallback and for the short side tasks,
the main model by its own name for the other side tasks and the subagents (never ``pli-auto``: its tool cut belongs
to the conversation, a side task or a child has its own first message), and as many children at once as PLI has
places left beside the parent. The task names are Hermes 0.23.6's ``auxiliary`` table (hermes_cli/config_defaults.py).
"""

from __future__ import annotations

from typing import Any

PLACEHOLDER = "<KEY>"
NO_KEY_VALUE = "pli"            # a client that insists on a non-empty key: any value is accepted when the server asks for none


# Hermes 0.23.6's side tasks: short ones on the light model, the others on the main model by name
HERMES_LIGHT_TASKS = ("title_generation", "memory_query_rewrite", "tts_audio_tags", "group_router", "monitor",
                      "profile_describer")
HERMES_MAIN_TASKS = ("vision", "compression", "approval", "review", "mcp", "voice_chat", "triage_specifier",
                     "kanban_decomposer", "goal_judge", "curator", "background_review")


def hermes_text(openai: str, model: str, key_env: str, *, light: str | None = None, auto: str | None = None,
                lanes: int | None = None) -> str:
    """Hermes's config.yaml: the main model alone, or with several models the main, fallback, side tasks and subagents."""

    if not (light and auto):
        return (f"model:\n  default: {model}\n  provider: pli\n  base_url: {openai}\n  api_mode: chat_completions\n"
                f"  key_env: {key_env}\n# and in the environment of Hermes:  {key_env}={PLACEHOLDER}\n")
    children = max(1, int(lanes) - 1) if lanes else 3
    lines = [
        f"model:\n  default: {auto}   # PLI-auto: {model} with the conversation's context profile\n  provider: pli\n"
        f"  base_url: {openai}\n  api_mode: chat_completions\n  key_env: {key_env}",
        f"providers:\n  pli:\n    name: pli\n    base_url: {openai}\n    api_mode: chat_completions\n    key_env: {key_env}",
        f"fallback_providers:   # a turn the main model cannot serve goes to the light model\n  - provider: pli\n"
        f"    model: \"{light}\"",
        "auxiliary:   # side tasks by name, never through pli-auto",
        *[f"  {task}:\n    provider: pli\n    model: \"{light}\"" for task in HERMES_LIGHT_TASKS],
        *[f"  {task}:\n    provider: pli\n    model: \"{model}\"" for task in HERMES_MAIN_TASKS],
        f"delegation:   # subagents: the main model by name, as many at once as PLI has places beside the parent\n"
        f"  provider: pli\n  model: \"{model}\"\n  max_concurrent_children: {children}",
        f"# and in the environment of Hermes:  {key_env}={PLACEHOLDER}",
    ]
    return "\n".join(lines) + "\n"


def snippets(base: str, model: str, key_env: str = "PLI_API_KEY", *, light: str | None = None,
             auto: str | None = None, lanes: int | None = None) -> list[dict[str, Any]]:
    """``base``: the address clients use, such as ``http://host:8080`` (no trailing slash, no ``/v1``). ``light``,
    ``auto`` and ``lanes``: with several models, the router's name, the virtual model and the main model's places."""

    openai = f"{base}/v1"
    return [
        {"id": "claude-code", "title": "Claude Code", "confirmed": True, "text":
            f"export ANTHROPIC_BASE_URL={base}\nexport ANTHROPIC_AUTH_TOKEN={PLACEHOLDER}\n"
            f"export ANTHROPIC_MODEL={model}\n"},
        {"id": "hermes", "title": "Hermes (config.yaml)", "confirmed": True,
         "text": hermes_text(openai, model, key_env, light=light, auto=auto, lanes=lanes)},
        {"id": "dsh", "title": "dsh", "confirmed": False, "text":
            f"# dsh: its settings are not checked yet; an OpenAI-compatible client reads these\n"
            f"OPENAI_BASE_URL={openai}\nOPENAI_API_KEY={PLACEHOLDER}\nMODEL={model}\n"},
        {"id": "openai", "title": "OpenAI client (generic)", "confirmed": True, "text":
            f"base_url = {openai}\napi_key  = {PLACEHOLDER}\nmodel    = {model}\n"},
    ]
