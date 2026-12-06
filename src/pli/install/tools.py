"""PLI 6.2, lots 3b and 5: the third-party programs PLI uses (``pli tiers``) and the configuration of the tools that
talk to it (``pli connect``).

``pli tiers`` checks each third-party program PLI runs but does not recode (decision of 24/11/2026): where it should be,
whether it answers, its version, and what to do when it is missing. Nothing is installed without the person asking:
``pli tiers`` only reports. ``pli connect TOOL`` prints the configuration to copy into a tool (Hermes, Qwen Code,
Claude Code, dsh, a generic OpenAI client), the same snippets as the Connection block of the page; the key is never
printed (``<KEY>``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from pli import compat_keys

COMMANDS = ("connect", "third-party", "tiers")


@dataclass
class ThirdParty:
    name: str
    role: str                             # what PLI does with it
    check: Callable[[], tuple[bool, str]]
    remede: str                           # what to do when it is missing
    required: bool = False                  # needed by the text server itself (the others serve one generation family)


def _module(name: str, python: str | None = None) -> tuple[bool, str]:
    """A Python module importable by ``python`` (this one by default), with its version when it has one."""

    # a venv's python links to the same interpreter: compare the paths as given, not resolved (the venv decides)
    if python is None or os.path.abspath(python) == os.path.abspath(sys.executable):
        if importlib.util.find_spec(name) is None:
            return False, "not importable"
        try:
            from importlib.metadata import version
            return True, version(name.replace("_", "-"))
        except Exception:  # noqa: BLE001 - a module without metadata is still there
            return True, "present"
    if not Path(python).exists():
        return False, f"{python} missing"
    code = (f"import importlib.util,sys; s=importlib.util.find_spec({name!r}); "
            f"sys.exit(3) if s is None else None; "
            f"from importlib.metadata import version\ntry: print(version({name.replace('_', '-')!r}))\n"
            f"except Exception: print('present')")
    try:
        p = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if p.returncode == 3:
        return False, f"not importable by {python}"
    return p.returncode == 0, (p.stdout.strip() or p.stderr.strip()[-120:])


def _binary(name: str, *version: str) -> tuple[bool, str]:
    path = shutil.which(name) or next((str(p) for p in (Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name)
                                        if p.exists()), None)
    if path is None:
        return False, "not found in the PATH"
    if not version:
        return True, path
    try:
        p = subprocess.run([path, *version], capture_output=True, text=True, timeout=20)
        line = (p.stdout or p.stderr).strip().splitlines()
        return True, f"{path} ({line[0][:60] if line else 'present'})"
    except (OSError, subprocess.SubprocessError):
        return True, path


def _file(path: str) -> tuple[bool, str]:
    p = Path(os.path.expanduser(path))
    return (p.exists() and os.access(p, os.X_OK), str(p) if p.exists() else f"{p} missing")


def gen_families(env: dict[str, str]) -> dict[str, dict[str, Any]]:
    """The generation families of PLI_GEN_CONFIG (gen/config.py): their argv, as the server launches them."""

    path = env.get("PLI_GEN_CONFIG")
    if not path:
        return {}
    try:
        return dict(compat_keys.english(json.loads(Path(os.path.expanduser(path)).read_text()), warn=False).get("families") or {})
    except (OSError, ValueError):
        return {}


def python_of(family: dict[str, Any] | None) -> str | None:
    """The interpreter of a family's child: argv[0] unless it is « {python} » (the server's own)."""

    argv = (family or {}).get("argv") or []
    return None if not argv or argv[0] == "{python}" else os.path.expanduser(str(argv[0]))


def h3_of(family: dict[str, Any] | None) -> str | None:
    """The h3 binary of the video catalogue (« h3 » key of the file after --catalogue in the video family's argv)."""

    argv = [str(x) for x in (family or {}).get("argv") or []]
    path = compat_keys.argv_value(argv, "--catalog")
    if path is None:
        return None
    try:
        cat = compat_keys.english(json.loads(Path(os.path.expanduser(path)).read_text()), warn=False)
    except (OSError, ValueError):
        return None
    return cat.get("h3") if isinstance(cat.get("h3"), str) else None


def tiny_voca_of(family: dict[str, Any] | None) -> str | None:
    """The python of a tiny-voca voice of the voice catalogue (file after --voix in the audio family's argv)."""

    argv = [str(x) for x in (family or {}).get("argv") or []]
    path = compat_keys.argv_value(argv, "--voices")
    if path is None:
        return None
    try:
        voice = compat_keys.english(json.loads(Path(os.path.expanduser(path)).read_text()), warn=False).get("voice") or {}
    except (OSError, ValueError):
        return None
    for v in voice.values():
        if isinstance(v, dict) and v.get("model") == "tiny-voca" and v.get("python"):
            return os.path.expanduser(str(v["python"]))
    return None


def catalog(env: dict[str, str] | None = None) -> list[ThirdParty]:
    """The programs, checked in the environments PLI's generation families use (PLI_GEN_CONFIG), else in this one."""

    env = dict(os.environ if env is None else env)
    fam = gen_families(env)
    mflux = python_of(fam.get("image"))
    audio = python_of(fam.get("audio"))
    h3 = h3_of(fam.get("video")) or ""
    tiny = tiny_voca_of(fam.get("audio"))
    out = [
        ThirdParty("mlx", "the GPU arrays of every model", lambda: _module("mlx"), "pip install mlx (in PLI's venv)", True),
        ThirdParty("mlx-lm", "model loading and tokenizers of the text models", lambda: _module("mlx_lm"),
              "pip install mlx-lm (in PLI's venv)", True),
        ThirdParty("transformers", "chat templates and tokenizers", lambda: _module("transformers"),
              "pip install transformers (in PLI's venv)", True),
        ThirdParty("tokenizers", "fast tokenizers", lambda: _module("tokenizers"), "pip install tokenizers (in PLI's venv)", True),
        ThirdParty("xgrammar", "structured outputs (JSON schema, grammars)", lambda: _module("xgrammar"),
              "pip install xgrammar (in PLI's venv); without it, response_format json_schema is refused"),
        ThirdParty("mlx-vlm", "vision of the text models and PipeNetwork's video engine", lambda: _module("mlx_vlm"),
              "pip install mlx-vlm (in PLI's venv)"),
        ThirdParty("onnxruntime", "tiny-voca voices (CPU)", lambda: _module("onnxruntime", tiny),
              "pip install onnxruntime (in the venv named by the tiny-voca voice, « python »)"),
        ThirdParty("mflux", "image generation (Qwen-Image, FLUX, Krea, h3image)",
              (lambda: _module("mflux", mflux)) if mflux else (lambda: _module("mflux")),
              "a venv with mflux, its python as argv[0] of the image family of PLI_GEN_CONFIG"),
        ThirdParty("mlx-audio", "voices and transcription", (lambda: _module("mlx_audio", audio)) if audio else
              (lambda: _module("mlx_audio")), "a venv with mlx-audio, misaki and spacy, its python as argv[0] of the audio family of PLI_GEN_CONFIG"),
        ThirdParty("h3.c", "video (MiniMax H3)", (lambda: _file(h3)) if h3 else (lambda: (False, "no video family in PLI_GEN_CONFIG, or no « h3 » in its catalogue")),
              "build antirez/h3.c (make) and name the binary in the video catalogue (« h3 »)"),
        ThirdParty("ffmpeg", "audio conversions and video assembly", lambda: _binary("ffmpeg", "-version"),
              "brew install ffmpeg"),
        ThirdParty("macmon", "live GPU and power readings of the page", lambda: _binary("macmon", "--version"),
              "brew install macmon"),
    ]
    return out


def third_party(a: argparse.Namespace) -> int:
    results = []
    for t in catalog():
        try:
            ok, detail = t.check()
        except Exception as exc:  # noqa: BLE001 - a broken check is a missing program, reported
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append({"name": t.name, "role": t.role, "ok": ok, "detail": detail, "required": t.required,
                          "remede": None if ok else t.remede})
    if getattr(a, "json", False):
        print(json.dumps(results, ensure_ascii=False, indent=1))
    else:
        for r in results:
            marque = "ok " if r["ok"] else ("MISSING" if r["required"] else "absent")
            print(f"{marque:8} {r['name']:13} {r['detail'][:70]:70}  {r['role']}")
            if not r["ok"]:
                print(f"{'':8} {'':13} -> {r['remede']}")
    return 0 if all(r["ok"] for r in results if r["required"]) else 1


def _snippets(base: str, model: str, key_env: str) -> list[dict[str, Any]]:
    from pli.webui.connection import snippets
    out = snippets(base, model, key_env)
    out.insert(2, qwen_code(base, model, key_env))
    return out


def qwen_code(base: str, model: str, key_env: str) -> dict[str, Any]:
    """Qwen Code: a model entry under ``modelProviders.openai`` of ``settings.json`` (documented at
    qwenlm.github.io/qwen-code-docs, users/configuration/model-providers: envKey names an environment variable,
    baseUrl is the /v1 root); a Qwen3.x model under a name not starting with qwen declares the reasoning profile."""

    entry: dict[str, Any] = {"id": model, "name": f"{model} (PLI)", "envKey": key_env, "baseUrl": f"{base}/v1"}
    if not model.lower().startswith("qwen"):
        entry["capabilities"] = {"reasoning": {"profile": "qwen-chat-template"}}
    text = json.dumps({"env": {key_env: "<KEY>"}, "modelProviders": {"openai": [entry]}}, indent=2)
    return {"id": "qwen-code", "title": "Qwen Code (~/.qwen/settings.json)", "confirmed": True, "text": text + "\n"}


WRITABLE = {"qwen-code": "~/.qwen/settings.json", "claude-code": "~/.claude/settings.json"}


def write_config(tool: str, base: str, model: str, key_env: str, key: str | None, path: str | None = None) -> str:
    """PLI 7.8.0 (Nicolas, 05/12: « veille à mettre à jour les scripts de configuration hermes, qwen code, claude code,
    dsh »): ``pli connect TOOL --write`` merges PLI into the tool's own settings file, a copy ``.before-pli`` first.

    - qwen-code, ``~/.qwen/settings.json``: the model entry of ``qwen_code`` in ``modelProviders.openai`` (an entry
      with the same id is replaced), and the key under ``env`` when it is known;
    - claude-code, ``~/.claude/settings.json``: ``ANTHROPIC_BASE_URL``, ``ANTHROPIC_MODEL`` and, when the key is
      known, ``ANTHROPIC_AUTH_TOKEN`` in its ``env`` block (documented at code.claude.com/docs/en/settings).
    Other tools are printed only: their files are not checked yet. Returns the file written."""

    import shutil
    target = Path(os.path.expanduser(path or WRITABLE[tool]))
    data: dict[str, Any] = {}
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8") or "{}")
        shutil.copyfile(target, str(target) + ".before-pli")
    env = data.setdefault("env", {})
    if tool == "qwen-code":
        entry = json.loads(qwen_code(base, model, key_env)["text"])["modelProviders"]["openai"][0]
        providers = data.setdefault("modelProviders", {}).setdefault("openai", [])
        providers[:] = [e for e in providers if e.get("id") != entry["id"]] + [entry]
        if key:
            env[key_env] = key
    elif tool == "claude-code":
        env.update({"ANTHROPIC_BASE_URL": base, "ANTHROPIC_MODEL": model})
        if key:
            env["ANTHROPIC_AUTH_TOKEN"] = key
    else:
        raise ValueError(f"pli connect --write: {tool} is printed only (its settings are not checked yet)")
    if not env:
        data.pop("env")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(target)
    return str(target)


def connect(a: argparse.Namespace) -> int:
    base = (a.base or f"http://{os.uname().nodename}:{a.port}").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    if getattr(a, "write", False):
        if a.tool not in WRITABLE:
            print(f"pli connect --write: one of {', '.join(WRITABLE)} (the others are printed only)", file=sys.stderr)
            return 2
        key = os.environ.get(a.key_env) or None
        written = write_config(a.tool, base, a.model, a.key_env, key)
        print(f"{a.tool}: {written} updated (copy: {written}.before-pli)"
              + ("" if key else f"; no key written: set {a.key_env} before, if this server asks for one"))
        return 0
    blocks = _snippets(base, a.model, a.key_env)
    if a.tool:
        blocks = [b for b in blocks if b["id"] == a.tool]
        if not blocks:
            print(f"pli connect: unknown tool {a.tool!r} (known: {', '.join(b['id'] for b in _snippets(base, a.model, a.key_env))})",
                  file=sys.stderr)
            return 2
    for b in blocks:
        print(f"# {b['title']}{'' if b.get('confirmed') else '  (settings not checked yet)'}")
        print(b["text"])
    print("# <KEY>: the API key of this server (pli web shows it once revealed); a server without keys takes any value.")
    return 0


def register(commands) -> None:
    p = commands.add_parser("third-party", aliases=["tiers"], help="check the third-party programs PLI uses (MLX, mflux, mlx-audio, h3.c, ffmpeg...)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=third_party)
    c = commands.add_parser("connect", help="print the configuration of a tool that talks to this server "
                                            "(hermes, qwen-code, claude-code, dsh, openai)")
    c.add_argument("tool", nargs="?", help="one tool (default: all)")
    c.add_argument("--base", help="address the tool uses, such as http://c3po:8080 (default: this Mac's name)")
    c.add_argument("--port", type=int, default=8080)
    c.add_argument("--model", default="pli", help="model name the tool asks for (default: pli)")
    c.add_argument("--key-env", default="PLI_API_KEY", help="environment variable that holds the key")
    c.add_argument("--write", action="store_true", help="write it into the tool's settings file (qwen-code, claude-code), "
                                                       "a copy .before-pli first; the key comes from --key-env when set")
    c.set_defaults(func=connect)
