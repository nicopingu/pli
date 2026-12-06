"""mlx_lm's tokenizer for checkpoints whose per-layer lists also count MTP layers (retry trims those lists)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def trimmed_config(model_dir: Path) -> Any | None:
    """A transformers config with per-layer lists cut to the decoder's layers, or None when none is longer."""

    raw = json.loads((Path(model_dir) / "config.json").read_text())
    text = raw.get("text_config") or raw
    layers = int(text.get("num_hidden_layers") or 0)
    long = [k for k, v in text.items() if k.endswith("layer_types") and isinstance(v, list) and len(v) > layers > 0]
    if not long:
        return None
    for key in long:
        text[key] = text[key][:layers]
    from transformers import AutoConfig

    return AutoConfig.for_model(raw["model_type"], **{k: v for k, v in raw.items() if k != "model_type"})


def compat_dir(model_dir: Path) -> tuple[Path, dict[str, Any]]:
    """The folder whose tokenizer files to read and extra tokenizer settings: ``model_dir``, or its
    ``tokenizer-compat/`` when only that one holds a tokenizer.json (Qwen4's releases, as llama.cpp b12969 reads
    them), then with the root's chat template when the compat folder names none, neither in a chat_template.jinja
    nor in its tokenizer_config.json (llama.cpp reads the compat folder's own one first). Nothing is written."""

    compat = model_dir / "tokenizer-compat"
    if (model_dir / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
        return model_dir, {}
    extra: dict[str, Any] = {}
    template = model_dir / "chat_template.jinja"
    own = (compat / "chat_template.jinja").is_file()
    if not own and (compat / "tokenizer_config.json").is_file():
        try:
            own = bool(json.loads((compat / "tokenizer_config.json").read_text(encoding="utf-8")).get("chat_template"))
        except (OSError, ValueError):
            own = False
    if template.is_file() and not own:
        extra["chat_template"] = template.read_text(encoding="utf-8")
    return compat, extra


def load_tokenizer(model_dir: Path, eos_token_ids: Any = None) -> Any:
    """``mlx_lm.utils.load_tokenizer``, retried with ``trimmed_config`` when transformers refuses the layer lists."""

    from mlx_lm.utils import load_tokenizer as load

    root = Path(model_dir)
    model_dir, extra = compat_dir(root)
    try:
        return load(Path(model_dir), eos_token_ids=eos_token_ids,
                    **({"tokenizer_config_extra": extra} if extra else {}))
    except Exception as error:
        if "layer_types" not in str(error):
            raise
        config = trimmed_config(root)
        if config is None:
            raise
        print("[pli] config.json lists a layer type for each MTP layer too; the tokenizer reads it without "
              "them", flush=True)
        return load(Path(model_dir), tokenizer_config_extra={**extra, "config": config}, eos_token_ids=eos_token_ids)
