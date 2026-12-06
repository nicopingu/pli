"""Qwen3.8 dense uses row-exact serial and drafted decoding, resuming prefill only at chunk starts to preserve fresh-prefill bits."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MODEL_TYPES = ("qwen3_5",)
TITLE = "Qwen3.8 dense"
LANES = True
MODELS = ("TensorFold/Qwen3.8-27B-MLX-4bit",)
DRAFTER = "z-lab/Qwen3.8-27B-DFlash2"
KERNEL_PACKAGE = "pli.kernels.qwen.dense.v1"
KERNEL_VERSION = "v1"

# the widest verify window checked at load (rows) with tensor units; without them ``row_matmul.WINDOW_ROWS``
WIDEST = 32
# the widest window a lone stream's copies may earn without tensor units (M3 Ultra: edits +22%, chat and code level)
ROW_COPY_ROWS = 128
# the widest copy window PLI_COPY_ROWS may ask for (the lane kernels' and the chain kernels' row limit)
COPY_ROWS_LIMIT = 128


def copy_rows(first: int, default: int) -> int:
    """The widest window a lone stream's copies may earn: PLI_COPY_ROWS if set (0: ``first``), else ``default``."""

    value = os.environ.get("PLI_COPY_ROWS", "").strip()
    if not value:
        return int(default)
    return max(int(first), min(int(value), COPY_ROWS_LIMIT)) if int(value) > 0 else int(first)


def tensor_units() -> bool:
    """Whether this GPU has Metal 4 tensor units (``applegpu_g17`` and later), which the lane kernels need."""

    from pli.kernels import device

    return device.tensor_units()


def load_lane_model(model_dir: Path) -> tuple[Any, Any]:
    """Load through mlx_lm; checkpoints that keep MTP tensors drop them before mlx_lm's sanitize."""

    from mlx_lm import load

    index_path = Path(model_dir) / "model.safetensors.index.json"
    names: list[str] = []
    if index_path.exists():
        weight_map = json.loads(index_path.read_text()).get("weight_map", {})
        names = [n for n in weight_map if n.startswith("mtp.") or ".mtp." in n]
    if not names:
        loaded = load(str(model_dir))
        return loaded[0], loaded[1]
    from mlx_lm.models.qwen3_5 import TextModel

    original = TextModel.sanitize

    def sanitize_without_mtp(self: Any, weights: dict[str, Any]) -> Any:
        kept = {k: v for k, v in weights.items() if not (k.startswith("mtp.") or ".mtp." in k)}
        return original(self, kept)

    TextModel.sanitize = sanitize_without_mtp  # type: ignore[method-assign]
    try:
        loaded = load(str(model_dir))
        return loaded[0], loaded[1]
    finally:
        TextModel.sanitize = original  # type: ignore[method-assign]


def install_row_decoder(model: Any) -> bool:
    """Install row-exact simd_qmm decoding without tensor units, returning False for unsupported weights."""

    from pli.kernels.qwen.dense.v1 import exact_attention, row_forward, row_matmul

    backend = row_matmul.simd_qmm_backend()
    if not row_matmul.fits(model, backend):
        return False
    exact_attention.install()
    # prompt chains of up to PROMPT_ROWS attend query by query too, so a prompt gets the bits decoding gives it
    exact_attention.EXACT_MAX_QUERIES = max(exact_attention.EXACT_MAX_QUERIES, row_forward.PROMPT_ROWS)
    row_matmul.install(model, backend)
    from pli.additions import relayout   # PLI (P2 b+c): PLI_RELAYOUT=1, off by default

    relayout.install(model)
    model._pli_row_decoder = True
    return True


def refusal(config: dict[str, Any], lanes: bool) -> str | None:
    """Why the lane kernels (``lanes``) or the decoder without tensor units cannot read a checkpoint, else None."""

    try:
        check_quantization(config, "mlx")
    except ValueError as exc:
        return str(exc)
    # PLI 7.6.3: the row decoder (M1 to M4) reads a tied head (family._tied_head); the lane kernels (M5) do not
    if lanes and (config.get("tie_word_embeddings") or (config.get("text_config") or {}).get("tie_word_embeddings")):
        return "the tied embedding head is not supported by the lane kernels"
    return None


def _language_specs(config: dict[str, Any]):
    from pli.quantization import quantization_block, resolve_affine

    specs = {"": resolve_affine(config)}
    for path, value in (quantization_block(config) or {}).items():
        if ((isinstance(value, dict) or type(value) is bool)
                and not any(part in path.split(".") for part in ("vision_tower", "visual"))
                and not path.endswith("embed_tokens")):
            specs[path] = resolve_affine(config, path)
    return specs


def check_quantization(config: dict[str, Any], backend: str) -> None:
    from pli.quantization import resolve_affine

    if resolve_affine(config) is None:
        raise ValueError("Qwen dense requires MLX affine quantization metadata; this checkpoint has none (unquantized weights)")
    _language_specs(config)


def native_lanes(config: dict[str, Any]) -> bool:
    return all(spec is None or spec.group_size == 64 or (spec.bits == 4 and spec.group_size == 32)
               for spec in _language_specs(config).values())


def check(model_dir: str | Path) -> None:
    """Refuse from config.json alone, before any weight downloads, a checkpoint this Mac's decoder cannot read."""

    from pli.families import read_config

    why = refusal(read_config(model_dir), False)
    if why:
        raise ValueError(f"{TITLE} cannot run this checkpoint: {why}. Use {MODELS[0]}")


def load(model_dir: Path, *, lane_kernels: str = "auto", drafter: str = "", drafter_bits: int = 4,
         vision: bool = False, vision_urls: bool = False, **_: Any) -> tuple[Any, Any]:
    """Load a supported checkpoint with tensor-unit lane kernels when enabled, otherwise the row-exact decoder."""

    from pli.families import read_config

    if lane_kernels == "on" and not tensor_units():      # the lane kernels' fragment layouts are the M5's
        raise SystemExit(f"[pli] {TITLE}: --lane-kernels on needs Metal 4 tensor units (an M5-generation GPU), "
                         f"which this GPU does not have. Use --lane-kernels auto or off")
    lanes = lane_kernels == "on" or (lane_kernels == "auto" and tensor_units())
    why = refusal(read_config(model_dir), lanes)
    if why:
        raise SystemExit(f"[pli] {TITLE} cannot run this checkpoint: {why}. Use {MODELS[0]}")
    if lanes and not native_lanes(read_config(model_dir)):
        if lane_kernels == "on":
            raise ValueError("this format uses the packed affine row kernels; use --lane-kernels auto or off")
        lanes = False
    model, tokenizer = load_lane_model(Path(model_dir))
    make = None
    mtp27 = os.environ.get("PLI_MTP_HEAD", "").strip()
    if mtp27:
        # PLI (item B1 of 11/10/2026, taken over on 24/10 on main): PLI_MTP_HEAD=/path/model.safetensors makes the dense 27B decode with its native
        # MTP head (mtp.* tensors published with Qwen3.8-27B) instead of DFlash2. Family of the 35B (Qwen36Family: same decoder,
        # chain drafts checked by the model, so same text). PLI_MTP_DRAFTS = drafts per round at most.
        from functools import partial

        from pli.families.qwen3_5_moe.family import DRAFTS, Qwen36Family

        path = Path(mtp27).expanduser()
        if not path.is_file():
            raise SystemExit(f"[pli] PLI_MTP_HEAD: the file {path} does not exist")
        if os.environ.get("PLI_HYBRID", "0") == "1" and drafter:
            # PLI (24/10/2026): DFlash2 and the MTP head together, the draft chosen per conversation (hybrid.py)
            from pli.families.qwen3_5_moe.hybrid import Qwen38Hybrid

            make = partial(Qwen38Hybrid, mtp_path=path, drafts=int(os.environ.get("PLI_MTP_DRAFTS", DRAFTS)))
            print(f"[pli] DFlash2 and MTP head together: {path}", flush=True)
        else:
            make = partial(Qwen36Family, mtp_path=path, drafts=int(os.environ.get("PLI_MTP_DRAFTS", DRAFTS)))
            drafter = ""
            print(f"[pli] native MTP head instead of DFlash2: {path}", flush=True)
    family = lane_family(model, lanes=lanes, drafter=drafter, drafter_bits=drafter_bits, title=TITLE, use=MODELS[0], make=make)
    if mtp27:
        # PLI (04/11/2026): the loaded MTP head and its mode (hybrid or instead of DFlash2), for the "checkpoint" field of /health
        family.pli_mtp_head = {"path": str(Path(mtp27).expanduser()), "hybrid": bool(os.environ.get("PLI_HYBRID", "0") == "1" and drafter)}
    if vision:
        from pli.vision.qwen_mlx import QwenVisionFrontend
        from pli.vision.rotary import install_rotary

        family.vision = QwenVisionFrontend.load(Path(model_dir), family.core.embed_tokens, allow_urls=vision_urls)
        print(f"[pli] image encoder: {family.vision.workspace_bytes / 1024**3:.2f} GiB workspace measured at "
              "the largest image request (four images, 4,096 image tokens)", flush=True)
        config = read_config(model_dir).get("text_config", {})
        sections = config.get("rope_parameters", {}).get("mrope_section", [11, 11, 10])
        install_rotary(family.core, sections)
    return family, tokenizer


def lane_family(model: Any, *, lanes: bool, drafter: str, drafter_bits: int, title: str, use: str,
                make: Any = None) -> Any:
    """Install the lane kernels (M5) or the row decoder (M1-M4) on ``model``; wrap it in ``make`` (the family)."""

    from pli.families.qwen3_5.family import Qwen35Family
    from pli.kernels.qwen.dense.v1 import lane_qmm

    model._pli_lanes = bool(lanes)
    if lanes:
        missed = lane_qmm.uncovered(model)
        if missed:
            kinds = ", ".join(f"{n} {kind}" for kind, n in sorted(missed.items()))
            raise SystemExit(f"[pli] {title}: the lane kernels do not take this checkpoint's layers ({kinds}): "
                             f"MLX's kernels would give drafted rows other bits than one-row steps. Use {use}")
        install_lane_kernels(model)
    else:
        # PLI 7.6.3: a head tied to the embedding (the small Qwen3.5) becomes a QuantizedLinear sharing the embedding's
        # packed weights, so the row decoder checks and reads it like any head (mlx_lm's own call is unchanged)
        lm = getattr(model, "language_model", model)
        if getattr(getattr(lm, "args", None), "tie_word_embeddings", False) and getattr(lm, "lm_head", None) is None:
            from pli.families.qwen3_5.tied import tied_head

            lm.lm_head = tied_head(lm.model.embed_tokens)
    if not lanes and not install_row_decoder(model):
        raise SystemExit(f"[pli] {title}: the lane decoder without tensor units does not take these weights")
    try:
        loaded = load_drafter(model, drafter, drafter_bits) if drafter else None
    except IndexError:          # PLI 7.6.4: a draft model made for another size (the 27B's with a small Qwen3.5)
        print(f"[pli] drafter {drafter}: its target layers are not this model's: served without a draft model", flush=True)
        loaded = None
    make = make or Qwen35Family
    if lanes:
        family = make(model, drafter=loaded, widest=copy_rows(WIDEST, WIDEST), first_copy_rows=WIDEST)
    else:
        from pli.kernels.qwen.dense.v1 import row_matmul

        family = make(model, drafter=loaded, widest=copy_rows(row_matmul.WINDOW_ROWS, ROW_COPY_ROWS),
                      rows=True, first_copy_rows=row_matmul.WINDOW_ROWS)
    timing = ", ".join(f"{w}: {ms:.1f}" for w, ms in sorted(family.window_costs.items()) if w in (1, 2, 4, 8, 16, 17,
                                                                                                    32, 64, 128))
    decoder = "lane kernels" if lanes else "lane decoder without tensor units"
    print(f"[pli] {decoder}: windows of up to {family.exact_width} rows reproduce one-row steps here "
          f"(ms by rows {timing})", flush=True)
    return family


def load_drafter(model: Any, drafter: str, drafter_bits: int = 4) -> Any:
    """The DFlash2 draft model bound to ``model``, its matmuls through the lane kernels when the target's are."""

    import mlx.core as mx

    from pli.drafters.dflash_drafter import DFlashDrafter

    loaded = DFlashDrafter(model, drafter, bits=int(drafter_bits))
    loaded.pli_bits = int(drafter_bits)         # PLI (16/11/2026): reload_drafter loads another one the same way
    if not getattr(model, "_pli_lanes", False):
        from pli.kernels.qwen.dense.v1 import row_matmul

        if row_matmul.route_drafter(loaded.model):   # the drafter's blocks through a cheap multi-row matmul
            for rows in (2, row_matmul.WINDOW_ROWS):   # the draft-vocabulary head's shapes compiled now
                mx.eval(loaded.candidate_logits(mx.zeros((1, rows, int(loaded.model.config.hidden_size)),
                                                         dtype=mx.bfloat16))[0])
            from pli.additions import draft_stack  # PLI (PLI_DRAFT_STACK=1, off): stacks before the modules are relaid out
            draft_stack.install(loaded.model)
            from pli.additions import relayout     # PLI (PLI_RELAYOUT_DRAFT=1, off): block projections relaid out
            relayout.install_draft(loaded.model)
            draft_stack.install_head(loaded)        # PLI (PLI_DRAFT_STACK): draft head relaid out, same bits
    if getattr(model, "_pli_lanes", False):
        from pli.kernels.qwen.dense.v1 import lane_qmm

        lane_qmm.install(loaded.model, rows=lane_qmm.MAX_ROWS, tile=os.environ.get("PLI_LANE_TILE", "1") != "0",
                         wide=True)
        lane_qmm.warm(loaded.model)
        hidden = mx.zeros((1, 16, int(loaded.model.config.hidden_size)), dtype=mx.bfloat16)
        mx.eval(*(a for a in loaded.candidate_logits(hidden) if a is not None))     # the draft head, compiled now
    print(f"[pli] drafter {loaded.path} block={loaded.block_size} bits={drafter_bits or 16}", flush=True)
    return loaded


def reload_drafter(loaded: Any, path: str) -> dict[str, Any]:
    """PLI (16/11/2026, PLI_TASKS=drafter): another DFlash2 drafter loaded into loaded itself, between two requests.

    The new drafter is loaded exactly as at start (same bits, same kernels, PLI_PREFILL_UNPACK_NN marks), then its
    attributes replace those of loaded: the family, its draft head, every stream slot and checkpoint keep pointing at
    the same object. A drafter of another shape (layers read, block, mask, window) is refused before anything changes.
    Returns the old attributes (restore_drafter puts them back). Called on the engine thread, no stream live.
    """

    bits = getattr(loaded, "pli_bits", None)
    if bits is None:
        raise ValueError("this drafter was not loaded by load_drafter")
    new = load_drafter(loaded.target, path, int(bits))
    same = (list(new.model.config.target_layer_ids) == list(loaded.model.config.target_layer_ids)
            and new.block_size == loaded.block_size and new.mask_id == loaded.mask_id and new.window == loaded.window
            and hasattr(new.model, "candidate_selector") == hasattr(loaded.model, "candidate_selector"))
    if not same:
        raise ValueError(f"{path}: another drafter shape than the served one")
    from pli.additions import unpack

    if unpack.active():
        unpack.install_draft(new)
    old = dict(loaded.__dict__)
    loaded.__dict__.clear()
    loaded.__dict__.update(new.__dict__)
    loaded.release_taps()
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
    return old


def restore_drafter(loaded: Any, old: dict[str, Any]) -> None:
    loaded.__dict__.clear()
    loaded.__dict__.update(old)


def install_lane_kernels(model: Any) -> None:
    """Install lane matmul, fused projections and lane attention, compiling every variant before requests arrive."""

    from pli.kernels.qwen.dense.v1 import exact_attention, lane_attention, lane_fuse, lane_qmm

    exact_attention.install()      # verify windows attend query by query, as one-row steps do
    # PLI_LANE_TILE=0 keeps MLX's weight layout without changing results.
    lane_qmm.install(model, rows=lane_qmm.MAX_ROWS, tile=os.environ.get("PLI_LANE_TILE", "1") != "0", wide=True)
    warmed = lane_qmm.warm(model)
    lane_fuse.enabled = True
    fused = lane_fuse.build(model)          # stacks share the weights' memory: no second copy
    lane_fuse.warm(model)
    exact_attention.EXACT_MAX_QUERIES = lane_qmm.MAX_ROWS
    lane_attention.install()
    lane_attention.warm(max_queries=lane_attention.MAX_QUERIES)
    print(f"[pli] lane kernels on: {warmed} matmul shapes warmed, fused projections {fused}", flush=True)


def engine_settings(model: Any) -> dict[str, Any]:
    """Set max_rows to the verification width and max_draft to the drafts each stream may offer per round."""

    width = int(getattr(model, "exact_width", 1) or 1)
    return {"max_rows": width, "max_draft": max(0, width - 1)}


def kernel_version(model: Any) -> str:
    """Names the kernels that computed a prefix snapshot (a snapshot computed by other kernels has other bits)."""

    import hashlib

    model = getattr(model, "inner", model)          # a family model's prefixes are its lane decoder's
    if not getattr(model, "_pli_lanes", False):
        from pli.kernels.qwen.dense.v1 import row_forward, row_matmul

        folder = Path(row_forward.__file__).parent
        parts = [row_matmul.BACKEND.name, f"row_attention={row_forward.ROW_ATTENTION}",
                 *(path.read_text() for path in sorted(folder.glob("*.py")))]
        from pli.kernels.qwen.dense.v1 import exact_attention

        if exact_attention.PLI_ATTENTION:          # PLI: the attention kernel changes the snapshots' bits
            from pli.additions import attention_gemm, attention_m1

            module = attention_gemm if exact_attention.PLI_ATTENTION == "gemm" else attention_m1
            parts += [f"pli_attention={exact_attention.PLI_ATTENTION}", *module.sources().values()]
        return "row-forward-" + hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]
    from pli.kernels.qwen.dense.v1 import (lane_attention, lane_fuse, lane_glue, lane_qmm, lane_widen,
                                                  stream_attention, stream_gdn)

    sources = [lane_qmm._MAIN, lane_qmm._MAIN_TILED, *lane_widen.sources().values(), lane_qmm._XSUM,
               lane_attention._PARTIAL, *stream_attention.sources().values(), lane_attention._MERGE,
               lane_glue._NORM_XS, lane_glue._GDN_PRE, lane_glue._GDN_POST, lane_glue._MLP_ACT,
               *stream_gdn.sources().values(), repr((lane_attention.CHUNK, lane_attention.TILE))]
    if lane_fuse.enabled:
        sources += [text for _, text in sorted(lane_fuse.sources().items())]
    folder = Path(lane_qmm.__file__).parent
    sources.extend(path.read_text() for path in sorted(folder.glob("*.py")))
    sources.extend(path.read_text() for path in sorted(Path(__file__).parent.glob("*.py")))
    return f"qwen-dense-{KERNEL_VERSION}-" + hashlib.sha256("\n".join(sources).encode()).hexdigest()[:12]
