"""Image generation child process (PLI 5): standalone OpenAI HTTP server, one mflux model loaded at a time.

    VENV_MFLUX/bin/python child_image.py --port N --catalogue catalogue.json [--simuler]

Standalone: does not import pli. Standard library only in --simuler mode; in real mode, mflux, mlx, numpy and PIL
are imported on first request (mflux venv). Launched by the supervisor (pli.gen.supervisor), which provides it with
PLI_GEN_DRAPEAU: as long as this file exists, the general model works and the child waits BETWEEN two denoising steps.

Routes : GET /sante, GET /etat, POST /v1/images/generations, POST /v1/images/edits, POST /annuler.

Editing (PLI 5.8.8), POST /v1/images/edits, JSON body (the main process turns the OpenAI multipart form into it,
gen/edit_body.py): « image » (base64 or data URL, or a list of them: the reference images, PNG, JPEG or WebP),
« prompt », and the fields of the generation route (model, size, seed, steps, guidance, negative_prompt, lora, n,
response_format). Classes that edit with the weights they generate with: qwen21 (QwenImage21Edit of mflux, 1 to 10
images, « mask » (transparent = repainted, or without alpha: white = repainted) and « strength » (0 to 1) accepted),
flux3klein (Flux3KleinEdit, 1 to 10 images) and h3image (Pipeline.edit of minimax_h3_mlx, 1 to 16 images, <Picture 1>,
<Picture 2>... in the prompt). Other classes: 400. Without « size » the model takes the size of the reference (qwen21 and
flux3klein: their own rule; h3image: the area of the catalogue « taille » with the aspect of the first image). An edit
never reads its weights from the disk; it loads the editing variant (the loading key changes: generation and editing
reload each other). Optional catalogue keys: « etapes_retouche » (steps of an edit, else « etapes »),
« guidance_retouche » (qwen21: guidance of an edit, else « guidance »; 1 = no negative branch, the mflux CLI default) and
« memoire_go_retouche » (memory need of an edit, else « memoire_go »). A LoRA with « retouche_seule »: true is refused
by the generation route.

Cancellation: POST /annuler (empty body) cancels the running request; 200 {"annulee": true|false}. The child process sees it
at the next wait point (before the first step, between two steps, during the flag wait), releases the model
(MLX cache cleared, the next request reloads) and responds to the cancelled request 499 {"error": {"type": "cancelled"}}. 499
("client closed", nginx usage) rather than 409: the caller gave up, there is no state conflict. The loading of the
model and a denoising step already started are not interrupted.

Catalogue (JSON) :
  {"defaut": "qwen21",
   "modeles": {"qwen21": {"classe": "qwen21|qwen2512|flux3klein|krea2|h3image|zimage", "chemin": "...", "horaire": "linear",
                          "etapes": 40, "guidance": 4.0, "taille": "1024x1024", "quantize": null,
                          "cache_limit_go": 4, "liberer_encodeur": true, "low_ram": false,
                          "cibles": [{"source": "img_in", "modele": "img_in"}]}},
  « stream_disque » (flux3klein, and h3image since PLI 7.6: see « etages » below; default false): the weights of the transformer blocks and of the text encoder layers
  are read from the SSD at each use instead of staying in memory (image_flux_stream.py); « stream_profondeur » (1 to 4,
  default 2): blocks read ahead. Same image, about 4 times less memory, a bit slower. « memoire_go_stream » (default 4):
  memory need in GB when the model runs with disk reads.
  PLI 5.8.1: disk reads on / off, strongest first: the request field « lecture_disque » (true or false; 400 for a model that
  cannot read from the disk), then the « lecture_disque.image » key of the generation config (written into the body by the
  supervisor as « lecture_disque_config », ignored by the models that cannot), then « stream_disque » of the catalogue. A
  request « in memory » (false) that does not fit in the available memory is refused 503 « memoire » (never switched to the
  disk silently). The choice is part of the loading key: a change reloads the model.
  « quantize »: bits passed to mflux at loading (3, 4, 5, 6 or 8; null = weights as is, already quantified or not).
  krea2 (Krea 2 Turbo, mflux 0.24 models/krea2): schedules er_sde (default, « linear » leads there: krea2.py:209-214) or
  euler; 8 steps and guidance 1.0 for Turbo (krea2_generate.py:15-20); the negative prompt is only encoded if
  guidance != 1.0, otherwise refusal 400 rather than an ignored negative.
  zimage (PLI 7.6.10, Z-Image Turbo of Tongyi-MAI, Apache-2.0, mflux 0.24 models/z_image): distilled, no guidance and no
  negative prompt (z_image.py:70-72 forces guidance 0; z_image_turbo_generate.py IGNORED_OPTIONS); 9 steps (the model
  card: 9 steps = 8 forwards), scheduler « linear »; « quantize » at loading as krea2 (the folder holds bf16 weights).
  h3image by stages (PLI 7.6): with disk reads, « etages » (0 to 50, default 0) blocks of the DiT stay in memory once read, or
  as many as « etages_memoire_go » GB hold; the others are read at each step (h3image_stages.py). Edits too.
  h3image (PLI 5.8.7, MiniMax-H3-Image, MLX port felix-ab/minimax-h3-image-mlx): « chemin » = an MLX tier folder
  (config.json, dit/, te/, vae/, tokenizer/), « paquet » = the folder of the minimax_h3_mlx package (pure Python on mlx,
  numpy, PIL and tokenizers, loaded by its path into this child: its own venv is not imported), « surface_min »
  (default 4194304 = 2048x2048, the runner's default: a smaller size is computed on a canvas of this many pixels, same
  aspect, then resized; 1024 = off). Fixed sampler « pdd » of 6 steps without guidance: steps other than 6, guidance
  and negative_prompt are refused (400); LoRA run beside the 4-bit linears (PLI 7.6, gen/h3image_lora.py: kohya or
  diffusers keys); no quantize, no disk reads (the 4-bit DiT stays in memory, as the runner
  does by default for a quantized tier). Waits for the flag before encoding, between two steps and before decoding.
   "lora":    {"lightning-v1": {"chemin": "...", "base": ["qwen21"], "force": 1.0,
                                "horaire": "lightning1", "etapes": 4, "guidance": 1.0, "cibles": []}}}
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

# PLI 7.6.15 (02/12/2026): started with -I from the mflux venv, the child finds its own package (pli.gen.h3image_stages,
# h3image_lora) beside this file, whether or not PLI is installed in that venv (ModuleNotFoundError on 12/02 at 19:18).
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.isdir(os.path.join(_SRC, "pli")) and _SRC not in sys.path:
    sys.path.append(_SRC)
from pli import compat_keys

MAX_WAIT_S = 600.0       # a flag never removed does not block the child forever (like fils_simule)
WAIT_STEP_S = 0.02
BODY_LIMIT = 8 * 1024**2
EDIT_BODY_LIMIT = 112 * 1024**2      # reference images in base64; the main process reads at most 128 MiB (routes.py)
CLASSES = ("qwen21", "qwen2512", "flux3klein", "krea2", "h3image", "zimage")
# classes that edit, with the most reference images: qwen_image_21_edit.py MAX_REFERENCES = 10,
# flux3_reference_images.py MAX_REFERENCES = 10; h3image: 16, the model's limit (the MLX port enforces none)
CLASSES_EDIT = {"qwen21": 10, "flux3klein": 10, "h3image": 16}
MASQUE_EDIT = ("qwen21",)                # mask_image and strength: QwenImage21Edit.generate_image only
SCHEDULES = {"qwen21": ("linear", "lightning1", "lightning2"), "qwen2512": ("linear",), "flux3klein": ("linear",),
            "krea2": ("linear", "er_sde", "euler"), "h3image": ("pdd",), "zimage": ("linear",)}
DEFAULT_SCHEDULE = {"h3image": "pdd"}           # other classes: "linear"
STEPS_H3IMAGE = 6                           # released PDD sampler: 6 steps, no guidance (minimax_h3_mlx/pipeline.py:1-8)
NO_GUIDANCE = ("flux3klein", "h3image", "zimage")     # distilled: no guidance, no negative prompt
GUIDANCE_NEGATIVE = 4.0                        # qwen21 with a negative prompt and a default guidance of 1 (PLI 5.8.9)
TARGET_CLASSES = ("qwen21", "qwen2512")       # additional LoRA targets: see _cibles_ajoutees
QUANTIFICATIONS = (3, 4, 5, 6, 8)
MIN_SIZE, MAX_SIZE, SIZE_STEP = 256, 2048, 16
GB = 1024**3
# memory need (GB) per class, measured on an M1 Ultra 64 GB (peak fingerprint); « memoire_go » of the model replaces it
# krea2: measured on 11/13/2026 (krea2-essai1, 1024x1024, 8 steps, quantize 8): child peak fingerprint 28.2 to 28.4 GB
# (MLX peak 27.7 to 28.1 GiB with LoRA), hence 29 GB.
STREAM_MEMORY_GB = 4.0     # flux3klein with disk reads: MLX peak measured 1.9 GiB (11/18/2026) + margin; « memoire_go_stream » replaces it
# h3image: measured on 11/17/2026 (h3i-essai2, 4-bit tier, 2048x2048 canvas, 6 steps, DiT in memory): peak footprint
# 15.9 GB (MLX peak 12.7 GB), 152 s; hence 17 GB.
# zimage: estimate before the first measure (6B DiT and Qwen3-4B encoder quantized to 8 bits at loading, bf16 read first)
CLASS_MEMORY_GB = {"qwen21": 26.0, "qwen2512": 34.0, "flux3klein": 16.0, "krea2": 29.0, "h3image": 17.0,
                     "zimage": 24.0}


class Cancelled(Exception):
    """The current request was cancelled by POST /annuler: response 499."""


class RequestError(Exception):
    def __init__(self, code: int, message: str, type_: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.code, self.message, self.type = code, message, type_


# ---------------------------------------------------------------- catalogue

def private_catalog():
    """The gen/private_catalog.py module, loaded by its path: this child does not import pli (other venv)."""

    import importlib.util
    import sys
    name = "_pli_catalogue_prive"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "private_catalog.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def library():
    """The gen/lora_library.py module (downloadable LoRA), loaded by its path like catalogue_prive."""

    import importlib.util
    import sys
    name = "_pli_lora_bibliotheque"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_library.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module                        # before the execution: the dataclasses look their module up
        spec.loader.exec_module(module)
    return sys.modules[name]


def flux_stream():
    """The gen/image_flux_stream.py module (weights streamed from the SSD), loaded by its path like catalogue_prive."""

    import importlib.util
    import sys
    name = "_pli_image_flux_stream"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_flux_stream.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def h3image_paquet(directory: str):
    """The minimax_h3_mlx package (felix-ab/minimax-h3-image-mlx) loaded by its folder: it only imports mlx, numpy, PIL
    and tokenizers, which the mflux venv has (same mlx version); its own venv is not put on sys.path.
    Returns (pipeline, weights, layout) modules."""

    import importlib
    import importlib.util
    import sys
    name = "minimax_h3_mlx"
    if name not in sys.modules:
        init = os.path.join(directory, "__init__.py")
        if not os.path.isfile(init):
            raise RuntimeError(f"h3image: package minimax_h3_mlx not found in {directory}")
        spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[directory])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return (importlib.import_module(name + ".pipeline"), importlib.import_module(name + ".weights"),
            importlib.import_module(name + ".layout"))


def ensure_library(cat: dict[str, Any], plan: "Plan", environ=os.environ):
    """Downloads the LoRA of the request that come from the library and are not in its cache (503 when offline).
    Returns the lease on them (context manager, to close when the generation is over): while it is held, no eviction
    deletes these files. The calling thread of the HTTP server does the download; the server has one thread per
    connection and the engine's lock is only taken by the generation, so the other routes stay served."""

    b = library()
    try:
        return b.borrow_request(cat["lora"], [name for name, _ in plan.loras], environ)
    except b.LibraryError as exc:
        raise RequestError(exc.code, exc.message, "lora") from None


def load_catalog(path: str, environ=os.environ) -> dict[str, Any]:
    """The JSON catalogue, plus the private LoRAs of PLI_GEN_CATALOGUE_PRIVE (gen/private_catalog.py), then validated."""

    with open(path, encoding="utf-8") as f:
        c = compat_keys.english(json.load(f), path)
    if isinstance(c, dict):
        private_catalog().merge(c, "image", environ)
        library().merge(c, "image", environ)      # library LoRA (never replaces a configured name)
    return validate_catalog(c)


def validate_catalog(c: dict[str, Any]) -> dict[str, Any]:
    c = compat_keys.english(c, warn=False)
    models, loras = c.get("models"), c.get("lora", {})
    if not isinstance(models, dict) or not models:
        raise ValueError("catalogue: « modeles » key missing or empty")
    if not isinstance(loras, dict):
        raise ValueError("catalogue: « lora » must be an object")
    for name, m in models.items():
        if m.get("class") not in CLASSES:
            raise ValueError(f"model {name}: class {m.get('class')!r} unknown (expected: {', '.join(CLASSES)})")
        if not m.get("path"):
            raise ValueError(f"model {name}: « chemin » missing")
        for key in ("memory_gb", "edit_memory_gb"):
            if key in m and (isinstance(m[key], bool) or not isinstance(m[key], (int, float)) or m[key] <= 0):
                raise ValueError(f"model {name}: « {key} » must be a positive number of GB")
        if "edit_steps" in m:
            e = m["edit_steps"]
            if isinstance(e, bool) or not isinstance(e, int) or not 1 <= e <= 200:
                raise ValueError(f"model {name}: « etapes_retouche » must be an integer from 1 to 200")
            if m["class"] not in CLASSES_EDIT:
                raise ValueError(f"model {name}: « etapes_retouche » for a class that does not edit ({m['class']})")
        if "edit_guidance" in m:
            g = m["edit_guidance"]
            if m["class"] not in CLASSES_EDIT or m["class"] in NO_GUIDANCE:
                raise ValueError(f"model {name}: « guidance_retouche » for a class that does not edit with guidance")
            if isinstance(g, bool) or not isinstance(g, (int, float)) or g < 1:
                raise ValueError(f"model {name}: « guidance_retouche » must be a number of at least 1")
        if m.get("scheduler", DEFAULT_SCHEDULE.get(m["class"], "linear")) not in SCHEDULES[m["class"]]:
            raise ValueError(f"model {name}: schedule {m['scheduler']!r} not supported for {m['class']}")
        _read_size(m.get("size", "1024x1024"))
        if m.get("targets") and m["class"] not in TARGET_CLASSES:
            raise ValueError(f"model {name}: unhandled extra LoRA targets for {m['class']}")
        if m.get("quantize") is not None and m["quantize"] not in QUANTIFICATIONS:
            raise ValueError(f"model {name}: quantize {m['quantize']!r} (expected null or {QUANTIFICATIONS})")
        if "stream_disk" in m:
            if not isinstance(m["stream_disk"], bool):
                raise ValueError(f"model {name}: « stream_disque » must be true or false")
            if m["stream_disk"] and m["class"] not in ("flux3klein", "h3image"):
                raise ValueError(f"model {name}: « stream_disque » only exists for the flux3klein and h3image classes")
            if m["stream_disk"] and (m.get("low_ram") or m.get("quantize") is not None):
                raise ValueError(f"model {name}: « stream_disque » excludes « low_ram » and « quantize »")
        if m.get("precision") is not None and (m["class"] != "zimage" or m["precision"] != "float16"):
            raise ValueError(f"model {name}: « precision » (float16) only exists for the zimage class")
        if m["class"] == "h3image":
            if not m.get("paquet"):
                raise ValueError(f"model {name}: « paquet » (folder of the minimax_h3_mlx package) missing for h3image")
            if m.get("quantize") is not None or m.get("low_ram"):
                raise ValueError(f"model {name}: h3image takes neither « quantize » nor « low_ram » (the tier is already quantized)")
            if m.get("steps", STEPS_H3IMAGE) != STEPS_H3IMAGE:
                raise ValueError(f"model {name}: h3image has a fixed sampler of {STEPS_H3IMAGE} steps")
            # PLI 7.6 (lot 6): by stages, the blocks kept when the DiT reads from the disk (h3image_stages.py)
            et = m.get("stages", 0)
            if isinstance(et, bool) or not isinstance(et, int) or not 0 <= et <= 50:
                raise ValueError(f"model {name}: « etages » must be an integer from 0 to 50 (blocks kept in memory)")
            if "stages_memory_gb" in m and (isinstance(m["stages_memory_gb"], bool)
                                             or not isinstance(m["stages_memory_gb"], (int, float)) or m["stages_memory_gb"] < 0):
                raise ValueError(f"model {name}: « etages_memoire_go » must be a number of GB (0 or more)")
            surface = m.get("surface_min", 4_194_304)
            if isinstance(surface, bool) or not isinstance(surface, int) or not 1024 <= surface <= 4096 * 4096:
                raise ValueError(f"model {name}: « surface_min » must be an integer from 1024 to 16777216 pixels")
        if "stream_memory_gb" in m and not (isinstance(m["stream_memory_gb"], (int, float)) and m["stream_memory_gb"] > 0):
            raise ValueError(f"model {name}: « memoire_go_stream » must be a positive number of GB")
        if "stream_depth" in m and (isinstance(m["stream_depth"], bool)
                                         or not isinstance(m["stream_depth"], int) or not 1 <= m["stream_depth"] <= 4):
            raise ValueError(f"model {name}: « stream_profondeur » must be an integer from 1 to 4")
    for name, lo in loras.items():
        if not lo.get("path"):
            raise ValueError(f"LoRA {name}: « chemin » missing")
        bases = lo.get("base")
        bases = [bases] if isinstance(bases, str) else bases
        if not bases or any(b not in models for b in bases):
            raise ValueError(f"LoRA {name}: 'base' must name models from the catalog")
        # PLI 6.2 (Nicolas, 25/11/2026): a LoRA made for one model fits every variant of the same class (krea2 and
        # krea2q48 share the architecture, only the stored precision differs); a model with "lora": false opts out
        bases = list(bases)
        for b in list(bases):
            for other, mm in models.items():
                if other not in bases and mm.get("class") == models[b].get("class") and mm.get("lora", True) is not False:
                    bases.append(other)
        lo["base"] = bases
        if "edit_only" in lo and not isinstance(lo["edit_only"], bool):
            raise ValueError(f"LoRA {name}: « retouche_seule » must be true or false")
        if lo.get("edit_only") and any(models[b]["class"] not in CLASSES_EDIT for b in bases):
            raise ValueError(f"LoRA {name}: « retouche_seule » on a base that does not edit")
        for b in bases:
            h = lo.get("scheduler")
            if h is not None and h not in SCHEDULES[models[b]["class"]]:
                raise ValueError(f"LoRA {name}: unhandled schedule {h!r} for {b}")
            if lo.get("targets") and models[b]["class"] not in TARGET_CLASSES:
                raise ValueError(f"LoRA {name}: unhandled extra targets for {models[b]['class']}")
        d = lo.get("defaults", {})
        if not isinstance(d, dict) or set(d) - {"passes", "size", "guidance"}:
            raise ValueError(f"LoRA {name}: « defauts »: passes, taille, guidance only")
        if "passes" in d and (isinstance(d["passes"], bool) or not isinstance(d["passes"], int) or not 1 <= d["passes"] <= 200):
            raise ValueError(f"LoRA {name}: defauts.passes: integer between 1 and 200")
        if "size" in d:
            _read_size(d["size"])
    default = c.get("default") or next(iter(models))
    if default not in models:
        raise ValueError(f"catalog: default {default!r} missing from models")
    c["default"] = default
    c["lora"] = loras
    return c


def _read_size(text: Any) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", str(text))
    if not m:
        raise RequestError(400, f"size {text!r}: expected 'WIDTHxHEIGHT', e.g. 1024x1024")
    w, h = int(m.group(1)), int(m.group(2))
    for v in (w, h):
        if not MIN_SIZE <= v <= MAX_SIZE or v % SIZE_STEP:
            raise RequestError(400, f"size {text!r}: sides between {MIN_SIZE} and {MAX_SIZE}, multiples of {SIZE_STEP}")
    return w, h


# ---------------------------------------------------------------- request

@dataclass
class Plan:
    model: str
    loras: list[tuple[str, float]]
    scheduler: str
    steps: int
    guidance: float
    width: int
    hauteur: int
    seed: int
    prompt: str
    negative: str | None
    stream: bool = False                  # the weights are read from the disk (PLI 5.8.1: request, config key or catalogue)
    edit: bool = False                # PLI 5.8.8: POST /v1/images/edits (largeur = hauteur = 0: size of the reference)
    references: list[bytes] = field(default_factory=list, repr=False)    # PNG, JPEG or WebP files
    masque: bytes | None = field(default=None, repr=False)
    force_edit: float | None = None   # « strength » (qwen21)
    guidance_auto: str | None = None      # PLI 5.8.9: why the guidance was raised (« negative_prompt »), shown in « pli »
    # PLI 6.2 (Nicolas, 25/11/2026 22:28: the engine never forces a rendering mode, the user chooses it): minimum area of
    # the canvas the image is drawn on before it is shrunk to the size asked; None = the catalogue's default (h3image:
    # « surface_min », 2048x2048 unless set; others: the size asked), 0 = native (drawn at the size asked)
    canvas: int | None = None

    @property
    def key(self) -> tuple:
        """Loading key: model + LoRA and forces (order irrelevant) + disk reads + editing variant. Schedule, steps and
        seed do not reload."""

        return (self.model, tuple(sorted(self.loras)), self.stream, self.edit)


def _number(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RequestError(400, f"{name} : nombre attendu")
    return float(v)


SIGNATURES_IMAGE = ((b"\x89PNG\r\n\x1a\n", "PNG"), (b"\xff\xd8\xff", "JPEG"))


def decoder_image(value: Any, name: str) -> bytes:
    """A reference image or mask of an edit: base64 text or data URL -> PNG, JPEG or WebP bytes (400 otherwise)."""

    if isinstance(value, dict):                       # {"image_url": "data:..."} or {"b64_json": "..."} (OpenAI JSON forms)
        value = value.get("image_url") or value.get("b64_json")
        if isinstance(value, dict):
            value = value.get("url")
    if not isinstance(value, str) or not value.strip():
        raise RequestError(400, f"{name}: base64 text or data URL expected")
    text = value.strip()
    if text.startswith("data:"):
        header, _, text = text.partition(",")
        if ";base64" not in header:
            raise RequestError(400, f"{name}: data URL in base64 expected")
    elif text.startswith(("http://", "https://", "/", "~")):
        raise RequestError(400, f"{name}: the image itself is expected (base64), not a URL or a path")
    try:
        nbytes = base64.b64decode("".join(text.split()), validate=True)
    except ValueError:
        raise RequestError(400, f"{name}: invalid base64") from None
    if not any(nbytes.startswith(s) for s, _ in SIGNATURES_IMAGE) and not (nbytes[:4] == b"RIFF" and nbytes[8:12] == b"WEBP"):
        raise RequestError(400, f"{name}: PNG, JPEG or WebP image expected")
    return nbytes


def images_of(request: dict[str, Any], cap: int) -> list[bytes]:
    """The reference images of an edit: « image » (one or a list) or « images » (a list), 1 to plafond of them."""

    if request.get("image") is not None and request.get("images") is not None:
        raise RequestError(400, "image and images: give one of them")
    raw = request.get("image") if request.get("image") is not None else request.get("images")
    if raw is None or raw == [] or raw == "":
        raise RequestError(400, "image: at least one reference image is required to edit")
    listing = raw if isinstance(raw, list) else [raw]
    if len(listing) > cap:
        raise RequestError(400, f"image: at most {cap} reference images for this model, got {len(listing)}")
    return [decoder_image(v, f"image {i + 1}") for i, v in enumerate(listing)]


CANVAS_MAX = 4096 * 4096        # a canvas of 16 M pixels at most (h3image « surface_min » has the same bound)


def read_canvas(value: Any) -> int | None:
    """PLI 6.2: the request's « canvas »: absent or null (the catalogue's default), "forcerendersize" (PLI 7.0.1, Nicolas
    26/11; "native" and "natif" kept: 0, drawn at the size asked, never on a larger canvas),
    "WIDTHxHEIGHT" or a number of pixels (the minimum area of the canvas, its aspect being the size asked's)."""

    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("forcerendersize", "force-render-size", "native", "natif"):
            return 0
        m = re.fullmatch(r"(\d+)x(\d+)", text)
        if m:
            aire = int(m.group(1)) * int(m.group(2))
        elif text.isdigit():
            aire = int(text)
        else:
            raise RequestError(400, f"canvas {value!r}: \"forcerendersize\", \"WIDTHxHEIGHT\" or a number of pixels expected")
    elif isinstance(value, int) and not isinstance(value, bool):
        aire = value
    else:
        raise RequestError(400, f"canvas {value!r}: \"forcerendersize\", \"WIDTHxHEIGHT\" or a number of pixels expected")
    if not 1024 <= aire <= CANVAS_MAX:
        raise RequestError(400, f"canvas {value!r}: an area from 1024 to {CANVAS_MAX} pixels")
    return aire


def drawing_canvas(plan: "Plan") -> tuple[int, int] | None:
    """PLI 6.2: (width, height) to draw at for an engine without a canvas rule of its own (all but h3image), or None
    (drawn at the size asked): only a canvas larger than the size asked changes anything."""

    if not plan.canvas or not plan.width or plan.canvas <= plan.width * plan.hauteur:
        return None
    w, h = plan.width, plan.hauteur
    ratio = w / h
    width = (plan.canvas * ratio) ** 0.5
    pas = SIZE_STEP
    lw = int(-(-width // pas) * pas)                      # rounded up: the canvas holds at least the area asked
    lh = int(-(-(width / ratio) // pas) * pas)
    return lw, lh


def resolve(request: dict[str, Any], cat: dict[str, Any], edit: bool = False) -> Plan:
    prompt = request.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RequestError(400, "prompt: non-empty text expected")
    model_name = request.get("model") or cat["default"]
    m = cat["models"].get(model_name)
    if m is None:
        raise RequestError(400, f"model {model_name!r} not in catalog (available: {', '.join(cat['models'])})")
    if edit and m["class"] not in CLASSES_EDIT:
        capables = [n for n, x in cat["models"].items() if x["class"] in CLASSES_EDIT]
        raise RequestError(400, f"model {model_name} ({m['class']}) cannot edit images "
                                 f"(models that edit: {', '.join(capables) or 'none'})", "retouche_impossible")
    if request.get("n", 1) != 1:
        raise RequestError(400, "n: only value 1 is supported (one model, one image per request)")
    if request.get("response_format", "b64_json") != "b64_json":
        raise RequestError(400, "response_format: only b64_json is supported")
    classe = m["class"]
    can_read_disk = classe in ("flux3klein", "h3image") and not m.get("low_ram") and m.get("quantize") is None
    force = request.get("disk_read")
    if force is not None and not isinstance(force, bool):
        raise RequestError(400, "lecture_disque: true (weights read from the disk) or false (in memory) expected")
    if force and not can_read_disk:
        raise RequestError(400, f"lecture_disque: model {model_name} cannot read its weights from the disk "
                                 "(flux3klein without low_ram or quantize, h3image)")
    if force and edit and classe != "h3image":
        raise RequestError(400, "lecture_disque: an edit keeps its weights in memory (true not supported on /v1/images/edits)")
    config = request.get("disk_read_config")        # « lecture_disque.image » key of the config, put by the supervisor
    if force is None and isinstance(config, bool):
        force = config
    stream = can_read_disk and (not edit or classe == "h3image") and (
        bool(m.get("stream_disk", False)) if force is None else force)

    loras: list[tuple[str, float]] = []
    steps_model = m.get("edit_steps", m.get("steps", 0)) if edit else m.get("steps", 0)
    scheduler, steps, guidance = (m.get("scheduler", DEFAULT_SCHEDULE.get(classe, "linear")), int(steps_model or 0),
                                 m.get("edit_guidance", m.get("guidance")) if edit else m.get("guidance"))
    impose_steps = impose_guidance = None
    raw = request.get("lora") or []
    if not isinstance(raw, list):
        raise RequestError(400, "lora: list expected, e.g. [{\"nom\": \"...\", \"force\": 1.0}]")
    vus: set[str] = set()
    schedule_lora = None
    defaults: dict[str, Any] = {}           # default settings from the first LoRA providing them ("defauts")
    for item in raw:
        name, force = (item, None) if isinstance(item, str) else (item.get("name"), item.get("force")) if isinstance(item, dict) else (None, None)
        lo = cat["lora"].get(name) if isinstance(name, str) else None
        if lo is None:
            raise RequestError(400, f"LoRA {name!r} hors catalogue (disponibles : {', '.join(cat['lora']) or 'aucun'})")
        if name in vus:
            raise RequestError(400, f"LoRA {name} given twice")
        vus.add(name)
        if model_name not in lo["base"]:
            raise RequestError(400, f"LoRA {name} incompatible with {model_name} (bases: {', '.join(lo['base'])})")
        if lo.get("edit_only") and not edit:
            raise RequestError(400, f"LoRA {name} only works on an edit (POST /v1/images/edits with the reference image)")
        force = float(lo.get("force", 1.0)) if force is None else _number(force, f"lora {name} : force")
        loras.append((name, force))
        for key, value in (lo.get("defaults") or {}).items():
            defaults.setdefault(key, value)
        if lo.get("scheduler"):
            if schedule_lora not in (None, lo["scheduler"]):
                raise RequestError(400, f"LoRA {name}: schedule {lo['scheduler']} conflicts with {schedule_lora}")
            schedule_lora = scheduler = lo["scheduler"]
            if lo.get("steps"):
                steps = impose_steps = int(lo["steps"])
            if lo.get("guidance") is not None:
                guidance = impose_guidance = float(lo["guidance"])

    if request.get("steps") is not None:
        s = _number(request["steps"], "steps")
        if s != int(s) or not 1 <= s <= 200:
            raise RequestError(400, "steps: integer between 1 and 200")
        if impose_steps is not None and int(s) != impose_steps:
            raise RequestError(400, f"steps: schedule {scheduler} requires {impose_steps} steps")
        steps = int(s)
    elif defaults.get("passes") and impose_steps is None:
        steps = int(defaults["passes"])
    if classe == "h3image":
        if request.get("steps") is not None and steps != STEPS_H3IMAGE:
            raise RequestError(400, f"steps: h3image has a fixed sampler of {STEPS_H3IMAGE} steps")
        steps = STEPS_H3IMAGE
    if request.get("guidance") is None and defaults.get("guidance") is not None and impose_guidance is None \
            and classe not in NO_GUIDANCE:
        guidance = float(defaults["guidance"])
    if request.get("guidance") is not None:
        if classe in NO_GUIDANCE:
            raise RequestError(400, f"guidance: {classe} (distilled) has no guidance")
        g = _number(request["guidance"], "guidance")
        if g < 0:
            raise RequestError(400, "guidance: positive number expected")
        if impose_guidance is not None and g != impose_guidance:
            raise RequestError(400, f"guidance : l'horaire {scheduler} impose {impose_guidance:g}")
        guidance = g
    if steps <= 0:
        steps = 16
    negative = request.get("negative_prompt") or None
    if negative is not None and (classe in NO_GUIDANCE or not isinstance(negative, str)):
        raise RequestError(400, "negative_prompt: text, and not supported by flux3klein, h3image and zimage")
    if negative is not None and classe == "krea2" and (guidance is None or float(guidance) == 1.0):
        # Krea2PromptEncoder only encodes the negative branch if guidance != 1.0 (krea2_generate.py:21-28)
        raise RequestError(400, "negative_prompt: Krea 2 ignores it with guidance 1.0; set guidance different from 1")
    guidance_auto = None
    if negative is not None and classe == "qwen21" and (guidance is None or float(guidance) <= 1.0):
        # PLI 5.8.9: qwen21 only runs its negative branch with guidance > 1 (qwen_image_21.py:107,
        # qwen_image_21_edit.py:132): a default guidance of 1 becomes the guidance of the catalogue if above 1, else 4
        # (twice the time: two passes per step). A guidance of 1 asked by the request or imposed by a LoRA schedule is kept,
        # so the negative prompt would be ignored: 400.
        if request.get("guidance") is not None:
            raise RequestError(400, "negative_prompt: qwen21 ignores it with guidance 1; give guidance > 1 or no guidance")
        if impose_guidance is not None:
            raise RequestError(400, f"negative_prompt: the {scheduler} schedule of the LoRA imposes guidance "
                                     f"{impose_guidance:g}, which ignores it (generate without that LoRA)")
        g_cat = m.get("guidance")
        guidance = float(g_cat) if isinstance(g_cat, (int, float)) and float(g_cat) > 1 else GUIDANCE_NEGATIVE
        guidance_auto = "negative_prompt"
    seed = request.get("seed")
    if seed is None:
        seed = random.randrange(2**31)
    elif isinstance(seed, bool) or not isinstance(seed, int):
        raise RequestError(400, "seed: integer expected")
    if not edit:
        w, h = _read_size(request.get("size") or defaults.get("size") or m.get("size", "1024x1024"))
        return Plan(model_name, loras, scheduler, steps, float(guidance) if guidance is not None else 1.0, w, h, seed,
                    prompt, negative, stream, guidance_auto=guidance_auto, canvas=read_canvas(request.get("canvas")))
    # editing: no « size » = size of the reference (catalogue « taille » and LoRA defaults are for generations)
    w, h = _read_size(request["size"]) if request.get("size") else (0, 0)
    references = images_of(request, CLASSES_EDIT[classe])
    masque = request.get("mask")
    force_edit = request.get("strength")
    if classe not in MASQUE_EDIT and (masque is not None or force_edit is not None):
        raise RequestError(400, f"mask and strength: not supported by {classe} (qwen21 only)")
    if masque is not None:
        masque = decoder_image(masque, "mask")
    if force_edit is not None:
        force_edit = _number(force_edit, "strength")
        if not 0 < force_edit <= 1:
            raise RequestError(400, "strength: number in (0, 1] expected (1 = the reference is only a condition)")
    if classe == "qwen21":
        # QwenImage21Edit.generate_image: linear or viggle_turbo schedule only, sides multiples of 32, >= 2 steps,
        # guidance >= 1 (qwen_image_21_edit.py, qwen_image21_latent_creator.py validate)
        if scheduler != "linear":
            raise RequestError(400, f"schedule {scheduler}: the qwen21 edit runs the linear schedule only "
                                     "(Lightning LoRA are for generations)")
        if w % 32 or h % 32:
            raise RequestError(400, "size: the qwen21 edit needs sides that are multiples of 32")
        if steps < 2:
            raise RequestError(400, "steps: the qwen21 edit needs at least 2 steps")
        if guidance is not None and float(guidance) < 1:
            raise RequestError(400, "guidance: the qwen21 edit needs a guidance of at least 1")
    return Plan(model_name, loras, scheduler, steps, float(guidance) if guidance is not None else 1.0, w, h, seed, prompt,
                negative, False, True, references, masque, force_edit, guidance_auto, read_canvas(request.get("canvas")))


# ---------------------------------------------------------------- memory (copied from supervisor.py: the child is standalone)

def analyser_vm_stat(text: str) -> int:
    """Recoverable memory in bytes according to vm_stat: free + inactive + speculative + purgeable pages."""

    size = re.search(r"page size of (\d+) bytes", text)
    if not size:
        raise ValueError("taille de page absente de vm_stat")
    pages = 0
    for line in text.splitlines():
        m = re.match(r"\s*Pages (free|inactive|speculative|purgeable):\s+(\d+)\.?\s*$", line)
        if m:
            pages += int(m.group(2))
    return pages * int(size.group(1))


def system_available_memory() -> int:
    if shutil.which("vm_stat"):
        output = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10, check=True,
                                env={**os.environ, "LC_ALL": "C"}).stdout
        return analyser_vm_stat(output)
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("available memory unreadable")


def need_gb(cat: dict[str, Any], model_name: str, stream: bool = False, edit: bool = False) -> float:
    m = cat["models"][model_name]
    if stream and m["class"] == "h3image" and "stream_memory_gb" not in m:
        # PLI 7.6 (estimate, to measure): the resident need less the 10 GB of blocks, plus the blocks kept (0.2 GB each)
        # and the ones read ahead
        guard = float(m["stages_memory_gb"]) if m.get("stages_memory_gb") is not None else 0.22 * int(m.get("stages", 0))
        return round(CLASS_MEMORY_GB["h3image"] - 10.0 + 1.0 + guard, 1)
    if stream:
        return float(m.get("stream_memory_gb", STREAM_MEMORY_GB))
    default = m.get("memory_gb", CLASS_MEMORY_GB[m["class"]])
    return float(m.get("edit_memory_gb", default) if edit else default)


# ---------------------------------------------------------------- preemption

# --- Equite (verbatim copy in child_audio.py and child_image.py, which run as scripts; edit pli/server/fairness.py first) ---
class Fairness:
    """Work that keeps yielding ends up working through (Nicolas, 25/11/2026 0 h 43 and 0 h 51).

    Each time the work yields (a video paused for the general model, a background prompt preempted for a foreground
    request) it gains a point. From ``points`` points on it no longer yields at once: it goes on for a time slice, then
    yields; the next slice is twice as long (up to ``tranche_max_s``). A voice (video: PLI_GEN_DRAPEAU_VOIX) and a
    level-1 request (text) always take the place at once. ``<PREFIX>=0`` turns this off.
    """

    def __init__(self, points: int = 3, slice_s: float = 30.0, slice_max_s: float = 600.0, active: bool = True) -> None:
        self.threshold, self.slice_max_s, self.active = max(0, int(points)), float(slice_max_s), bool(active)
        self.points, self.slice_s, self.start = 0, float(slice_s), None
        self.slice_finished = False

    @classmethod
    def from_env(cls, prefix: str = "PLI_GEN_EQUITE") -> "Fairness":
        """PLI_GEN_EQUITE (video) or PLI_EQUITE (text), with _POINTS, _TRANCHE_S and _TRANCHE_MAX_S."""

        env = os.environ
        if prefix == "PLI_EQUITE":
            return cls(int(env.get("PLI_EQUITE_POINTS", "3")), float(env.get("PLI_EQUITE_TRANCHE_S", "30")),
                       float(env.get("PLI_EQUITE_TRANCHE_MAX_S", "600")), env.get("PLI_EQUITE", "1") != "0")
        return cls(int(env.get("PLI_GEN_EQUITE_POINTS", "3")), float(env.get("PLI_GEN_EQUITE_TRANCHE_S", "30")),
                   float(env.get("PLI_GEN_EQUITE_TRANCHE_MAX_S", "600")), env.get("PLI_GEN_EQUITE", "1") != "0")

    def pause_wanted(self, general: bool, voice: bool, paused: bool, now: float) -> bool:
        if voice:
            return True
        if not general:
            self.start, self.slice_finished = None, False
            return False
        if paused:
            return True                                  # paused until the general model is idle
        if not self.active or self.points < self.threshold:
            return True
        if self.start is None:
            self.start = now                       # the job works through this slice
        if now - self.start < self.slice_s:
            return False
        self.slice_finished = True
        return True

    def pause_started(self, voice: bool) -> None:
        if voice:
            return
        self.points += 1
        self.start = None
        if self.slice_finished:                            # a slice was used: the next one is twice as long
            self.slice_s = min(self.slice_s * 2, self.slice_max_s)
            self.slice_finished = False

    def view(self) -> dict:
        return {"points": self.points, "slice_s": round(self.slice_s, 1), "privilege": self.active and self.points >= self.threshold}
# --- end of the Equite copy ---



def wait_flag(flag: str, *, max_s: float = MAX_WAIT_S, pas: float = WAIT_STEP_S, halt=None) -> int:
    """Waits while the flag file exists; returns the number of waiting steps (0 if the path is free).
    arret() vrai interrompt l'attente."""

    if not flag:
        return 0
    start, n = time.monotonic(), 0
    while os.path.exists(flag) and time.monotonic() - start < max_s:
        if halt is not None and halt():
            break
        n += 1
        time.sleep(pas)
    return n


# ---------------------------------------------------------------- activity (supervisor /health, event log)

# --- Activity (verbatim copy in child_audio.py and child_image.py; edit pli/gen/activity.py first) ---
class Activity:
    EVENT_STEP_S = 1.0
    SORTIES = {"chargement": "gen_load_end", "fusion_lora": "gen_lora_end"}
    INPUTS = {"chargement": "gen_load_start", "fusion_lora": "gen_lora_start", "calcule": "gen_start"}

    def __init__(self, family: str, events_path: str | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.family = family
        self.path = os.environ.get("PLI_EVENTS", "").strip() if events_path is None else events_path
        self._h = clock
        self._lock = threading.Lock()
        self._d: dict[str, Any] = {"state": "pret", "task": None, "real_model": None, "model_path": None,
                                   "voice": None, "lora": [], "step": None, "since": clock(), "req": None,
                                   "stt_model": None}           # PLI 7.6: the transcription model held beside the voice
        self._start_request = clock()
        self._start_state = clock()
        self._last_step = 0.0

    def view(self) -> dict[str, Any]:
        with self._lock:
            d = dict(self._d)
            d["lora"] = list(d["lora"])
            d["step"] = dict(d["step"]) if d["step"] else None
            return d

    def request(self, req: str | None, task: str, real_model: str | None = None, model_path: str | None = None,
                lora: Any = (), voice: str | None = None) -> str:
        """A request starts: its task and the model that will work. Returns its identifier."""

        with self._lock:
            req = req or "gen-" + uuid.uuid4().hex[:12]
            self._d.update(req=req, task=task, real_model=real_model, model_path=model_path, voice=voice,
                           lora=list(lora), step=None)
            self._start_request = self._h()
            self._last_step = 0.0
        return req

    def stt(self, name: str | None) -> None:
        """PLI 7.6: the transcription model loaded in the child (None: none); the dashboard shows it as its own card."""

        with self._lock:
            self._d["stt_model"] = name

    def model(self, reel: str | None, path: str | None = None, lora: Any = (), voice: str | None = None) -> None:
        """The model really loaded in the child (None: nothing loaded)."""

        with self._lock:
            self._d.update(real_model=reel, model_path=path, lora=list(lora), voice=voice)

    def state(self, new: str, step: dict[str, Any] | None = None) -> None:
        with self._lock:
            old, now = self._d["state"], self._h()
            duration = now - self._start_state
            if old == new:
                if step is not None:
                    self._d["step"] = step
                return
            self._d.update(state=new, since=now, step=step)
            self._start_state = now
        if old in self.SORTIES:
            self._ev(self.SORTIES[old], duration=duration)
        if new in self.INPUTS:
            self._ev(self.INPUTS[new])

    def step(self, name: str, done: int, total: int | None = None) -> None:
        with self._lock:
            self._d["step"] = {"name": name, "done": int(done), "total": None if total is None else int(total)}
            now = self._h()
            if now - self._last_step < self.EVENT_STEP_S:
                return
            self._last_step = now
        self._ev("gen_step")

    def end(self, job_status: str = "ok", **champs: Any) -> None:
        """The request ends: ok, annulee, refusee or echec (champs: octets, type...)."""

        with self._lock:
            old, now = self._d["state"], self._h()
            state_duration, duration = now - self._start_state, now - self._start_request
            context = dict(self._d)
            self._d.update(state="pret", since=now, step=None, req=None)
            self._start_state = now
        if old in self.SORTIES:
            self._ev(self.SORTIES[old], context, duration=state_duration, interrompu=True)
        action = {"ok": "gen_done", "annulee": "gen_cancelled", "refusee": "gen_refused"}.get(job_status, "gen_failed")
        self._ev(action, context, duration=duration, **champs)

    @contextmanager
    def follow(self, req: str | None, task: str, **model: Any):
        """One request from start to end: the exception that leaves the block decides how it ends (the caller calls
        fin("ok", octets=...) itself when it has the size; otherwise the end of the block does)."""

        self.request(req, task, **model)
        try:
            yield self
        except BaseException as exc:
            if self.view()["req"] is not None:
                name = type(exc).__name__
                if name == "Cancelled":
                    self.end("annulee")
                elif name in ("InsufficientMemory", "ClientError", "RequestError"):
                    self.end("refusee", type=getattr(exc, "type", None) or ("memoire" if name == "InsufficientMemory" else "requete"))
                else:
                    self.end("echec", type=name)
            raise
        else:
            if self.view()["req"] is not None:
                self.end("ok")

    def _ev(self, action: str, context: dict[str, Any] | None = None, **champs: Any) -> None:
        if not self.path:
            return
        try:
            c = context or self.view()
            d: dict[str, Any] = {"t": round(self._h(), 3), "m": c["real_model"] or "", "a": action, "req": c["req"],
                                 "family": self.family, "task": c["task"], "real_model": c["real_model"],
                                 "lora": c["lora"]}
            if action == "gen_step":
                d["step"] = c["step"]
            for key, value in champs.items():
                d[key] = round(value, 3) if isinstance(value, float) else value
            line = json.dumps({k: v for k, v in d.items() if v is not None}, ensure_ascii=False,
                               separators=(",", ":")) + "\n"
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
        except Exception:  # noqa: BLE001 - the log never makes a request fail
            pass
# --- end of Activity ---


def short_path(path: str | None) -> str | None:
    """Short name of a model: a folder of the machine by its last name only, a repository as is."""

    if not path:
        return None
    return os.path.basename(path.rstrip("/")) if path.startswith(("/", "~")) else path


def request_id(en_tetes) -> str | None:
    """X-PLI-Req header of the supervisor (the identifier of the events), if it looks like one."""

    value = (en_tetes.get("X-PLI-Req") or "").strip()
    return value if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value) else None


# ---------------------------------------------------------------- moteurs

class Engine:
    """A single loaded model. The loading key changes (model, LoRA or forces): unload then reload."""

    def __init__(self, cat: dict[str, Any], flag: str, available_memory: Callable[[], int] | None = None) -> None:
        self.cat, self.flag = cat, flag
        self.available_memory = available_memory or system_available_memory
        self.key: tuple | None = None
        self.loads = 0
        self.activity = Activity("image")       # read by the supervisor (GET /activite) and written to the events
        self.lock = threading.Lock()
        self.waits = 0
        self._lock_annulation = threading.Lock()
        self._numero = 0
        self._courante: int | None = None     # number of the request currently running
        self._cancelled: int | None = None      # number cancelled by /annuler

    @contextmanager
    def _request(self):
        """One request at a time (lock); numbers the request so that /annuler targets the one running."""

        with self.lock:
            with self._lock_annulation:
                self._numero += 1
                self._courante = self._numero
            try:
                yield
            finally:
                with self._lock_annulation:
                    self._courante = self._cancelled = None

    # PLI 7: memory negotiated with the supervisor (GET /memoire, POST /reduire)
    def memory(self) -> dict[str, int]:
        """Fixed part (loaded weights, MLX active memory) and flexible part (MLX buffer cache) of this child."""

        mx = self._mx_if_loaded()
        if mx is None:
            return {"fixed_bytes": 0, "soft_bytes": 0}
        return {"fixed_bytes": int(mx.get_active_memory()), "soft_bytes": int(mx.get_cache_memory())}

    def reduce(self, nbytes: int) -> dict[str, int]:
        """Gives back the flexible part: the MLX buffer cache (freed buffers only: safe during a job)."""

        mx = self._mx_if_loaded()
        if mx is None:
            return {"released_bytes": 0, **self.memory()}
        before = int(mx.get_cache_memory())
        mx.clear_cache()
        return {"released_bytes": max(0, before - int(mx.get_cache_memory())), **self.memory()}

    def _mx_if_loaded(self):
        return getattr(self, "mx", None) if "mlx.core" in sys.modules else None

    def cancel(self) -> bool:
        """Cancels the request currently running; false if there is none."""

        with self._lock_annulation:
            if self._courante is None:
                return False
            self._cancelled = self._courante
            return True

    def annulation_requested(self) -> bool:
        with self._lock_annulation:
            return self._cancelled is not None and self._cancelled == self._courante

    def check(self) -> None:
        if self.annulation_requested():
            raise Cancelled("request cancelled")

    def wait(self) -> None:
        self.check()
        e = getattr(self, "fairness", None)
        busy = bool(self.flag) and os.path.exists(self.flag)
        if e is not None and busy and not e.pause_wanted(True, False, False, time.monotonic()):
            return                                     # PLI 6.1.1: an image that yielded often works through a slice
        if e is not None and busy:
            e.pause_started(False)
        elif e is not None:
            e.pause_wanted(False, False, False, time.monotonic())
        self.waits += wait_flag(self.flag, halt=self.annulation_requested)
        self.check()

    def check_memory(self, plan: "Plan") -> None:
        """503 'memoire' if available memory is below the model's need. An unreadable value does not refuse."""

        need = need_gb(self.cat, plan.model, plan.stream, plan.edit) * GB
        try:
            free = int(self.available_memory())
        except Exception:  # noqa: BLE001
            return
        if free < need:
            raise RequestError(503, f"insufficient memory to load {plan.model}: {free / GB:.1f} GB available, "
                                     f"{need / GB:.1f} GB required", "memoire")

    def state(self) -> dict[str, Any]:
        return {"key": None if self.key is None else [self.key[0], [list(x) for x in self.key[1]]],
                "loads": self.loads}

    def preparer(self, plan: Plan) -> None:
        """Reads what the request brings (reference images of an edit) before any loading: 400 if unreadable."""

    def generate(self, plan: Plan) -> tuple[bytes, dict[str, Any]]:
        with self._request():
            self.preparer(plan)                          # under the lock: the opened images belong to this request
            t0 = time.monotonic()
            loaded = False
            if self.key != plan.key:
                self._release()
                self.check_memory(plan)              # the old model is already unloaded: we measure what remains
                self.activity.state("chargement", {"name": "poids", "done": 0, "total": None})
                self._load(plan)
                self.key, loaded = plan.key, True
                self.loads += 1
            self.activity.state("calcule", {"name": "encodage", "done": 0, "total": None})
            t1 = time.monotonic()
            self.waits = 0
            self.fairness = Fairness.from_env("PLI_GEN_EQUITE")      # PLI 6.1.1: one per request
            try:
                png, extra = self._produce(plan)
            except BaseException:
                self._release()               # uncertain state: the next request reloads
                raise
            if self._disposable(plan):
                self._release()
            infos = {"loads": self.loads, "charge": loaded, "waits": self.waits,
                     "load_seconds": round(t1 - t0, 2), "generation_seconds": round(time.monotonic() - t1, 2),
                     "steps": plan.steps, "scheduler": plan.scheduler, "disk_read": plan.stream,
                     "guidance": plan.guidance, **extra}
            if plan.guidance_auto:
                infos["guidance_auto"] = plan.guidance_auto
            if plan.edit:
                infos.update(edit=True, references=len(plan.references), masque=plan.masque is not None)
                if plan.force_edit is not None:
                    infos["strength"] = plan.force_edit
            if png[:8] == b"\x89PNG\r\n\x1a\n":
                infos["width"], infos["hauteur"] = struct.unpack(">II", png[16:24])
            return png, infos

    def _release(self) -> None:
        if self.key is not None:
            self._unload()
        self.key = None

    def _disposable(self, plan: Plan) -> bool:
        return False

    def _load(self, plan: Plan) -> None: ...
    def _unload(self) -> None: ...
    def _produce(self, plan: Plan) -> tuple[bytes, dict[str, Any]]: ...


def png_uni(width: int, hauteur: int, rvb: tuple[int, int, int]) -> bytes:
    """Valid PNG of a single color (standard library only)."""

    def block(type_: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + type_ + data + struct.pack(">I", zlib.crc32(type_ + data))

    line = b"\x00" + bytes(rvb) * width
    return (b"\x89PNG\r\n\x1a\n" + block(b"IHDR", struct.pack(">IIBBBBB", width, hauteur, 8, 2, 0, 0, 0))
            + block(b"IDAT", zlib.compress(line * hauteur, 6)) + block(b"IEND", b""))


class SimEngine(Engine):
    """No model: fake step loop that waits for the flag before each step, like the real engine."""

    def __init__(self, cat, flag, *, step_duration: float = 0.0, loading_duration: float = 0.0,
                 available_memory=None) -> None:
        super().__init__(cat, flag, available_memory or (lambda: 1 << 50))  # simulated: the machine's real memory does not count
        self.step_duration, self.loading_duration = step_duration, loading_duration

    def _load(self, plan: Plan) -> None:
        time.sleep(self.loading_duration)

    def _produce(self, plan: Plan) -> tuple[bytes, dict[str, Any]]:
        self.activity.step("diffusion", 0, plan.steps)
        for i in range(plan.steps):
            self.wait()
            time.sleep(self.step_duration)
            self.activity.step("diffusion", i + 1, plan.steps)
        self.activity.step("decodage", 0, None)
        self.wait()
        c = (plan.seed * 37 % 256, plan.steps * 11 % 256, (len(plan.loras) * 60 + len(plan.references) * 7) % 256)
        return png_uni(min(plan.width or 64, 64), min(plan.hauteur or 64, 64), c), {"simulated": True}


class MfluxEngine(Engine):
    """mflux 0.24: see file:line references in the comments (venv mflux 0.24)."""

    def __init__(self, cat, flag, available_memory=None) -> None:
        super().__init__(cat, flag, available_memory)
        import mlx.core as mx          # noqa: PLC0415 - late import: simulated mode does not have mflux
        self.mx = mx
        self.model: Any = None
        self.stream = None
        self.disposable = False
        self._images: list = []           # PIL references of the current edit (preparer)
        self._masque = None
        _record_schedules()

    def _disposable(self, plan: Plan) -> bool:
        return self.disposable

    def preparer(self, plan: Plan) -> None:
        """Opens the reference images and the mask with PIL (EXIF orientation applied by the models): 400 if unreadable."""

        plan_images, plan_masque = [], None
        if plan.edit:
            from PIL import Image
            for i, nbytes in enumerate(plan.references):
                plan_images.append(_open(Image, nbytes, f"image {i + 1}"))
            if plan.masque is not None:
                plan_masque = masque_mflux(_open(Image, plan.masque, "mask"))
        self._images, self._masque = plan_images, plan_masque

    def _load(self, plan: Plan) -> None:
        mx = self.mx
        m = self.cat["models"][plan.model]
        classe = m["class"]
        if classe == "h3image":
            self._load_h3image(m)
            return
        targets = list(m.get("targets") or [])
        for name, _ in plan.loras:
            targets += self.cat["lora"][name].get("targets") or []
        paths = [self.cat["lora"][n]["path"] for n, _ in plan.loras] or None
        forces = [f for _, f in plan.loras] or None
        limit = float(m.get("cache_limit_gb", 4))
        low_ram = bool(m.get("low_ram", False))
        release = bool(m.get("release_encoder", True))
        bits = m.get("quantize")                                     # None : poids tels quels
        mx.reset_peak_memory()
        with _targets_added(classe, targets), _lora_tracking(self.activity, len(plan.loras)):
            if classe == "qwen21" and plan.edit:
                # qwen_image_21_edit.py:46-68: same initializer and weights as QwenImage21
                from mflux.models.common.config import ModelConfig
                from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
                model = QwenImage21Edit(quantize=bits, model_path=m["path"], model_config=ModelConfig.qwen_image_21(),
                                         lora_paths=paths, lora_scales=forces, bake_lora=False)
            elif classe == "qwen21":
                from mflux.models.common.config import ModelConfig
                from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
                model = QwenImage21(quantize=bits, model_path=m["path"], model_config=ModelConfig.qwen_image_21(),
                                     lora_paths=paths, lora_scales=forces, bake_lora=False)
            elif classe == "qwen2512":
                from mflux.models.common.config import ModelConfig
                from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
                model = QwenImage(quantize=bits, model_path=m["path"], model_config=ModelConfig.qwen_image(),
                                   lora_paths=paths, lora_scales=forces, bake_lora=False)
            elif classe == "krea2":
                # krea2.py:31-49; LoRA ai-toolkit (diffusion_model.blocks.N.*, txtfusion.*) covered by
                # Krea2LoRAMapping (512 keys out of 512 for the 3 LoRAs waiting, verified on 11/13)
                from mflux.models.common.config import ModelConfig
                from mflux.models.krea2.variants.txt2img.krea2 import Krea2
                model = Krea2(quantize=bits, model_path=m["path"], model_config=ModelConfig.krea2(),
                               lora_paths=paths, lora_scales=forces, bake_lora=False)
            elif classe == "zimage":
                # z_image.py:31-53 (ZImageInitializer), z_image_turbo_generate.py:62-70; LoRA: z_image_lora_mapping.py
                from mflux.models.common.config import ModelConfig
                from mflux.models.z_image.variants.z_image import ZImage
                # « precision »: "float16" runs the inside of attention and feed-forward in float16 (mflux
                # ComputePrecision: float16 is its only choice, compute_precision.py:10); absent: as published
                # (essai pli72-image-7610, as published: 7 s a step at 1024x1024, 24 GiB peak).
                precision = mx.float16 if m.get("precision") == "float16" else None
                model = ZImage(quantize=bits, model_path=m["path"], model_config=ModelConfig.z_image_turbo(),
                                lora_paths=paths, lora_scales=forces, bake_lora=False, compute_precision=precision)
            elif plan.edit:
                # flux3_klein_edit.py: same _Flux3KleinCore (weights, LoRA) as Flux3Klein, references encoded by the VAE
                from mflux.models.flux3.variants.edit.flux3_klein_edit import Flux3KleinEdit
                model = Flux3KleinEdit(quantize=bits, model_path=m["path"], lora_paths=paths, lora_scales=forces,
                                        bake_lora=False)
            else:
                from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein
                model = Flux3Klein(quantize=bits, model_path=m["path"], lora_paths=paths, lora_scales=forces,
                                    bake_lora=False)
        self.stream = None
        if plan.stream:
            self.stream = flux_stream().enable_flux3klein(model, m["path"], depth=int(m.get("stream_depth", 2)))
            model.callbacks.register(self.stream.reminder())
        # Memory: same wiring as mflux/callbacks/callback_manager.py:92-129 (_register_memory_saver).
        from mflux.callbacks.instances.memory_saver import MemorySaver
        limit_bytes = int(limit * 1000**3)                       # callback_manager.py:137 (decimal GB)
        if low_ram:      # callback_manager.py:92-106: transformer freed after the loop, limited cache, VAE tiling
            saver = MemorySaver(model=model, keep_transformer=False, cache_limit_bytes=limit_bytes or 1000**3,
                                num_seeds=1, keep_text_encoder=False)
        else:            # callback_manager.py:107-129: encoder freed after encoding (memory_saver.py:50), limited cache
            saver = MemorySaver(model=model, keep_transformer=True, cache_limit_bytes=None, num_seeds=1,
                                keep_text_encoder=not release)
            mx.set_cache_limit(limit_bytes)
            mx.clear_cache()
            mx.reset_peak_memory()
        # Before the saver: the registry calls callbacks in registration order (callback_registry.py:16-22).
        model.callbacks.register(_EvaluateEmbeddings(mx, model))
        model.callbacks.register(saver)
        model.callbacks.register(_Preemption(mx, self.wait, self.activity.step))
        self.model = model
        # Encoder or transformer freed: the model is no longer needed for another prompt, it must be reloaded.
        self.disposable = low_ram or release
        self.load_peak = mx.get_peak_memory()

    def _h3image_stages(self, plan: Plan):
        """PLI 7.6 (lot 6): with disk reads, the DiT keeps its first « etages » blocks (or as many as « etages_memoire_go »
        holds) and reads the others at each step (h3image_stages.py); without, unchanged (all resident)."""

        import contextlib
        import importlib
        from pli.gen import h3image_stages
        if not plan.stream:
            return contextlib.nullcontext()
        m = self.cat["models"][plan.model]
        h3image_paquet(m["paquet"])
        dit = importlib.import_module("minimax_h3_mlx.dit")
        n = int(m.get("stages", 0))
        if m.get("stages_memory_gb") is not None:
            n = h3image_stages.residents_for(os.path.join(m["path"], "dit"), float(m["stages_memory_gb"]))
        return h3image_stages.by_stages(dit, n, self.mx)

    def _lora_h3image(self, plan: Plan):
        """PLI 7.6: the request's LoRA attached to the DiT blocks while they load (h3image_lora.py)."""

        import contextlib
        import importlib
        from pli.gen import h3image_lora
        if not plan.loras:
            return contextlib.nullcontext()
        h3image_paquet(self.cat["models"][plan.model]["paquet"])
        dit = importlib.import_module("minimax_h3_mlx.dit")
        loras = [(self.cat["lora"][n]["path"], f) for n, f in plan.loras]
        return h3image_lora.attacher(dit, loras, self.mx)

    def _load_h3image(self, m: dict[str, Any]) -> None:
        """Nothing heavy here: the Pipeline loads the text encoder, the DiT and the VAE one after the other during the
        generation and frees each one after use (pipeline.py: encode_prompt, denoise, decode). Hence jetable."""

        from pathlib import Path
        pipeline, weights, _ = h3image_paquet(m["paquet"])
        if not weights.is_tier_dir(Path(m["path"])):
            manque = [f for f in weights.REQUIRED if not os.path.exists(os.path.join(m["path"], f))]
            raise RuntimeError(f"h3image: {m['path']} is not a MiniMax-H3-Image MLX tier (missing {', '.join(manque)})")
        limit = m.get("cache_limit_gb", 4)
        self.mx.reset_peak_memory()
        self.model = pipeline.Pipeline(m["path"], dtype=self.mx.bfloat16, stream=None,
                                        cache_limit_gb=float(limit) if limit else None)
        self.stream = None
        self.disposable = True
        self.load_peak = 0

    def _produce_h3image(self, plan: Plan) -> tuple[bytes, dict[str, Any]]:
        """text-to-image of pipeline.py __call__, stage by stage, with the flag waited for between the stages and the steps."""

        from PIL import Image
        mx = self.mx
        m = self.cat["models"][plan.model]
        _, _, layout = h3image_paquet(m["paquet"])
        canvas = layout.canvas_size(plan.hauteur, plan.width, surface_h3image(plan, m, layout))
        pipe = self.model
        mx.reset_peak_memory()
        t0 = time.monotonic()
        self.wait()
        self.activity.step("encodage", 0, None)
        ids, h = pipe.encode_prompt(plan.prompt)
        t1 = time.monotonic()
        self.wait()
        self.activity.step("diffusion", 0, STEPS_H3IMAGE)

        def pas(i, rows):
            self.activity.step("diffusion", i + 1, STEPS_H3IMAGE)
            if i + 1 < STEPS_H3IMAGE:
                self.wait()          # rows already evaluated by the pipeline (pipeline.py: mx.eval(rows) before on_step)

        rows, lay = pipe.denoise(h, len(ids), canvas, plan.seed, on_step=pas)
        del h
        t2 = time.monotonic()
        self.wait()
        self.activity.step("decodage", 0, None)
        image = Image.fromarray(pipe.decode(rows, lay))
        del rows
        if (plan.hauteur, plan.width) != canvas:
            image = image.resize((plan.width, plan.hauteur), resample=Image.LANCZOS)
        tampon = io.BytesIO()
        image.save(tampon, format="PNG")
        return tampon.getvalue(), {"pic_gio": round(mx.get_peak_memory() / 2**30, 2), "canvas": f"{canvas[1]}x{canvas[0]}",
                                   "encode_seconds": round(t1 - t0, 2), "diffusion_seconds": round(t2 - t1, 2),
                                   "decode_seconds": round(time.monotonic() - t2, 2)}

    def _produce_h3image_edit(self, plan: Plan) -> tuple[bytes, dict[str, Any]]:
        """Pipeline.edit (pipeline.py:110-215): vision tower and text encoder, reference latents, 6 steps, decoding, each
        stage loading then freeing its weights. The flag is waited for before the call, between two steps and after the
        last step (before decoding)."""

        mx = self.mx
        m = self.cat["models"][plan.model]
        _, _, layout = h3image_paquet(m["paquet"])
        width, hauteur = plan.width, plan.hauteur
        if not width:
            aire = _read_size(m.get("size", "1024x1024"))
            width, hauteur = same_aspect_size(self._images[0].size, aire[0] * aire[1])
        mx.reset_peak_memory()
        t0 = time.monotonic()
        self.wait()
        self.activity.step("encodage", 0, None)
        start_stream = []

        def pas(i, rows):
            if not start_stream:
                start_stream.append(time.monotonic())
            self.activity.step("diffusion", i + 1, STEPS_H3IMAGE)
            self.wait()                   # rows already evaluated (pipeline.py: mx.eval(rows) before on_step)
            if i + 1 == STEPS_H3IMAGE:
                self.activity.step("decodage", 0, None)

        res = self.model.edit(plan.prompt, list(self._images), height=hauteur, width=width, seed=plan.seed,
                               min_generation_area=surface_h3image(plan, m, layout), on_step=pas)
        tampon = io.BytesIO()
        res.image.save(tampon, format="PNG")
        t = res.timings
        return tampon.getvalue(), {"pic_gio": round(mx.get_peak_memory() / 2**30, 2), "canvas": f"{res.canvas[1]}x{res.canvas[0]}",
                                   "encode_seconds": round(t.get("text_encoder_s", 0.0), 2),
                                   "diffusion_seconds": round(t.get("denoise_s", 0.0), 2),
                                   "decode_seconds": round(t.get("vae_s", 0.0), 2)}

    def _produce_edit(self, plan: Plan) -> tuple[bytes, dict[str, Any]]:
        mx = self.mx
        classe = self.cat["models"][plan.model]["class"]
        if classe == "h3image":
            with self._lora_h3image(plan), self._h3image_stages(plan):
                return self._produce_h3image_edit(plan)
        mx.reset_peak_memory()
        size = {"width": plan.width, "height": plan.hauteur} if plan.width else {}
        if classe == "qwen21":
            # guidance > 1 needs a negative prompt, which may be empty (qwen_image_21_edit.py:117-118)
            negative = plan.negative if plan.negative is not None else ("" if plan.guidance > 1 else None)
            plus: dict[str, Any] = {}
            if self._masque is not None:
                plus["mask_image"] = self._masque
            if plan.force_edit is not None:
                plus["strength"] = plan.force_edit
            img = self.model.generate_image(seed=plan.seed, prompt=plan.prompt, num_inference_steps=plan.steps,
                                             guidance=plan.guidance, negative_prompt=negative, image_paths=list(self._images),
                                             scheduler=plan.scheduler, **size, **plus)
        else:            # flux3klein: Flux3KleinEdit.generate_image opens its references with PIL.Image.open
            img = self.model.generate_image(seed=plan.seed, prompt=plan.prompt,
                                             image_paths=[io.BytesIO(o) for o in plan.references],
                                             num_inference_steps=plan.steps, **size)
        tampon = io.BytesIO()
        img.image.save(tampon, format="PNG")
        return tampon.getvalue(), {"pic_gio": round(mx.get_peak_memory() / 2**30, 2)}

    def _unload(self) -> None:
        if getattr(self, "stream", None) is not None:
            self.stream.close()
            self.stream = None
        self.model = None
        gc.collect()
        self.mx.clear_cache()

    def _produce(self, plan: Plan) -> tuple[bytes, dict[str, Any]]:
        mx = self.mx
        classe = self.cat["models"][plan.model]["class"]
        if plan.edit:
            try:
                return self._produce_edit(plan)
            finally:
                self._images, self._masque = [], None
        if classe == "h3image":
            with self._lora_h3image(plan), self._h3image_stages(plan):
                return self._produce_h3image(plan)
        mx.reset_peak_memory()
        drawing = drawing_canvas(plan)                    # PLI 6.2: the request's canvas, when larger than the size asked
        lw, lh = drawing or (plan.width, plan.hauteur)
        if classe in ("flux3klein", "zimage"):        # distilled: no guidance, no negative (zimage: scheduler linear)
            img = self.model.generate_image(seed=plan.seed, prompt=plan.prompt, num_inference_steps=plan.steps,
                                             height=lh, width=lw)
        else:            # qwen21, qwen2512 and krea2 (krea2.py:51-65: same argument names)
            img = self.model.generate_image(seed=plan.seed, prompt=plan.prompt, num_inference_steps=plan.steps,
                                             height=lh, width=lw, guidance=plan.guidance,
                                             scheduler=plan.scheduler, negative_prompt=plan.negative)
        image = img.image
        if drawing is not None:
            from PIL import Image
            image = image.resize((plan.width, plan.hauteur), resample=Image.LANCZOS)
        tampon = io.BytesIO()
        image.save(tampon, format="PNG")
        infos = {"pic_gio": round(mx.get_peak_memory() / 2**30, 2), "canvas": f"{lw}x{lh}"}
        if getattr(self, "stream", None) is not None:
            infos.update(self.stream.resume())
            infos["stream_gib_read"] = round(sum(f.tokens_read for f in self.stream.flux) / 2**30, 2)
        return tampon.getvalue(), infos


def _open(Image, nbytes: bytes, name: str):
    """PIL image of a request file, fully read (a truncated or corrupt file is a 400, not a 500 during the edit)."""

    try:
        im = Image.open(io.BytesIO(nbytes))
        im.load()
    except Exception as exc:  # noqa: BLE001
        raise RequestError(400, f"{name}: unreadable image ({type(exc).__name__})") from None
    if not (16 <= im.width <= 8192 and 16 <= im.height <= 8192):
        raise RequestError(400, f"{name}: {im.width}x{im.height}, sides from 16 to 8192 pixels expected")
    return im


def masque_mflux(im):
    """OpenAI mask (transparent = repainted) -> mflux mask (white = repaint, qwen_image_21_edit.py:150); a mask without
    alpha is taken as an mflux mask (white = repaint)."""

    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        return im.convert("RGBA").getchannel("A").point(lambda v: 255 if v < 128 else 0)
    return im.convert("L")


def surface_h3image(plan: "Plan", m: dict[str, Any], layout: Any) -> int:
    """PLI 6.2: minimum canvas area for h3image: the request's « canvas » (native = 1024, the smallest the rule takes,
    so the canvas is the size asked), else the catalogue's « surface_min », else the model's default (4 194 304)."""

    if plan.canvas is not None:
        return max(1024, plan.canvas)
    return int(m.get("surface_min", layout.DEFAULT_MIN_AREA))


def same_aspect_size(dimensions: tuple[int, int], aire: int) -> tuple[int, int]:
    """Width and height of about « aire » pixels with the aspect of « dimensions », multiples of PAS_TAILLE within the
    route's limits (TAILLE_MIN to TAILLE_MAX)."""

    w, h = dimensions
    ratio = w / h
    width = (aire * ratio) ** 0.5

    def borne(v: float) -> int:
        return int(min(MAX_SIZE, max(MIN_SIZE, round(v / SIZE_STEP) * SIZE_STEP)))

    return borne(width), borne(width / ratio)


def _tableaux(value) -> list:
    """MLX arrays from a prompt cache entry (tuple, list or array only); the rest is ignored."""

    if isinstance(value, (tuple, list)):
        return [t for v in value for t in _tableaux(v)]
    return [value] if hasattr(value, "dtype") and hasattr(value, "shape") else []


class _EvaluateEmbeddings:
    """mflux callback registered BEFORE MemorySaver: evaluates prompt embeddings (positive and negative).

    qwen21 (qwen_image_21.py:105-112, qwen21_prompt_encoder.py:32), qwen2512 (qwen_image.py:92-102, qwen_prompt_encoder.py:41)
    and flux3klein (flux3_klein_core.py:84-85,158-164) store lazy embeddings in model.prompt_cache: the
    graph keeps the encoder weights alive until the mx.eval of the first step, even after MemorySaver
    (memory_saver.py:50-51,80-100) sets text_encoder to None. Evaluated here, before the saver, the encoder is freed by it
    before the first step. krea2 already evaluates its embeddings (krea2.py:86-88)."""

    def __init__(self, mx, model) -> None:
        self._mx, self._model = mx, model

    def call_before_loop(self, seed, prompt, latents, config, canny_image=None, depth_image=None, control_images=None):
        cache = getattr(self._model, "prompt_cache", None)
        tableaux = [t for v in (cache or {}).values() for t in _tableaux(v)]
        if tableaux:
            self._mx.eval(*tableaux)


class _Preemption:
    """mflux callback: waits for the flag before the first step (call_before_loop) then after each step, so before
    the next one (call_in_loop). Hook: mflux/models/qwen/variants/txt2img/qwen_image.py:102,130;
    qwen21/variants/txt2img/qwen_image_21.py:112,147 ; flux3/variants/flux3_klein_core.py:97,115 ;
    krea2/variants/txt2img/krea2.py:92,101; dispatch in mflux/callbacks/generation_context.py:30-69. Krea 2 passes
    "denoised" to in_loop as well, but only to callbacks that declare it: call_in_loop does not declare it.

    mflux calls ctx.in_loop BEFORE mx.eval(latents) (qwen_image_21.py:147-148): without mx.eval here, the step that just
    finished computing would still be queued when waiting. We evaluate first, so the GPU is free during the wait.
    """

    def __init__(self, mx, wait: Callable[[], None], tracking: Callable[..., None] | None = None) -> None:
        self._mx, self._wait, self._tracking = mx, wait, tracking

    def call_before_loop(self, seed, prompt, latents, config, canny_image=None, depth_image=None, control_images=None):
        self._mx.eval(latents)
        self._wait()
        if self._tracking:
            self._tracking("diffusion", 0, config.num_inference_steps)

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps):
        self._mx.eval(latents)
        self._wait()
        if self._tracking:
            self._tracking("diffusion", t + 1, config.num_inference_steps)

    def call_after_loop(self, seed, prompt, latents, config):
        if self._tracking:
            self._tracking("decodage", 0, None)


@contextmanager
def _lora_tracking(activity: "Activity", total: int):
    """While mflux applies the LoRA of a loading, the state is « fusion_lora » (mflux has no hook: its two static functions
    are wrapped for the time of the loading, then put back). Without LoRA, or if mflux changed, nothing is wrapped."""

    if not total:
        yield
        return
    try:
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        origin = LoRALoader.__dict__["load_and_apply_lora"]
        origin_one = LoRALoader.__dict__["_apply_single_lora"]
        call, call_one = origin.__func__, origin_one.__func__
    except Exception:  # noqa: BLE001 - another mflux: the state stays « chargement »
        yield
        return
    done_items = [0]

    def apply(*a, **k):
        done_items[0] = 0
        activity.state("fusion_lora", {"name": "lora", "done": 0, "total": total})
        try:
            return call(*a, **k)
        finally:
            activity.state("chargement", {"name": "poids", "done": 0, "total": None})

    def one_call(*a, **k):
        try:
            return call_one(*a, **k)
        finally:
            done_items[0] += 1
            activity.step("lora", done_items[0], total)

    LoRALoader.load_and_apply_lora = staticmethod(apply)
    LoRALoader._apply_single_lora = staticmethod(one_call)
    try:
        yield
    finally:
        LoRALoader.load_and_apply_lora = origin
        LoRALoader._apply_single_lora = origin_one


_DONE_SCHEDULES: list[bool] = []


def _record_schedules() -> None:
    """Lightning schedules of Qwen-Image-2.1, copied from the trial script gen21.py:21-59 of the validated machine (12/11)."""

    if _DONE_SCHEDULES:
        return
    import mlx.core as mx
    from mflux.models.common.schedulers import register_contrib
    from mflux.models.common.schedulers.base_scheduler import BaseScheduler
    from mflux.models.common.schedulers.linear_scheduler import LinearScheduler

    class _Fixed(BaseScheduler):
        NODES: tuple = ()
        SHIFT = False

        def __init__(self, config):
            self.config = config
            steps = config.num_inference_steps
            if steps != len(self.NODES):
                raise ValueError(f"{type(self).__name__}: {len(self.NODES)} required steps, received {steps}")
            raw = mx.array(list(self.NODES), dtype=mx.float32)
            if self.SHIFT:
                self._sigmas = LinearScheduler.shift_sigmas(raw, config, use_terminal=False)
            else:
                self._sigmas = mx.concatenate([raw, mx.zeros(1)])
            self._timesteps = mx.arange(steps, dtype=mx.float32)

        @property
        def sigmas(self):
            return self._sigmas

        @property
        def timesteps(self):
            return self._timesteps

        def step(self, noise, timestep, latents, **kwargs):
            dt = (self._sigmas[timestep + 1] - self._sigmas[timestep]).astype(latents.dtype)
            return latents + noise.astype(latents.dtype) * dt

    class Lightning1(_Fixed):
        NODES, SHIFT = (1.0, 0.75, 0.5, 0.25), True

    class Lightning2(_Fixed):
        NODES, SHIFT = (1.0, 0.95418, 0.89508, 0.704534), False

    register_contrib(Lightning1, "lightning1")
    register_contrib(Lightning2, "lightning2")
    _DONE_SCHEDULES.append(True)


@contextmanager
def _targets_added(classe: str, targets: list[dict[str, str]]):
    """Adds LoRA targets to the mflux mapping for the duration of loading (gen21.py:62-76; q2512lora.py:6-14), then restores."""

    if not targets:
        yield
        return
    from mflux.models.common.lora.mapping.lora_mapping import LoRATarget
    if classe == "qwen21":
        from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping as Mapping

        def target(c):
            return LoRATarget(model_path=c["model"], possible_up_patterns=[f"transformer.{c['source']}.lora_B.weight"],
                              possible_down_patterns=[f"transformer.{c['source']}.lora_A.weight"])
    elif classe == "qwen2512":
        from mflux.models.qwen.weights.qwen_lora_mapping import QwenLoRAMapping as Mapping

        def target(c):
            pre = "diffusion_model.transformer_blocks.{block}."
            return LoRATarget(model_path="transformer_blocks.{block}." + c["model"],
                              possible_up_patterns=[f"{pre}{c['source']}.lora_B.weight"],
                              possible_down_patterns=[f"{pre}{c['source']}.lora_A.weight"])
    else:
        raise ValueError(f"unhandled additional LoRA targets for {classe}")
    original = Mapping.__dict__["get_mapping"]
    extras = [target(c) for c in targets]
    Mapping.get_mapping = staticmethod(lambda: list(original.__func__()) + extras)
    try:
        yield
    finally:
        Mapping.get_mapping = original


# ---------------------------------------------------------------- HTTP

def make_server(port: int, engine: Engine, cat: dict[str, Any], host: str = "127.0.0.1",
                  sorties: str = "") -> ThreadingHTTPServer:
    class Manager(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _error(self, code: int, message: str, type_: str) -> None:
            self._json(code, {"error": {"message": message, "type": type_}})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/sante"):
                self._json(200, {"ok": True})
            elif path == "/activite":
                self._json(200, engine.activity.view())
            elif path in ("/memory", "/memoire"):
                self._json(200, engine.memory())
            elif path in ("/state", "/etat"):
                self._json(200, {**engine.state(), "models": list(cat["models"]), "lora": list(cat["lora"]),
                                 "memory_gb": {n: need_gb(cat, n) for n in cat["models"]}})
            else:
                self._error(404, "inconnu", "not_found")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            edit = path == "/v1/images/edits"
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= (EDIT_BODY_LIMIT if edit else BODY_LIMIT):
                self.close_connection = True
                self._error(400, "Content-Length missing or too large", "invalid_request_error")
                return
            body = self.rfile.read(length)
            if path == "/annuler":
                self._json(200, {"annulee": engine.cancel()})
                return
            if path == "/reduire":
                try:
                    nbytes = int((json.loads(body or b"{}") or {}).get("nbytes") or 0)
                except (ValueError, TypeError, AttributeError):
                    nbytes = 0
                self._json(200, engine.reduce(nbytes))
                return
            if path not in ("/v1/images/generations", "/v1/images/edits"):
                self._error(404, "inconnu", "not_found")
                return
            try:
                request = compat_keys.english(json.loads(body or b"{}"), warn=False)
                if not isinstance(request, dict):
                    raise ValueError
            except ValueError:
                self._error(400, "a JSON body (object) is expected (the PLI server converts the multipart form)",
                             "invalid_request_error")
                return
            try:
                plan = resolve(request, cat, edit=edit)
                bail = ensure_library(cat, plan)
            except RequestError as exc:
                self._error(exc.code, exc.message, exc.type)
                return
            try:
                depot = (cat["models"].get(plan.model) or {}).get("path")
                with engine.activity.follow(request_id(self.headers), "retouche" if edit else "image",
                                            real_model=plan.model, model_path=short_path(depot),
                                            lora=[n for n, _ in plan.loras]) as act:
                    with bail:                                # the files are not evicted while the engine uses them
                        png, infos = engine.generate(plan)
                    act.end("ok", nbytes=len(png), width=plan.width or infos.get("width"),
                            hauteur=plan.hauteur or infos.get("hauteur"), steps=plan.steps)   # edit without size: the image's
            except Cancelled as exc:
                self._error(499, str(exc), "annulee")
                return
            except RequestError as exc:
                self._error(exc.code, exc.message, exc.type)
                return
            except Exception as exc:  # noqa: BLE001 - any mflux failure becomes a JSON error
                self._error(500, f"{type(exc).__name__} : {exc}", "generation")
                return
            finally:
                if engine.key is None:                        # nothing stays loaded (released after the image, or failed)
                    engine.activity.model(None)
            if sorties:
                try:
                    infos["file"] = keep_output(sorties, png, request, infos, origin=_origin(self.headers))
                except OSError as exc:  # the image is still rendered; the copy failure is reported
                    infos["error_file"] = str(exc)
            self._json(200, {"created": int(time.time()),
                             "data": [{"b64_json": base64.b64encode(png).decode()}], "pli": infos})

    server = ThreadingHTTPServer((host, port), Manager)
    server.daemon_threads = True
    return server


def _origin(headers: Any) -> dict[str, Any] | None:
    """The X-PLI-Request-Origin header the parent sets (gen/media_origin.py; read here without importing pli: this
    child runs in the mflux venv)."""
    from urllib.parse import unquote
    raw = ((headers.get("X-PLI-Request-Origin") or headers.get("X-PLI-Origine-Demande")) if headers is not None else None) or ""
    if not raw or len(raw) > 2048:
        return None
    try:
        d = compat_keys.english(json.loads(unquote(raw)), warn=False)
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    return {"source": d.get("source") if isinstance(d.get("source"), str) else None,
            "label": str(d.get("label") or "")[:120], "level": d.get("level") if d.get("level") in (1, 2, 3) else None}


def keep_output(directory: str, png: bytes, request: dict[str, Any], infos: dict[str, Any],
                  origin: dict[str, Any] | None = None) -> str:
    """Keeps each produced image: DOSSIER/AAAAMMJJ/HHMMSS-modele-graine.png,
    with a .json next to it (request without attached images, generation info, and since PLI 6 who asked for it:
    ``origine`` = source, label, level, see gen/media_origin.py). Personal use, local disk only."""
    t = time.localtime()
    day = os.path.join(directory, time.strftime("%Y%m%d", t))
    os.makedirs(day, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(request.get("model") or "defaut"))[:40]
    if infos.get("edit"):
        name += "-retouche"
    base = os.path.join(day, f"{time.strftime('%H%M%S', t)}-{name}-{request.get('seed', 'x')}")
    n, path = 1, base + ".png"
    while os.path.exists(path):
        n += 1
        path = f"{base}-{n}.png"
    with open(path, "wb") as f:
        f.write(png)
    meta = {k: v for k, v in request.items() if k not in ("image", "images", "mask", "b64_json")}
    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump({"request": meta, "pli": infos, "origin": origin}, f, ensure_ascii=False, indent=1)
    return path  # not Flask: a file path; nosemgrep: python.flask.security.audit.directly-returned-format-string.directly-returned-format-string


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--catalog", "--catalogue", required=True)
    p.add_argument("--host", "--hote", dest='host', default="127.0.0.1")
    p.add_argument("--simulate", "--simuler", action="store_true", help="no mflux import, fake steps", dest='simuler')
    p.add_argument("--step-duration", "--duree-etape", dest='step_duration', type=float, default=0.0)
    p.add_argument("--loading-duration", "--duree-chargement", dest='loading_duration', type=float, default=0.0)
    p.add_argument("--available-memory-gb", "--memoire-disponible-go", dest='available_memory_gb', type=float, default=None,
                   help="imposed available memory (tests); otherwise read with vm_stat")
    p.add_argument("--outputs", "--sorties", dest="outputs", default=os.environ.get("PLI_GEN_SORTIES", ""),
                   help="folder to keep each produced image in (empty: no copy)")
    a = p.parse_args()
    cat = load_catalog(a.catalog)
    flag = os.environ.get("PLI_GEN_DRAPEAU", "")
    memory = (lambda: int(a.available_memory_gb * GB)) if a.available_memory_gb is not None else None
    engine = (SimEngine(cat, flag, step_duration=a.step_duration, loading_duration=a.loading_duration,
                           available_memory=memory)
              if a.simuler else MfluxEngine(cat, flag, memory))
    make_server(a.port, engine, cat, a.host, sorties=a.outputs).serve_forever()


if __name__ == "__main__":
    main()
