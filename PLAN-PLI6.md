# PLI 6 plan

Goal (Nicolas, 18/11 and 24/11/2026): PLI becomes the corner stone of home inference for people who know nothing about
it. One command installs and starts it; the CLI or the built-in web page sets everything; scripts connect the usual
tools (Hermes, Qwen Code, Claude Code, dsh); models are downloaded on demand by name or URL, MLX first. Launch
arguments, `PLI_*` variables and TOML files stay; the TOML is the saved form of the settings and profiles, with backups.

Order: a novice gets a working installation end to end as early as possible; optimisations and h3.c come after.
Machines first (Nicolas, 24/11 21:02): 32 GB and 64 GB Macs, tuned on the M1 Ultra 64 GB; the other sizes later.

## Done in this branch (`pli-6`)

| Lot | What | Commit |
| --- | --- | --- |
| 0 | Merge of `web-reglages` (page slice 1 and batch 2: monitor, live settings, all settings, caches, try, connection, backups, profiles, model choice, guided reload, password and generated API key) into 5.8.8 | 37ed6fd |
| 1 | Page served by the parent of `--multi` / `--supervise` (up while the general model is set aside or loading), before the API key check; live settings written to the TOML (backup) and read again by the child; priorities applied in the parent; `pli web-password`; a reload starts from the environment of the first launch | 3fc80cf |
| 1b | Origin of each media (`X-PLI-Source`, label, priority level) in the `.json` next to each image and video | e7575da |
| 2 | Movements of the models (load, unload, set aside, resumption; time, duration) and activity by model (what, kind, resource) in `/health`, the page and `PLI_EVENTS`; live machine measure with macmon, only while the page is open | 4f808d0 |
| - | Merge of 5.8.9 | ed69d70 |
| - | 6.0.0 number, CHANGELOG, this plan | 12dec9b |
| 3 | Unload of the main model after inactivity (`[multi] inactivite_s`, off by default; 1800 s in c3po's production) and wake-up by a call to the router model (`reveil_par`) or `/v1/pli/reveil`; priority aging from `[runtime.priority] aging_s` (30 s in production, no `PLI_*` name); simple and expert views of the page (`[ui] level`); `pli path` and `pli setup` put `pli` in the PATH | cd63b9d, cf6f420 (6.0.1) |
| - | From `pli-patchs`: Hugging Face links pasted in `serve`, `pull`, `info`, `plan` (read as owner/name); `PLI_PRIORITY_AGING_S` (priority aging, off by default, not to be switched on in production without Nicolas's agreement) | b06f877, a3c2e22 |

| - | 6.0.2: Ollama-compatible API (`/api/version`, `tags`, `ps`, `show`, `chat`, `generate`; key required), checkpoint at the end of the tools block, up to 3 saved system blocks warmed at start, tiny-voca lexicon | c75506a (in production since 24/11 16:58) |
| - | Explicit-image filter and `quantize_encodeur` tried, then both removed (filter: Nicolas, 24/11 21:21; `quantize_encodeur`: no peak gain on Krea 2) | 786404e, reverted by 09bd09c and 04be66e |
| P1 | Inference view (design D chosen 24/11 21:59): `/ui/api/activity` from `PLI_EVENTS` (requests through queue, loading, reading, writing or computing, done; tokens read, resumed, written, read and write tok/s, first token; size, steps, s/step; movements and snapshots to the millisecond), machine tiles without watts, models in memory, `POST /ui/api/cancel` (stop the generation of a family). Page restyled with Pico CSS 2.1.1 (MIT, local) and the wireframe logo; style attributes through CSSOM (the CSP refused them). r2d2 dashboard reads the same route (commit 91f7505 there), hidden until this is in production. Not yet: pause and resume of a queue (no engine support), stop a text request | 2bb94cc |
| - | Guard: video key frames (`first_frame`, `last_frame`) not read as text (raw base64 matched refused words by chance: false « mineur »); Kokoro English voices `kokoro-en` (af_heart), `kokoro-en-m` (am_michael) in the default catalog. Production: same two voices added to `~/serveurs/pli/gen/voix.json` (backup `.avant-kokoro-en-20261124`) and `spacy` + `en_core_web_sm` installed in `~/venvs/mlx-audio` (misaki English needs them; freeze before in `~/serveurs/pli/gen/mlx-audio-freeze-avant-spacy-20261124.txt`) | f8342a5 |

Measured on 24/11 after 6.0.2: a new Hermes conversation (CLI, 19 351 tokens) took 69 s the first time after the restart
(no saved block yet) and 0.33 s the second time (19 344 tokens reused). The saved blocks are warmed at the next start.

## Priorities of Nicolas (24/11/2026, 20:44 and 20:53)

| Order | What | Notes |
| --- | --- | --- |
| P1 | **Inference view revisited**, in the r2d2 dashboard **and the same view in the PLI page** (Nicolas, 24/11 21:21): loading, unloading, checkpoints, which model reads, writes or computes, kind of work (text, image, video, voice), GPU or Neural Engine | PLI already exposes movements and activity by model in `/health` and `PLI_EVENTS` (lot 2, macmon); the dashboard view reads them. Coordinate with the « optimisation stack » conversation, which built the current view |
| P2 | **Hermes start snapshot**: a PLI route that reads a prompt base and saves its checkpoint without answering; a small Hermes plugin (no change to Hermes's code) that sends its prompt base at start and when it changes. With it, the **Hermes skills for images, video and voice written for PLI**, published with the setup script | check first that Hermes loads such a plugin |
| P3 | **pli-able**: tool setup (lot 5: Hermes network, skills, profiles; Qwen Code; Claude Code; dsh), generated configuration to copy or access asked; released on GitHub with PLI (lot 11) after Nicolas's agreement | |

**6.2 addition (25/11 13:47)**: keep the router (and the voice of Shyrka) wired in memory so macOS cannot swap them
(MLX wired limit: to check in the installed MLX before use). The set-aside of the 27B under pressure stays off
(pression_mise_de_cote false): never unload the 27B (Nicolas, 25/11 13:23).

**Done on 25/11 (evening, branch pli-6, not in production)**: `pli-lora-natif --sauter-f32` (ed5b186) and `--f32`
(F32 targets converted for the h3.c-lora branch `lora-f32`, which merges them once at load into audio_patch_proj and
final_layer.audio_out); an image LoRA fits every model of its class, so krea2q48 takes the Krea 2 LoRA (a0f048e;
mflux on the pre-quantized q48 weights still to check by a render). Anionex h3-image-mlx 0.1.0a10 measured against
the served felix-ab port: 45 to 88 s against 141 to 145 s per 1024x1024 image, about 2.5 GB per stage against 14.7
GB; candidate to replace felix-ab for h3image after Nicolas looks at the images (one H3 Image LoRA only, through
`H3_LORA`, force 1).

**Rule (Nicolas, 25/11 22:28): the engine never forces a rendering mode, the user chooses it.** h3image was drawn on a
2048x2048 canvas then shrunk (felix-ab default `min_generation_area`, 4 194 304 pixels), 4 times the pixels asked
for: production catalog set to `"surface_min": 1024` (off) on 25/11 22:30 (copy `.avant-surface-min-20261125`). For
6.2: a per-request option (canvas size, or "native", the default) on the API, the page and Hermes, read the same
way by every image engine; the catalog value is only the default.

**Release decision (Nicolas, 25/11 11:16)**: nothing goes to GitHub before **6.2**, so that the post matches what a
newcomer gets: 6.2 = 6.1.2 (set-aside under memory pressure, Inference view of the page) + P2 (Hermes start snapshot
and skills) + P3 (pli-able) + lots 3, 3b and 4 (novice install, third-party programs by pli setup, models from the
page), then lot 11 (release preparation). Public today: 5.6.5 (17/11).

## PLI 7 (agreed 24/11)

- Video engine from PipeNetwork/minimax-h3-mlx (Nicolas, 25/11 21:59): fork it and port it into PLI to go faster
  than h3.c, with MLX models (published 8/6/4-bit builds) and LoRA. Starting point measured on 25/11 (512x512, 22
  frames, 4-bit DiT, mlx-vlm 0.7.6 added: missing from its requirements): 9.7 s per pass against 3.9 s for h3.c
  (BF16 streamed from the SSD), peak 47 GiB for its bf16 text encoder (run in its own process, else both stay
  resident: over 64 GB) then 35 GiB for DiT + VAE, against 9.8 GiB for h3.c. Levers to measure first: 4-bit text
  encoder, DiT weights streamed by block (as Anionex does for images), PLI's own kernels; LoRA as a side path
  beside the quantized matmul (Anionex `core.py` delta) so that several LoRA and a force are possible.
- Search engine in the expert view: LoRA by model (Civitai public API: query, type, base model; Hugging Face), switched on
  per model, plugged into the existing LoRA library; models of every kind (text, code, voice, image, video) from
  Hugging Face; recommended presets (steps, guidance, LoRA strength) taken from the model cards.
- Memory manager that negotiates with the children (Nicolas, 25/11 13:45): each program declares a fixed part (weights)
  and a flexible part (caches, LoRA kept in memory, prompt cache, disk reads); PLI gives each a budget and, under
  pressure, asks first to shrink the flexible parts (27B prompt cache, video to disk reads, image cache) instead of
  unloading anything. h3.c needs a command channel to switch modes while running. Reason: on 25/11 macOS swapped the
  router almost whole (4.9 of 5 GB) and 2.7 of 38 GB of the 27B; unloading the 27B is refused (Nicolas, 13:23).
- Small requests on CPU + Neural Engine while a heavy job saturates the GPU (Nicolas, 25/11 13:45). First a bench:
  router 4-bit on the CPU during a H3 video (latency of the 30 sentences, video speed with and without); worth it if
  the router stays under 0.5 s and the video loses less than 5 %. Shared memory bandwidth is the main risk.
- Start snapshot for every model, with or without LoRA (Nicolas, 25/11 14:21): taken at the first load, read back for a
  quick return; a size budget for the snapshot folder (oldest and least used dropped first) and a free-space check
  before writing. Today only the general model has a startup cache (73 s cold, 9 s warm on c3po).
- Storage choice (Nicolas, 25/11 14:21): one disk and folder for the models, another for the snapshots, chosen in the
  page or the CLI, with a helper that measures each disk (read speed, free space) and proposes the fastest one that
  holds the need. Goes with lot 4 (models from the page).
- Names (Nicolas, 25/11 14:50): PLI-P becomes **pli ant** (an ant; and « pliant » in French); the phone module is
  **pli mobile**.
- pli ant (Nicolas, 25/11 14:21): small requests sent to other computers of the network (a short prompt on luke when
  c3po is full). Same idea as PLI-P (pool with luke, 10/10/2026); needs the memory manager first.
- pli mobile (Nicolas, 25/11 14:21): a module for a phone, either working for PLI or serving alone as a mini server;
  first automatic pairing by network scan (Bonjour/mDNS). Link security between clients (Hermes, phone) and PLI, both
  ways: PLI makes its own certificate; pairing (PIN or QR code shown on the page) gives the client the certificate
  fingerprint and its key, and the client pins that fingerprint (no public certificate authority needed on the LAN);
  for calls back (PLI to Hermes) the same exchange in the other direction, i.e. mutual TLS.
- Heretic on demand (Nicolas, 25/11 14:24): PLI runs p-e-w/heretic (AGPL-3.0, an outside program in its own venv,
  installed and checked by pli setup, never vendored) to lift a model's refusals; first run on Sabi-Noema bf16
  (heretic 2.1.0, 100 trials, slices of 4 h with the production cut, resumed from its study journal). Requantization
  and the switch in production are decided by Nicolas once the trials are in.
- To check then: Civitai downloads that need a key, whether CivArchive has an API, LoRA for MiniMax H3 (h3.c has no
  LoRA: merge into the DiT weights).

## Next lots (proposed order)

| Lot | What | Why now | Size |
| --- | --- | --- | --- |
| 3 | **Novice start**: one command installs and starts (`install.sh`, then `pli` with no argument opens the page, `pli web`); automatic machine profile from the memory (every Apple Silicon, 8 to 192 GB; tuned first for M1 Ultra 64 GB), a small default model downloaded, a first answer with no setting; a terminal assistant mirroring the page's | first working install end to end | M |
| 3b | **Third-party programs installed and checked by `pli setup`** (Nicolas asked on 24/11 22:58 which programs PLI does not recode): MLX and mlx-lm, transformers and tokenizers, xgrammar, mlx-vlm, onnxruntime (tiny-voca) in PLI's venv; mflux (images), minimax_h3_mlx (h3image), mlx-audio with misaki, spacy and `en_core_web_sm` (voices, English needs them), h3.c (video, to compile or ship prebuilt for arm64), ffmpeg and macmon (Homebrew). Today: four separate venvs set by hand on c3po. Recoding them is months for little gain; the novice blocker is the install. One generation venv when versions allow, each piece checked with a clear message | part of the novice install | M |
| 4 | **Models from the page and the CLI**: `pli models add NAME-OR-URL` (links read since b06f877) and the Model tab: supported architecture, licence, disk room, fits in memory before the download (`pli plan` rules), the list of models that fit this machine (like `pli models`), MLX variant chosen or proposed; without an MLX version PLI proposes the conversion with a rough time estimate for this machine and the person decides; download with few connections (the Freebox restarts under heavy load: 2 connections by default, a setting); catalogue entry with its role (text, image, voice, video); delete with confirmation | without it a novice is stuck at the first model | L |
| 5 | **Tool connection, generated configuration first** (decision of 24/11): for Hermes (provider, model, voice, images, video, transcription), Qwen Code (OpenAI base URL and key), Claude Code (`/v1/messages`, Anthropic format: checked on 24/11, it answers through the parent, delegation works), dsh: the page and `pli connect TOOL` print the configuration to copy, and the way back; applying it on the tool's machine comes later, if reasonable | the page already shows snippets | M |
| 6 | **Launch profiles for novices**: code, voice assistant, creation, small machine, all included, profiles with LoRA; written as TOML profiles, activated from the page or `--profil NAME` | uses the profiles of batch 2 | S |
| 6b | **Ollama-compatible API** (agreed 24/11; Home Assistant uses it): routes read from Ollama's official API documentation, not guessed; then `continue_final_message` | after the novice install | M |
| 7 | **Generation on the page**: catalogues, LoRA library (private LoRA never on GitHub), generation cache sizes, disk reading of image and video on and off, request journal tab | rest of the agreed scope | M |
| 8 | **Try space**: text, image and voice (exists, slice 1) completed with transcription and video | small | S |
| 9 | Startup cache keyed without the release number (each new release now costs one cold start, 73 s instead of 9 s on c3po), hot reload of `[runtime]` without restart, history charts kept server side, accessibility pass, a read-open switch for the LAN monitor | comfort | S |
| 10 | h3.c integrated, reviewed for M1 Ultra: "we test, then decide" | after the page | L |
| 11 | **Public release preparation** (no publication without Nicolas's agreement): English everywhere, no personal data (paths, names, hosts of c3po), private LoRA never in the repository, secret scans (gitleaks, semgrep, Strix on the local copy) | when the novice path works | M |

## Rules kept

- Code and docs in English; nothing on GitHub without Nicolas's agreement; private LoRA never on GitHub.
- The minors guard cannot be changed from anywhere.
- Live monitoring runs only while the page is open (macmon is started by the page and stopped 15 s after its last
  reading); the movement watcher is the exception: one in-memory comparison a second, because a movement missed is lost.
- Everything that loads a model on c3po goes through the bench queue; the production is never cut by hand.

## Open questions for Nicolas

- Password of the page in production: set it with `pli web-password --config ~/serveurs/pli/pli6.toml` at a terminal of c3po
  (until then the page is closed to the network, open on c3po itself).
- Names to accept for the page: `[ui] hosts = ["c3po.home"]` (an IP address always works).
