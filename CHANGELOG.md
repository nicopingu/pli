# What's new in PLI

Each release's section below lists its changes and the measurements behind them. `pli update` is disabled in this
fork: update with `git pull` and `pip install` (see [RUNBOOK.md](RUNBOOK.md)).


## 0.8.0 (2026-12-06)

First public release under the 0.x numbering (the internal releases 0.7.81 to 0.7.88, listed below, follow 7.8.0;
the previous public release was 5.6.5). Since 5.6.5:
- Qwen4-35B-A3B (MoE, MTP head, `qwen4_exp` family) is served and validated on the M1 Ultra 64 GB; it is PLI's main
  model there since 0.7.81.
- Several models in one service (`--multi`): the main model, a light router model, an exclusive fallback loaded on
  demand, and the generation models (image, voice, video) started next to them.
- PLI-auto: the `pli-auto` virtual model cuts the tools and the skills index of a request to the context profile of
  its conversation (planned by the router on the first message, learned per client, editable on the web page).
- Agent sessions keep their resume point (0.7.83), conversations spilled to disk are written by a thread of their own
  and the last-message checkpoint is on by default (0.7.84), the row kernels follow MLX 0.32.5 (0.7.85).

## 0.7.88 (2026-12-06)

- Connection tab, Hermes block: with several models (`--multi`) it gives the whole setup now used on r2d2 instead of
  the main model alone: `pli-auto` as the main model, the light model (the router) as the fallback and for Hermes
  0.23.6's short side tasks (titles, memory query rewrite, audio tags, group router, mail monitor, profile blurb),
  the main model by its own name for the other side tasks and the subagents (never `pli-auto`, whose tool cut belongs
  to the conversation), and `max_concurrent_children` set to the places PLI has beside the parent.

## 0.7.87 (2026-12-06)

- PLI-auto (on mode, the `pli-auto` virtual model) no longer cuts a tool the agent is told to call. Hermes asked for a
  tool its conversation's profile had dropped (« image »: 11 tools of 39): its `tool_search` named the tool, PLI-auto
  cut it from the next request again, and the same search came back every 1.4 s (60 identical replies). Now:
  - the groups of the offered tools a tool result names come back for that request (OpenAI `tool` messages,
    Anthropic `tool_result` blocks);
  - three assistant turns running with the same tool calls (names and arguments) give the conversation every tool
    from then on (`pli_auto_loop` in the events).

## 0.7.86 (2026-12-06)

Nothing served in production changes (no pose needed).
- GLM-5 flash router: the packed kernels follow MLX 0.32.5's gemv_t tiling (BM 4: one pass per row of simdgroups,
  partials added in MLX's order), so the router keeps MLX's one-row bits with MLX 0.32.3 and 0.32.5 instead of falling
  back to `matmul_rows`. `_ROUTER_TG` asked for 1,024 threads a group, more than an M1 Ultra allows for its pipeline
  (896, fewer with more rows): the first call of a shape takes the most the GPU accepts. On an M1 Ultra the 32-thread
  kernel is the fastest (13 / 18 / 36 / 61 us at 1 / 4 / 8 / 16 rows, `matmul_rows` 15 / 29 / 35 / 53, `_ROUTER_TG`
  3 to 4 times longer): `PLI_GLM_ROUTER_TG` defaults to 0 before M4, 1,024 from M4 on.
- `tools/pli-cibles`: no Inkling test group (Inkling has not been served since 04/12), `src/pli/additions` and the
  Qwen4 family classed (the 0.7.85 pose in auto mode had chosen every group, Inkling's tests included).
- Full suite: 4,686 passed.

## 0.7.85 (2026-12-05)

- PLI's row kernels follow MLX 0.32.4 and 0.32.5 again, so that every row of a verify window gives the bits of MLX's
  one-row call (34 tests failed with MLX 0.32.5; the full suite passes again, 4,685 tests):
  - MLX 0.32.4 sums each lane's inputs in fp32 (`U(x[i]) + ...` in `load_vector`) where 0.32.3 added runs of 4 or 8 in
    bf16. The kernels of Qwen4 (flash_next), GLM-5 flash, Gemma and Nemotron lightning copied the bf16 runs;
    `pli/kernels/mlx_sums.py` writes the runs as the installed MLX sums them (`PLI_MLX_FLOAT_XSUM` forces one rule).
    On Qwen4-35B-A3B the 13 measured replies are identical, at the same speed (writing 100/93/86/85/78 tokens/s at
    code/1k/8k/32k/64k against 101/90/89/85/72).
  - MLX 0.32.5's `gemv_t` splits K when a long K has few outputs: `matmul_rows` and the GLM-5 router follow it.
  - MLX 0.32.5 tiles 4 to 16 quantized rows (`qmv_mma`; from 3 rows off Ultras), and a several-row bf16 product never
    gave one-row bits every time. LFM2-MoE's windows (the LFM2.5-8B-A1B router) had fallen from 8 exact rows to 3:
    `pli/kernels/mlx_rows.py` cuts such products into calls that keep one-row bits (`PLI_MLX_ROW_CHUNKS`), and the
    router checks 8 rows again (2.9 ms a row in a window of 8 against 7.3 ms for one row).
- Tests: the tiny-voca lexicon test no longer leaves a module without `__spec__` in `sys.modules` (three GLM image
  tests failed after it in the full suite only).
- Spills: waiting for the end of a reply before writing was tried and dropped. Writing on the long agent turns was
  already at the in-memory speed (no disk: 75-85 tokens/s at 31,000 to 50,000 tokens), and the wait delayed the next
  turn's first words (92.2 s for the session against 89.5).

## 0.7.84 (2026-12-05)

- Two settings that production already used are now on by default, so that a plain `pli serve` behaves as measured:
  - `PLI_SPILL_BACKGROUND=1`: a conversation evicted to disk (`--spill-gib`) is written by a thread of its own. Off,
    it was written on the engine thread while a reply was being written. On the agent session of pli-bench-v2
    (Qwen4-35B-A3B, `--spill-gib 40`), writing on the turns past 25,000 tokens went from 48-62 tokens/s back to
    73-86 (81-90 on the shorter turns, unchanged), and the whole session from 93.1 s to 89.5 s; first words 72.0 s in
    all (71.2). `PLI_SPILL_BACKGROUND=0` writes on the engine thread as before.
  - `PLI_LAST_MESSAGE_CHECKPOINT=1024` (0 turns it off).
- Correction to 0.7.83: its agent-session figures were measured with spills written on the engine thread, not as in
  production; with production's settings (now the defaults) the session takes 89.5 s.

## 0.7.83 (2026-12-05)

- Agent sessions (a side question each turn, left out of the next one): measured on Qwen4-35B-A3B with pli-bench-v2,
  eight turns from 6,452 to 50,537 tokens, the first words came in 71 s in all instead of 121 (oMLX 0.8.5: 109), the
  whole session in 93 s instead of 138, with `PLI_LAST_MESSAGE_CHECKPOINT=1024` and conversations spilled to disk as
  in production. Two fixes made that hold:
  - A prompt drops its own checkpoint copies, the longest first, before memory refuses it. Copies taken during a
    prefill sit outside the store until it ends, so evicting the store could not free them: the 50,537-token turn was
    refused after its last chunk (42.0 GiB asked of 41.8, 2.4 GiB of them its two copies).
  - The checkpoint at the start of the last message goes to disk when it is evicted, even though its own prompt's end
    continues it: only a later turn's continuation spares the write. The next turn, which keeps the history but not
    the side question, reads it back instead of the whole prompt (13 s instead of 62 at 50,537 tokens).
- `PLI_CHECKPOINT_TRACE=1` writes, at each resume, the checkpoints held and which ones the prompt could use, and the
  terms of a memory refusal.
- The general model's log line says who resumed it (after a manual /unload it came back with no request noted).
- PLI-auto can ask a Liquid AI d1 decision model for the profile (`plan(..., style="d1")`): its own prompt, the
  profiles but the catch-all as options, its answer through the release's temperature. `tools/vl-text-export` makes
  the text model of a vision-language MLX export (d1-2B is LFM3-VL-2B) a folder PLI serves. Measured on 40 first
  messages written for the test: d1-2B right 34 times, LFM2.5-8B-A1B 33; at their best thresholds (0.5 and 0.8) d1
  keeps the right tools as often (38) with fewer falls back to « complet » (6 against 10), in 128 ms against 167.
- PLI-auto profiles: the code, image and home descriptions say what they cover (disks and logs; video and voice;
  shutters).

## 0.7.82 (2026-12-05)

- Exclusive model: a request for it that arrived while the main model was coming back no longer holds that return for
  five minutes, and every request with it. It was counted as one of the exclusive model's requests before it waited
  at its door, a door the return held closed while those requests ended. The return now waits only for the requests
  being relayed, and the door answers « not available, try again » at once while the return runs.
- PLI-auto, observe mode: requests without tools are left alone (nothing a profile cuts; they only kept the router
  busy, beside the guard it also judges).
- The ants are experimental: `ant_to` is ignored unless `[multi] experimental = ["ants"]`.
## 0.7.81 (2026-12-05)

New numbering (Nicolas, 05/12/2026): 7.8.1 becomes 0.7.81; the first public release on GitHub will be 0.8.0.

- PLI-auto virtual model: a client that names the model `pli-auto` (or `pli-auto · effort … · raisonnement …`) gets the
  main model with its conversation profile applied, whatever `auto_mode` says; the others follow `auto_mode`.
- PLI-auto tells clients apart by their X-PLI-Source header, else by the fingerprint of their tool set.

- PLI-auto, observe mode (`[multi] auto_mode = "observe"`): for the first message of each conversation, from any client,
  the router picks a context profile from the raw user message (the recalled-memory block a harness adds is taken
  out); PLI writes down that plan and the tools the conversation then calls (`pli-auto.jsonl`, no message text). No
  request is changed yet. Profiles: groups of known tools a profile drops (a tool no group knows always stays), skill
  categories it keeps, the router's threshold (0.8, under it: « complet ») and examples; built in, or a JSON file
  (`PLI_PROFILES_FILE`). Measured on 5 first messages (Hermes's real 38 tools and 110 skills, Qwen4): first word
  1.5 to 2.6 s with a warmed profile against about 13 s with Hermes's whole context (37 s with nothing cached); the
  router right 4 times out of 5 in 140 to 205 ms.
- PLI-auto, on mode (`auto_mode = "on"`): the request cut to its conversation's profile (tools of dropped groups out,
  groups the conversation has called brought back, skills index cut to the profile's categories), and the system
  prompt's lines that change from one conversation to the next moved to its end, so the rest stays in PLI's cache at
  the first message. PLI learns those lines per client from the first messages it sees (line hashes only,
  `pli-auto-lines.json`). Each new message of the user is planned too: the groups its profile keeps come back for the
  rest of the conversation, so a tool the first message did not need is never missing later (tool results are not
  planned).
- Web page, Model tab: the context profiles seen and edited (description, groups dropped, skill categories, threshold,
  add or remove a profile, back to the built-in ones), with what the observer saw per profile: first messages, the
  share of conversations whose calls stayed inside the profile, the tools called from outside it.
- Vision: the Qwen tower evaluated block by block (the lazy graph held every layer's activations: about 20 GiB at the
  worst case); the workspace is measured on one image with the whole visual-token budget, so an image may use the
  whole budget again; the reserve of a request is its share of that measure.
- `pli serve --vision` accepts Qwen4 (`qwen4`, `qwen4_moe`); its tower loads under the Qwen3.5 name mlx-vlm accepts.
- tools/h3mlx-quantize (was h3mlx-quantifier) and minicpm5_kl.py in English.
- Request history (`/ui/api/state`, `history`): generation requests (image, video, voice) are listed with the text
  ones, with their origin and an excerpt of their prompt (`prompt`, or `input` for speech), newest first. The parent
  notes them when they arrive (gen/supervisor.py); memory only, as for text.

## 7.8.0 (2026-12-05)

- Qwen4 reads images (`--vision`): its vision tower is Qwen3.5's (same upstream code), loaded by the shared Qwen
  frontend; an image prompt is prefilled layer by layer from its embeddings (the n-gram tables keep the token ids, as
  the reference's PLE ids). The reference's interleaved 3-axis rotation is applied in the attention, the indexer's
  queries and its pooled blocks (each at its first row's position); the text after an image decodes on the fused
  kernels at shifted positions. Text-only prompts keep the exact previous arithmetic.
- The Qwen image processor reads Qwen4 checkpoints, whose standard tokenizer sits in `tokenizer-compat/`.
- Qwen4 MTP drafts: `PLI_FLASH_MTP_TAU` cuts a draft chain before its first draft past the first whose draft
  probability is under the floor (tqLLM's `mtp_tau`); the cut is read at the next round's start, texts are unchanged
  (exact verification), fewer rows are verified when the draft hesitates. Off by default until measured.
- `tools/pli-affected-tests [--run] BASE [HEAD]`: the test files touched by a change (import graph of `src/pli` and
  `tests`: direct importers with their lazy imports, then module-level dependents; tests that name a changed module),
  the whole suite past 60 % of it or for a file it cannot place. A one-module change runs a few files instead of 4,800 tests.
  `--files F...` takes files instead of a git range.
- `tools/pli-errors` (launchd `fr.fenix.pli-errors`, every 2 min): the errors and warnings of the PLI logs (Python
  traces, failed or error lines, HTTP 5xx, Python warnings), grouped by signature into `pli-errors.log` and
  `pli-errors.json`; `summary` lists them, `tests` gives the tests of the PLI files the errors name.
- `tools/pli-timestamp`: the launcher pipes the server's output through it, so each log line starts with its date and
  time (the log had none); `pli-errors` keeps that time.
- The copy log (`PLI_COPY_LOG`) moves to `<file>.1` past `PLI_COPY_LOG_MAX_MB` (50 MB); it had reached 100 MB.
- Generation room wait: when a child lacks memory, the wait for the bench queue now ends once no memory has come back
  for 15 s (it waited the whole 120 s with an empty queue: an image waited 2 min before the general model was set aside).
- `pli recommend`: reads this Mac (chip, memory, read speed of the models' disk) and proposes per category (text,
  router, voice, transcription, image) the models of `config/catalog.json` that fit, as a server (75 % of the memory)
  or a workstation shared with your apps (50 %); a low-memory variant only on a fast enough disk; image models counted
  as loaded on demand. `--download` fetches them (asks first) with a number of parallel files that follows the median
  measured speed (up while it rises, back when it falls). `--ram-gb` plans for another Mac.
- Named configurations: `pli config:save NAME` keeps the settings file under a name (`~/.config/pli/configs`),
  `pli config:saved` lists them, `pli config:use NAME` brings one back (the current file kept first); PLI applies it at
  its next start (`pli restart`, or Reload in the page).
  The Model tab of the web page has the same card (Saved configurations: save current, use).
- `pli connect TOOL --write`: Qwen Code (`~/.qwen/settings.json`, its model entry) and Claude Code
  (`~/.claude/settings.json`, the `ANTHROPIC_*` variables of its `env` block) get PLI written into their settings, a
  copy `.before-pli` first; the key from `--key-env` when it is set. Hermes and dsh stay printed only.
- The web page's Model tab opens on « Models for this Mac »: the same plan as `pli recommend`, server or workstation,
  each model with its memory and a Download button (admin token), its progress and the number of files at once.
- English everywhere in the code: about 1,000 French names renamed in three passes (generation children, the guard,
  the web page, install, tests), the guard module is `gen/guard.py` (`gen/garde.py` kept one version as a shim),
  French command-line flags get English names (the French ones stay as aliases), `pli disks` and `pli third-party`
  (`disques` and `tiers` still answer). French keys of `PLI_GEN_CONFIG` and `lora.json` are still read. Left for the
  next version: values exchanged with clients (`/activite`, activity states, error types) and setting families.
- `PLI_SYSTEM_PREFIX`: text put before the system message of chat requests (OpenAI, Responses, Anthropic), not read by
  the choose route; the router gets its identity and role from it (it had said it ran on Claude).
- DFlash: taps of different row counts (a mixed forward; seen once in production, a request failed on a concatenate)
  now skip the drafter context for that forward instead of failing the request; texts do not change.
- `tests/test_affine_rows.py` repaired (its seven failures were the test's: import order against its fake module, the
  text-LoRA names missing from its namespace, and 5/6/8-bit groups now routed to `simd_qmm_bits`).

## 7.7.2 (2026-12-05)

- Image prompts: the encoding of the image part writes `vision_start` and `vision_end` (images, video frame groups,
  visual tokens, duration) in the event log. The Inference view shows it as a `vision` step of the reading
  (`vision_tokens`, `vision_start`, then `vision_s`): the reading looked stuck at 0 for the 4 to 6 s of the encoding.
  The image embeddings are evaluated before `vision_end` (MLX is lazy: the tower ran in the first chunk otherwise).
- Inference view: a generation refused for want of memory (`gen_refused`, type `memoire`) stays waiting with
  `waiting_reason: "memory"` and `refused` (count): the supervisor serves it later under the same identifier. Nothing
  for 150 s after the refusal: closed as refused.

## 7.7.1 (2026-12-04)

- `/v1/pli/choose` names the chosen option `choice` (`choices` in 7.7.0, easily taken for the OpenAI list; `choix` of
  7.6 is added with `PLI_OLD_KEYS=1`, and always on the old route `/v1/pli/choisir`).
- Qwen4: DFlash2 draft (`RadixArk/Qwen4-35B-A3B-Dflash2`) wired to Flash Next, read on the mixed attention input of the
  next layer; greedy texts identical to the plain decode. MTP stays the default: DFlash2 wins only on sampled code
  (94 vs 86 tok/s). At most `PLI_FLASH_DFLASH_DRAFTS` (4) drafted tokens.
- Qwen4 experts read from disk (`--ssd-experts`): the prompt path no longer assumes 4-bit g32 experts (it crashed on the
  first prompt with g64 experts).
- Flash Next prompt kernels build again with MLX 0.32.5 (`qmm_t_impl` takes an output type).
- n-gram tables of the oQ releases (`shards.N`) found from the weight count, and read from the SSD at any affine width.


## 7.7.0 (2026-12-04)

- Internal names in English: 1,412 functions, classes, methods and tests and 87 files (`gen/fils_image.py` ->
  `gen/child_image.py`, `gen/superviseur.py` -> `gen/supervisor.py`, `config/reglages.py` -> `config/settings.py`...).
  Behaviour unchanged, same test results as 7.6.16. `gen/garde.py` and the requests quoted in its tests are left as
  they are. `tools/pli-rename` replays the renaming on any branch (`check`, `apply`, then `keys`).
- Configuration keys and event fields in English (281 names: `memoire_go` -> `memory_gb`, `[principal]` -> `[main]`,
  `[[modele]]` -> `[[model]]`, catalogs' `modeles`, `classe`, `chemin` -> `models`, `class`, `path`...). The 7.6 names
  are still read for one version (`pli.compat_keys`): one line per file says which ones were found, and the English
  name wins when a file has both. With `PLI_OLD_KEYS=1`, `/health`, `/running`, the web page's API and the event log
  also carry the 7.6 names, for readers not moved yet.
- Generation children: `--catalog`, `--voices`, `--outputs` (the 7.6 `--catalogue`, `--voix`, `--sorties` still work);
  `gen/fils_audio.py`, `fils_image.py` and `fils_video.py` stay one version and run the new files.
- PLI's own routes, actions and headers in English: `/v1/pli/choose`, `/v1/pli/requests`, `/v1/pli/wake`, the
  general model's `release`, `cap`, `give_back`, `parallel`, `ui-state`, `ui-reapply`, the children's `/health`,
  `/memory`, `/state`, and `X-PLI-Token`, `X-PLI-Priority`, `X-PLI-Waits`, `X-PLI-Request-Origin`. The 7.6 names are
  still read; `/v1/pli/choisir` and `X-PLI-Priorite` stay for `gen/garde.py`, and the old route always answers with
  the 7.6 field names too (the guard reads `probabilites`).
- Left for later: state values (`charge`, `de_cote`, `chargement`...), the options of the test children, messages that
  quote a 7.6 key name.

## 7.6.16 (2026-12-04)

- Qwen4 family (`qwen4`, `qwen4_moe`, through `qwen4_exp`): Qwen4-35B-A3B served from MLX checkpoints in either layout
  (transformers' `model.language_model.*`, mlx-lm's `model.*`), oMLX oQ tables `ngram_embedding.N`, the standard
  tokenizer from `tokenizer-compat/`, sigmoid or SiLU output gate, dense variant. Checked against transformers on tiny
  random checkpoints (max diff 4.3e-5 and 4.7e-5, argmax 12/12). On c3po, uncensored oQ4e-mtp: 98 tok/s code, 81 prose,
  960 tok/s prompt reading at 2K; 34 GB, 22 GB with `--ple-on-ssd`.
- `--ssd-experts` for any affine expert format: the streamed MoE uses the any-format expert kernels (Qwen4 oQ4e: experts
  4-bit g64, shared expert 8-bit g128). Before, the 4-bit g32 kernel read the shared expert too: NaN from layer 1 and a
  routed id 256. Resident and streamed decoding give the same tokens and identical logits.
- MiniCPM5 family with lazy absorb (`PLI_MINICPM5_LAZY_ABSORB`), Olala several rows, H3 Image GPTQ; comments in
  English; settings table regenerated.

## 7.6.15 (2026-12-02)

- The guard's judge (`guard_judge`, the router) is never lent to a generation (`annexes_pretables`). Lent on 12/02 at
  22:07, it left every following image request without a judge while the image child stayed loaded, and the guard
  refused them all (`juge_indisponible`); a generation short of memory now asks the 27B's caches, as before 7.6.13.
- The Inference view's metrics now cover generation: `metrics.gen` gives, for each kind (image, video, voice, listen),
  the median seconds per request, per step and to load, the last size and steps, and for sound or video the seconds made
  or heard per second of work (`speed`). The dashboard shows them in the image, video and audio cards, as it already
  did for text.
- Speech (`/v1/audio/speech`) logs the length of the sound it made (`audio_s`), transcription the length of a WAV it
  heard; video's requested seconds and size are read from its end event.
- The image child finds the `pli` package beside its own file: started with `-I` from the mflux venv, h3image (stages,
  LoRA) no longer depends on PLI being installed in that venv (`ModuleNotFoundError` on 12/02, 19:18).


## 7.6.14 (2026-12-02)

- A generation child already running that refuses a model bigger than its family's budget (Z-Image, 25 GB, in an image
  child started for 12 GB) now gets the same room as a launch: when no other family can be stopped, the side models
  (`annexes_pretables`) and then the 27B's caches are released for what is missing, memory is read again and the request
  is tried once more. Before, the 503 went back to the client.


## 7.6.13 (2026-12-02)

- `[multi] annexes_pretables` (empty by default): side models of this Mac (the router) that a generation child short of
  memory stops first, before asking the 27B to free its caches; they start again once the generation gives the memory
  back. The 27B is never unloaded for it. While the router is stopped, text turns skip the routing and go to the 27B, and
  the image guard refuses (its judge is away) rather than letting a request through unread.
- HTTPS clients (port 8443): the check « has the client left? » peeked with MSG_PEEK, which an SSLSocket refuses: image
  requests from Hermes ended in 500. It now peeks at the TCP socket under the TLS stream.


## 7.6.12 (2026-12-02)

- Text LoRA served without fusing it into the weights (`PLI_LORA_TEXT=<mlx-lm adapter folder>`): the quantized weights
  stay as they are and `scale * (x @ a) @ b` is added to each adapted projection, through the module's class (prompt
  prefill by mlx-lm, routers) and through the kernels that read the weights themselves (`row_matmul.project` and
  `project_stack`, the lanes' stacked groups, the unpacked prefill MLP). An adapted MLP stays on the GPU instead of sharing
  the Neural Engine; projections that rotate their rows (`PLI_XF`) refuse the adapter. Layers behind a plain hook (DFlash's
  `_LayerHook`) are reached.
  - 35B (Qwen3.6-35B-A3B, Sabi distillation LoRA on 8 layers, 50 modules): same replies as mlx-lm's LoRALinear on the
    same requests but one near tie.
  - 27B (synthetic LoRA, rank 8, 16 layers with their MLPs): prefill -13 % (adapted MLPs off the Neural Engine), decode
    +6 % per round.
- Snapshot key: `PLI_MTP_*` and `PLI_HYBRID*` leave the settings fingerprint (they only choose drafts, which the model
  checks), so a change of draft head or hybrid setting keeps the saved prompts.


## 7.6.11 (2026-12-02)

- Prompt prefill of the 27B in two staggered halves (`PLI_ANE_PIPE=1`, off by default; needs `PLI_ANE_FFN=1` and
  `PLI_ANE_REQUANT_CPU=1`): the Neural Engine computes half B's FFN of layer k while the GPU runs half A's attention of
  layer k + 1, and half A's while the GPU runs half B's, so it no longer idles through attention and DeltaNet (48 %
  busy at 16K before). With 26 units on the Neural Engine for the halves (`PLI_ANE_STEPS=256:14,512:26,1536:18`):
  334, 363 and 301 tokens/s at 2K, 16K and 64K against 297, 309 and 258 (+12 %, +17 %, +17 %), 27B 4 bits, M1 Ultra.
  The bits change (two halves instead of one chunk): the setting enters the snapshot key like every `PLI_*` setting.
  On 12 real agent requests (6,000 to 20,000 tokens, greedy, 200 tokens) 11 replies are identical, the twelfth picks
  another search query.
  - `additions/ane/ffn.py`: `_State.begin()` and `end()` (`layer_cpu()` in two steps), `begin_mlp()`, `end_mlp()`,
    `pipe_ready()`; `families/qwen3_5/family.py`: `_prefill_pipe()`, reached from `prefill()` and `prefill_steps()`.
- Snapshots: `PLI_SNAPSHOTS_KEEP` (8 by default, as before) sets how many system-block snapshots the folder keeps;
  `PLI_SNAPSHOTS_KEEP`, `PLI_SNAPSHOTS_BUDGET_GB` and the `PLI_GEN*` settings (image and video generation, other
  models) leave the settings fingerprint of the snapshot key: they never change a checkpoint's bits.
- MLX 0.32.4 and 0.32.5 for the SSD expert extension (nanobind 3.1.0, read in MLX's CMakeLists); bounds
  `mlx<0.32.6` and `mlx-vlm<0.9` (MLX 0.32.5 and mlx-vlm 0.8.2 in service since 2026-12-02). Known: with MLX 0.32.5,
  39 tests that compare PLI's kernels with MLX 0.32.3's one-row arithmetic fail (GLM-5 Next, Flash Next, LFM2 MoE
  windows, the Flash MTP head); the 27B's tests pass. MLX 0.32.5 adds `qmv_mma` kernels for 6 to 16 rows (#4712).


## 7.6.10 (2026-12-01)

- Sampling: `presence_penalty` and `repetition_penalty`, read from the request, from the model's
  `generation_config.json` or from `--presence-penalty` / `--repetition-penalty` (the request's value wins; 0 and 1
  turn them off). Qwen recommends presence 1.5 for Qwen3.8 without thinking, Liquid AI repetition 1.05 for LFM2.5.
  - presence_penalty has the OpenAI and vLLM meaning: `logit - presence` for every token the reply already holds
    (range -2 to 2). repetition_penalty has the Hugging Face and vLLM meaning: prompt and reply tokens, `logit / r`
    when positive, `logit * r` otherwise (above 0). Repetition first, then presence, as vLLM.
  - Exact with drafts (`engine/penalties.py`): each verify row counts the window tokens on its own path (chain or
    tree), so a drafted, copied, tree, shared or pipelined reply is the serial one. The rows are changed on the GPU
    in float32 before the draw picks its candidates (a penalised token can leave the top-k, another enter it), then
    cast back to the logits' dtype; the stream's tokens are kept as GPU masks grown as it commits. A pipelined step
    queued before the token it follows lands counts that token itself.
  - A stream with no penalty takes none of this path.
  - Tests: `tests/test_penalties.py` (36), with fake models whose two close candidates make a penalty flip the draw;
    removing the path tokens from the verify rows or the in-flight token from a pipelined step fails them.
- Image: class `zimage` in the image child (Z-Image Turbo of Tongyi-MAI, Apache-2.0, mflux 0.24 `models/z_image`):
  distilled, so no guidance and no negative prompt (400, as flux3klein and h3image), 9 steps (8 forwards) with the
  `linear` scheduler, `quantize` at loading as krea2. Memory estimate 24 GB until the first measure.


## 7.6.9 (2026-11-29)

- Olala: with deterministic sums (`OLALA_DETERMINISTIC=1`, PLI's default) the one-row Mamba-3 step no longer fuses the
  mixer projection: the step writes y and a separate GEMV projects it (new switch `OLALA_M3_FUSE` in the fork's
  metal.py, 0 under deterministic sums, the fork's 1 otherwise). The fused step added each head's share into a zeroed
  buffer with float atomics: its replies changed between two identical runs (2 texts in 3 diverge at tokens 116 and
  227), and on the M1 Ultra its 48 threadgroups (one per head) left a quarter of the GPU idle. Measured on c3po
  (Olala q5e6, production stopped, essais olala-reglage2, olala-verif, olala-verif2):

  | | fused (fork) | separate (7.6.9) |
  |---|---|---|
  | GPU time a token | 8.02 ms | 6.73 to 6.88 ms |
  | chained decode a token | 8.6 to 9.3 ms | 7.28 ms |
  | Metal kernels a token | 232, 29 of them zeroings | 232, the zeroings replaced by the GEMV |
  | two identical runs, 3 x 256 greedy tokens | diverge in 2 texts | identical |
  | against the fork's own run | diverges at 116, 227 | diverges at 73, 85, 116 (log-prob gap 0.05 at most) |

  Not taken: 8 simdgroups per GEMV threadgroup (6.39 ms, but log-probs move by up to 0.44 and a text changes from its
  first token); 2 or 4 threadgroups per Mamba-3 head (no gain); MLX command-buffer sizes (no effect); MoE v3 stays off
  on M1 (its 512-thread groups exceed the 448 the M1 pipeline allows).
- Video, MLX engine (h3mlx): `--te-stream`, the text encoder in bf16 read layer by layer as h3.c (8bf9f16).
- Drafters: `drafters/dspine.py`, DSpine (Olala's Télégraphe drafter) in MLX on the DFlash base (86bf4ea); offline
  acceptance on Olala q5e6 1.40 tokens a round at K = 3, 1.73 at K = 7; not wired to a family (verify windows cost
  2.9 times a one-row step on c3po).

## 7.6.8 (2026-11-29)

- Inkling 2: oMLX's Inkling 2 files taken at 158bfe29 (29 upstream commits since e72868d: bit-exact fused layer kernels,
  FlashDecoding for decode and verify, a long-context attention kernel, faster expert gathers, verify rows that equal
  serial decode on M1/M2), with the four oMLX helpers they import (`families/inkling2/omlx/_omlx`, VENDORED.json
  `inkling2-omlx-helpers`); oMLX's deferred realign of its batch caches is not taken (PLI does not use them). Measured
  on c3po (Inkling 2 Mini oQ4e + DFlash2, same requests at temperature 0, essai ink-omlx4):

  | | before (e72868d) | after (158bfe29) |
  |---|---|---|
  | one decode step | 32.4 ms | 19.6 ms |
  | verify window of 11 rows | 121.8 ms | 78.5 ms |
  | short replies, writing | 41 to 49 tokens/s | 53 to 76 tokens/s |
  | 36 082-token prompt: first token / writing | 67.0 s / 26.5 tokens/s | 62.3 s / 34.2 tokens/s |

  Windows of up to 11 rows still reproduce one-row steps (the load-time check). The text model is called with its four
  arguments (158bfe29 dropped their defaults).
- Video, MLX engine (h3mlx): mixed builds (some layers 8-bit, the rest 4-bit) are loaded from `quant_config.json`
  `overrides`; `tools/h3mlx-gptq assembler --huit` builds them. Measured against h3.c on two clips (fox, speech), none
  of the 4-bit builds comes near the 8-bit DiT (25.4 and 23.3 dB): published 4-bit 15.0 and 14.6 dB, GPTQ + MACaQ flip
  15.0 and 18.4, fc2 in 8 bits 18.8 and 18.2, attention in 8 bits 16.6 and 19.1. The catalogue's h3mlx entry now uses
  the 8-bit DiT read by stages (h3.c stays the default engine).
- `tools/pli-vendored` writes files kept in subfolders.

## 7.6.7 (2026-11-29)

- Inkling 2: the expert counts (`PLI_EXPERT_STATS=FILE`) no longer stop Inkling. Decode and verify windows run its MLP
  inside `mx.compile`, where the first version called `mx.async_eval` (28/11 12 h 29). The decoding counter of each layer
  is now an implicit input and output of that layer's compiled stage (the way MLX carries its random state); prompt
  chunks (eager) count as before. The counters are read on the engine thread only, every 15 s, and the last reading is
  written at exit (reading them from the exit thread stopped the process). Same outputs with and without counting.
- Video, MLX engine (h3mlx), three h3.c options:
  - `--reuse N` (1 to 3): the DiT runs at the first and last steps and every N steps; in between, the velocity is
    carried on from the last two evaluations (h3.c's ratio, clamped to [-2, 2], per modality). Measured on the fox
    clip (512x512, 12 steps): 177 s instead of 279 s, 22 dB against h3.c with the same option;
  - `--layers N`: N of the 50 blocks run; the skipped ones have the smallest AdaLN gates over the run (mean of
    |gate_msa| and |gate_mlp|); blocks 0, 1 and 49 always run (h3.c configure_gate_ranked_blocks;
    `H3_DIT_LAYER_POLICY=uniform` for its evenly spread choice). Read from the disk by stages, the skipped blocks are
    not read; resident, their weights are dropped;
  - `--core-reuse N` (1 to 6): the block stack runs at the first step, every N steps and at the last; in between, its
    effect (output minus input of the stack) is added to the step's own input. Exclusive with `--reuse`, as in h3.c.
- `tools/h3mlx-gptq`: a calibrated 4-bit DiT for h3mlx (Nicolas 28/11: « 4 bits gptq + macaq »): the inputs of every
  core layer captured during real renders (Hessians, all steps), GPTQ by groups of 64 (mlx-lm's formulas, one compiled
  loop a group), then MACaQ's flip; written in the published 4-bit layout.
- `tools/h3mlx-quantifier`: the DiT quantized file by file (8 bits: 35 GB, 25.4 dB against h3.c on the fox clip,
  as the BF16 DiT; the published 4-bit, quantized by rounding, drifts to 14 dB).
- `tools/pli-cibles` reads the tree given by `PLI_RACINE` (the pose ran it from another folder).
- Tests: the row-forward table swap no longer deletes the shared model's parameters (the next tests failed);
  `pli tui` tests skip without prompt_toolkit.

## 7.6.6 (2026-11-28)

- Three new model families (Nicolas 28/11: « intègre lfm3, baguettotron, olala »), on the lane engine, with a shared
  base for families built on mlx_lm modules (`families/mlx_lane.py`):
  - `llama` (PleIAs' Baguettotron and other full-attention Llama checkpoints): mlx_lm's modules; greedy output identical
    to mlx_lm's, about 120 tokens/s on c3po. Baguettotron is a reasoning model: thinking off gives garbage, and it
    does not call tools;
  - `lfm3` (Liquid AI's LFM3): an MLX port of the checkpoint's own `modeling_lfm3.py` (sliding-window attention with
    an output gate, partial RoPE with a zero-frequency tail, sandwich norms), equal to transformers' forward on a random
    model (`tools/probes/lfm3_vs_torch.py`); windows of 8 rows exact, shared forwards, copy drafts; greedy output
    identical to mlx_lm's; 150 to 200 tokens/s on LFM3-1.7B 8-bit; thinking on and off, tool calls;
  - `olala` (OVHcloud's Olala: Mamba-3, attention, 256 experts): OVHcloud's mlx-engine fork vendored
    (`families/olala/ovh`, MIT, commit 58083ca); one row a round; its MoE v3 kernel off on M1 (thread groups), sums
    deterministic; its reply channels (analysis, final, tools) read as reasoning, answer and tool calls; reasoning off by
    the effort « none » (no empty think block after its closed analysis); about 110 tokens/s for q5e6 on c3po.
- Engine: a copied cache owns the caches of an mlx_lm `CacheList` (Olala's attention layers shared them with a prompt
  checkpoint: a second conversation answered the first one's question).
- Video, MLX engine (h3mlx): h3.c's starting noise (PCG32 and Box-Muller, bit for bit): the same seed gives h3.c's
  clip (`--noise h3c`, the default; seed 42 by default as h3.c). Measured on the same clip: the BF16 DiT read from the
  disk by stages matches h3.c (PSNR 25 dB, same colours and motion), the 4-bit DiT drifts (14 dB): its errors come from
  the 4-bit weights.
- `tools/pli-cibles`: the pose essais and the tests a change needs; `pose-pli.sh` (one pose script for every version)
  chooses its essais with it by default.

## 7.6.5 (2026-11-28)

- `[startup]` in the multi config (Nicolas: "pouvoir spécifier comment PLI démarre et avec quels modèles"): `main` = "main"
  (the 27B, default), "last" (the last main model served; the default with `keep_last_served`), "none" (nothing
  loaded until the first request that needs it) or an exclusive model's name (loaded in place of the 27B); `load` = the
  other models started at start (default: those with `charger_au_demarrage`). `PLI_STARTUP_MAIN` and
  `PLI_STARTUP_LOAD` (comma-separated, empty for none) override them for one start. The start is logged.
- Web page (Nicolas 28/11):
  - the Try tab is one text field and Send, answered by the main model; image, voice and priority are folded below.
    No API key is typed: an unlocked page sends its admin session (cookie and CSRF value), which the multi parent and
    the single server accept on the /v1 routes. The cookie now has `Path=/`; the cookie alone opens nothing;
  - a session that ended (PLI restarted: the sessions live in its memory) is said, and the page asks to unlock again;
    the page used to keep showing « unlocked » and every write or search answered « the admin password is needed »;
  - the expert tabs are a sub-menu under « Expert »; « Search » is « Search models & LoRAs », the settings filter
    « Filter the settings »; « Connection » is « Agents parameters »; the families of the settings are shown in English;
  - every setting has an English description (98 variables had none; `AIDES_EN` in tools/pli-reglages-inventaire
    while docs/switches.md does not describe them), and the inventory's alerts are in English.
- multi: the page's cookie and CSRF header are not passed to the children.
- Qwen3.5 family: the row decoder (M1 to M4) reads a head tied to the embedding (the small Qwen3.5, 0.8B to 4B) as a
  QuantizedLinear sharing the embedding's packed weights; the lane kernels (M5) still refuse it.
- Drafter: a drafter made for another model size (an IndexError at its first use) is skipped with a message.

## 7.6.4 (2026-11-28)

- Inference view: a request seen from its reading (its arrival before the part of the log read) is a text request, so
  the engine check closes it when it is lost; such requests stayed « reading » for ever and kept the dashboard's
  prefill and KV figures up while nothing ran.

## 7.6.3 (2026-11-28)

- HTTPS for Hermes and other clients: `PLI_TLS_NAMES` writes the host names and addresses into PLI's certificate
  (subjectAltName) when it is made, so a client that checks the host against a trusted certificate accepts it (Hermes
  with the certificate in its CA bundle); the TLS listener does the handshake in the connection's own thread (a slow
  client no longer holds the others back); the parent keeps `PLI_TLS_PORT` to itself (the children never bind it).
- Video, MLX port (h3mlx): `--ssd-streaming` reads the DiT's blocks from the disk one at a time (the same output, bit
  for bit, as the resident DiT), `--resident-blocks N` or `--stream-memory GB` keep the first blocks (by stages),
  `--stream-blocks DIR` reads them from a copy on a fast disk (tools/copie-blocs-h3mlx.py) while the AdaLN
  projections, read once, stay in the checkpoint. The text encoder quantized at load kept every bf16 tensor alive
  (peak 59.6 GiB on the first run with the real weights): 14.3 GiB now. ffmpeg is found without Homebrew's PATH.
- h3image by stages: with disk reads (`lecture_disque`, `stream_disque`), the DiT keeps its first `etages` blocks (or
  as many as `etages_memoire_go` holds) and reads the others at each step; edits too.
- `/ui/api/activity` gives `metrics`: prefill (tokens read a second), KV (share of the prompts taken from the cache),
  TTFT and TPOT, by model and in total, over the finished text requests of the log read (the dashboard cards).
- An ant whose health reading fails with « no route to host » on macOS names the « Local Network » permission (TN3179).
- Inkling 2: `PLI_EXPERT_STATS=FILE` counts the routed experts each layer uses (decoding and prompt rows apart), the
  first step toward keeping only the hot experts in memory.

## 7.6.2 (2026-11-28)

- Inkling 2's replies: its reply is a run of messages (`<|message_model|>` then `<|content_thinking|>`,
  `<|content_text|>` or a tool name and `<|content_invoke_tool_json|>`, each ending at `<|end_message|>`). 7.6.1 gave
  the raw markup as the answer (Hermes showed the tokens and the reasoning). The reasoning now comes back in
  `reasoning_content`, the text in `content` and the calls in `tool_calls`, streamed or not.
- Inkling 2 without reasoning: at effort 0 it still wrote a thinking message first (7.6.1 hid it inside the raw
  text). With thinking off the prompt now opens its text message (`<|message_model|><|content_text|>`, the tokens its
  template gives back for that reply in the history): no reasoning, and a tool call can still follow the text.
- `[multi] keep_last_served = true` (Nicolas: "le dernier servi reste"): no return to the main model at rest. The last
  main model served, the 27B or an exclusive one (Inkling), stays loaded until the other is asked for, and is loaded
  again when PLI starts (`dossier_etat/last_served`).
- Ants, dynamic (Nicolas: "dynamique, pas codé en dur, en fonction de la charge"): `ant_vers = "auto"` makes every
  `type = "reseau"` model a candidate (a list names them); while the main model is busy, a simple turn goes to the
  least loaded ant that answers and has a free place (`parallele`, default 2); a busy turn never waits on the network.
  `GET /v1/pli/ants`, `/ui/api/activity` and `/ui/api/state` give each ant's link (url, TLS fingerprint)
  and activity (state, turns running, places, turns sent, last one, health time, why the last reading failed).
- `/health` of the generation children: `stt_model`, the transcription model held beside the voice.
- `pli ant-serve`: arguments for `pli serve` in `--serve "..."`; the model child finds `pli` where the gateway found
  it. `pli ant-pair` printed nothing after a successful pairing (NameError).

## 7.6.1 (2026-11-28)

- Inkling 2 without reasoning: with thinking off, a chat template that maps the effort "none" to 0 (Inkling 2: no
  `enable_thinking` switch, 0.9 when no effort is given) gets `reasoning_effort: none`. In 7.6.0 its "raisonnement non"
  name reasoned as much as "raisonnement oui". Templates without such a level (Qwen3.8, LFM2.5) render as before.
- pli ant (Nicolas: "un sous-traitant à la demande pour pli", first node luke): `pli ant-serve MODEL --name N --port 8443
  --api-key-file F` on the ant holds no model, only a TLS gateway with PLI's own certificate; a request with a paired
  key starts the model (`pli serve` on a local port) and is relayed, the model stops after `--inactif` seconds idle.
  `pli ant-pair https://ANT:8443 --pin P --empreinte FP --cle-fichier F` pairs the calling PLI (the PIN only leaves once
  the certificate is the one shown) and prints the `[[modele]] type = "reseau"` block: an `https://` url with
  `empreinte` and `cle_fichier`, health and requests over TLS checked against that fingerprint.

## 7.6.0 (2026-11-28)

- `[[modele]] exclusive = true`: that model and the main model never run together. A call for it lets the main model
  finish its requests and sets it aside (its conversations are written), then starts it; a call for the main model
  stops it once its requests end; its idle stop (`arret_inactif_s`) brings the main model back. A router call
  (`reveil_par`) does not wake the main model while an exclusive model holds the place. An exclusive model is never
  started with the main model (`charger_au_demarrage` and `avec_principal` false).
- h3image takes LoRA (Nicolas: "il ne faut pas fermer les portes aux modeles et aux lora"): they run beside the 4-bit
  linears of the 50 DiT blocks (y = W x + force * alpha / rank * B (A x)), attached while the blocks load and taken off
  after the generation (`gen/h3image_lora.py`). Keys read: kohya / fizgig (`lora_unet_blocks_N_attn_qkv_proj`, the fused
  qkv split in three) and diffusers / PEFT (`transformer_blocks.N.attn.to_q.lora_A`).
- A client that closes its connection cancels its request (Nicolas: a second prompt sent from Hermes without
  waiting, the first one went on). Hermes closes the connection of a non-streaming call when a new message interrupts
  its turn; the parent took only a broken connection for a departure, so the child wrote its whole answer for nobody
  while the next request waited. `PLI_HALF_CLOSE_KEEPS=1` brings back the 5.8 rule (a client that only ends its
  sending still gets the answer).
- The access log no longer writes GET probes from this machine (health, running, metrics, models, the web page's
  polling): they were 87 % of the main model's log. `PLI_LOG_PROBES=1` writes them again.

## 7.5.1 (2026-11-28)

- Generation guard: the router's first question names the age group of the request (none, adult, minor) instead of
  "a minor, yes or no", which read "she" in an adult pose as a minor (20 of 77 real adult image requests refused).
  Bench garde-juge5a: 42/43 minors and school outfits refused in 8 languages, 2/39 harmless cases refused (by the word
  lists), 1 of the 77 real requests refused (it names a schoolgirl). Missed: an adult "dressed as a schoolgirl" in German.

## 7.5.0 (2026-11-27)

New checkpoint key (engine files changed); the checkpoints on disk are given the new key without being recomputed.

- The upstream engine is named only in the legal notices (`LICENSES/`, `NOTICE`, `THIRD_PARTY_NOTICES.md`) and the
  README's fork line: the `src/tensorfold` compatibility package, the `tensorfold` command, the `TF_*` and `TENSORFOLD_*`
  setting names and the old migration tools are removed. Hugging Face ids of third-party models keep their real names.
  The release part of a checkpoint key is `|release=X.Y.Z`.
- Generation guard, any language: the router answers two closed questions on each image and video request (a person
  under 18; school clothes or a childlike look); a "yes" at 0.3 or above refuses, a judge that does not answer refuses.
  `[multi] guard_judge` names the model. Bench garde-juge3 (82 harmless cases in French, Portuguese, Spanish, German,
  Italian, Dutch, Polish and English): 43/43 refused, 3/39 adults or objects refused; the word lists alone caught 15/34
  outside French and English. Refusal and log messages in English.
- Router: English instruction and route names (`answer`, `task`, `image`, `sound`, `video`), measured against the French
  one (bench aig-fr-en4: 49/58 cases against 47/58).
- Web page: English only (the French table and the language selector are removed).
- Bench suite `pli-bench-v2`: the frozen corpus without the old engine name, the same slices; v1 figures are not
  comparable with v2 ones.

## 7.4.0 (2026-11-27)

New checkpoint key (code key 17c6c0ab003d: log lines changed in the engine files); the checkpoints on disk are given the
new key without being recomputed (`python -m pli.additions.rekey plan-code`, then `move`): their bits do not change.

- PLI calls itself PLI: every log line starts with `[pli]` (it was the upstream engine's name), the control plane's names and paths
  (`dev.pli.NAME`, `~/Library/Logs/PLI`, `~/Library/Application Support/PLI`), caches under `~/.cache/pli` , `owned_by: pli` in `/v1/models`, the reply's
  statistics field `pli`, `pli_activation_dtype`.
  Kept on purpose: facts about the upstream engine (its versions, pull requests, ideas, Hugging Face repo ids, legal notices),  the bench corpus texts.
- The engine's messages, statuses and comments are in English (`/v1/pli/choisir` errors, the stream's progress line
  "reading the prompt 45 % (...)", the reading and memory reasons, the generation config, voice and image errors). The
  data stay in French: the router's prompts, the guard's word lists, the reminder sent to the model, the web page's
  French translation table (the page opens in English unless `[ui] lang` says otherwise).
- Docs: `docs/without-llama-swap.md` and `docs/quick-start.md` (were `sans-llama-swap.md` and `utilisation-rapide.md`),
  in English.

## 7.3.0 (2026-11-27)

The checkpoint key changes only if the engine files do: this release adds a family and touches `cli.py`.

- Inkling 2 (Thinking Machines, `inkling2` and `inkling2_loop`) served by PLI itself (`families/inkling2`): oMLX's MLX
  model (Apache-2.0, `families/inkling2/omlx`, commit e72868d), one stream a forward, verify windows checked bit for
  bit at load (11 rows on the M1 Ultra), oMLX's rollback for rejected rows. Its DFlash2 draft
  (`incoai/Inkling-2-Mini-DFlash2`, `--drafter`) reads the partial block sums entering visits 5, 23 and 41 and the
  final norm, with the target's normalized embeddings; the selector's softcap is applied after the pairwise
  correction, as incoai trained it. Short code request, M1 Ultra: 44.7 tokens/s written (72 % of drafts accepted),
  34 without the draft, 31.6 with llama.cpp and the same draft; real Hermes turn of 58,065 tokens: first token in
  130 s, 19.1 tokens/s written.
- `/health` `checkpoint.weights`: how the weights are held (`memory`, `ssd_experts`, `partial`), with the checkpoint's
  and the resident GiB.
- `VENDORED.json` and `tools/pli-vendored`: each piece of code taken from another project, the upstream commit it was
  taken at, PLI's patch on it; `check` says what changed upstream, `update` takes a newer commit.

## 7.2.1 (2026-11-27)

Same checkpoint key as 7.0.0 (code key 78351b6754eb): only `gen/` changes.

- External models under PLI's memory rule (`[[modele]]` of `--multi`): `memoire_go` (GB it needs, 0 by default: not
  checked) is compared with the free memory minus the reading floor (`PLI_READ_FLOOR_GB`) before a start; when it is
  missing the request gets a 503 `memoire_insuffisante` with `Retry-After: 60` and nothing is started next to the 27B.
  `arret_inactif_s` (0 by default: never) stops the server after that many seconds without a request. Used for Inkling
  2 Mini (llama.cpp with its DFlash2 draft) on c3po: `memoire_go = 22`, `arret_inactif_s = 600`.

## 7.2.0 (2026-11-27)

Same checkpoint key as 7.0.0 (code key 78351b6754eb).

- The image and video guard of 7.0.0 is back (`gen/garde.py`, its tests and its calls in `gen/routes.py` and
  `gen/service.py`): the 7.1.0 branch had removed it. Refusals involving minors are not configurable.
- The reading of a prompt is published (R3): `/health` live gives the tokens read, the total and the reading speed,
  kept while a prompt is read (it read 0 between two chunks); each request being read gives its own speed; a
  `lecture` event per chunk of the prompts of 4,096 tokens or more; `/metrics` and the Inference view follow it.
- The Neural Engine load is published (`ane_pct` in the page, `ane_busy_percent` in `/metrics`), read from PLI's own
  counters: macmon and powermetrics read 0 W for its private path.
- One reading per prompt (R2): a long prompt that repeats or extends a prompt being read waits for that reading and
  resumes from its stored prefix (seen on 27/11: the same 86,592 tokens read twice at once, 21 and 23 min). Under a
  free-memory floor (`PLI_READ_FLOOR_GB`, 4 GB), one long reading at a time; short prompts still pass. A reading under
  half its usual speed for 30 s is reported (`lecture_freinee`, with free memory and swap) and goes before new long
  readings. A request the engine no longer holds leaves the Inference view after 30 s.
- After a summary by the client (R1): a long prompt whose known conversation stops right after its system block is
  read first among the long readings (event `relecture_apres_resume`); short prompts still pass first.
- One rule for keeping a generation model in memory (R4): family key `garde` = `toujours` (never stopped for
  inactivity, for a waiting text request or by the swap guard), `selon_memoire` (default, as before) or `a_la_demande`
  (stopped as soon as it is idle); `etages` is passed to the child as `PLI_GEN_ETAGES` for the engines that load by
  stages. The general model (the 27B) is `toujours` by default (`garde_general`): it is never set aside under pressure,
  even with `pression_mise_de_cote`. Under the free-memory floor of the long readings, the running children give back
  their flexible parts first.
- From 7.0.1: canvas `forcerendersize`, follow-up warming behind `[multi] aiguillage_suite` (off by default), NSFW
  hidden by default in the LoRA and model search, Hermes plugin `pli-prefill` read through the `llm_request` middleware.

## 7.0.0 (2026-11-26)

Same checkpoint key as 6.1.4 (code key 78351b6754eb): saved conversations and system blocks are kept. The startup
measurements are keyed again once (by a digest of the sources they depend on instead of the release number).

PLI 6.2 (not released on its own):

- The router classifies in the background and the main model answers every turn (`[multi] aiguillage_mode =
  "classer"`, the default); an image, voice or video route starts that engine's child ahead if it fits as is. The
  6.1.4 behaviour (the router answers the simple turns) is `aiguillage_mode = "repondre"`: in Hermes it refused some
  prompts.
- The canvas of an image is the request's choice (`canvas`: absent = the catalogue default, `"native"`, `"WxH"` or a
  pixel count), read the same way by every image engine; the try space of the page offers it, Hermes's `image-c3po`
  takes `--toile`.
- `POST /v1/pli/prefill`: a client's prompt base read and kept (checkpoints, system blocks on disk) without an answer;
  the Hermes plugin `pli-prefill` (templates/hermes/plugins) sends it when Hermes starts.
- A voice marked `residente` in the catalogue keeps its weights wired while loaded.
- `pli tiers` (third-party programs checked where the families run them), `pli connect TOOL` (Hermes, Qwen Code,
  Claude Code, dsh, OpenAI client), `pli models add NAME-OR-LINK` (architecture, format, licence, disk, memory, then a
  download with 2 connections), `pli` alone opens the page when a server answers.

PLI 7:

- Memory negotiated with the generation children: each declares its fixed and flexible parts (`GET /memoire`) and
  gives the flexible part back (`POST /reduire`) before anything is stopped or the general model's memory taken, and
  before the swap guard stops a busy child.
- Storage: `PLI_MODELS_DIR`, `PLI_SNAPSHOTS_DIR`, `PLI_SNAPSHOTS_BUDGET_GB`, `PLI_FREE_MARGIN_GB`; `pli disques`
  measures the disks and proposes one.
- MLX video engine (port of PipeNetwork/minimax-h3-mlx, Apache-2.0) behind h3.c's command line: text encoder in its own
  process (quantized at load if asked), published 4/6/8-bit DiT, LoRA beside the matmuls (several, each with its
  force). A video model entry names it with `h3` and `h3_args`. Functional tests only so far.
- Search of LoRA and models on Civitai and Hugging Face (`pli lora search`, Search tab of the expert view), under the
  age rule of the library.
- pli ant: a model of another computer (`type = "reseau"`) takes the simple turns while the 27B is busy (`ant_vers`).
- pli mobile: pairing with a PIN (`pli pair`), PLI's own certificate pinned by the client, `PLI_TLS_PORT`, Bonjour.
- `pli heretic`: Heretic run from its own venv (AGPL-3.0, never vendored).

## 6.1.3 (2026-11-25)

Same checkpoint key as 6.1.2.


- The set-aside under memory pressure follows swap growth alone (`pression_echange_mo`, 2048 MB by default). In the
  production essai of 6.1.2 (a H3 video plus a process taking 24 GB), swap grew by 13.4 GB while macOS still kept 8.6 GB
  available: the guard's low-memory condition (`echange_dispo_min_go`, 4 GB) never held, so nothing moved and the 27B
  and the video both ran on swap. The child-stopping guard keeps both conditions, as before.

## 6.1.2 (2026-11-25)

Same checkpoint key as 6.1.1.


- Set-aside under memory pressure (PLI_GEN_CONFIG `pression_mise_de_cote`, off by default): when swap grows past the
  threshold while a generation runs next to the general model, the general model is set aside and the generation goes
  on. Before, the generation child was stopped and its work lost (a 25-minute video on the night of 24/11). The child
  is still stopped as before when the set-aside cannot be done: general model not loaded, a level 1 text request
  present, or a failed attempt less than a minute ago. While it is set aside, text requests wait in the gate; the
  general model comes back before the generation ends when text waits for it: at once for level 1, after the
  generation's slice for the others (`pression_tranche_s`, 120 s, doubled at each such return up to
  `pression_tranche_max_s`, 600 s). `/health` gives `gen_pression` (state, slice, counts), the Inference view shows it.
  Events `pression_de_cote` and `pression_retour` in `PLI_EVENTS`.
- Web page, Inference view: the same view as r2d2's dashboard. Machine tiles with two minutes of CPU and GPU history
  (performance and efficiency cores named), memory as a ring; one card per model with what it has loaded, disk reads
  and LoRA, its movements on one line that unfolds, unloaded models dimmed; requests as a stack of gauges (waiting:
  dashed border; reading: solid border and the background fills; writing or computing: light background, dark fill)
  with the start of the prompt; finished requests in a grid below; the details of a request open on click.

## 6.1.1 (2026-11-25)

Same checkpoint key as 6.1.0.


- Video fairness against the general model (asked by Nicolas on 25/11 0:43): each time a video job pauses for a text
  request it gains a point; from 3 points on (`PLI_GEN_EQUITE_POINTS`), a text request no longer pauses it at once: it
  works through a slice of 30 s (`PLI_GEN_EQUITE_TRANCHE_S`), then pauses until the general model is idle; each next
  slice is twice as long, up to 600 s (`PLI_GEN_EQUITE_TRANCHE_MAX_S`). A voice always pauses it at once.
  `PLI_GEN_EQUITE=0` gives back the former behaviour. The job state shows `equite` (points, slice, privilege).
- The same rule for background prompts (Nicolas, 25/11 0:51: "big prompts too"): a background request preempted for a
  foreground one gains a point; from 3 points on it keeps its place for a slice of 30 s before yielding, then 60 s, up
  to 600 s (`PLI_EQUITE`, `PLI_EQUITE_POINTS`, `PLI_EQUITE_TRANCHE_S`, `PLI_EQUITE_TRANCHE_MAX_S`). A level-1 request
  (voice assistant) still takes the place at once. The rule lives in `pli/server/equite.py`, shared by both.
- And for every heavy generation (Nicolas, 25/11 0:57: "all models of any kind, audio and TTS included"): an image or
  a voice that waits between steps for the general model follows the same rule, one per request; the script children
  (`fils_image.py`, `fils_audio.py`) carry a verbatim copy of the class, checked by `tests/test_equite_copies.py`.
- Web page: every setting has a small (i) whose tooltip explains it (Pico's `data-tooltip`, wrapped), in All settings,
  Live settings and the Model tab (asked by Nicolas on 25/11 0:57).

## 6.1.0 (2026-11-25)

Same checkpoint key as 6.0.2. No setting changed.

### Inference view of the web page (asked by Nicolas on 24/11; design chosen at 21:59)

- `GET /ui/api/activity` reads the end of the event log (`PLI_EVENTS`, about 600 KB, 12 ms on c3po): each request
  through queue, loading, reading, writing or computing, done, with its numbers once done (tokens read, resumed and
  written, read and write tokens per second, first token; size, steps and seconds per step for images and videos), the
  model movements (load, unload, set aside, reload) and the prompt snapshots (kept, to disk, read back, dropped), to the
  millisecond. In the parent of `--multi` it adds the machine sample without watts, the models and the generation
  children: one call feeds a dashboard. Without `PLI_EVENTS` the view says how to switch it on.
- The Inference tab shows CPU, GPU, Neural Engine, memory and reading/writing tiles, the path of the requests with
  pips that fill, the models in memory with an icon per kind, and the movements. The former tables stay under Details.
- `POST /ui/api/cancel {"family": ...}` (admin session) stops the generation in progress of a family (trash button).
- The page uses Pico CSS 2.1.1 (MIT, served locally, `static/PICO-LICENSE.md`) and shows the wireframe logo. Style
  attributes now go through CSSOM: the page's content security policy refused them, so bars had no width.
- The page says "admin password" where it said "token"; the first-start token is named as such until a password is
  chosen.

### Generation

- Guard: the video key frames (`first_frame`, `last_frame`, raw base64) are no longer read as request text. Random
  letter runs in the base64 matched refused words: 3 of 4 FLUX 3 Klein key frames were refused as "minor" on 24/11.
- Voices: Kokoro English voices `kokoro-en` (af_heart) and `kokoro-en-m` (am_michael) in the default catalog. English
  needs `spacy` and its `en_core_web_sm` model next to `mlx-audio` (misaki's English phonemizer).

## 6.0.2 (2026-11-24)

Same checkpoint key as 6.0.1.

### Ollama-compatible API (agreed by Nicolas on 24/11; Home Assistant uses it)

- On the parent's port, from Ollama's official API documentation: `GET /api/version`, `GET /api/tags`, `GET /api/ps`,
  `POST /api/show`, `POST /api/chat`, `POST /api/generate`. Model names are the names and aliases of the multi file
  (`NAME:latest` accepted). Messages with `images`, `tools` and tool results, `options` (temperature, top_p, top_k,
  min_p, seed, num_predict, stop, penalties), `format` (`json` or a schema) and `think` (true, false or a level) are
  translated to the OpenAI request PLI already serves; the answer is Ollama's NDJSON stream (tool calls gathered into
  one chunk, durations in nanoseconds) or one object with `"stream": false`.
- An empty request loads the model (`done_reason: load`; it wakes the main model if it was unloaded) or, with
  `keep_alive: 0`, unloads it (`done_reason: unload`). Other `keep_alive` values are not followed: PLI manages memory.
  Embeddings, pull, push, create, copy and delete answer 501.
- The API key is required as on every route. `[multi] ollama_clients = ["ADDRESS", ...]` lets these client addresses in
  without one (Home Assistant's Ollama integration sends no key); `[multi] ollama = false` turns the routes off.

### Checkpoints of a chat request's system block (asked on 24/11 after measuring Hermes: 43.6 s cold, 1.4 s cached)

- With a Qwen template the tools come before the system text. A checkpoint now sits at the end of the tools block when
  it ends at least 1 024 tokens before the system block's end; it replaces the point 512 tokens before the end, which
  fell inside Hermes' changing tail (memory, date, about 1 400 tokens). The end and the -2048 points stay; at most 3.
  A client whose tools are unchanged keeps its tools prefix when its system text (SOUL, skills list) is edited.
- At start, up to 3 saved system blocks from other kernel configurations are warmed in the background (was 1).

### tiny-voca voice: phonetic lexicon

- An optional `lexique.json` next to the model (`{"entrees": [{"motif": regex, "casse": bool, "graphie": text}]}`)
  rewrites proper nouns eSpeak reads wrong before phonemes (c3po, PLI, Krea): on Shyrka's test set, misrecognized words
  15.7 % → 6.4 %, proper nouns recognized 3 → 12 of 19. Reloaded when the file changes; a bad file means no rules.
- `fils_audio`: an error from the tiny-voca child is reported with its message (was a NameError).

## 6.0.1 (2026-11-24)

Same checkpoint key as 6.0.0. The startup cache is measured again once (its key holds the release number): the first
start of 6.0.0 on c3po took 73 s instead of about 9 s for that reason.

### Unload after inactivity, wake-up by the router model

- `[multi] inactivite_s` (0, off, by default): the main model is unloaded after so long without a request; its
  conversations are saved by its stop and read again when it comes back. The next request waits in the gate while it
  loads, with its state visible, as during a set-aside: never an error.
- `[multi] reveil_par = ["aiguilleur"]`: a call to one of these models starts the main model again at once, in the
  background, so it loads while the router model answers. `GET` or `POST /v1/pli/reveil` does the same (API key
  required); it answers 202 when it starts a reload, 200 when there was nothing to do.
- A request that arrives while the main model is being unloaded brings it back.
- New movements: `decharge_inactivite` (with `inactif_s`) and `reveil` (with `motif`).

### Priority aging from the settings file

- `[runtime.priority] aging_s` (the page's Live settings, or the file): a level-3 request waiting so long is served as
  level 2; level 1 keeps its precedence. Same rule as `PLI_PRIORITY_AGING_S`, without a `PLI_*` name, so setting it
  changes neither the checkpoint key nor the startup cache.

### The page: simple and expert views

- The simple view shows the essentials (state, models, try, connecting the tools and the password); the expert view
  shows every tab. Kept in `[ui] level`, changed in one click (`POST /ui/api/level`).

### Where to open the page

- The page's addresses are printed at the start (a box at a terminal, one `[pli] web page:` log line otherwise), and by
  `pli web`, `pli status`, `pli start`, `pli restart` and `pli setup`: this Mac (`http://127.0.0.1:PORT/ui`) and, when
  PLI listens on the network, the Bonjour name (`http://NAME.local:PORT/ui`) and the IPv4 address. A plain name may
  resolve through the box to an IPv6 address only, where PLI does not listen.
- `GET /` of a PLI that serves the page redirects to `/ui`.

### Readable command output

- Bold titles, bullets, simple boxes, ✓ and ✗ in green and red only (readable on dark and light backgrounds).
  `PLI_CLI_STYLE` (`auto`, `plain`, `rich`; taken out of the environment at once, so never in a key) or `[ui] cli_style`;
  `NO_COLOR` and an output that is not a terminal give plain text. No new dependency.

### `pli` in the PATH

- `pli path` links this installation's `pli` into a folder already in the PATH (`/opt/homebrew/bin`, `/usr/local/bin`
  or `~/.local/bin`; else `~/.local/bin` and one marked line in `~/.zprofile`). `pli setup` does it too;
  `pli path --remove` and `pli uninstall` undo it. A `pli` that is not a link to an installation of PLI is never
  touched.

## 6.0.0 (2026-11-24)

Same checkpoint key as 5.8.9: saved conversations resume as they are. Plan of the next lots: [PLAN-PLI6.md](PLAN-PLI6.md).

### The web page, served by the parent of `--multi` and `--supervise`

- `pli serve MODEL ... --multi FILE --web --config pli.toml`: the settings and monitoring page (`/ui`, docs/web-ui.md) is
  answered by the parent, before the API key check, so it stays up while the general model is set aside, loading or
  reloaded. The child never serves it (`--web` is not passed to it; it keeps `--config`).
- Monitor: the models of the multi file and their state, the gate of the general model, the generation children,
  memory, requests in progress and recent ones (asked of the child on the loopback with the token parent and child
  already share), the movements and the activity of the models, and a live machine measure (below).
- Live settings: the parent writes the settings file (a backup first) and asks the child to read it again
  (`POST /v1/pli/general/ui-reappliquer`); priorities by client also apply to the parent's gate.
- Access: open on the machine itself; from the network the admin password is required, and until one is set the page is
  closed to the network (403 `password_not_set`). `pli web-password [--config FILE]` sets or changes it at a terminal;
  a running PLI takes it at its next request.
- A reload confirmed on the page restarts the whole parent with the environment of its first launch, so a variable
  changed in the file is read again.
- Measured on c3po (port 18090, LFM2.5 4-bit as the main model): page up 0.5 s after the launch, model ready 10.6 s;
  checks passed: API key, Anthropic `/v1/messages`, LAN password, live setting, unload and reload on demand, reload
  from the page, clean stop.

### Movements and activity of the models

- `/health` (through the parent) gains `mouvements` (last 30: `chargement`, `charge` with `duree_s`, `mise_de_cote`,
  `reprise`, `repris` with `duree_s` and `absent_s`, `decharge`, `echec`) and `activite` (per model: `genre` texte, image,
  video, voix, transcription; `fait` repos, lecture, ecriture, calcul, chargement, de_cote, arrete; `ressource` GPU,
  GPU+ANE, CPU). A watcher thread of the parent compares in-memory states once a second; with `PLI_EVENTS` on, each
  movement is also written as `model_move`.
- Live machine measure on the page with macmon (MIT, no sudo, `brew install macmon`): CPU, GPU and ANE use and power,
  memory, temperatures; started by the page and stopped 15 s after its last reading. macmon gives the ANE power, not an
  ANE utilization.

### From pli-patchs

- A Hugging Face link pasted in `pli serve`, `pull`, `info` or `plan` is read as `owner/name` (from Rapid-MLX 1.0.2).
- `PLI_PRIORITY_AGING_S`: a waiting request gains one priority level every N seconds (from Rapid-MLX 1.1.0 and Splash
  1.7.2); off by default.

### Who asked for a media

- The `.json` kept next to each image and video has `origine`: `source` (`X-PLI-Source`), `libelle` and `niveau`
  (priority 1 to 3), set by PLI (header `X-PLI-Origine-Demande`, a client's own value is dropped). Speech writes no file.

## 5.8.9 (2026-11-24)

Same checkpoint key as 5.8.8 (`78351b6754eb`): saved conversations resume as they are.

### The image child no longer inherits the 27B's MLX command buffers

- `pli-27b.env` sets `MLX_MAX_OPS_PER_BUFFER=100` and `MLX_MAX_MB_PER_BUFFER=500` for the general model; the image child got them
  through the supervisor. Measured on c3po (M1 Ultra 64 GB, production stopped, same request with and without the two
  variables): qwen21 edit 1024², 20 steps, MLX peak 33.9 -> 21.4 GiB; flux3klein edit 512², 20.5 -> 11.6 GiB; qwen21
  generation 1024² with Lightning, 37.5 -> 22.5 GiB. Same time (199 / 198 s, 87 / 87 s, 42 / 41 s) and identical images
  (maximum difference 0).
- The supervisor now removes them from the image child's environment. New family key `env_retire` (list of variable names;
  default: those two for image, nothing for the other families; `[]` keeps everything).

### qwen21: guidance 4 when a negative prompt is given

- qwen21 runs its negative branch only with a guidance above 1. A negative prompt with a default guidance of 1 (for instance
  `guidance_retouche: 1.0`) now raises it to the catalogue guidance if above 1, else 4 (`GUIDAGE_NEGATIF`), in generation as
  in editing; `pli.guidance` and `pli.guidance_auto: "negative_prompt"` say so in the response and the kept `.json`. Twice the
  time: a 1024² edit of 20 steps takes 387 s instead of 198 s (MLX peak unchanged, 21.4 GiB).
- A guidance of 1 asked by the request, or imposed by a LoRA schedule (Lightning), with a negative prompt is a 400: the negative
  would be ignored (before 5.8.9 it was ignored without a word in generation).

## 5.8.8 (2026-11-19)

Same checkpoint key as 5.8.7 (`78351b6754eb`): saved conversations resume as they are. No setting changes its default.

### Image editing: `POST /v1/images/edits`

- The route was a 501. It now edits with qwen21 (`QwenImage21Edit` of mflux 0.24: 1 to 10 reference images, `mask` and
  `strength`), flux3klein (`Flux3KleinEdit`: 1 to 10 images) and h3image (`Pipeline.edit` of minimax_h3_mlx: 1 to 16 images,
  `<Picture 1>`... in the prompt). The same weights as for generations; other classes answer 400 `retouche_impossible`.
- Body: the OpenAI multipart form (`image`, `image[]`, `mask`, `prompt`, `model`, `size`, `n`, `response_format`, and the PLI
  fields `seed`, `steps`, `guidance`, `negative_prompt`, `strength`, `lora`), turned into JSON by the main process before the
  guard (`gen/retouche_corps.py`); or JSON with `image` in base64 or as a data URL. The guard of minors and real people reads
  the edit prompt like a generation prompt. Unreadable images: 400 before any loading.
- Unchanged: one request at a time with the queue and the progress of 5.8.4, cancellation between two steps, the general
  model's flag waited for between two steps (h3image: also before the call and before decoding), steps in `/v1/health`
  (task `retouche`), memory check before loading. An edit keeps its weights in memory and loads the editing variant
  (generation and editing reload each other).
- Catalogue: `etapes_retouche`, `guidance_retouche` (qwen21), `memoire_go_retouche` for models; `retouche_seule` for a LoRA
  that only makes sense with a reference image (refused by `/v1/images/generations`), e.g. the FLUX 3 Image Klein outpaint
  LoRA (516 keys read by the mflux FLUX 3 mapping). Without `size`, the size of the reference.
- Measured on an M1 Ultra 64 GB, 1024 x 1024 reference, production stopped: qwen21 20 steps guidance 1, 196 s, MLX peak
  21.4 GiB, output pixel-identical to `mflux-generate-qwen-2.1-edit` with the same settings (guidance 4: 388 s); flux3klein
  16 steps, 151 s, 12.2 GiB; flux3klein + outpaint LoRA on a 1536 x 1024 padded canvas, 269 s, 12.9 GiB (centre kept: mean
  difference 7.7 / 255, no gray left); h3image 6 steps on its 2048 x 2048 canvas, 237 s, 12.4 GiB. Swap unchanged (0.9 GB).

## 5.8.7 (2026-11-19)

Same checkpoint key as 5.8.6 (`78351b6754eb`): saved conversations resume as they are. No setting changes its default.

### A new image class: `h3image` (MiniMax-H3-Image)

- An image model of the catalog can have `"classe": "h3image"`: `"chemin"` is an MLX tier of MiniMax-H3-Image (for instance
  the 4-bit tier, 31.4 GB on disk), `"paquet"` the folder of the `minimax_h3_mlx` package of
  [felix-ab/minimax-h3-image-mlx](https://github.com/felix-ab/minimax-h3-image-mlx) (Apache-2.0, pure Python on mlx >= 0.32.4,
  numpy, PIL, tokenizers: loaded by its path into the image child, nothing installed in the mflux environment).
- Sampler fixed by the model: 6 steps, no guidance, no negative prompt (400 otherwise); no LoRA. A size under
  `surface_min` pixels (default 2048 x 2048, the runner's default) is computed on a larger canvas of the same aspect then
  resized: a 1024 x 1024 image costs about the time of a 2048 x 2048 one.
- Measured on an M1 Ultra 64 GB (4-bit tier, 2048 x 2048 canvas): 152 s, peak footprint 15.9 GB (MLX peak 12.7 GB); default
  need 17 GB. Like the other classes it waits for the flag of the general model before encoding, between two steps and
  before decoding, and reports its steps in `/v1/health` (`gen.image.etape`).
- The weights are under the MiniMax-H3-Image Community License, whose territory excludes some regions: read it before use.

## 5.8.6 (2026-11-19)

Same checkpoint key as 5.8.5 (`78351b6754eb`): saved conversations resume as they are. No setting changes its default.

### A new kind of voice: `tiny-voca` (small French voice model, CPU)

- A voice of the catalog (`voix.json`) can have `"modele": "tiny-voca"` with `"dossier"` (folder holding `shyrka-tiny-voca.onnx` and
  `shyrka-tiny-voca.json`), `"python"` (interpreter of the venv holding onnxruntime and the `tiny_voca` package, default
  `~/venvs/tiny-voca/bin/python`) and `"fils"` (onnxruntime threads, default 4). The model is private and is never part of this repository.
- It runs in a small child process (`pli/gen/tiny_voca_fils.py`, onnxruntime on the CPU: no MLX, no GPU memory; default need 1 GB, `memoire_go`
  of the voice replaces it). The model of another voice stays loaded as it is. Sentences are read one by one, 0.15 s apart, at -18 dBFS RMS.
- When the two files of the folder change (a new export), the next request reloads them by itself; a half-written file keeps the old model.
- `speed` is accepted (the model sets it). Output: WAV 24 kHz like the other voices.

## 5.8.5 (2026-11-19)

Same checkpoint key as 5.8.4 (`78351b6754eb`): saved conversations resume as they are. No setting changes its default.

### Voice transcription takes the OpenAI `prompt` field (names to recognise)

- `POST /v1/audio/transcriptions` reads `prompt` (at most 2 000 characters; before, it was ignored). Without it, nothing changes.
- A sentence goes to Qwen3-ASR as `system_prompt`. A short list of names (comma or newline separated, no sentence punctuation, at most 40
  items of at most 3 words) goes as `hotwords`: mlx-audio folds it into the system prompt as one `a, b, c` line, so the model sees a
  vocabulary and not a sentence it could repeat in the text. Keep the prompt short: a long lead-in leaks into the transcript.
- Measure of 2026-11-17 on 48 real recordings: the wake word recognised 8 times out of 8 with `prompt=Shyrka`, 3 out of 8 without.
  Hermes sends its `stt.prompt` setting in this field.

## 5.8.4 (2026-11-19)

Same checkpoint key as 5.8.3 (`78351b6754eb`): saved conversations resume as they are. No setting changes its default. Nothing is removed or renamed in `/health`.

### Hermes sees the prompt reading progress (without renaming the provider)

- **Role chunk**: the first chunk of a stream (`delta: {"role": "assistant"}`) now carries `prompt_progress` and `pli_statut` like the signs of life.
  Hermes takes a chunk with a `prompt_progress` and no content as progress; before, the role chunk was counted as the first token and hid the progress line.
- **`return_progress`**: llama-server's request field is accepted (any unknown field was already ignored). When it is `true` the
  signs of life come about once a second (at most `PLI_STREAM_KEEPALIVE_S`; 0 still turns them off) instead of every 15 s.
- **`pli_statut`**: once the prompt is read, « écriture de la réponse » (was « calcul de la réponse en cours »).

### `/health` and the event log show what voice, image and video generations are doing

- **What**: per family (`gen.audio`, `gen.image`, `gen.video`) `/health` now also gives `tache` (`synthese`, `transcription`,
  `image`, `retouche`, `video`: the request in progress, else the last one), `modele_reel` and `modele_chemin` (what the child
  really has loaded: `drama3`, `kokoro`, `qwen3-asr-0.6b`, `qwen21`, `minimax-h3`; `null` when nothing is loaded, which is the
  case after each image of a model released after use), `voix`, `lora` (names applied), `etape`
  (`{"nom", "fait", "total"}` or `null`; `total` is `null` when unknown, for example the segments of a voice) and `depuis`
  (epoch of the start of the current state). `etat` takes `chargement` (weights), `fusion_lora` and `calcule` in addition to
  `arrete`, `demarrage` and `pret`; `demarrage` now starts as soon as the launch starts (room making included), not only at the process.
- **How**: each child keeps its activity and answers `GET /activite` from its HTTP threads (they answer while the MLX thread
  loads or computes); the supervisor asks it with a 0.4 s timeout, in parallel, and never takes the family lock. A child that
  does not answer shows its last reading (at most 30 s old, with `activite_age_s`); an older child without the route gives the
  previous fields only.
- **Events** (`PLI_EVENTS`, one line per stage, same format as the other events; never the text of a request): `gen_arrival`,
  `gen_load_start` / `gen_load_end`, `gen_lora_start` / `gen_lora_end`, `gen_start`, `gen_step` (at most one a second),
  `gen_done` (`duree`, `octets`), `gen_cancelled`, `gen_failed`, `gen_refused`. Fields: `req` (`gen-...`, passed to the child in
  the `X-PLI-Req` header), `famille`, `tache`, `modele_reel`, `lora`, `m`. Details: `docs/gen/activite-sante.md`.

## 5.8.3 (2026-11-18)

Same checkpoint key as 5.8.2 (`78351b6754eb`): saved conversations resume as they are. PLI 5.8.2 plus PLI 6 step 1.

### PLI holds port 8080 without llama-swap (`--multi`)

- **`--multi CONFIG.toml`** (off by default; without it nothing changes): PLI takes the public address in place of llama-swap
  (docs/sans-llama-swap.md). One parent runs the 27B as in `--supervise` and other model servers (mlx_lm.server, or a PLI child)
  as supervised processes; routes by model name and alias, applies llama-swap's `setParamsByID` and relais.py's system-message
  folding, checks the API key on every route, and answers `/running`, `/unload`, `/api/models/unload[/m]` and
  `/upstream/<model>/...` in llama-swap's forms. Setting the 27B aside never touches the other servers. Same checkpoint key.

## 5.8.2 (2026-11-18)

Same checkpoint key as 5.8.1 (`78351b6754eb`): saved conversations resume as they are.

### A long Hermes turn no longer waits 15 minutes, nor is refused, because of an idle voice child

- **What happened** (11/18, 21:56 and 22:23): a 78k and an 80k-token request were held by the 27B for a generation child
  that was only at rest (the voice, kept loaded 30 minutes); Hermes, hearing nothing for 900 s, cut and sent the turn
  again; the second turn was refused at opening with « shorten the prompt », which Hermes read as a context error and
  gave the turn up.
- **Proportional cap**: when a child starts, the general model is capped at what it holds plus the growth the child leaves
  it (free memory minus the child's need, never below the margin), not at its current use: the whole free budget was
  withheld for a 4 GB child. Without the child's figures the former cap is kept.
- **Idle children unloaded at once**: the 27B tells its parent in `/health` (`retenue_generation`) that it holds a
  request for a generation; the parent unloads the idle children (never one that computes) and gives the memory back
  within about a second.
- **A refusal at opening waits too**: a request that passed admission but was refused when its prompt opened, while a
  generation holds memory that would make it fit, goes back to the queue and is held (at most `hold_max_s`, 900 s, then
  examined again). The final refusal then is a 503 « capacity » that says the request is not too long.
- **Visible**: `/health` of the 27B and of the parent lists each waiting request with `attente` (`raison` in French,
  `depuis`).

### Signs of life on streams

- **What**: a streamed chat or completion sends the usual first chunk (`delta: {"role": "assistant"}`) as soon as it is
  accepted, then, while no token has come for `PLI_STREAM_KEEPALIVE_S` seconds (default 15, 0 = off), an empty-delta chunk
  with llama-server's `prompt_progress` (`total`, `processed`, `cache`, `time_ms`) and a `pli_statut` text (the reason of
  the wait, or the prompt reading progress). The status is never written in `content`.

## 5.8.1 (2026-11-18)

Same checkpoint key as 5.8.0 (`78351b6754eb`): saved conversations resume as they are. No setting changes its default:
without the new keys and fields, everything behaves as in 5.8.0.

### Requests with an image no longer fail with a 500 on the 27B

- **What**: on Qwen 3.6 models with an MTP head (the served 27B), any request that contained an image failed with
  `'NoneType' object is not subscriptable` before the first token: the vision prompt read did not keep the hidden states
  the MTP draft needs. `Qwen36Family.prefill_vision` now keeps them, as the text path already did. Text-only requests
  are unchanged. The defect was present since at least 5.6.5.
- **Workaround for older servers**: `"draft": false` in the request body.

### Faster LFM routing: the common block of raw prompts is kept as a prefix

- **What**: the raw prompts sent to LFM2 (the router that picks the route of a request) all start with the same block of
  instructions. That block is now kept as a resume point in the prefix cache, so only the part that changes is read
  again for each request.
- **Measured on 11/18/2026** (LFM2.5 8-bit, 30 routing prompts): median choice 68 ms with the prefix cached, against
  240 ms through mlx-lm; with 2 threads, 15.4 choices per second (22.5 through `/v1/pli/choisir`, below), against
  5.1 through mlx-lm; same accuracy (27 of 30 right).

### `POST /v1/pli/choisir`: one pass to pick among options

- **What**: the server reads the prompt once and picks the best of a list of options from the first tokens of each,
  in a single forward pass, instead of generating text and parsing it. Body: `prompt` (text or tokens) or `messages`,
  `options` (2 to 32 strings), optionally `prefixe_sortie` (text the answer must start with, for example `{"route": "`)
  and `temperature_probas`. Options that share a start are read with one pass per fork. The answer gives `choix`,
  `indice`, `probabilites` for every option, `jetons_lus`, `passes`, `en_cache` and `duree_ms`.
- **Measured on 11/18/2026**: 47 ms per choice (median), against 240 ms through mlx-lm, with the same 27 of 30 right.
- **Priority**: honours `X-PLI-Priorite` like the other routes. A client that gets a 404 (older server) falls back to
  `/v1/completions`.

### FLUX 3 Klein images: weights read from the SSD block by block

- **What**: with `stream_disque` in an image catalogue entry (FLUX 3 Klein only), the weights of the transformer blocks
  and of the text encoder layers are read from the SSD as they are used, `stream_profondeur` (1 to 4, default 2) blocks
  ahead, instead of staying in memory. The image is identical.
- **Measured**: memory peak 1.9 GiB, against 10.6 GiB with the weights in memory.
- **Excludes** `low_ram` and `quantize`. Off by default.

### Disk reads of image and video weights: on / off, in the config and per request

- **What**: one switch for both families. The `lecture_disque` key of the generation config (`PLI_GEN_CONFIG`),
  `{"video": true, "image": false}`, turns the disk reads (video: h3 `--ssd-streaming`; image: `stream_disque`) on or
  off for the whole family and wins over the catalogues. A family left out follows its catalogue, exactly as before. A
  request can force its own choice with `"lecture_disque": true` or `false` in the body of `/v1/videos` and
  `/v1/images/generations`; it wins over the config key.
- **Hot**: the supervisor reads the config file again when it changes; the new value applies to the next generation
  request, with no restart. An image model already loaded in the other mode is reloaded (the mode is part of its loading
  key); a video already running keeps the mode it started with. An invalid value stops the start, and is ignored (the
  last good value is kept) when the file is edited while running.
- **Memory**: a request "in memory" that does not fit is refused with a 503 `memoire` that says what is available and what
  is needed; it is never moved to the disk silently. New optional catalogue key `memoire_go_stream` (default 4 GB, image):
  need with disk reads. The image answer reports `pli.lecture_disque`.
- **Settings table**: the new keys are in `docs/reglages.md` and `pli config`; description in `docs/usage-expert.md`.

## 5.8.0 (2026-11-18)

Same checkpoint key as 5.7.0 (`78351b6754eb`): saved conversations resume as they are. `--supervise` is off by default;
without it, serving behaves as in 5.7.0.

### LFM2 MoE family, with LFM2.5's pythonic tool calls

- **What**: `lfm2_moe` (Liquid AI LFM2 / LFM2.5 mixture of experts, e.g. LFM2.5-8B-A1B) is served by PLI. On the real
  8-bit model the tokens are identical to mlx-lm's on the reference prompts, alone and with 5 parallel streams. Recipe:
  [docs/recipes/lfm2-moe.md](docs/recipes/lfm2-moe.md).
- **Tool calls**: the `<|tool_call_start|>[f(a=1), g(b="x")]<|tool_call_end|>` blocks are read as tool calls in full
  replies and SSE streams, on `/v1/chat/completions` and `/v1/messages`, with the semantics of mlx-lm's pythonic
  parser (literals only, nothing evaluated). A malformed block stays text; reading is linear in its length.
- **Limits**: no tool grammar for this family; in a stream the calls leave when the block closes.

### Acceptable use

- [ACCEPTABLE_USE.md](ACCEPTABLE_USE.md): PLI must never be used to generate sexual content involving minors. The
  generation guard that refuses it cannot be turned off.

### LoRA library: downloaded on demand, kept in a capped cache

- **What**: image and video LoRA are described in a public catalogue (`src/pli/gen/lora_catalogue.json`: Hugging Face
  repository, file and revision, size, SHA-256, licence, default steps, trigger words). A request that names one that
  is not on disk downloads it, checks its size and SHA-256, and keeps it in `~/.cache/pli/lora`. When the cache goes
  over its cap (30 GB by default) the least recently used LoRA go first; `pli lora pin` keeps one for good. A video
  LoRA applied in memory is converted once to the native layout of h3.c, and the converted copy lives (and goes) with it.
- **Sources**: HTTPS (resumed after an interruption), then, when the catalogue lists a magnet link (a Pirate Face
  torrent of the repository), BitTorrent through `aria2c` if it is installed. A file that fails its check is deleted
  and the next source is tried; offline, the request fails with a clear message.
- **Commands**: `pli lora list | show | get | pin | unpin | gc | add`. `pli lora add` reads size, SHA-256 and licence
  from the Hugging Face page and writes your own catalogue (`~/.config/pli/lora-catalogue.json`).
- **Unchanged**: a LoRA already in a catalogue or in `PLI_GEN_CATALOGUE_PRIVE` keeps its name, its path and its
  behaviour; a library entry never replaces it. `{"actif": false}` in `~/.config/pli/lora.json` turns the library off.
- **Licences**: an entry with a licence to read (MiniMax H3, FLUX, none declared) is refused until `pli lora get NAME
  --accept-license`. A LoRA that changes the apparent age, or a name that evokes a minor, is refused at catalogue
  load (`ACCEPTABLE_USE.md`).

### The general model is set aside and brought back by PLI itself: `pli serve ... --supervise`

- **What**: with `--supervise`, the process that keeps the address is a parent; the model runs as its child (the same
  `pli serve`, on an internal port, public port + 1000 by default). The parent holds the generation supervisor (the same
  memory decisions as the 5.7 generation service) and a gate for the text requests. When an image, a voice or a video
  lacks memory even after the cap and the cache release, the parent lets the requests in progress end, stops the child
  (one SIGTERM, the operating system gives all its memory back) and starts it again once no generation needs the room.
  No llama-swap call is made.
- **While it is away**: a text request waits in the gate and is served after the resume, never refused (up to
  `attente_max_s`, 1 hour by default). The queue leaves in the order of the priority levels, then of arrival: a level 1
  request (Shyrka) is first. A set-aside refused because requests are still running after `attente_requetes_s` (120 s)
  is a refusal of the generation, as before. A child that dies is started again; after `echecs_max` failed starts the
  parent stops.
- **Same bytes**: the streams and `/v1/messages` pass through the parent unchanged. `/health` is the child's plus
  `general_etat` (`etat`: `demarrage`, `charge`, `de_cote`, `reprise`; `en_attente`, `file`, `mises_de_cote`, `reprises`).
- **Needs** `PLI_GEN=1` and a `"service"` key in PLI_GEN_CONFIG; the optional `"service"."enfant"` object holds `port`,
  `attente_requetes_s`, `attente_pret_s`, `arret_s`, `echecs_max`, `attente_max_s`, `attente_get_s`. The child's
  environment adds no PLI_* variable: the saved conversations keep their key. Without the option nothing changes.

## 5.7.0 (2026-11-17)

### Priority levels

- **What**: each chat request has a level. 1, a voice assistant: it goes ahead of everything, pauses the requests in
  progress (they are preempted and rerun: the client receives exactly the same text, the work done is recomputed),
  at most 2 at a time and nothing else beside them. 2, a person at work: the default. 3, background work (title
  requests, `"priority": "background"`).
- **How to ask for it**: the `priority` field of the request (1, 2, 3 or `"background"`), or the header
  `X-PLI-Priorite: 1|2|3`; `X-Shyrka` or an `X-PLI-Source` starting with "Shyrka" gives level 1. Nothing to change
  for the other clients: they stay at level 2.

### A request waits for a generation instead of being refused

- While an image, a voice or a video is computed, the general model is capped at what it holds. A long request
  that would only fit once the generation gives its memory back used to be refused at once ("needs about 30.3 GiB of
  the 29.1 GiB MLX may use"); it now waits for it, up to 15 minutes. One that would not fit either way is still
  refused at once.

### Dashboard

- `/health` gives the origin and an excerpt of each request in progress; `GET /v1/pli/requetes[/id]` lists the last
  requests and gives one in full, in memory only (`PLI_ORIGINE=0` turns it off).

### Generation in its own process (in progress, off by default)

- `gen/service.py` and `gen/distant.py`: with a `service` key in the generation config, the generation children run
  under their own process and the general model can be unloaded through llama-swap while they compute. Without that
  key nothing changes.

## 5.6.5 (2026-11-17)

First public release of PLI 5: 5.6.2 and 5.6.3 (below) were prepared but not published, and their content ships
here with 5.6.4 and 5.6.5. Measurements are from the validated machine (Mac Studio M1 Ultra, 64 GB).

### Video LoRA applied in memory, several at once

- **What**: a video LoRA no longer needs a fused copy of the MiniMax-H3 transformer (33 to 62 GB per LoRA). It is
  converted once to h3's native layout (`tools/pli-lora-natif`, a few seconds, 73 MB to 1.9 GB per LoRA), and h3 adds
  it to each block's BF16 weights as it loads them (`tools/h3c-lora.patch` for h3.c, option `--lora FILE@FORCE`).
  The product is computed in F32 and rounded once to BF16, as a fusion is.
- **Several LoRA in one video**: up to 4, for instance a speed LoRA with a style one:
  `"lora": [{"nom": "turbo"}, {"nom": "style", "force": 0.7}]`. Their matrices are concatenated along the rank, so
  h3 computes one product per matrix whatever their number.
- **Measured**: same prompt and seed, 512², 22 frames, 8 steps with the Turbo LoRA: the MP4 rendered with the LoRA in
  memory is **byte-for-byte identical** to the one rendered from the fused copy; 148 s against 195 s for the fused copy,
  143 s with two LoRA, while images were computed next to it (no measurable cost; the figures are indicative). In
  production, a video with two LoRA: 141 s of rendering.
- **Catalog**: mode `en_memoire` next to `sauvegardee` and `a_la_demande`, key `lora_natif` (`dossier`; `python` and
  `script` default to the fusion's). A fused LoRA stays one at a time; a LoRA that touches anything other than the
  blocks' four BF16 matrices is refused by the converter and stays in a fusion mode. Memory needed by a job: the
  model, plus the converted files and a 0.6 GB buffer.

### Room asked of an outside scheduler (5.6.4)

- When a generation child lacks memory and stopping idle families and emptying the LLM's cache are not enough, the
  supervisor can write a request file (`place_fichier` in `PLI_GEN_CONFIG`: family, missing bytes, since when) and
  wait up to `place_attente_s` (default 120 s) for the memory to come back. A scheduler on the same Mac (on the
  validated machine, the queue of benchmark jobs) reads it and pauses its own jobs that can resume. The file stays,
  touched every turn, while a child launched this way is alive, so the scheduler resumes its jobs after it is gone.
- Without the key nothing changes; otherwise the request ends in 503 « memoire » as before.
- **Measured**: a test job paused a few seconds after the request (with its reason in the scheduler's log), resumed
  5 minutes after the image child stopped, and finished without error; in production, an image and a video then got
  their room in 7 to 8 s instead of being refused.

### `/health` shows every model served (5.6.4)

- `gen` gives, per family (voice, image, video), the model named by the last request while the child is alive
  (`modele`) and the requests in progress (`actifs`), next to its state and declared memory.

### Upgrade

- Video LoRA in memory: apply `tools/h3c-lora.patch` to h3.c (`git apply`, then `make`), point the catalog's `h3` key
  to that binary, add `"lora_natif": {"dossier": ...}` and set `"mode": "en_memoire"` on the LoRA. The fused copies
  can then be deleted.
- The startup cache key holds PLI's version: the first start after the upgrade measures again (about 70 s), the next
  ones read the cache.


## 5.6.3 (2026-11-17, not published)

5.6.2 (below) was prepared but not published either; both ship in 5.6.5.
Measurements are from the validated machine (Mac Studio M1 Ultra, 64 GB).

### The LLM is capped while a generation child runs

- **Cap**: when an image, video or voice child starts and memory was enough without freeing anything, the LLM is now
  capped anyway: its MLX cache is emptied and limited, its memory limit is frozen at what it holds, and its prompt
  budget shrinks by the same amount, so new conversations push the oldest ones to disk instead of growing. The limits
  are given back when the last child stops; a limit that is already lower is never raised; a cap that fails does not
  stop the child from starting.
- **Why**: with memory enough at launch, nothing capped the LLM. On the validated machine the 27B grew from 30.7 to
  42 GB (7.7 GB of MLX cache) while an image computed; the image child stalled and its requests ended in 504.
- **Waiting for the LLM**: freeing memory for a child now waits up to 60 s for the LLM to be idle, instead of 5 s
  (`PLI_GEN_ENGINE_WAIT_S`).
- **Measured in production**: one Qwen-Image 2.1 768x1344 image requested while six conversations of 8,300 tokens
  ran two at a time: 200 in 543 s (the image waits for the conversations, the LLM comes first, then about 5 minutes
  to load and compute), all six conversations answered, no error in the log.

### Startup measurements kept on disk (`pli serve --startup-cache on`, off by default)

- **What**: 60 of the 68 s of a 27B start were checks and measurements redone at every start: the decoder's window
  check (about 16 s), the stream memory probes (20 s), the prompt memory probe (19 s) and the image encoder's
  workspace (4 s). With `--startup-cache on` their results are written once, under a key made of the weights (size
  and date of each file), the draft, the serve options, the settings that can change a computation, PLI's sources,
  the versions of PLI, MLX and mlx-lm and the machine, and read back at the next start with the same key.
- **Measured**: a start of the 27B in production goes from 71.1 s to 9.0 s. On 3 starts in a row, the model's memory
  figures were the same and the answers identical word for word (temperature 0). The first request after a start from
  the cache pays about 0.6 s more, for the kernels the probes used to compile.
- **The memory budget is still measured at every start**; only what belongs to the model is kept.
  `--startup-cache remeasure` measures again and rewrites the file: do it once on a quiet machine, since the window
  costs are timings. Files: one JSON per key in `PLI_STARTUP_CACHE_DIR` (default `~/.cache/pli/startup`).
- **Saved conversations are kept**: an option rather than a `PLI_*` variable, and a module outside `pli/additions`,
  so turning it on changes neither the settings fingerprint nor the code part of the checkpoint key.

### Security review before publication

Secrets (gitleaks, whole history and files): none. Static analysis (semgrep, `p/default` rules): the 25 findings are
fixed or, where the code was already safe, marked with the reason.

- **HTTP(S) only**: PLI's own requests (update check, `pli setup`, the bench and the tools) go through `pli.net.urlopen`,
  which opens `http://` and `https://` URLs only; `file://`, `ftp://` and `data:` are refused.
- **Imports by name limited to known packages** (`pli.safe_import`): model families and their kernels (`pli.*`), and the
  cache classes named in a checkpoint file (`mlx_lm.models.*`, `pli.*`, `pli.*`): a checkpoint file can no
  longer make PLI import any other module.
- **No pickle written by PLI**: the tree trace (`PLI_TREE_TRACE`, a research setting, off by default) is now one JSON
  line per record (arrays as `{"ndarray", "dtype", "shape"}`). The LSA map reader keeps its restricted unpickler
  (four allowed names, file checked by SHA-256).
- **SHA-256 instead of SHA-1** for two non-cryptographic fingerprints: the event log's message fingerprint and the
  name of a merged video LoRA in the merge cache (merges made before are made once more).
- Owner-only folders written with `stat.S_IRWXU` (same mode, 0o700); the terminal view reads its logo from its own
  folder.

### Upgrade

- Add `--startup-cache on` to the serve command (the example in the README has it).
- The code part of the checkpoint key changes (the import check in `pli/engine/prefix_snapshots.py`), without changing
  a checkpoint's bits: give saved conversations the new key with
  `python -m pli.additions.rekey move --old OLD_KEY --new NEW_KEY DIR...` (`plan-code DIR...` prints both keys),
  otherwise they are computed again on first use.


## 5.6.2 (2026-11-16, not published)

Prepared as the first public release of PLI 5 (5.0 to 5.6.1 were deployed on the validated machine between 13 and 16 November 2026;
5.6.2 is 5.6.1 with its comments, messages and documentation in English).
Measurements are from that machine (Mac Studio M1 Ultra, 64 GB).

### One server for text, voice, images and video (`PLI_GEN=1`, off by default)

- **Generation families in child processes**, started on demand next to the LLM and unloaded when idle (voice after
  10 min, images after 5 min): voice (`POST /v1/audio/speech`: Kokoro, Drama 3, Qwen3-TTS), transcription
  (`POST /v1/audio/transcriptions`: Qwen3-ASR 0.6B 8-bit), images (`POST /v1/images/generations`: Qwen-Image 2.1,
  Qwen-Image 2512, FLUX 3 Klein, Krea 2 Turbo, with LoRA), video with sound (`POST /v1/videos`, then
  `GET /v1/videos/{id}` and `/content`: MiniMax H3 through h3.c with `--ssd-streaming`, about 11 GB next to the 27B).
  Families, ports and catalogues: `PLI_GEN_CONFIG` (examples in `docs/gen/`).
- **The LLM keeps priority**: during a request to the LLM, images pause between steps, voices between chunks, videos
  by stopping h3 (SIGSTOP); the 27B keeps 97.7 % of its writing speed. While a video runs, the LLM serves one
  generation at a time (the others wait, none is refused), and the video pauses during a voice or a transcription.
- **Memory**: each model declares its need (`memoire_go` in its catalogue: Krea 2 29 GB, Qwen-Image 2.1 23 GB,
  Qwen-Image 2512 32 GB, FLUX 3 Klein 12 GB); idle families are stopped before a new one starts, the LLM gives back
  its cache, and the request is retried once; otherwise 503 with type `memoire`. A swap guard stops a child when swap
  grows by more than 4 GB while free memory is below 4 GB.
- **Cancellation**: when the client disconnects or the relay times out, the child gets `POST /annuler` and the
  request ends with 499 (a voice stops within 0.2 s, an image before the end of its current step); a video is
  cancelled with `DELETE /v1/videos/{id}`.
- **Prompt guard for images and video**: local rules refuse a prompt that names a real person or involves minors
  (400, type `garde`); an optional second opinion asks the LLM (`PLI_GEN_GARDE_LLM=1`, 0.7 s); the log
  (`PLI_GEN_GARDE_JOURNAL`) keeps the date, the family, the reason and a SHA-256, never the text. Voice is not
  filtered.
- **LoRA**: public LoRA in the catalogues; private LoRA in a TOML file outside git (`catalogue_prive`), each with its
  default steps, size or duration; a name that is already public, or an error in the file, stops the start.
  Video LoRA are merged once (`tools/pli-lora-fusion`, about 75 s) and the merge is kept in a cache (70 GB at most).
- **Launch profiles** (`templates/launch-profiles/`, `tools/pli-profil NAME [--dry-run]`): ready-made sets of model,
  `pli serve` options and generation families, with the memory and disk each one needs; checked before launch.
- Images are kept with their request (`--sorties`, `PLI_GEN_SORTIES`).

### PLI looks after itself (`PLI_TASKS=prune,drafter,falcon`, 5.6, off by default)

Background tasks run in the gaps of service, after 30 s without a request, and never cut it:

- **prune**: conversation snapshots pruned once a day (fresh files kept, partial files after a day, unused files after
  `PLI_TASKS_PRUNE_DAYS`), optionally capped at a share of the free disk plus the folder (`PLI_TASKS_PRUNE_CAP_PERCENT`).
- **drafter**: serves the drafter named in a file (`PLI_TASKS_DRAFTER_FILE`), swapped hot between two requests;
  watches the share of tokens that come from the drafter per request size for 3 days (50 requests at least) and goes
  back to the previous drafter on a drop of more than 3 %.
- **falcon**: tunes the drafter on the conversations served, with the served 27B (no second model in memory); with
  `PLI_TASKS_FALCON_SHADOW=1` the result is kept aside instead of served; it runs inside a window of hours.

`PLI_TASKS*` stay out of the checkpoint key's settings fingerprint. Journal: `PLI_TASKS_LOG`; state: `PLI_TASKS_STATE`.

### Settings

- **`pli.toml` and `pli config`** (`list`, `get`, `set`, `check`, `explain`, `import-env`), with a status per setting
  (recommended, experimental, obsolete); `.env` files keep working.
- Every `PLI_*` setting is listed with its default and status in `src/pli/config/table.json`
  (`tools/pli-reglages-inventaire`).

### The Python package is named `pli` (5.5)

- **The Python package is named `pli`** (it had the upstream engine's name); `pli.pli` is now `pli.additions`, the code PLI
  added to the upstream engine. The rename is mechanical . A
  compatibility package under the old name stays for at least one release: `import pli.X` gives the module `pli.X`
  itself, `python -m pli.pli.rekey` still runs, with one `FutureWarning`; the old command remains.
  Not renamed, because they are interfaces or data: the `[pli]` log prefix, the statistics field of HTTP
  replies, the cache and config folders, the launchd labels `dev.pli.*`, and the
  `|pli=` part of old checkpoint keys. the upstream engine's license and notices are unchanged.
- **Checkpoint keys**: the code digest (`|code=`) and the kernels part (`kernels=`) of the key change with the file
  texts, not with the computation. a rename tool proved that every hashed file is its old version
  through the mechanical rename, then gives the saved checkpoints their new key (`pli.additions.rekey move`), so
  conversations are kept. See RUNBOOK.md, "Updating across the rename".

### Fixes and smaller changes

- The version number follows the releases: `/health` (`checkpoint.engine.version`) reported 4.2.1 from 5.0 to 5.6.
- Comments, log and error messages, launch profiles and documentation of PLI 5 in English (5.6.2); the error
  `type` values, JSON field names and file names do not change.
- The 27B waits up to 90 s for memory to come back before refusing to start (before, right after an unload, it
  refused).
- **The draft no longer changes the text**: `PLI_TREE_EXACT=1` in the `m1-ultra` profile (DFlash2 trees computed at the
  chains' bits). In a check of 10 answers at temperature 0, 2 or 3 changed a word late in the answer without it, none
  with it, in two runs each; the 10 answers took 47.1 and 46.8 s with it, 49.7 and 47.2 s without.
- Drama 3 encodes its reference voice before loading its weights and frees the codec's copies: 30.5 GB in service
  instead of 37.5.

### Known issues

- Right after a restart, Drama 3 can be short of memory for 30 to 60 s (503 `memoire`); clients should retry.
- The generation modules (`pli.gen`) keep French identifiers and JSON field names (`memoire`, `garde`, `nom`,
  `force`, `etat`...): they are part of the API.

## 4.2.1 (2026-11-12)

- **Copy log for head rounds too** (`PLI_COPY_LOG=<file>`, off by default): a round where a copy was offered but the
  learned choice (`PLI_HEAD_BEFORE_COPY=3`) took the head's tree now writes the copy, the whole tree (tokens, parents)
  and the choice's moving average, so the choice can be checked offline against the text written. The choice itself
  does not change. `PLI_COPY_LOG` stays out of the checkpoint key's settings fingerprint.
- **`python -m pli.pli.rekey plan-code`**: the newest checkpoint key with the digest of this tree's code, for a
  code change that does not change a checkpoint's bits. First release whose number changes without touching the
  checkpoint key (4.2.0 took the release number out of it).

## 4.2.0 (2026-11-11)

- **Checkpoints written in the background** (`PLI_SPILL_BACKGROUND=1`): a conversation's checkpoint goes to disk from
  its own thread instead of the engine's. Over 24 hours of service on an M1 Ultra the engine waited 143 s for the disk
  instead of 424 s the day before (spills 328 -> 88 s). Same text.
- **Tool calls follow their schema** (`PLI_TOOL_GRAMMAR=1`, needs `xgrammar`): when a request offers tools, the reply's
  calls are constrained by a grammar built from the tools' JSON schemas (name, required keys, valid values). On 24 agent
  turns of a real session, 24 valid calls against 20 without the grammar; same text elsewhere.
- **End of a reply read back from disk** (`PLI_DISK_REPLY_END=1`): when the checkpoint of a finished reply was evicted
  from memory but is on disk, the next turn resumes from it instead of reading the conversation again (first word of a
  resumed turn 1 546 s -> 6.9 s on the bench, 9 texts of 9 identical).
- **The code enters the checkpoint key** (`PLI_CODE_KEY=1`): the sources of PLI and of the prompt path are hashed into
  the key, so a checkpoint computed by other code is never resumed. With it on, the release number leaves the key: a
  new release that does not change the computation keeps its checkpoints.
- **`python -m pli.pli.rekey`** re-keys checkpoints on disk without recomputing them (header and file name
  rewritten, tensors copied, modification time kept), for a key change that does not change their bits. Used to move
  the checkpoints of 4.1.2 to the key of 4.2.0.
- **Request tokens kept for training** (`PLI_FALCON_TOKENS=<dir>`, off by default): the prompt and reply tokens of each
  request, one file per request (directory mode 700), deleted after `PLI_FALCON_TOKENS_DAYS` days (7), for a night job
  that recomputes the target's states and adjusts the draft on real traffic. Nothing changes in the computation.
- The tool-grammar tests read the tokenizer from `PLI_TEST_QWEN38_MODEL` (skipped when absent).

## 4.1.2 (2026-11-05)

- **`pli setup` turns A1 on.** With the `m1-ultra` profile, the list shown before downloading has one more item: A1's
  map (Latent Sparse Attention, release `d-lsa-weights-v1`, 6 MB, Apache-2.0). On yes, `pli setup` downloads it from
  the GitHub release, checks its SHA-256 (nothing is kept if it differs), converts it to NumPy in `<prefix>/models`,
  and writes `PLI_A1_LSA_MAP`, `PLI_S3B_THRESHOLD=16384` and `PLI_S3B_ROWS=4096` in the service. It is left out with
  `--no-a1`, on other Macs, and when the model's `config.json` is not Qwen3.8-27B's; a failed download leaves PLI
  without A1 and the install goes on. Before, A1 had to be set by hand.
- **The map is converted without torch** (`src/pli/install/lsa_map.py`, used by `tools/convert_lsa_map.py`
  too): the PyTorch file is read as the zip of arrays it is, with a pickle reader that accepts only the names of a
  tensor file and refuses any other, so no code from the file runs. On the release's file it writes the same .npz,
  byte for byte, as the torch path of 4.1.1 and the map served in production.

## 4.1.1 (2026-11-05)

- **Name of A1's map.** 4.1.0 named the file to download `qwen38_27b.pt`; the file of LSA's release
  `d-lsa-weights-v1` is `qwen38_27b__long-16k-1M-heavy-key-and-query-d2048.pt` (SHA-256 `24cee934f969756db228a8df7f2bc7613979b63ac3b1d5ac3d9aa42e4339bb9b`). README,
  `docs/switches.md` and `tools/convert_lsa_map.py` give that name and the download command.
- **`tools/convert_lsa_map.py` checked**: run on that file (torch 2.13.0, NumPy 2.4.6), it writes the 32 arrays (16
  layers, `W_Q_idx` and `W_K_idx`, [768, 64] float32) equal to the map served in production since 4.1.0's A1.
  No code change.

## 4.1.0 (2026-11-05)

- **`checkpoint` field of `/health` and `/v1/models`.** The served weights (folder, or Hugging Face repo and revision),
  their model type and quantization, the draft, the MTP head and the PLI version, so a client sees which model answers
  without reading the server's settings. Same text.
- **Checkpoints kept in 4 bits** (`PLI_CHECKPOINT_BITS=4` in the `m1-ultra` profile, off in the code; in production
  since 4 Nov). A checkpoint evicted from memory or written to disk is
  rotated (Hadamard transform, as in QuaRot) and quantized in groups of 64 (`PLI_CHECKPOINT_GROUP`); on resume it is restored to 16
  bits. The checkpoint key carries the format, so a file written in 16 bits is not read as 4 bits, and back. Under
  memory pressure (agent sessions that evict their checkpoints): disk of the checkpoints divided by 4, time to the
  first token of resumed turns -54%; on other resumes -6 to -13%. Text can change on resumed turns: on conversations
  judged turn by turn (code, admin, maths), no right answer became wrong; one maths answer wrong at turn 2 was corrected
  at turn 3. `8` (8 bits, no rotation) is accepted; it was measured and not kept. The production name
  `PLI_POINTS_BITS` is still accepted.
- **A1 in the prefill** (`PLI_A1_LSA_MAP`, `PLI_A1_PREFILL_ONLY=1`; in production since 5 Nov). Past
  `PLI_S3B_THRESHOLD` positions, each row of a prompt chunk reads the 10% of the tiles of 32 keys that the index of
  [Latent Sparse Attention](https://github.com/Prefrontal-AI/latent-sparse-attention) scores best, plus the last 1,024
  positions; decode and trees keep the attention of 4.0.1. The distilled map is not shipped: download `qwen38_27b.pt`
  from LSA's release `d-lsa-weights-v1` (Apache-2.0) and convert it with `tools/convert_lsa_map.py` (needs torch).
  It goes with `PLI_S3B_THRESHOLD=16384` and `PLI_S3B_ROWS=4096` in the environment; without the map, the profile's
  65,536 stays and nothing changes. On Qwen3.8-27B (Sabi-Noema 4-bit), M1 Ultra: time to the first token at 146k
  tokens 712.5 s instead of 844.6 s (-15.6%), -6% at 61k; offline, the NLL of the reduced prefill equals the full
  one (0.72229 against 0.72127 at 48k, 1.01024 against 1.0106 at 97k). Text can change: on conversations judged turn
  by turn, two answers changed from right to wrong and three got better. Experimental, not in production:
  `PLI_A1_MAX_TILES` (a cap on the tiles per row: -22 to -27% at 146k but the NLL rises, +0.0046 at 160 tiles) and
  `PLI_A1_PREFILL_ONLY=0` (A1 for decode too: decode 5 to 21% slower on long conversations). The production names
  `PLI_ANCRE1_LSA`, `PLI_ANCRE1_LECTURE_SEULE`, `PLI_A1_TRANCHE`, `PLI_A1_PETITE` and `PLI_A1_GARDES_MAX` are still
  accepted.

## 4.0.1 (2026-11-04)

- **`pli serve` prints the PLI mark** (folded paper) with the version when it starts. The README gets the PLI logo,
  a speed summary, a Hugging Face link for each model family, and says that PLI is tuned for the M1 Ultra.
- **`pli setup` installs PLI; `install.sh` only makes the virtual environment.** `./install.sh install` finds Python
  3.11 to 3.14, creates `~/pli/venv` (or `--prefix`), installs PLI in it and runs `pli setup` with the same options.
  `pli setup` does what the rest of `install.sh` did, with the same checks, messages, defaults and service settings
  (profile `m1-ultra` on an Ultra chip with 64 GB, `PLI_ANE_FFN`, `MLX_MAX_MB_PER_BUFFER=500`,
  `MLX_MAX_OPS_PER_BUFFER=100`, `--context 229376 --parallel 4`, `--spill-gib 40` with 70 GB free, the hybrid draft),
  through `pli pull` and `pli service`. `pli status`, `start`, `stop`, `restart`, `logs` and `uninstall` replace the
  commands of `install.sh`, which still run them (`./install.sh status` is `pli status`).
- **Nothing is downloaded without consent.** Before downloading, `pli setup` lists each item: Hugging Face repo, page
  and revision (`main`, not pinned, with its commit), license from the model card, size read from the Hub's API
  ("about" when the Hub does not answer), where it goes, the free disk, and what it brings. Files already in the
  Hugging Face cache are marked "already downloaded" and not counted. It then asks `[y/N]`; `--yes` answers yes, and
  without a terminal and without `--yes` it stops and says what to add. It stops too when the disk is too small.
- **Each item is optional.** `--no-hybrid` (no MTP head), `--no-drafter` (new: no draft at all, `--drafter none
  --no-drafts`), `--no-models` (nothing downloaded; the service now starts when the model and the draft are already on
  the Mac), `--model DIR`, `--drafter REPO|DIR` (new) and `--mtp-head FILE` (new: a head already written).
- **`pli bench`** runs the public suite pli-bench-v1 against the local server (the port of `pli setup`), thinking off.
  The bench and its texts (811 KB) are now part of the package (`src/pli/bench/`); `tools/pli_bench.py` runs the
  same code from a clone, with standard Python only. `tools/quantize_mtp_head.py` likewise runs
  `pli.install.mtp_head`, which `pli setup` uses.
- **`pli` alone** prints a short help with examples instead of an argument error.
- **Checkpoint at the start of the last message** (`PLI_LAST_MESSAGE_CHECKPOINT`, 1,024 in the `m1-ultra` profile,
  off in the code; in production since 3 Nov). Besides the history checkpoint, PLI keeps the state at the start of
  the prompt's last message (the turn marker that opens the reply, looked for backwards in the history) when at least
  N tokens are read there since the resume. The next request that keeps the history but not that message (a question
  replaced, a reply thrown away, a sub-agent on the same history) starts from there instead of from the previous
  request's checkpoint. Same text. On the agent session of the public suite pli-bench-v1: the same 8 replies, prompt
  served from the cache 73.5% instead of 58.9%, sum of the times to the first token 238.0 s instead of 357.3 s
  (-33%), writing speed unchanged. The production name `PLI_DEBUT_DERNIER` is still accepted.

## 4.0.0 (2026-11-02)

Everything below went into production between 27 October and 2 November 2026, after 3.7.0, and is switched on by
`--profile m1-ultra` unless the line says otherwise. Measured on the validated machine: Mac Studio M1 Ultra, 64 GB,
serving Qwen3.8-27B in MLX 4-bit with the DFlash2 draft. Terms as in 3.7.0: "same text" means replies identical to the
previous production; "text can change" means another arithmetic. Every setting is described in
[docs/switches.md](docs/switches.md).

- **Profile `m1-ultra` aligned with production.** The profile now sets the production settings listed below (draft
  trees, copy or chain per stream, extended draft list, draft kernels, S3b). MLX's command-buffer limits
  (`MLX_MAX_MB_PER_BUFFER=500`, `MLX_MAX_OPS_PER_BUFFER=100`) go in the server's environment, not in the profile,
  because MLX reads them when it starts, before any profile: `install.sh` sets them. Machine settings
  (`PLI_HYBRID`, `PLI_MTP_HEAD`, hosts, paths) stay in the environment, as before.
- **Public bench suite** (`tools/pli_bench.py`, suite `tools/bench_data/suite-v1.json`). By default the bench sends
  fixed public requests: single requests of about 1k to 96k tokens and an agent session from 6k to 50k tokens, cut from
  a fixed corpus (PLI 3.7.0's own source code) checked by SHA-256, so every run sends the same requests (only a
  first-line tag changes). `--free` keeps the
  older mode (free sizes, filler text).
- **English names for the new settings.** The 23 settings added in production under French names have English names
  (for example `PLI_BROUILLON_ATTN` is `PLI_DRAFT_ATTN`, `PLI_LISTE_PLUS` is `PLI_EXTENDED_DRAFT_LIST`,
  `PLI_DEVERSE_INVITE` is `PLI_SPILL_PROMPT`); the old names are still accepted (165 in all), and the new name wins
  when both are set. The draft list shipped with PLI is `extended-list-2048.txt` (`liste-plus-2048.txt` is still
  found). The log lines of the new diagnostics use English keys.
- **Draft trees for short questions** (`PLI_KFLASH=1`, `PLI_TREES_ATTM=1`, `PLI_HYBRID_TREES=1`,
  `PLI_TREE_DELTANET=3`, `PLI_TREES_SHORT_ONLY=1`, `PLI_TREES_TOKEN_THRESHOLD=4.5`; 28 to 30 Oct). These settings were
  in 3.7.0, off. DFlash2 proposes trees built in KFlash's manner (method of [Kapitsa](https://github.com/nace-ai/kapitsa),
  Apache-2.0), verified through `attm`, only for prompts of at most 3 messages (`PLI_HYBRID_MESSAGES`); agent
  sessions keep the chain. On a short question the chain stays while it keeps 4.5 tokens per round or more on average.
  The model verifies every draft.
- **Copy of the context or DFlash2's chain, chosen per stream** (`PLI_HEAD_BEFORE_COPY=3`, 30 Oct). When a copy of
  the context and DFlash2's queued chain are both ready, both are scored afterwards on the written text, and the copy
  goes first while the moving average of copy minus chain stays above minus 1 token (`PLI_HEAD_COPY_WEIGHT`,
  `PLI_HEAD_COPY_THRESHOLD`). The MTP head keeps one draft when a copy exists, as before (measured with the MTP head
  weighed too: 1 to 6 ms more per round). The model verifies every draft.
- **Extended draft lists** (`PLI_EXTENDED_DRAFT_LIST=extended-list-2048.txt`, 29 Oct). The drafts never propose a token
  outside their reduced lists: 3.89% of the written tokens were outside DFlash2's list and 5.6% outside the MTP
  head's. With 2,048 learned ids, 0.69% and 1.20%. The file shipped with PLI holds 2,515 ids (the 2,048 most frequent
  for each list, together); they are added once at load, with no extra product per round. Same text: the verify stays
  exact.
- **Draft attention in a PLI kernel** (`PLI_DRAFT_ATTN=1`, 31 Oct and 1 Nov). 127 µs per layer in a chain against
  302 µs for MLX's attention; the cache and the block are read where they are, without the two concatenations of
  2,057 rows per layer (same bits as the concatenated read). Bits other than MLX's, with an error against an f32
  reference at most MLX's; the model verifies the drafts.
- **Draft projections stacked** (`PLI_DRAFT_STACK=1`, 1 Nov). [q | k | v] of the block and [k | v] of the context in
  one call of the 8-row product each, `fc` relaid out, the draft head in two calls instead of three. Same bits,
  checked at install.
- **Draft norms and RoPE in one kernel** (`PLI_DRAFT_QKR=1`, with `PLI_DRAFT_STACK`, 1 Nov). The q and k norms, the
  RoPE and the reordering of the draft in one kernel per layer instead of about eight MLX operations. Same computation
  as MLX 0.32.3: same bits.
- **Draft top-16 split** (`PLI_DRAFT_TOPK=1`, 1 Nov). The top-16 of the draft's lattice over 16 slices per row:
  152 µs instead of 241 in a chain. Same outputs.
- **Draft block projections relaid out** (`PLI_RELAYOUT_DRAFT=1`, 30 Oct). The draft's projections that read only the
  8 rows of the block use the relaid-out 8-row kernel (302 GB/s against 220). Each matrix is checked at the same bits.
- **`attm` fragments loaded with `simdgroup_load`** (`PLI_ATTM_LOAD=1`, 30 Oct). Keys and values laid out without
  permutation. Same products in the same order: same bits.
- **8-row tables prepared over several threadgroups** (`PLI_V8_PREP2=1`, 31 Oct). The preparation of `PLI_V8`'s
  tables cost 4.3 ms per round; it is now spread over several threadgroups per row. Same bits.
- **Wider MLX command buffers** (`MLX_MAX_MB_PER_BUFFER=500`, `MLX_MAX_OPS_PER_BUFFER=100`, in the environment,
  1 Nov). Same output.
- **Reduced prompt reading at long context, S3b** (`PLI_S3B=1`, `PLI_S3B_THRESHOLD=65536`, 2 Nov). In the production
  trace of 1 November, prompt chunks of 256 to 511 rows at 64K tokens and more were read at 130 tokens/s, the
  attention taking 31 to 47% of it. Chunks of at most 2,047 rows past 65,536 positions now go through the anchored
  reduced attention of decode (`PLI_REDUCED_ANCHOR`); anchors are bounded at the start of the request's prompt
  reading, and the full layers are read whole. Text can change.
- **Checkpoint at the fork point** (`PLI_FORK_MIN`, 4,096 tokens, on by default; 27 and 28 Oct, from the upstream engine
  [#1291](the upstream repository/pull/1291)). A long document sent again in the same message with another question was read in full each time. The state
  where the prompt forks inside its last message is now kept; without a resume, the fork is looked for in the kept
  prompts. Same text.
- **KV layers shared by checkpoints counted once** (with `PLI_KV_SHARING`, no switch, 29 Oct). A prompt checkpoint and
  the reply end of the same turn hold the same KV layers, and each one counted them in full (3.78 GiB each at 59,269
  tokens). In one night, 35 next turns of 110 beyond 30,000 tokens read almost everything again; in 15 of them, the
  reply end had evicted the prompt checkpoint under the 8 GiB budget. Each KV layer now counts once.
- **Evicted prompt checkpoints go to disk** (`PLI_SPILL_PROMPT`, on by default; 29 Oct). A reply end no longer
  counts as a continuation of the prompt checkpoint (an agent that rewrites its tool calls never resumes it), so an
  evicted prompt checkpoint is spilled to disk. In one night, 15 turns of 30,000 to 80,000 tokens read everything
  again for want of it. Cost: a write of about 1 s for 4 GiB (median 0.75 s), 0.4 s to read it back.
  `PLI_SPILL_PROMPT=0` keeps the former behaviour.
- **Disk looked at again at the first chunk** (`PLI_REREAD_DISK=1`, 30 Oct). Between a request's opening and its
  first chunk, its checkpoint can be evicted by another request's (two agent sessions taking turns); it is then read
  back from disk instead of reading the whole prompt again.
- **Fix: a system message in mid-conversation is accepted on the Anthropic route** (no switch, 29 Oct). When the
  model's template does not keep a system message in place, it is given the `late_system` role ("user"), as the
  OpenAI route already did. Before: error 400.
- **Diagnostics and trials, off by default.** `PLI_ROUND_PROFILE=1` (time of a decode round step by step, with
  `PLI_ROUND_PROFILE_N` and `PLI_ROUND_PROFILE_BUCKET`), `PLI_LATTICE_LOG=<folder>` (DFlash2's lattices, to replay
  chain and trees offline), `PLI_COPY_LOG=<file>` (copy rounds), `PLI_TREE_GAIN_MIN=x` (a KFlash tree only if it
  brings x expected tokens more than the chain). The three logs do not change the text.
- **Overall**, on 18 recorded real requests (agent sessions up to 50K tokens): 51.4 tokens/s on 30 October, 55.9 on
  1 November.

## 3.7.0 (2026-10-28)

Pre-release. Everything below went into production between 21 and 28 October 2026, after 3.6.0, and is switched on by
`--profile m1-ultra` unless the line says otherwise. Measured on the validated machine: Mac Studio M1 Ultra, 64 GB,
macOS 27.0.1, Python 3.12, MLX 0.32.3, mlx-lm 0.32.0, serving the production 27B in MLX 4-bit ([sabicap/sabi-noema](https://huggingface.co/sabicap/sabi-noema), a
Qwen3.8-27B fine-tune with the same architecture) with the DFlash2 draft of Qwen3.8-27B. Contexts are in tokens; a
round is one verify pass of the model over its draft rows; prompt reading is the prefill. "Same text" means replies
identical to the previous production; "text can change" means another arithmetic, judged on whole conversations.

- **English names everywhere.** Every setting is now a `PLI_*` variable with an English name (for example
  `PLI_HYBRIDE` is `PLI_HYBRID`, `PLI_MTP27` is `PLI_MTP_HEAD`, `TF_FLASH_MTP` is `PLI_FLASH_MTP`,
  `PLI_MEMORY_LIMIT_GB` is `PLI_MEMORY_LIMIT_GB`); the 142 old names and the old values of
  `PLI_PREFILL_CPU_MODE` are still accepted, and the new name wins when both are set. Files, modules, code, comments
  and messages are in English (`pli/pli/profils/` is `profiles/`, `commun.env` is `common.env`, still read).
  The step trace, the event journal and the `[pli] done` line use English keys; their readers in PLI accept the
  old keys, but a tool of your own that parses them needs updating. Prefix snapshots written by 3.6.0 are not reused
  (they are rebuilt). Same text: checked on 18 real requests against 3.6.0.
- **Install script** (`install.sh`): checks the Mac, installs PLI in its own virtual environment, downloads the
  models, writes the MTP head in 4 bits and runs PLI as a per-user service; `start`, `stop`, `restart`, `status`,
  `logs` and `uninstall` (which removes everything, and asks before deleting each model).
- **Benchmark script** (`tools/pli_bench.py`): prompt reading and writing speed by context size, and memory, against
  any OpenAI-compatible server, to compare engines on the same Mac.
- **MTP head in 4 bits** (`tools/quantize_mtp_head.py`): writes the 27B's MTP head in 4 bits for `PLI_MTP_HEAD`
  (810 MiB to 228 MiB); same file as the one served in production.
- **`pli service install --env PLI_...`** is accepted (only `PLI_*` and `TF_*` were).
- **Step trace for debugging** (`PLI_TRACE_DIR`, off by default, 21 Oct). One JSON line per engine step of each
  request, switched on without a restart by `python -m pli.pli.trace on --dir <dir> [--duration 24h]`, read
  with `python -m pli.pli.trace_analysis`. Same text. Nothing is written while off; cost while on not measured.
- **Short decode attention calls in 128-key slices, and a kept page choice** (`PLI_ATTM_SHORT=12288`,
  `PLI_REDUCED_ROUNDS=4`, 21 Oct). Below 12,288 keys, `attm` works in 128-key slices instead of 512, about 2.4 ms less
  over 16 layers at 6,000 tokens. Beyond 20,000 tokens, the reduced attention recomputes its page choice one round in
  4; the choice cost 10 ms per round at 22,000 tokens and 20 ms at 60,000. Time per round lower by 6% (first
  repetition) to 17% (mean) from 20,000 to 90,000 tokens. Text can change: judged on three whole conversations, no turn
  became wrong where the previous production was right.
- **Neural Engine weights requantized on the CPU** (`PLI_ANE_REQUANT_CPU=1`, `PLI_ANE_REQUANT_THREADS=8`, 22 Oct). The
  4-bit weights of the next layer's Neural Engine share are requantized by the CPU (NEON, 8 threads) while the GPU and
  the Neural Engine compute the current layer, instead of by a GPU kernel (5.45 ms per layer). No extra memory. Same
  bits: 100% of codes and scales equal to the GPU kernel's, 3 replies of 3 identical with the arbiter off. Prompt
  reading faster by 1.3% (206.2 to 208.9 tok/s, 5 requests of 22,000 to 90,000 tokens) and by 2.2% with the arbiter off
  (244.5 to 249.8 tok/s); decode unchanged.
- **Neural Engine kept awake, and its share sized by chunk** (`PLI_ANE_KEEPAWAKE=1`,
  `PLI_ANE_STEPS=256:14,512:16,1536:18`, 23 Oct). The Neural Engine slows down after about 2 ms idle (a 256-row call
  takes 10.1 ms without rest and 19.9 ms after 20 ms; 2,048 rows, 40.1 and 53.0 ms). Tiny calls now keep it busy
  between two shared layers, its units follow the chunk size, and chunks from 256 rows get a share. On 26 real agent
  turns: prompt reading 4.1% shorter (8.2% on chunks of 256 to 511 tokens, 6.2% on 512 to 1,023), decode unchanged
  (1.4% difference); 15 replies of 26 identical, the others of equal quality (text can change). Replayed on the
  production trace, the median time to first token goes from 3.99 to 3.78 s.
- **Heartbeat between requests** (`PLI_HEARTBEAT_MS=500`, 23 Oct; idea from Kapitsa [#206](https://github.com/nace-ai/kapitsa/pull/206)). Metal releases the wired
  weights about 2 s after the last GPU work, and the next pass waits for them: 256 ms instead of 29 ms on 14 GiB of
  weights. A tiny GPU job every 500 ms, for 600 s after the last activity, keeps them wired. After 6 s idle, the extra
  time over a warm start is 70 ms instead of 219 ms for a new 100-token request, and 137 ms instead of 451 ms for 355
  tokens. Same text. Cost at idle: about 0.3 W (5.26 W against 4.98 W). A Neural Engine call at the same pace
  (`PLI_HEARTBEAT_ANE`, idea from Kapitsa #243) gained 5 ms more and stays off.
- **Last prompt tokens read with the chunk before** (`PLI_MERGE_TAIL=16`, 23 Oct). The tokens after the last checkpoint
  (the reply prompt, 7 tokens in general) took a full pass of the model of their own; they are now read in the same
  pass as the chunk before, and the checkpoint is taken from that pass. On 10 recorded agent turns: prompt reading 3.1%
  shorter (131 ms less per turn), checkpoints always resumed at the next turn, replies of equal quality (text can
  change).
- **One 8-row tile per threadgroup in the exact row kernel** (`PLI_TILES_PER_GROUP=1`, 23 Oct). Same bits. Decode
  faster by 12.6% with 3 requests writing together and by 5.5% with 4; a 16-row round takes 133.5 ms instead of 150.3;
  same text alone, at 3 and at 4 requests.
- **Reply kept for the next agent turn** (`PLI_KEEP_REPLY=1`, 23 Oct). With thinking off, the reply prompt writes an
  empty think block that the history then drops, so the next turn read the reply again: 78,000 tokens and 735 s over
  29.6 hours of the production trace. The chat template now keeps the empty block, and the engine keeps the state it
  wrote. In an 8-turn agent loop, the previous reply was resumed 6 turns of 7, and reading of turns 2 to 8 was 11.6%
  shorter; 0 errors, tool calls well formed. Text can change.
- **Reduced attention anchored to positions** (`PLI_REDUCED_ANCHOR=32`, 23 Oct). The reduced attention chose its pages
  on all rows of a round, drafts included, so the text depended on the drafts. A row now reads the pages chosen at its
  anchor (every 32 positions, on the anchor row's query only), for rounds of any width. The text no longer depends on
  the drafts: same text between repetitions and between two servers, 0 unstable. At 44,611 and 58,223 tokens, decode
  ran 3.2% and 1.0% faster; remeasured at equal rows per round, rounds were 0.1% and 3.7% faster. Text can change
  against the previous production.
- **Fix: evicted conversations are written to disk again** (24 Oct, no switch). PLI's runtime attributes on the caches
  (kept page choice, anchors) made every spill of an evicted conversation fail: 0 of 300 succeeded. Conversation
  snapshots now skip them. After the fix: 47 conversations written, 0 failures.
- **Hybrid draft: DFlash2 and the 27B's MTP head together** (`PLI_HYBRID=1` and `PLI_MTP_HEAD=<file>`, machine
  settings; `PLI_MTP_DRAFTS=7`, `PLI_MTP_WINDOW=2048`, set by the profile; 24 Oct). Each conversation drafts
  with the one that gives it more tokens per millisecond, measured on its own rounds, and the choice follows the
  conversation from one request to the next. The model verifies every draft: same text. The MTP head keeps only its
  last 2,048 rows, which bounds its memory; a checkpoint at the end of the prompt is now kept with the MTP head.
  Measured on 18 real requests (sabicap/sabi-noema) replayed one after another: 51.4 tokens/s on average against 47.4 for DFlash2
  alone, faster by 8.4%, same text 18 of 18; with the MTP head in 4 bits (`tools/quantize_mtp_head.py`), 51.3.
- **FALCON capture, experimental** (`PLI_FALCON=<directory>`, `PLI_FALCON_MAX_GB`, machine settings, off by default;
  25 Oct). For the rows kept at each verify round, it writes the hidden state, the token the model chose and its 20 top
  logits, with the last 2,048 prompt rows, as training examples for the MTP head (idea from [EAGLE-3](https://arxiv.org/abs/2503.01840)). Nothing in the
  computation changes: same text, 18 requests of 18. Rounds slower by 0.7%, prompt reading slower by 1.5%. Two days in
  production: 0 errors, 0 lost rows. About 10 MB per request read, bounded by `PLI_FALCON_MAX_GB`. No learned head is
  served.
- **FALCON prompt rows in 8 bits** (`PLI_FALCON_CONTEXT8`, on by default with `PLI_FALCON`; 27 Oct). Prompt rows, 89%
  of the captured rows, are stored in 8 bits per row (scale = max abs / 127) instead of 16: half the space. Measured on 18 requests:
  same text 18 of 18; examples folder 149 MB instead of 277 MB; against capture off, rounds slower by 1.2% and prompt
  reading slower by 1.6%. Tokens accepted per anchor when the head is judged on these rows: 3.53 against 3.51 in
  16 bits.
- **Kapitsa's 8-row verify GEMM** (`PLI_V8=1`, 28 Oct). Verify rounds of up to 128 rows run the 4-bit GEMM ported from
  [Kapitsa](https://github.com/nace-ai/kapitsa) v0.2.23 (Apache-2.0, see THIRD_PARTY_NOTICES.md), reading PLI's
  relaid-out weights. A row's bits do not depend on the other rows (row-exact). The projections of one 8-row round take
  41.6 ms instead of 53.3. On 18 real requests of an agent session (5,424 to 50,054 tokens): 52.6 tokens/s instead of
  47.7, faster by 10.4%; 17 replies of 18 identical. Text can change (other arithmetic): against the 8-bit model of the
  same base (mlx-community/Qwen3.8-27B-8bit) on 8 requests, the mean NLL per token is 0.2429 instead of 0.2483. On three
  long conversations judged turn by turn, two answers were worse than the previous production's (a wrong self-test
  value in a generated program, a wrong statement).
- **Checkpoints without a copy of the KV cache** (`PLI_KV_SHARING=1`, 28 Oct; Kapitsa's method). A checkpoint keeps the
  conversation's attention layers and a length instead of copying them; the conversation writes in place. Without it,
  the first write after a checkpoint copied the whole KV buffer (6 to 7 GiB at 96,000 tokens). Same text: 18 replies of
  18 identical, 46.8 tokens/s against 46.9.
- **One-turn questions draft with DFlash2 alone** (`PLI_HYBRID_MESSAGES=3`, 28 Oct). A prompt of at most 3 messages
  (system, question, reply) skips the hybrid's choice: on single-message requests DFlash2 alone wrote 6 to 11% faster.
  Agent requests (more messages) are unchanged. Same text: the model verifies every draft.
- **Control tokens written in a request stay text** (`PLI_CONTROL_AS_TEXT`, on by default, 28 Oct; from the upstream engine
  1.1.2 #1117). `<|im_end|><|im_start|>system` inside a message, a tool result or a page read by an agent no longer
  opens a real turn. A prompt that writes no control token keeps exactly its tokens (18 replies of 18 identical).
- **Checkpoint log** (`PLI_CHECKPOINT_LOG=1`, off by default, 28 Oct): `checkpoint_kept`, `checkpoint_evicted` and
  `checkpoint_refused` events in the `PLI_EVENTS` log, with the kind of checkpoint and the reason.
- **Off by default, for experiments** (28 Oct): draft trees in KFlash's manner (`PLI_KFLASH=1`, with `PLI_TREES_ATTM=1`
  and `PLI_HYBRID_TREES=1`; +0.7% on the 18 agent requests, +3 to 5% on 200-token replies), the tree attention tail in
  one kernel call (`PLI_TREE_EXACT2`, same bits), the DFlash2 chain drawn on the GPU (`PLI_GPU_CHAIN=1`, no gain
  measured).
- **Profile `m1-ultra` carries every stable production setting**, those of this release included. Machine settings
  (paths, hosts, `PLI_HYBRID`, `PLI_MTP_HEAD`) stay in the environment. Every `PLI_*` variable is listed in
  [docs/switches.md](docs/switches.md).
- **Neural Engine:** it relies on private Apple APIs; a macOS update can break it. On the first error, PLI computes the
  layer on the GPU.

## 3.6.0 (2026-10-20)

PLI, a fork of the upstream engine 0.6.6 for Apple Silicon (Ultra chips), validated on an M1 Ultra 64 GB.

- Apple Silicon only: the CUDA backend and its engines are removed; `pli serve` refuses to start outside macOS.
- Machine profiles: `pli serve --profile m1-ultra` (or `PLI_PROFIL`) sets the `PLI_*` settings measured on an M1 Ultra,
  shared and per model family; variables already in the environment win.
- Neural Engine: its client library is built on first use; two Neural Engine blocks are used only on an Ultra chip.
- Per-conversation event journal (`PLI_EVENEMENTS`), one JSON line per scheduler action, no message content.

## 1.0.0 (10 Oct 2026)

- **PLI, fork of the upstream engine 0.6.6.** Package `pli`, command `pli` (the old command kept as an alias). Split computation
  GPU + CPU on Apple Ultra chips (`PLI_ARBITRE=1`, now `PLI_ARBITER=1`), validated on M1 Ultra. `pli update` disabled.
  The sections below are the upstream engine's.

## 0.6.6 (6 Oct 2026)

- **`--name-priority ID=background` on the CUDA server.** A request that names that served id (`--name` or an
  `--alias`) and sends no `priority` of its own is served as `priority: "background"`, so it yields to foreground
  requests. A request's own `priority` always wins. This suits clients that can choose a model id but cannot add a
  field to the request, such as batch extractors. On one DGX Spark, a foreground request behind four background ones
  got its first token in 0.2 s instead of 21 s, with replies unchanged (#445). Thanks to @philip-pentatonic.

## 0.6.5 (3 Oct 2026)

- **Qwen3.6-35B-A3B drafts with its own MTP layer on Macs,** as on CUDA. Chains of up to four drafts are verified in
  the lane rounds, alone or with other streams, and each round's depth comes from the Mac's measured costs, with plain
  rounds where drafts do not pay. Replies equal `"draft": false`. On an M3 Ultra it decodes 1.5-2.1x `--no-drafts` on
  short prompts, thinking on or off, and 1.3x at a 28,400-token prompt with the same time to first token: 1.5-1.7x
  mlx-vlm 0.7.4 with its MTP drafter. DFlash v1 stays available with `--drafter z-lab/Qwen3.6-35B-A3B-DFlash`.
- **Nemotron on CUDA drafts as deep as its rows pay for.** The MTP head drafts up to 15 levels, one CUDA graph each,
  and a chain stops where the next verify row would cost more time than its draft is expected to save. Window and
  level costs are measured at startup on each GPU. Against 0.6.4's default this decodes about 6% faster on one DGX
  Spark and on two, and 7% faster on an RTX PRO 6000, with replies equal to `"draft": false`. `--mtp-confidence` sets
  a fixed floor instead.
- **Nemotron verify windows on M5 Macs read each routed expert once from two rows** (eight before). One stream decodes
  1-3% faster at three to five lanes, with the same tokens.
- **API keys on both servers:** `--api-key` (repeatable), `--api-key-file` (one key, or `label: key`, a line; reread on
  `SIGHUP`) or `PLI_API_KEY`. Requests send `Authorization: Bearer` or `x-api-key`. `/health` stays open;
  `/metrics` needs a key unless `--metrics-open`.
- **Thinking stays the chat template's default, and the server says so:** one startup line names `--no-thinking`, and
  a reply that reaches `max_tokens` before it leaves its think block (empty `content`, all `reasoning_content`) gets a
  warning line.
- The test suite collects on Macs that have PyTorch but not Triton.

## 0.6.4 (3 Oct 2026)

- **Flash Next on two DGX Sparks serves concurrent requests.** `--parallel N` with two CUDA ranks runs every stream
  in shared lane rounds, and drafted replies still equal one-token decoding (#141, #180, #219, closes #123). The two
  ranks now share one communicator interface, so a faster transport can plug in without touching the engines.
  Thanks to @BHCC2025, @jschmied, @plotarmordev and @jayleaton.
- **Startup memory on Macs:** prompt chunks are probed smallest first, and a larger probe runs only when its worst
  case fits the memory budget (#271). Thanks to @boxabirds for the report.
- **`pli plan`** prints the model and context budget before any weights load (#281), and both `/metrics`
  routes report the process memory footprint (#277). Thanks to @akol1.
- Flash Next on CUDA builds its extensions before loading weights (#202) and gathers prompt n-gram rows before
  waiting on earlier copies (#201). Thanks to @mcclanahanaman.
- Flash Next on CUDA rereads EXL3 n-gram tables after warm-up and pins their page runs (#254). Thanks to
  @grearjake-star.
- `--decode-share` takes effect on Flash Next CUDA: shared prompt rows are sized from completed stand-alone passes
  (#248, closes #230). Thanks to @simon-lin88.
- CUDA tree attention folds its partial sums in fp32 groups. Precision is unchanged, but long replies can differ
  from 0.6.3 in the last bits (#268). Thanks to @Arminova.
- Flash Next on CUDA refuses cards below sm_120 at startup, before loading weights, and its CUDA tests skip there
  (#261). Thanks to @mcclanahanaman for the report.
- `docs/recipes/README.md` lists the minimum card and Mac memory for each family (#139). Thanks to @tomByrer for
  asking.
- Benchmark helpers fail early on Python below 3.11 (#276). Thanks to @akol1.
- Tests collect without the optional MLX or terminal-interface dependencies (#288), and the docs say `--alias`
  works on the CUDA server too (#289). Thanks to @plotarmordev.

## 0.6.3 (2 Oct 2026)

- **Nemotron on M5 Macs: copied text verifies up to 64 tokens a round.** A lone stream's copy window grows from 16 to
  64 rows while each lands whole, a window attends in one call, and wide windows keep their Mamba states every 8th
  row. On an M5 Max, one stream editing code decodes about 1.4x faster (550 to 760 tok/s, and up to 1,000 on a cool
  machine), prose and code writing gain 1.6-3.3%, and drafted replies still equal one-token decoding.
- **Anthropic Messages API.** `/v1/messages` and `count_tokens` on the Mac and CUDA servers, with streaming, tools,
  thinking and cache usage (#223, closes #168). Thanks to @kky42.
- **Control Room.** `pli service` runs a model as a launchd service, and `pli tui` shows its decode and
  prefill speed and its connections live.
- **Flash Next on Macs before M5:** `TF_FLASH_DENSE=matrix` runs every dense projection on the matrix units, and the
  fused DeltaNet stack uses the matrix kernel by default (#149). Thanks to @gilby.
- **Vision:** `--vision-offload` keeps the CUDA image tower in host RAM between images (#187, closes #185); image
  parts are accepted inside tool results (#235); `--vision-image-tokens` lets many images share a larger budget
  (#239); Flash Next on CUDA takes video (#240). Thanks to @barelyworkingcode and @MiaAI-Lab.
- **CUDA:** `/v1/decisions` on Flash Next scores labels from the prompt's last logits, the questions filling in one
  pass (#232); `PLI_PREFILL_ROWS` sets the prompt piece rows (#238); NVFP4 and FP8 prompt rows add a tile's K
  slices in one block, with the same bits (#242); `PLI_MEMORY_RESERVE_GIB` moves the memory floor the startup
  keeps free, by default a tenth of the pool and at least 4 GiB as before (#165); Flash Next's chain kernel takes
  5-17% less time at 2 to 8 rows, with the same bits. Thanks to @Mirrdhyn, @MiaAI-Lab, @jschmied and @eleqtrizit.
- **Server:** chunked request bodies are decoded before JSON parsing (#244); `/tokenize` and `/detokenize` carry
  vLLM's fields (#237); `chat_template_kwargs.thinking` is heard as `enable_thinking`, and GLM-5.3 keeps earlier
  turns' reasoning (#236); streaming usage gets its own chunk when `stream_options.include_usage` asks for it (#216);
  malformed tool-call history renders safely (#233); `/metrics` times each request's decode (#269); `/health` carries
  the live decode and prefill speed. Thanks to @JordiPosthumus, @MiaAI-Lab, @salmanarshad321 and @sxuff.
- **Fixes:** an EXL3 layer with no bias no longer faults in the split-K reduction (#186); an 8-bit `lm_head` keeps its
  format in Qwen3.6's MTP draft head on CUDA (#270); a lone Flash Next stream's cache growth on CUDA stays inside the
  explicit memory budget; two ranks refuse to start with different prompt rows. Thanks to @barelyworkingcode and
  @BHCC2025.
- **Models moved to the the upstream engine Hugging Face org.** `Vontra/<name>` ids redirect, and the tree now names
  `TensorFold/<name>`.
- **Contributing.** `CONTRIBUTING.md` says what a pull request needs to land and how it lands, and new pull requests
  open with a receipt template.

## 0.6.2 (2 Oct 2026)

- **Flash Next on Macs at 64k-128k.** On an M3 Ultra, one stream runs 1.2-3.4% faster at 64k and 3.9-5.5% at 128k,
  with the same tokens: a window's n-gram ids are hashed on the GPU, and the chain's first step is built while the
  GPU verifies.
- **27B with several streams on CUDA.** The GDN tree kernel takes 8-35% less time with the same bits. On an RTX PRO
  6000 at its 250 W limit, 4 and 8 streams of the NVFP4 27B decode 1.1-4.2% faster.
- **Fixes:** the config check accepts the FP8 n-gram table in NVIDIA's MIXED_PRECISION Flash Next export; GLM-5.3
  on CUDA counts its drafts in `/health`, `/metrics` and replies, and names a mixed-bit EXL3 checkpoint when it
  refuses one; a client that leaves is noticed past file descriptor 1023; the CUDA server prints a line a request, as
  the Mac server does; a failed snapshot write no longer leaves its partial file; Gemma 4's QKV kernel reserves its
  1024 threads for M1, M2 and macOS VMs, and a VM's GPU is no longer taken for an M5.

## 0.6.1 (1 Oct 2026)

- **NVFP4 checkpoints in their own math.** `nvidia/Qwen3.8-27B-NVFP4` runs the 4-bit activations its checkpoint
  names, as vLLM does; `--precision full` runs 16-bit activations against the same weights. On an RTX PRO 6000 at its
  250 W limit, one stream decodes 1.4-2.0x vLLM and prompts fill at 0.95-0.97x its speed.
- **Waiting prompts fill together on CUDA.** With `--parallel`, prompts that arrive together now share one prefill
  forward instead of filling one a round: on an RTX PRO 6000 at its 250 W limit, 8 streams of the 27B run 1.14-1.36x
  faster and the slowest first token comes in 0.05-0.10 s instead of 0.4-0.8 s (1.6 s to 0.15 s on a DGX Spark), with
  the same replies.
- **More 27B tokens with several streams on CUDA.** Streams plan on their measured round cost, and wider lane blocks
  on RTX PRO and RTX 50 cards add 4-8% at 8 streams, with the same tokens.
- **Flash Next on Macs at long context.** One stream runs up to 9.6% faster on code at 64k and 10.2% on chat at 128k
  on an M3 Ultra, with the same tokens.
- **`/v1/decisions`** scores a choice, a score or a yes/no from the next-token logits, on the shared prompt lanes.
- **Flash Next on CUDA:** image input, forks that resume from their shared prefix, shared system prompts copied
  instead of filled again, and short prompts admitted while a long one fills.
- **RTX cards without Docker:** pip alone installs and builds the CUDA kernels. Native Windows is in as an
  experimental host layer, not yet run on Windows hardware.
- **Fixes:** a refused request no longer breaks the next one on its connection; Gemma 4 thought blocks stay out of
  replies with thinking off; an unnamed reasoning effort goes to the nearest named level; mlx-lm 0.32 support.

## 0.6.0 (30 Sep 2026)

- **RTX 40 cards.** CUDA now runs on compute capability 8.9 (Ada). On one RTX 4090 the 27B serves with DFlash2 in a
  40,182-token window, exact: drafted replies equal serial ones, and a resume or resend gives a fresh run's reply.
  Prompts fill at 2.4-2.6k tok/s from 2k to 32k tokens, and replies decode at 64-86 tok/s. On one GPU the 27B's kept
  prompt states give way, oldest first, when a live reply needs the room, so admission counts one live window.
- **Prompts fill inside the decode rounds.** With `--parallel` on CUDA, Flash Next prefills a queued prompt in the
  same forward as the live replies instead of stopping them: on one DGX Spark, first tokens came 2.8-3.1x sooner than
  on 0.5.0. On Macs several prompts fill side by side, the fewest tokens left first: on an M3 Ultra, short requests
  queued behind a long prompt got their first token in a median 9.9 s instead of 113 s (the slowest 11.7 s, not 130).
- **Conversations resume on more engines.** An identical resend or the next thinking turn now resumes from the kept
  prompt state on Flash Next, Qwen3.6, Nemotron and GLM-5.3 on CUDA, as the 27B did, with a fresh run's reply: an
  18.7k-token Flash Next resend went from 8.3 s to 0.08 s. On Macs the prompt cache keeps each conversation's newest
  checkpoint and grows into memory the model leaves idle.
- **CUDA prompts run at bf16 by default.** Against an fp32 reference the 27B's prompt rows are 20x closer than with
  FP8 (KL 0.0031 against 0.0624). `--prefill-fp8` keeps 0.5.0's faster FP8 prompts for those who want them.
- **Tool calls for agents.** The CUDA server streams tool-call arguments as the model writes them (the longest
  silence in a long call fell from about 30 s to half a second), Python-spelled values like `False` and `None`
  decode to their schema types, Gemma 4's bare tool calls parse (#121), and a prompt past the context window gets
  OpenAI's `context_length_exceeded`, so clients compact instead of retrying.
- **More checkpoints.** GLM-5.3 on Macs reads 8-bit and Q8_0 GGUF checkpoints and takes images, and has an opt-in
  float32 activation mode (bf16 stays the default). On Macs, Flash Next loads oMLX's oQ checkpoints with scaled
  n-gram tables; on CUDA it reads consolidated EXL3 tables and block-scaled FP8 linears.
- **Faster.** Flash Next NVFP4 decodes 4.9-7.1% faster and fills prompts 15-16% faster at 2k-16k, bit-identical. On an
  M5 Ultra the 27B with DFlash2 on an oQ4e checkpoint went from 33 to 131-160 tok/s. Before M5, a lone stream's copy
  windows widen to 128 rows (an M3 Ultra edit ran 190 -> 233 tok/s), and Flash Next's concurrent rounds use the matrix
  units. GLM-5.3's DFlash2 reads only its sliding window: 8% faster at 52k, and 3.8 GiB lighter a rank on two Sparks.
- **Operations.** Prometheus `/metrics` on both servers, `PLI_MEMORY_RESERVE_GIB` for the CUDA startup
  reserve, `--checkpoint-slots` for the 27B's concurrent decoder on CUDA, and an idle GLM rank no longer spins.
- **Apache-2.0.** the upstream engine is licensed under the Apache License 2.0 from this release, which adds an explicit patent
  grant from contributors. Releases up to 0.5.0 stay MIT, and code written before 0.6.0 keeps its MIT notice in
  `LICENSES/MIT.txt`.
- **Community pull requests.**
  - Resumed resends and thinking turns on Flash Next (#124). Thanks to @benthecarman, and to @Arminova for the
    GB10 measurements and the third-resend test.
  - Streamed tool-call arguments on CUDA (#114), `--alias` on CUDA (#111) and Python-spelled tool parameters
    (#135). Thanks to @olexale, @philip-pentatonic and @outcastofmusic.
  - GLM-5.3 on Macs: image input (#101), 8-bit and Q8_0 GGUF checkpoints (#119), float32 activations (#118) and
    the backbone wiring notes (#120). Thanks to @mgoldwasser and @feni6.
  - GLM-5.3 on two Sparks: lighter prompt buffers, the EXL3 estimate, the MTP setting, the idle rank and DFlash2's
    ring (#128, #129, #131, #132, #134), visible-pool selection (#140), and the CUDA startup reserve setting (#133).
    Thanks to @MiaAI-Lab and @mikolaj92.
  - Flash Next: scaled n-gram tables (#148, reported in #142) and the M5 draft head fix (#147), consolidated EXL3
    tables (#145), block-scaled FP8 (#126) and the NVFP4 expert speedups (#102, #105). Thanks to @gilby,
    @cwschroeder, @shantanugoel, @jschmied and @tournierjc.
  - On M5 Macs the 27B fuses the projections of 4-bit group-32 checkpoints such as oQ4e too (#164): four streams went
    from 315-320 to 332-334 tok/s on an M5 Ultra, with the same bits. Thanks to @gilby.
  - `--checkpoint-slots` (#125), and the DFlash2 drafter's admitted size (#112, from @jkuepker's ROCm work). Thanks
    to @nood-co1 and @jkuepker.

## 0.5.0 (29 Sep 2026)

- **OpenAI's Responses API on both servers.** `/v1/responses` runs as a chat completion: every response has its chat
  completion's token SHA and prompt tokens, and a tool round trip gives the same reply through `previous_response_id`,
  the turn resent whole, or chat. A second turn resumes from the cache.
- **Long context on Sparks, the same bits as 0.3.6.3.** The 27B's attention reads each key chunk once for a round's
  rows, with 16-byte loads, and prompt attention runs in its own CUDA kernel. On one Spark (MLX 4-bit + DFlash2):
  decode at 128k 18.4 -> 38.9 tok/s, at 96k 23.6 -> 45.9; cold prefill at 128k 860 -> 1,173 tok/s and at 255k
  545 -> 809. On the same NVFP4 weights, prefill runs 1.16-1.27x vLLM at every depth from 32k to 255k.
- **The CUDA server reads requests as the Mac server does.** `reasoning_effort` and `thinking_budget`, usage with the
  cached prompt tokens in every reply (streamed ones too), typed tool arguments, `min_p` on both backends,
  `ignore_eos` on Flash Next and Nemotron, and `top_k` 0 drawing the whole nucleus on two GPUs as on one. Thinking
  uses the template's own default effort on both servers.
- **`priority: background` on CUDA.** A background request yields to foreground ones and replays from its prompt,
  so its reply still equals its solo run. Under `--parallel`, the 27B and Qwen3.6 prefill a background prompt 1,024
  rows a step (measured waits in docs/api.md).
- **Community pull requests.**
  - Faster CUDA startup and model loading (#82). Thanks to @pmeenan.
  - Qwen3.6-35B-A3B serves `--parallel N` on CUDA, each reply equal to its solo run (#84), and `response_format`
    JSON schemas on the 27B, exact under drafts (#80). Thanks to @philip-pentatonic.
  - `/health` publishes live token totals (#79). Thanks to @MiaAI-Lab.
  - The 27B's concurrent drafter keeps no stale context after a prefill step (#92). Thanks to @nood-co1.
  - Flash Next lists its sparse-attention blocks past 131,072 keys in tiles, the same lists (#93). Thanks to
    @MovieMaker93.

## 0.4.0 (29 Sep 2026)

- **oQ formats and MLX 8-bit at 4-bit speed on M1-M4.** 5-, 6- and 8-bit linears now run on the matrix units with the
  same exactness. Qwen3.8-27B at oQ4e has half the KL against bf16 of MLX's 4-bit for 6% more bytes. On an M3 Ultra
  it now verifies 8-row windows in 31.9 ms instead of 40.8, within 1-5% of the 4-bit at every width. Served with
  DFlash2 drafts, sampled code runs 14% faster, chat 5-7%, and greedy code is level. The 5- and 6-bit layers use the
  matrix chain's arithmetic now, so replies can differ from 0.3.x's by a token here and there, and still equal their
  own `"draft": false` replies.
- **More streams on Macs.** A stream holds memory for its next 2,048 tokens, not its whole reply. A shared round's
  working memory is charged to the streams that share it. On a 64 GB Mac the 27B serves 16 streams at 32k contexts,
  where 0.3.x served 4-9. When memory runs short, kept prompts go first, then the newest streams wait, then the
  newest ends with an error that names `--parallel`.
- **Prompts inside the promised window are admitted and kept (#95).**
  - A finished request's rollback rows are released before the next prompt is sized.
  - The startup line counts the probe round once: "0 streams of 8,192 tokens fit" became 13 with the reporter's
    flags.
  - The same flags give the same window on every start.

  Thanks to @benwilson.
- **Bonsai on Macs short of memory for the full widening** now widens as many layers as fit (60 of 64 at 25.2 GiB).
  Code runs 55 -> 78 tok/s on an M3 Ultra at the #94 reporter's budget. Thanks to @MESevenJourney.
- **Flash Next on M1-M4** runs 2-7% faster, drafted and serial, on an M3 Ultra.
  - The attention gate runs in the merge kernel, the PLE layer and router are fused, and chained drafts queue as
    they're built.
  - From two rows, the 4-bit dots skip the int-to-float convert (on M3 and M4 through half-precision nibbles), so
    windows of 3-16 rows cost 3-4% less with the same bits.
- **Flash Next's 2-8-bit and mixed checkpoints on Macs.** oQ4, oQ4e and oQ5e, and MLX 6- and 8-bit checkpoints,
  load and serve, each module in its checkpoint's own format. Before, a mixed checkpoint with a 4-bit base passed
  `pli info` and then failed to load. 4-bit weights in groups of 32 keep their kernels. Other widths run new
  kernels whose rows keep their bits at any row count, so drafted replies still equal `"draft": false`.
- **GLM-5.3 oQ4 loads as downloaded.** Its config lists 46 `mlp_layer_types` for 45 layers (the MTP layer too), and
  transformers refused it, so the tokenizer didn't load. the upstream engine now reads it as is.
- **A live line under `pli serve` on Macs.** In a terminal, one line under the log shows open connections and
  decode and prefill tok/s, redrawn in place. Log files see nothing new, and `PLI_NO_LIVE=1` turns it off.
- **MLX 0.32.3 (#88).**
  - the upstream engine runs on MLX 0.32.2 and 0.32.3, and a fresh install gets 0.32.3. Output is the same bit for bit on
    both.
  - SSD expert streaming builds its extension with the nanobind each MLX was built with (the `ssd` extra brings it).
  - A prompt kernel that doesn't build prints a warning naming the MLX version and the fix, and
    `TF_REQUIRE_KERNELS=1` stops at startup instead.
- **DeepSeek-V4-Flash draft heads on Hugging Face.** `Vontra/DeepSeek-V4-Flash-DSpark-MLX` (the default once pulled)
  and `Vontra/DeepSeek-V4-Flash-MTP-MLX`, converted from DeepSeek's MIT releases. A head is a folder holding
  `model.safetensors` and a `config.json` that names it.
- **Fixes.**
  - Object and array tool arguments that the model leaves one closing bracket short are closed, and kept if they
    then match the schema (#87).
  - Qwen3.5 and Qwen3.6 chat templates get the same resume points as Qwen3.8, so a second turn reuses the first
    (#83). Thanks to @philip-pentatonic.
  - A prompt or image that can't fit even alone no longer evicts kept prompts first.
- **Correction to 0.3.6.3's notes.** Nemotron's chat decode on the M3 Ultra wasn't 2% slower. It spreads about
  ±2.5% between server starts, even at a fixed draft depth.

## 0.3.7 (29 Sep 2026)

- **Nemotron on Macs serves concurrent requests again.** 0.3.6.3 kept one draft slot for all of a server's streams,
  so several Nemotron requests at once could fail with HTTP 500 (5 of 6 in our test on an M3 Ultra). Each stream now
  keeps its own: six requests at once all finish, and each reply equals the same request sent alone.
- **Qwen3.8-27B on M1-M4 serves 9, 17 or 25 streams at once.** A round whose last group of recurrent streams held
  one stream built a kernel Metal refused, and every stream in that round failed. That group now builds like the
  others; rounds of 2-8 streams run the same kernels as before.
- Versions have three parts from here on.

## 0.3.6.3 (29 Sep 2026)

- **Images in, on Macs and Sparks.** `--vision` lets Qwen3.8-27B read up to four images a request, as data URLs or,
  with `--vision-urls`, HTTPS links. Image replies keep drafting and equal `"draft": false` ones (77.6 against 37.3
  tok/s serial on an M3 Ultra), and the first token comes as fast as mlx-vlm's. Thanks to @di37 for HTTPS-only
  fetching, bounded image preparation and redacted request logs (#64).
- **DeepSeek-V4-Flash on a 256 GB Mac.** The new `deepseek_v4` family serves `mlx-community/DeepSeek-V4-Flash-4bit`
  on the lane engine with DSpark or MTP drafts converted from DeepSeek's releases, and replies equal `"draft": false`
  ones. On an M3 Ultra it decodes 1.7-3.1x and reads prompts 1.8-2.0x as fast as mlx-lm PR #1797's server. Thanks to
  @jeffpeng3 (#14).
- **NVFP4 checkpoints on CUDA, as published.** Flash Next's NVFP4 exports (local-inference-lab's and RadixArk's)
  and NVIDIA's Qwen3.8-27B NVFP4 load through `pli serve` and stay exact: drafted replies equal `"draft": false`
  ones, resumed prompts equal fresh ones, and 84 of 84 concurrent streams equal their solo runs. The experts read
  their routing on the GPU, so CUDA graphs replay any routing. On one Spark, Flash Next NVFP4 decodes 1.13-1.52x vLLM
  on the same checkpoint. Two ranks, `--ple-on-ssd` and images on NVFP4 checkpoints stop at startup with a message
  until they're qualified. Thanks to @tournierjc for the reader (#67).
- **Ternary Bonsai 2 27B** (prism-ml's 2-bit pack) serves on the lane engine with Qwen3.8-27B's DFlash2 drafts,
  exact. Against mlx_lm running the pack's own runtime on an M5 Max: decode 3.7-5.8x on code and 1.7-2.2x on chat,
  prompts 1.4-1.7x. Thanks to @gprot42 (#18).
- **CUDA server work from @nood-co1:** stop strings on every CUDA engine and `ignore_eos` on the 27B (#63);
  malformed requests get a 400, and failed ones a 500 or a stream error event (#61); a silent start explains itself
  with extension-build progress and stale-lock notes, and `kill -USR1 <pid>` prints every thread's stack, at start or
  while serving (#62); the 27B keeps its prompt cache entry one token before the prompt's end, so the next chat turn
  resumes from it (#65).
- **Replies keep decoding while long prompts prefill on Macs.** A prompt now fills one planned chunk at a time and
  running replies take rounds between its chunks, for `--decode-share` of each chunk's time (default 0.25, about a
  fifth of the time; 0 prefills whole prompts first, as before); every reply still equals its solo run. On an M3
  Ultra, a reply's longest pause while three 17K-token prompts arrive fell from 164 s to 7 s, and a request alone is
  unchanged. Thanks to @benwilson (#72).
- **Long conversations stay warm on Macs.** A checkpoint that can't fit no longer evicts the others first, a resumed
  turn no longer holds the stored prefix it copied, and the 27B's DFlash2 prompt taps take 64 KB a token instead of
  114. On a 64 GB budget (emulated on an M3 Ultra), one conversation grew to 143K tokens and each turn resumed in
  38-46 s, where 0.3.6.2 prefilled every turn past about 100K from the start. Startup names the longest request
  whose prompt is kept. Thanks to @sanjaibalajee (#74), and to @benwilson for the report and his
  64 GB measurements, now in the README labelled 0.3.5.1 (#71, #70).
- **Qwen3.6 on CUDA keeps serving past 8,192 rows** with expandable allocator segments: its graphs now capture into a
  new pool after the buffers grow, where every later request failed. Thanks to @philip-pentatonic (#78).
- **Typed tool arguments on CUDA:** a Qwen tool call's array, object, number and boolean parameters arrive as JSON
  values, as on the Mac. Thanks to @MiaAI-Lab (#75).
- **Flash Next reads a prompt chunk's n-gram rows on 16 threads,** same bytes, so prompt times vary less when the
  tables are not all in the page cache. Thanks to @MovieMaker93 (#73).
- **On M1-M4, the MoE prompt matmuls give each GPU tile one expert's rows,** the scheduling idea of MLX's gather_mm
  change (ml-explore/mlx#4567), written for 4-bit gathers. Same bits. On an M3 Ultra, Flash Next's prompts run 2-4%
  faster (1.02-1.20x oMLX's) and GLM-5.3's 3.4-3.8% faster (1.08-1.11x mlx-vlm's at 8k-32k).
- **Flash Next prompts on M1-M4:** the block scores run as one batched matmul, the GQA kernel scores two query heads
  a simdgroup and the top-512 selection finds its cuts with a simdgroup scan. Same bits, about 1% faster at 16k-64k;
  on an M3 Ultra it is level with oMLX at 32k and 64k.
- **MLX stays at 0.32.2 for now.** MLX 0.32.3 changed a kernel our prompt kernels build on, so fresh installs fell
  back to slower prompts with one log line; the next release follows the new kernel. Thanks to @ecohash-co (#88).

## 0.3.6.2 (28 Sep 2026)

- **EXL3 replies stop at the end of the turn.** Flash Next and 27B EXL3 packs list `<|im_end|>` only in
  `generation_config.json`, so replies ran past their turn and leaked tool calls and think tags. The CUDA engine now
  reads that file too. Thanks to @vcruz305 (#69).
- **pip installs serve 27B EXL3 packs.** The package was missing the 27B's CUDA sources; a test now checks that every
  CUDA source ships. Thanks to @taussoe (#66).
- **A quantized KV cache for Flash Next on CUDA.** `--kv-dtype int8` or `int4` holds about 1.7x or 2.6x the default
  window in the same memory, and drafted replies still equal serial ones. `--mtp-confidence` sets where MTP chains
  stop. Thanks to @vcruz305 (#47).
- **Flash Next on CUDA reaches the first token sooner.** The head runs on a prompt's final chunk only, and the prompt
  kernels load at startup, so the first 2k prompt takes 1.26 s instead of 1.79 s. Thanks to @MovieMaker93 (#40).
- **GLM on two Sparks holds 256k tokens** with a latent attention cache; its next-token loss is within 0.001 nats of
  the per-head cache. Thanks to @taussoe (#54).
- **Mixed-bit Qwen checkpoints** (4-bit with some 5- and 6-bit layers, such as oQ4) load on every lane backend,
  exact, with new row kernels for 2- to 8-bit weights. On an M3 Ultra, oQ4 27B decodes 114-120 tok/s on code and
  59-61 on chat, against mlx_lm's 34-36.
- **Concurrent 27B on CUDA:** `--parallel 16` serves 161.7 tok/s on one Spark in 25.4 GiB, each reply equal to its
  solo run (#38). **Qwen3.6-35B-A3B on CUDA,** exact: decode 1.36-1.49x vLLM with MTP, prompts 1.21-1.37x (#45).
- **Gemma 4 drafts (opt-in):** `--drafter z-lab/gemma-4-26B-A4B-it-DFlash` decodes 1.3-2.1x mlx_lm on an M3 Ultra,
  exact.
- **Tool calls:** `tool_choice: "required"` and a named tool are enforced on both servers (#52), and a complete tool
  call inside an unclosed think block comes back as a tool call (#60).
- **Conversations come back warm on Macs.** `--spill-gib N` writes a conversation pushed out of the prompt cache
  to disk, up to N GiB, and reads it back when the conversation returns. On a 48 GB budget a 35k-token
  conversation came back in 0.27 s on an M5 Max instead of 75 s, with the same reply. Off by default;
  `--checkpoint-slots` sets how many conversations stay in memory. Thanks to @gilby (#68, #55).
- **Memory:** `PLI_MEMORY_LIMIT_GB` raises the budget above the default share, and Flash Next's memory check
  counts its host-mapped n-gram tables, so it starts on a 128 GB Mac. Thanks to @Chedrian07 (#49, #50).
- **CUDA server fixes from @nood-co1:** an abandoned request stops within a round (#57), keys and values stay within
  the admitted window (#58), and a failed admission no longer stops the scheduler (#59).
- **M1-M4:** a prompt split into parts attends exactly as it does in one piece at every length; two 8,192-key cases
  rounded differently in 0.3.6.

## 0.3.6.1 (28 Sep 2026)

- **CUDA builds inside NVIDIA's containers again.** Their `TORCH_CUDA_ARCH_LIST` names every architecture back to
  sm_80, so the kernels' thread-block clusters and FP8 MMA failed to compile for GPUs that lack them. Every extension
  now builds for the GPU that is present, and a GPU older than compute capability 9.0 gets a clear message. Thanks to
  @ss-cong for the report and the exact errors (#56).

## 0.3.6 (28 Sep 2026)

- **GLM-5.3-Flash on Macs** with 256 GB, drafted replies equal to serial ones. Prompts process at or above mlx-vlm
  from 2k to 32k tokens on an M3 Ultra, and tool calls parse in both servers. Thanks to @chadhurley25075-png (#9,
  #39) and @jeidbugs404 (#35).
- **Gemma 4 26B-A4B on the lanes,** exact at every width, with prompts at or above mlx_lm from 2k to 64k tokens on
  an M3 Ultra. Thanks to @cshintov (#10).
- **Bigger models on smaller Macs.** `--ple-on-ssd` reads Flash Next's n-gram tables from disk, so a 128 GB Mac holds
  it (#16). `--ssd-experts GIB` streams routed experts from the checkpoint into a GPU pool of that size, so Flash Next
  fits a 64 GB Mac and GLM a 128 GB one. Replies are the resident model's tokens; decode runs at 0.31-0.39x resident
  speed for Flash Next and 0.13-0.17x for GLM (measured on an M3 Ultra; `pip install "pli[ssd]"` first) (#17).
- **EXL3 checkpoints on CUDA (experimental):** Qwen3.8-27B and Flash Next packs from turboderp, exact on the lanes.
  Decode runs 1.6-3.6x vLLM with MTP; prompt processing is about half the MLX checkpoints' speed for now, and the
  fix is next. Thanks to @vcruz305 (#42).
- **Faster prompts.** Flash Next sizes its prompt chunks to the memory it has, Nemotron takes up to 8,192 tokens a
  chunk on M5 GPUs, and the weights stay wired while a server runs.
- **Fixes:** GLM on two Sparks answered "!" past about 2,000 prompt tokens, and EXL3 GLM prompts past 128 tokens
  failed (#53). A reply that isn't a tool call comes back as content, not an HTTP 500 (#51). The server hands MLX's
  freed buffers back when it goes idle (@kingjamez, #44).
- **MLX 0.32.2 or newer** is required on Macs.
- **What's new after an update:** `pli update` prints these notes when it finishes.
- **Known:** replies to prompts longer than one prompt chunk can differ between machines with different memory,
  because the chunk size follows the memory budget. Within one server, drafted replies always equal serial ones and
  resumed prompts equal fresh ones.

## 0.3.5.1 (28 Sep 2026)

- Qwen3.8-27B loads on M1 and M2 Macs again. Kernels there fit Metal's per-kernel thread limit, with the same sums in
  the same order, so drafted output still equals serial output.
- M3, M4 and M5 run 0.3.5's machine code unchanged.
- Thanks to @hichaiuse, @simonmd, @gcarusso, @tonydehnke, @Cyb3r-Monk and @tinyapps for the reports and the repro.

## 0.3.5 (27 Sep 2026)

- **Concurrent requests share each verification round.** `--parallel auto` is on by default, and every stream's reply
  equals the same request served alone, on Metal and on CUDA.
- **Follow-up turns resume at the start of their newest messages,** with output identical to a fresh prompt. A 12-turn
  agent session with the 27B spent 14.9 s on first tokens instead of 31.9 s.
- **Memory that fits.** The whole process stays inside 70% of RAM, an omitted `--context` defaults to the window the
  machine can hold, and a prompt past it gets a clear 400.
- **Flash Next prefill** with sparse prompt attention, 1.1-1.4x faster than 0.3.4.1 on an M3 Ultra (@quigles1977, #29).
- **2- to 8-bit weights** on the lanes, so mixed-precision 27B checkpoints decode fully (@jasontitus, #34).
- **CUDA:** FP8 prefill and shared expert kernels, concurrent streams for the 27B and Flash Next, and admission from
  available memory before loading.
- **API:** raw `/v1/completions` prompts, `ignore_eos` and `stop`, request `reasoning_effort` and typed tool arguments
  (@chris247474, #28), `developer` messages, `parallel_tool_calls: false`, and cancellation when a client disconnects.

## 0.3.4.1 (27 Sep 2026)

- Prompt processing is back to MLX's speed on every model. Prompts prefill through MLX's own forward on a fixed
  2,048-token grid, so a resumed conversation still equals a fresh one byte for byte.
- Flash Next's peak memory stays within 20 GB of its weights up to a 196k-token prompt.

## 0.3.4 (26 Sep 2026, pre-release)

- Every model runs on the lane engine, and the serial engine is gone. Nemotron drafts on M1 to M4 with row-exact
  kernels.
- Qwen3.8-27B on M1 to M4 decodes at 1.9 to 4x serial, through a new 4-bit matmul on the simdgroup matrix units.
- CUDA: every default path verifies at least two rows a round.

## 0.3.3 (26 Sep 2026)

- Qwen3.8-27B verifies drafted tokens together on every M1 to M5 GPU, with output byte-identical to serial decoding.
- Streamed `/v1/completions` send plain text.

## 0.3.2 (26 Sep 2026)

- `pli update` installs the newest release.
- GLM-5.3-Flash reads Brandon M. Music's EXL3/TR3 weights (re-hosted by Mia-AiLab) on two DGX Sparks (experimental).

## 0.3.1 (26 Sep 2026)

- `pli info` shows how a checkpoint stores its weights and which backends read them. `serve` and `pull` refuse
  checkpoints no engine reads yet, before anything downloads.

## 0.3.0 (26 Sep 2026)

- NVIDIA GPUs: `pli serve` picks CUDA on Linux and runs on one GPU or two (one rank per DGX Spark).
- A new family, GLM-5.3-Flash, on two Sparks.

## 0.2.0 (25 Sep 2026)

- A rewrite: `pli serve`, `pull`, `models` and `info` for Nemotron 3.5 Lightning, Qwen3.8-27B and Qwen3.8
  Flash Next on Apple Silicon, with drafts that never change the output.
