# PLI Settings

This document lists all PLI settings and describes their organization into families (decision of 11/15/2026).
The inventory (section 3) is produced by `tools/pli-reglages-inventaire`: it reruns on every code change
and loads no model.

## 1. Comment lire l'inventaire

A setting comes from one of three sources:

- an **option** of `pli serve` (`--context`, `--parallel`...), read in `src/pli/cli_args.py`;
- an environment **variable** `PLI_*` (and the two `MLX_*` read by MLX), read in `src/`;
- a **JSON key** from generation files (`PLI_GEN_CONFIG` and the files it names).

Colonnes :

- **Key**: the stable name `family.setting` (see the design, section 2).
- **Option**: the existing option kept, then the `--family.setting` form.
- **Variable**: the name read by the code, then the name derived from the key (`PLI_FAMILY_SETTING`) when it differs, then in
  parentheses the old names still accepted (table in `src/pli/additions/env_names.py`).
- **Type**: deduced from what the code does with the value (`int()`, `float()`, comparison to `"1"`...). flag: 0 or 1.
- **Default**: the code value when nothing is set; "computed" when the code computes it.
- **Read at**: `file:line` under `src/` (the first two locations, then the count of others).
- **Production**: value in the machine's production files (common = `pli.env`, 27b = `pli-27b.env`, 35b =
  `pli-35b.env`, options in `config.yaml`). Paths, hosts, and keys are not copied.
- **m1-ultra profile**: value set by `src/pli/additions/profiles/m1-ultra/*.env`.
- **Aide** : reprise de `docs/switches.md` (statut entre crochets) ou de l'aide de l'option.

Rerun: `tools/pli-reglages-inventaire` (with the PLI venv Python). `--verifier` says if
`src/pli/config/table.json` (the table that `pli config` will read) is up to date; `--sans-prod` ignores production.

## 2. Design (written before the code)

### 2.1 But

A setting has a single readable name, `family.setting`, and is set the same way everywhere: in a `pli.toml` file
organized by families, as an option, or as a variable. Commands in the style of `occ` (Nextcloud) list it, read it,
write it, verify it, and explain where its value comes from. Nothing changes for those who do not use it: same
`PLI_*` variables, same options, same `.env` files.

### 2.2 The `pli.toml` file

One section per family, one line per setting. `#` comments are allowed.

```toml
[cache]
context = 229376
spill_gib = 120.0
checkpoint_bits = 4

[brouillons]
hybrid = true
mtp_head = "/chemin/vers/mtp-4bit.safetensors"
mtp_head_drafts = 7

[ane]
ffn = true
steps = "256:14,512:16,1536:18"

[gen]
actif = true
config = "/chemin/vers/pli-gen.json"
```

Types: `flag` is written `true`/`false` (becomes `1`/`0` in the environment), `integer`, `float`, `text`, `list`
(for `--alias`, `--api-key`). A value that a type does not render identically (for example `"015"`) remains written
as text in quotes: the string passed to the code is always exactly the one from before.

The file is only read if it is named: `pli serve --config FILE` or `PLI_CONFIG=FILE`. No default location
is read silently (an accidental `pli config:set` must not change production on the next
startup).

### 2.3 Noms

- **Key**: `family.setting`. The family is one of the 17 in the inventory. The setting is the current English name without
  `PLI_` and without the prefix that repeats the family (`ane_`, `attention_`, `prefill_`, `tree_`/`trees_`, `draft_`,
  `gen_`). Exemples : `PLI_ANE_FFN` donne `ane.ffn`, `PLI_TREE_DELTANET` donne `arbres.deltanet`,
  `PLI_CHECKPOINT_BITS` gives `cache.checkpoint_bits`, `--spill-gib` gives `cache.spill_gib`. Exceptions are
  written manually in the script (`CLES_FORCEES`): `PLI_MTP_DRAFTS` becomes `brouillons.mtp_head_drafts` because
  `--mtp-drafts` (`brouillons.mtp_drafts`) is a different setting. Keys are fixed in
  `src/pli/config/table.json`; a test verifies that the table follows the code.
- **Option**: the existing option remains (`--context`); `--family.setting VALUE` (or `=VALUE`) is accepted for
  all settings, including the 230 variables. A flag alone (`--ane.ffn`) is true.
- **Variable**: the current English name remains the one read by the code (no read location changes). The name derived
  from the key, `PLI_FAMILY_SETTING` (for example `PLI_TREES_DELTANET`), is accepted in addition when it differs. It
  is not created if it collides with another variable or with the old name of another (the script checks this). For an
  option, the variable derived from the key (`PLI_CACHE_CONTEXT`) provides its default value.
- **Old names**: those from `env_names.py` remain accepted in the environment and in profiles (a
  `pli.toml` uses only keys). At `pli serve` startup, a single warning line lists the old names
  set, with the name and key to use. Today no option has an old name.

### 2.4 Priority order

option > variable > `pli.toml` > machine profile > code default.

Implementation, in `cli.main`, before the profile and before any kernel import (at the same time as the profile
today, so with the same effect as a variable set in the shell):

1. `pli/__init__.py` (unchanged): an old name set gives its value to the new name.
2. The `--family.setting` from the command line are removed from argv: for a variable, `os.environ[VAR] = value`
   (the option wins); for an option, they are rewritten as the existing option.
3. The names derived from keys (`PLI_FAMILY_SETTING`) set the variable read by the code if it is not already set,
   then are removed from the environment.
4. `pli.toml`: `os.environ.setdefault(VAR, value)` for variables; for options, the value becomes the
   parser default (a command-line option wins; a `PLI_CACHE_CONTEXT` variable wins over the file).
5. The profile (unchanged): `setdefault`, so after everything else.

`PLI_CONFIG`, the names derived from keys and option variables are removed from the environment once read: they
do not enter the fingerprint of the checkpoint key settings (`code_key.settings_fingerprint` reads
all `PLI_*`), and child processes only see the usual names.

### 2.5 Commandes

| Command | Role |
| --- | --- |
| `pli config:list [family] [--deployments]` | the settings of a family (or all) with their value and source |
| `pli config:get key` | the value only (for a script) |
| `pli config:set key value` | writes the value to `pli.toml` (checked first); `config:set key --remove` removes the line |
| `pli config:check` | validates types and values of the file and environment; reports unknown and legacy names |
| `pli config:explain key` | help, type, default, read location, accepted names, value and where it comes from |
| `pli config:import-env A.env [B.env]` | translates `.env` files (read in order, last one wins) to `pli.toml` |

Target file: `--file F`, otherwise `PLI_CONFIG`, otherwise `./pli.toml`. The commands load no model and
do not import MLX. The machine profile counts in `list`, `get` and `explain` if named (`--profile NAME`
`--famille-modele qwen3_5`).

### 2.6 Assumptions

- H1. The code reads its variables at module import or later. `import pli.cli` imports neither MLX nor kernel
  (verified on 11/15/2026): setting the environment in `cli.main` is equivalent to setting it in the shell, including for
  `MLX_MAX_MB_PER_BUFFER` and `MLX_MAX_OPS_PER_BUFFER`, read by MLX at its import in `cmd_serve` (test
  `test_mlx_n_est_pas_importe_avant_la_preparation`).
- H2. The checkpoint key depends only on the final environment and hashed files. The new code is
  in `src/pli/config/`, `cli.py` and `cli_args.py`, outside `src/pli/additions` and the engine files
  hashed: `|code=` does not change (verified by test), and the same environment gives the same fingerprint.
- H3. The types inferred by the script are correct for all production and profile values (verified). A
  wrong type elsewhere does not block the service: only `config:check` complains, and `set` says so.
- H4. The JSON generation files remain what they are in this batch: `pli.toml` names them (`gen.config`), and
  the inventory lists their keys.

### 2.7 Alternatives and trade-offs

- **A (chosen): a translation layer.** The key is translated to the name read by the code. No read location changes,
  nor does the checkpoint key. Trade-off: two variable names live side by side (the current English one
  and `PLI_FAMILY_SETTING`), and the short name of a key is not always the variable name.
- **B: rename everywhere to `PLI_FAMILY_SETTING`** (like the English rename of 10/27). A single name. But about
  230 settings and hundreds of read locations affected, hashed files modified (all saved conversations
  lost at deployment), all bench scripts to redo or covered by 230 more legacy names.
- **C: the code reads `reglages.get("cache.checkpoint_bits")`** instead of `os.environ`. Cleanest long-term (types and
  defaults in one place), same cost as B; possible later family by family, above A.

### 2.8 Risks and fallback

- R1. A mistranslated value changes a calculation: variable-by-variable equivalence test on the production configuration
  (the two production `.env` files yield the same environment as the generated `pli.toml`), plus
  `config:check`.
- R2. One extra warning line at startup in production while `pli.env` keeps its old names
  (about 60): no effect on calculation; running `pli config:import-env` makes it disappear.
- R3. A name derived from a key might one day collide with a new variable: the script refuses collisions and
  the `--verifier` test fails if the table is not regenerated.
- R4. Remove `PLI_CONFIG` and the names derived from environment keys: only `cli.main` reads them.

Fallback: as long as production keeps its `.env` and uses neither `--config` nor `PLI_CONFIG`, the new code does
nothing (tested: without file, without `--famille.reglage` and without `PLI_FAMILLE_REGLAGE`, arguments and environment
identical). After a deployment with `pli.toml`, removing `PLI_CONFIG` from the launch is enough to revert to `.env`; otherwise
revert to the previous commit.

### 2.9 To be decided

1. Variable names: A (current English + `PLI_FAMILLE_REGLAGE` accepted) or B (rename for good).
2. Reading `pli.toml`: only if named (retained) or also a default location.
3. Switch production to `pli.toml` (`pli config:import-env`) or keep the `.env`.
4. Merge the generation JSONs into `pli.toml` (`[gen.image]`...) or keep them separate.
5. The dead settings found by the inventory: remove them from `env_names.py` and the docs, or keep them.

### 2.10 Statuses (added on 11/15/2026)

Each setting has a status, calculated by the inventory script and stored in the table:

- **recommends**: safe, documented, and measured or used in production. Only settings deployed by the
  reference production (`tests/fixtures/reglages`, cleaned copy of the 11/15/2026 production) or by the
  `m1-ultra` profile (measured), those classified stable by `docs/switches.md`, and documented options of `pli serve`;
- **experimental**: research, effect not guaranteed (`docs/switches.md` "experimental" or "fine-tuning", variables
  inherited from the upstream engine not documented, fine-tuning options);
- **obsolete**: kept for compatibility (`--backend`, `--no-update-check`, `PLI_NO_UPDATE_CHECK`). Old
  variable names are reported separately by `config:check`.

A production setting whose docs say otherwise is ranked "recommends" but marked "(?)": the list of cases
douteux is in the inventory. The status is visible in `pli config:list` (filter `--statut`), `pli config:explain`,
and `pli config:check` warns when an experimental or obsolete setting is deployed.

### 2.11 `PLI_ATTENTION_PER_ROW` split into two settings (decision of 11/15/2026)

The code reads `PLI_ATTENTION_PER_ROW` in two places (`exact_attention.py:22` and `:26`): "1" disables query grouping,
a number N > 1 is a threshold. Both reads mean the same thing: one call per line as soon as N keys are present,
and N = 1 means from the first key, so always. The separation is done without touching the kernel:

- `attention.per_row` (`PLI_ATTENTION_PER_ROW`) keeps the threshold meaning (production: 15000);
- `attention.per_row_always` (`PLI_ATTENTION_PER_ROW_ALWAYS`, new flag) is translated by the settings layer into
  `PLI_ATTENTION_PER_ROW=1`, then removed from the environment. If set with another value of
  `PLI_ATTENTION_PER_ROW` (variable or command line), it is refused; if coming from `pli.toml`, it yields to the variable.

Why not in the kernel: `families.kernel_source_version` hashes the sources of the kernel package
(`kernels/qwen/dense/v1`) in the checkpoint key. Changing `exact_attention.py` would lose all
conversations guarded for the 27B at deployment. The flag can move into the kernel during a change that already changes
this key (the renaming from the upstream engine to PLI, for example).

## 3. Inventaire

<!-- debut inventaire (generated by tools/pli-reglages-inventaire, do not edit by hand) -->

### Count by family

| Family | Options | Variables | JSON Keys | In production |
| --- | --: | --: | --: | --: |
| modele | 17 | 8 | 0 | 5 |
| brouillons | 4 | 44 | 0 | 15 |
| cache | 7 | 15 | 0 | 11 |
| memoire | 4 | 5 | 0 | 3 |
| parallele | 2 | 7 | 0 | 5 |
| lecture | 1 | 18 | 0 | 8 |
| attention | 0 | 43 | 0 | 15 |
| arbres | 0 | 17 | 0 | 7 |
| ane | 0 | 14 | 0 | 8 |
| gen | 0 | 22 | 21 | 3 |
| gen.voix | 0 | 4 | 0 | 0 |
| gen.image | 0 | 0 | 23 | 0 |
| gen.video | 0 | 2 | 20 | 0 |
| gen.lora | 0 | 0 | 17 | 0 |
| taches | 0 | 28 | 0 | 9 |
| reseau | 11 | 5 | 0 | 4 |
| journal | 0 | 30 | 0 | 5 |
| expert | 1 | 57 | 0 | 7 |
| **total** | **47** | **319** | **81** | **105** |

Production : pli.env, pli-27b.env, pli-35b.env, config.yaml (27b). Paths, hosts and keys are masked.

### modele

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `modele.alias` | recommande | `--alias`, `--modele.alias` | `PLI_MODELE_ALIAS` | liste | `[]` | `pli/cli_args.py:64` | 27b `expert expert-pense rapide code deleg pense difficile` |  | another model id to answer to |
| `modele.backend` | obsolete | `--backend`, `--modele.backend` | `PLI_MODELE_BACKEND` | choix : auto/mlx | `auto` | `pli/cli_args.py:164` |  |  | MLX on Apple Silicon (the only backend PLI has; kept for compatibility) |
| `modele.control_as_text` | recommande | `--modele.control_as_text` | `PLI_CONTROL_AS_TEXT` or `PLI_MODELE_CONTROL_AS_TEXT` (`PLI_CONTROLE_TEXTE`) | drapeau | `1` | `pli/server/text.py:312` |  |  | Control tokens written in the text of a request (messages, tools, tool results) stay ordinary text; 0: the former behaviour. *[switches.md : stable]* |
| `modele.glm_clear_thinking` | experimental | `--modele.glm_clear_thinking` | `PLI_GLM_CLEAR_THINKING` or `PLI_MODELE_GLM_CLEAR_THINKING` (`TF_GLM_CLEAR_THINKING`) | texte | `0` | `pli/families/glm5_next/prompts.py:24` |  |  | GLM: 1 drops the reasoning of earlier turns from the prompt as the newest template does (an agent's tool loop is then read again); 0 keeps it |
| `modele.max_tokens` | recommande | `--max-tokens`, `--modele.max_tokens` | `PLI_MODELE_MAX_TOKENS` | entier | `4096` | `pli/cli_args.py:85` |  |  | reply tokens when a request does not say |
| `modele.min_p` | recommande | `--min-p`, `--modele.min_p` | `PLI_MODELE_MIN_P` | reel |  | `pli/cli_args.py:91` |  |  | keep tokens at least this share of the likeliest one's probability (default: the model's generation config, else 0: off) |
| `modele.name` | recommande | `--name`, `--modele.name` | `PLI_MODELE_NAME` | texte | vide | `pli/cli_args.py:63` | 27b `qwen3.8-27b` |  | model id clients ask for (default: the model's name) |
| `modele.presence_penalty` | recommande | `--presence-penalty`, `--modele.presence_penalty` | `PLI_MODELE_PRESENCE_PENALTY` | reel |  | `pli/cli_args.py:94` |  |  | subtract this from the logit of every token the reply already holds (default: the model's generation config, else 0: off) |
| `modele.profile` | recommande | `--profile`, `--modele.profile` | `PLI_MODELE_PROFILE` | texte |  | `pli/cli_args.py:158` |  |  | machine profile of PLI_* settings (e.g. m1-ultra; also PLI_PROFILE); variables already in the environment win |
| `modele.profile_env` | recommande | `--modele.profile_env` | `PLI_PROFILE` or `PLI_MODELE_PROFILE_ENV` (`PLI_PROFIL`) | texte | vide | `pli/cli.py:128` |  |  | Machine profile to load, as --profile (for example m1-ultra). *[switches.md : autre]* |
| `modele.profiles_file` | experimental | `--modele.profiles_file` | `PLI_PROFILES_FILE` or `PLI_MODELE_PROFILES_FILE` | chemin |  | `pli/gen/context_profiles.py:77` |  |  | The JSON file of PLI-auto's context profiles (groups of tools each profile drops, skill categories it keeps, the router's threshold and examples); the web page edits it. Default: ~/.config/pli/context-profiles.json; absent, the built-in profiles. |
| `modele.reasoning_effort` | recommande | `--reasoning-effort`, `--modele.reasoning_effort` | `PLI_MODELE_REASONING_EFFORT` | choix : low/medium/high/xhigh |  | `pli/cli_args.py:102` |  |  | default effort when a request omits one. An unnamed level maps to the nearest level the template names, and a tie takes the higher one. This flag uses that rule. xhigh stays xhigh, so GLM-5.3 renders it as Max |
| `modele.repetition_penalty` | recommande | `--repetition-penalty`, `--modele.repetition_penalty` | `PLI_MODELE_REPETITION_PENALTY` | reel |  | `pli/cli_args.py:97` |  |  | divide (multiply when negative) the logit of every token of the prompt or the reply (default: the model's generation config, else 1: off) |
| `modele.require_kernels` | experimental | `--modele.require_kernels` | `PLI_REQUIRE_KERNELS` or `PLI_MODELE_REQUIRE_KERNELS` (`TF_REQUIRE_KERNELS`) | drapeau |  | `pli/kernels/qwen/flash_next/v1/prefill_mm.py:282` |  |  | 1: stop at start when PLI's prompt kernels cannot run on this MLX version, instead of warning and using MLX's slower kernels |
| `modele.seed_salt` | experimental | `--modele.seed_salt` | `PLI_SEED_SALT` or `PLI_MODELE_SEED_SALT` | texte | vide | `pli/engine/exact_sampling.py:39` |  |  | an integer mixed into every seed derived from the prompt (0: no change); changes the sampled replies without changing the settings |
| `modele.temperature` | recommande | `--temperature`, `--modele.temperature` | `PLI_MODELE_TEMPERATURE` | reel |  | `pli/cli_args.py:87` |  |  | 0 decodes greedily (default: the model's generation_config.json, else 0) |
| `modele.thinking` | recommande | `--thinking`, `--no-thinking`, `--modele.thinking` | `PLI_MODELE_THINKING` | drapeau | `True` | `pli/cli_args.py:100` | 27b |  | open a think block when the chat template supports it |
| `modele.thinking_budget` | recommande | `--thinking-budget`, `--modele.thinking_budget` | `PLI_MODELE_THINKING_BUDGET` | entier | `0` | `pli/cli_args.py:106` |  |  | most thinking tokens before the server closes the think block (0: no limit) |
| `modele.tool_grammar` | recommande (?) | `--modele.tool_grammar` | `PLI_TOOL_GRAMMAR` or `PLI_MODELE_TOOL_GRAMMAR` | drapeau | `0` | `pli/engine/grammar.py:27` | 27b `1` |  | 1: a request that offers tools, without response_format or guided_*, gets its model's tool-call grammar (xgrammar builtin structural tag, Qwen XML for qwen3_5 and qwen3_5_moe): free text, and in each call an offered tool's name then its parameters in the schema's order, values valid against their schema. Needs pli[grammar]. A tools grammar that does not compile leaves the request free (logged). *[switches.md : reglage-fin]* |
| `modele.top_k` | recommande | `--top-k`, `--modele.top_k` | `PLI_MODELE_TOP_K` | entier |  | `pli/cli_args.py:90` |  |  | (default: the model's generation config) |
| `modele.top_p` | recommande | `--top-p`, `--modele.top_p` | `PLI_MODELE_TOP_P` | reel |  | `pli/cli_args.py:89` |  |  | (default: the model's generation config) |
| `modele.video_tokens` | experimental | `--modele.video_tokens` | `PLI_VIDEO_TOKENS` or `PLI_MODELE_VIDEO_TOKENS` | entier |  | `pli/vision/qwen_processing.py:269` |  |  | vision models: token budget for the frames of one video in a prompt (default 16384); more tokens keep more detail per frame |
| `modele.vision` | recommande | `--vision`, `--modele.vision` | `PLI_MODELE_VISION` | drapeau | `False` | `pli/cli_args.py:74` | 27b |  | enable image input for supported GLM and Qwen vision checkpoints |
| `modele.vision_max_images` | recommande | `--vision-max-images`, `--modele.vision_max_images` | `PLI_MODELE_VISION_MAX_IMAGES` | entier |  | `pli/cli_args.py:78` |  |  | with --vision, maximum images across the full request history (default: 4); byte, pixel and visual-token limits still apply |
| `modele.vision_urls` | recommande | `--vision-urls`, `--modele.vision_urls` | `PLI_MODELE_VISION_URLS` | drapeau | `False` | `pli/cli_args.py:76` |  |  | with --vision, accept public HTTP(S) image URLs (default: data URLs only) |

### brouillons

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `brouillons.attn` | recommande | `--brouillons.attn` | `PLI_DRAFT_ATTN` or `PLI_BROUILLONS_ATTN` (`PLI_BROUILLON_ATTN`) | drapeau | `0` | `pli/additions/attention_draft.py:20` | 27b `1` (nom ancien : PLI_BROUILLON_ATTN) | m1-ultra/qwen3_5 `1` | Attention of the DFlash2 draft in a PLI kernel (sliding window, non-causal block of 1 to 8 rows, two passes), reading the cache and the block without concatenating them. Bits other than MLX's; the model verifies the drafts. *[switches.md : stable]* |
| `brouillons.copy_match` | experimental | `--brouillons.copy_match` | `PLI_COPY_MATCH` or `PLI_BROUILLONS_COPY_MATCH` (`TF_COPY_MATCH`) | entier | `8` | `pli/drafters/dflash_proposer.py:231` |  |  | drafts: length (tokens) from which a copy of earlier text replaces the draft tree instead of becoming one of its branches |
| `brouillons.copy_rows` | experimental | `--brouillons.copy_rows` | `PLI_COPY_ROWS` or `PLI_BROUILLONS_COPY_ROWS` (`TF_COPY_ROWS`) | texte | vide | `pli/families/qwen3_5/__init__.py:29` |  |  | drafts: widest window a lone stream's copies may earn (0: the first width; empty: the family's default) |
| `brouillons.drafter` | recommande | `--drafter`, `--brouillons.drafter` | `PLI_BROUILLONS_DRAFTER` | texte | `auto` | `pli/cli_args.py:112` | 27b |  | a draft model (repo id or directory); auto: the family's draft model when it has been pulled; none: no draft model |
| `brouillons.drafter_bits` | recommande | `--drafter-bits`, `--brouillons.drafter_bits` | `PLI_BROUILLONS_DRAFTER_BITS` | entier | `4` | `pli/cli_args.py:115` |  |  | quantize the draft model's linears (0: bf16) |
| `brouillons.extended_draft_list` | recommande | `--brouillons.extended_draft_list` | `PLI_EXTENDED_DRAFT_LIST` or `PLI_BROUILLONS_EXTENDED_DRAFT_LIST` (`PLI_LISTE_PLUS`) | texte | vide | `pli/additions/extended_list.py:19` | 27b (machine-specific) | m1-ultra/qwen3_5 `extended-list-2048.txt` | File of token ids (one per line) added once, at load, to the reduced heads of DFlash2 and of the MTP head, so the drafts can propose them; a bare file name is looked up next to the package, which ships extended-list-2048.txt. No extra product per round; the verify stays exact (same text). *[switches.md : stable]* |
| `brouillons.falcon` | experimental | `--brouillons.falcon` | `PLI_FALCON` or `PLI_BROUILLONS_FALCON` | texte | vide | `pli/additions/falcon/capture.py:29` |  |  | Experimental. Directory where FALCON captures training examples for the MTP head (hidden state, chosen token, top logits). Off when unset. *[switches.md : machine]* |
| `brouillons.falcon_batch` | experimental | `--brouillons.falcon_batch` | `PLI_FALCON_BATCH` or `PLI_BROUILLONS_FALCON_BATCH` (`PLI_FALCON_LOT`) | entier | `4096` | `pli/additions/falcon/capture.py:31` |  |  | FALCON: rows per capture file. *[switches.md : experimental]* |
| `brouillons.falcon_context8` | experimental | `--brouillons.falcon_context8` | `PLI_FALCON_CONTEXT8` or `PLI_BROUILLONS_FALCON_CONTEXT8` (`PLI_FALCON_CONTEXTE8`) | drapeau | `1` | `pli/additions/falcon/capture.py:39` |  |  | FALCON: prompt rows captured in 8 bits per row (scale = max abs / 127) instead of 16. *[switches.md : experimental]* |
| `brouillons.falcon_head` | experimental | `--brouillons.falcon_head` | `PLI_FALCON_HEAD` or `PLI_BROUILLONS_FALCON_HEAD` (`PLI_FALCON_TETE`) | texte | vide | `pli/families/qwen3_5_moe/hybrid.py:76` |  |  | FALCON: JSON file naming a published MTP head; checked every 30 s, the head is swapped between two rounds. *[switches.md : experimental]* |
| `brouillons.falcon_k` | experimental | `--brouillons.falcon_k` | `PLI_FALCON_K` or `PLI_BROUILLONS_FALCON_K` | entier | `20` | `pli/additions/falcon/capture.py:30` |  |  | FALCON: top logits kept per row. *[switches.md : experimental]* |
| `brouillons.falcon_max_gb` | experimental | `--brouillons.falcon_max_gb` | `PLI_FALCON_MAX_GB` or `PLI_BROUILLONS_FALCON_MAX_GB` (`PLI_FALCON_MAX_GO`) | reel | `2` | `pli/additions/falcon/capture.py:32` |  |  | Experimental. Disk cap of the FALCON capture in GB; the oldest files go first. Code default 2. *[switches.md : machine]* |
| `brouillons.falcon_prompt` | experimental | `--brouillons.falcon_prompt` | `PLI_FALCON_PROMPT` or `PLI_BROUILLONS_FALCON_PROMPT` | entier | `2048` | `pli/additions/falcon/capture.py:36` |  |  | FALCON: last prompt rows kept per request. *[switches.md : experimental]* |
| `brouillons.falcon_stream` | experimental | `--brouillons.falcon_stream` | `PLI_FALCON_STREAM` or `PLI_BROUILLONS_FALCON_STREAM` (`PLI_FALCON_FLOT`) | drapeau | `1` | `pli/additions/falcon/capture.py:233` |  |  | FALCON: capture on its own GPU stream, so the next round's drafts do not wait for it. *[switches.md : experimental]* |
| `brouillons.falcon_targets_every` | experimental | `--brouillons.falcon_targets_every` | `PLI_FALCON_TARGETS_EVERY` or `PLI_BROUILLONS_FALCON_TARGETS_EVERY` (`PLI_FALCON_CIBLES_UN_SUR`) | entier | `2` | `pli/additions/falcon/capture.py:35` |  |  | FALCON: top-logit targets captured one round in N. *[switches.md : experimental]* |
| `brouillons.falcon_tokens` | recommande (?) | `--brouillons.falcon_tokens` | `PLI_FALCON_TOKENS` or `PLI_BROUILLONS_FALCON_TOKENS` | texte | vide | `pli/additions/falcon/tokens.py:27`<br>`pli/tasks/falcon.py:259` | 27b (machine-specific) |  | FALCON B: directory where the prompt and reply tokens of each request are kept (one file per request, mode 700), for the night job that recomputes the 27B states and adjusts the DFlash2 draft. Off when unset. *[switches.md : experimental]* |
| `brouillons.falcon_tokens_days` | recommande (?) | `--brouillons.falcon_tokens_days` | `PLI_FALCON_TOKENS_DAYS` or `PLI_BROUILLONS_FALCON_TOKENS_DAYS` | reel | `7` | `pli/additions/falcon/tokens.py:28` | 27b `7` |  | FALCON B: days a token file is kept; older files are deleted. *[switches.md : experimental]* |
| `brouillons.flash_draft_vocab` | experimental | `--brouillons.flash_draft_vocab` | `PLI_FLASH_DRAFT_VOCAB` or `PLI_BROUILLONS_FLASH_DRAFT_VOCAB` (`TF_FLASH_DRAFT_VOCAB`) | drapeau | `1` | `pli/families/qwen4_exp/runtime.py:61` |  |  | Qwen Flash: the draft scores a cut vocabulary (1, faster); 0 scores the full vocabulary |
| `brouillons.flash_mtp` | experimental | `--brouillons.flash_mtp` | `PLI_FLASH_MTP` or `PLI_BROUILLONS_FLASH_MTP` (`TF_FLASH_MTP`) | entier | `3` | `pli/families/qwen4_exp/runtime.py:460` |  |  | Qwen Flash: tokens drafted per step by the model's MTP head (0: no MTP draft) |
| `brouillons.flash_mtp_tau` | experimental | `--brouillons.flash_mtp_tau` | `PLI_FLASH_MTP_TAU` or `PLI_BROUILLONS_FLASH_MTP_TAU` | reel | `0` | `pli/families/qwen4_exp/mtp_chain.py:17` |  |  | Qwen4 MTP drafts: a chain is cut before its first draft past the first whose draft probability is under this floor (0, the default: off); fewer verified rows when the draft hesitates, same texts |
| `brouillons.gpu_chain` | experimental | `--brouillons.gpu_chain` | `PLI_GPU_CHAIN` or `PLI_BROUILLONS_GPU_CHAIN` (`PLI_CHAINE_GPU`) | drapeau | `0` | `pli/families/qwen3_5/dflash_head.py:24`<br>`pli/families/qwen4_exp/dflash.py:96` |  |  | DFlash2's greedy chain drawn on the GPU from its lattice; no gain measured. *[switches.md : experimental]* |
| `brouillons.head_before_copy` | recommande | `--brouillons.head_before_copy` | `PLI_HEAD_BEFORE_COPY` or `PLI_BROUILLONS_HEAD_BEFORE_COPY` (`PLI_TETE_AVANT_COPIE`) | texte | `0` | `pli/engine/lane_family.py:22` | 27b `3` (nom ancien : PLI_TETE_AVANT_COPIE) | m1-ultra/qwen3_5 `3` | Copy of the context or DFlash2's queued chain: 1: never a copy when the head has a chain queued; 2: the copy only if its first two tokens are those of the chain; 3: learned per stream, both scored afterwards on the written text, the copy goes first while the moving average of copy minus head stays above -PLI_HEAD_COPY_THRESHOLD. With the MTP head, the former behaviour. The model verifies every draft. *[switches.md : stable]* |
| `brouillons.head_copy_threshold` | experimental | `--brouillons.head_copy_threshold` | `PLI_HEAD_COPY_THRESHOLD` or `PLI_BROUILLONS_HEAD_COPY_THRESHOLD` (`PLI_TETE_COPIE_SEUIL`) | reel | `1` | `pli/engine/lane_family.py:52` |  |  | PLI_HEAD_BEFORE_COPY=3: the copy goes first while that average stays above minus N tokens. *[switches.md : reglage-fin]* |
| `brouillons.head_copy_weight` | experimental | `--brouillons.head_copy_weight` | `PLI_HEAD_COPY_WEIGHT` or `PLI_BROUILLONS_HEAD_COPY_WEIGHT` (`PLI_TETE_COPIE_POIDS`) | reel | `0.2` | `pli/engine/lane_family.py:51` |  |  | PLI_HEAD_BEFORE_COPY=3: weight of the moving average of copy minus head. *[switches.md : reglage-fin]* |
| `brouillons.hybrid` | recommande | `--brouillons.hybrid` | `PLI_HYBRID` or `PLI_BROUILLONS_HYBRID` (`PLI_HYBRIDE`) | drapeau | `0` | `pli/families/qwen3_5/__init__.py:170`<br>`pli/families/qwen3_5/__init__.py:183` | 27b `1` (nom ancien : PLI_HYBRIDE) |  | DFlash2 and the MTP head loaded together; each conversation drafts with the one that gives it more tokens per millisecond. Needs PLI_MTP_HEAD and --drafter. Stable, in production. *[switches.md : machine]* |
| `brouillons.hybrid_depth` | experimental | `--brouillons.hybrid_depth` | `PLI_HYBRID_DEPTH` or `PLI_BROUILLONS_HYBRID_DEPTH` (`PLI_HYBRIDE_PROFONDEUR`) | drapeau | `0` | `pli/families/qwen3_5_moe/hybrid.py:317` |  |  | In MTP mode, the hybrid picks its depth like the MTP head alone (acceptance by depth, cost of one step). *[switches.md : experimental]* |
| `brouillons.hybrid_force` | experimental | `--brouillons.hybrid_force` | `PLI_HYBRID_FORCE` or `PLI_BROUILLONS_HYBRID_FORCE` (`PLI_HYBRIDE_FORCE`) | texte | vide | `pli/families/qwen3_5_moe/hybrid.py:72` |  |  | dflash or mtp: freezes the hybrid's choice (benches). *[switches.md : experimental]* |
| `brouillons.hybrid_global_rounds` | experimental | `--brouillons.hybrid_global_rounds` | `PLI_HYBRID_GLOBAL_ROUNDS` or `PLI_BROUILLONS_HYBRID_GLOBAL_ROUNDS` (`PLI_HYBRIDE_GLOBAL_TOURS`) | entier | `12` | `pli/families/qwen3_5_moe/hybrid.py:37` |  |  | Rounds of each draft the engine measures before new conversations start on the better one. *[switches.md : reglage-fin]* |
| `brouillons.hybrid_im_start` | experimental | `--brouillons.hybrid_im_start` | `PLI_HYBRID_IM_START` or `PLI_BROUILLONS_HYBRID_IM_START` (`PLI_HYBRIDE_IM_START`) | entier | `248045` | `pli/families/qwen3_5_moe/hybrid.py:35` |  |  | Message start token counted by PLI_HYBRID_MESSAGES (Qwen3.8: < *[switches.md : reglage-fin]* |
| `brouillons.hybrid_messages` | recommande | `--brouillons.hybrid_messages` | `PLI_HYBRID_MESSAGES` or `PLI_BROUILLONS_HYBRID_MESSAGES` (`PLI_HYBRIDE_MESSAGES`) | entier | `0` | `pli/families/qwen3_5_moe/hybrid.py:34` | 27b `3` (nom ancien : PLI_HYBRIDE_MESSAGES) | m1-ultra/qwen3_5 `3` | With PLI_HYBRID, a prompt of at most N messages (counted by PLI_HYBRID_IM_START, 248045) drafts with DFlash2 alone. *[switches.md : stable]* |
| `brouillons.lean` | experimental | `--brouillons.lean` | `PLI_DRAFT_LEAN` or `PLI_BROUILLONS_LEAN` (`TF_DRAFT_LEAN`) | texte | `1` | `pli/drafters/dflash_proposer.py:21` |  |  | DFlash draft attention: 1 lean (PLI), 0 the vendor's, alt alternates the two lattices |
| `brouillons.mtp_drafts` | recommande | `--mtp-drafts`, `--brouillons.mtp_drafts` | `PLI_BROUILLONS_MTP_DRAFTS` | entier |  | `pli/cli_args.py:116` |  |  | most MTP drafts a round (Qwen3.8 Flash Next: 3; Qwen3.6 MoE: 4, each round's depth, plain included, from measured costs); 0: no MTP drafts |
| `brouillons.mtp_head` | recommande | `--brouillons.mtp_head` | `PLI_MTP_HEAD` or `PLI_BROUILLONS_MTP_HEAD` (`PLI_MTP27`) | texte | vide | `pli/families/qwen3_5/__init__.py:158` | 27b (machine-specific) (nom ancien : PLI_MTP27) |  | Path of the 27B's native MTP head (mtp.* tensors, 4-bit safetensors). Alone, it replaces DFlash2; with PLI_HYBRID=1, both are loaded. *[switches.md : machine]* |
| `brouillons.mtp_head_drafts` | recommande | `--brouillons.mtp_head_drafts` | `PLI_MTP_DRAFTS` or `PLI_BROUILLONS_MTP_HEAD_DRAFTS` (`PLI_MTP27_BROUILLONS`) | entier | `(calculated: DRAFTS)` | `pli/families/qwen3_5/__init__.py:174`<br>`pli/families/qwen3_5/__init__.py:177` | 27b `7` (nom ancien : PLI_MTP27_BROUILLONS) | m1-ultra/qwen3_5 `7` | Most MTP drafts per round when the 27B drafts with its MTP head (PLI_MTP_HEAD). *[switches.md : stable]* |
| `brouillons.mtp_head_window` | recommande | `--brouillons.mtp_head_window` | `PLI_MTP_WINDOW` or `PLI_BROUILLONS_MTP_HEAD_WINDOW` (`PLI_MTP27_FENETRE`) | entier | `0` | `pli/engine/family_prefill.py:87`<br>`pli/families/qwen3_5_moe/mtp.py:17` | 27b `2048` (nom ancien : PLI_MTP27_FENETRE) | m1-ultra/qwen3_5 `2048` | The MTP head keeps only its last N rows (sliding window), which bounds its memory. *[switches.md : stable]* |
| `brouillons.mtp_rounds` | experimental | `--brouillons.mtp_rounds` | `PLI_MTP_ROUNDS` or `PLI_BROUILLONS_MTP_ROUNDS` (`TF_MTP_ROUNDS`) | drapeau | `1` | `pli/families/nemotron_h/model.py:593` |  |  | Nemotron-H: 0 turns the MTP draft off |
| `brouillons.nemotron_mtp` | experimental | `--brouillons.nemotron_mtp` | `PLI_NEMOTRON_MTP` or `PLI_BROUILLONS_NEMOTRON_MTP` (`TF_NEMOTRON_MTP`) | texte | vide | `pli/families/nemotron_h/model.py:592` |  |  | Nemotron-H: folder of the MTP layer to draft with (0: none; empty: the default folder) |
| `brouillons.ngram_host` | experimental | `--brouillons.ngram_host` | `PLI_NGRAM_HOST` or `PLI_BROUILLONS_NGRAM_HOST` (`TF_NGRAM_HOST`) | texte | vide | `pli/families/qwen4_exp/host_table.py:25` |  |  | n-gram tables in the host memory (1) or on the GPU (0); empty: host when read from the SSD or past the GPU working-set threshold |
| `brouillons.ngram_weight` | experimental | `--brouillons.ngram_weight` | `PLI_NGRAM_WEIGHT` or `PLI_BROUILLONS_NGRAM_WEIGHT` (`TF_NGRAM_WEIGHT`) | reel | `0.1` | `pli/drafters/dflash_proposer.py:237` |  |  | drafts: weight of the n-gram prior (the last three tokens of the path) in the tree scores |
| `brouillons.no_drafts` | recommande | `--no-drafts`, `--brouillons.no_drafts` | `PLI_BROUILLONS_NO_DRAFTS` | drapeau | `False` | `pli/cli_args.py:110` |  |  | one token a round: the serial reference (same output, slower) |
| `brouillons.qkr` | recommande | `--brouillons.qkr` | `PLI_DRAFT_QKR` or `PLI_BROUILLONS_QKR` (`PLI_BROUILLON_QKR`) | drapeau | `0` | `pli/additions/draft_qkr.py:22` | 27b `1` (nom ancien : PLI_BROUILLON_QKR) | m1-ultra/qwen3_5 `1` | With PLI_DRAFT_STACK, the draft's q and k norms, RoPE and reordering (heads, rows) in one kernel per layer instead of about eight MLX operations; same computation as MLX 0.32.3, same bits. *[switches.md : stable]* |
| `brouillons.qwen36_draft_vocab` | experimental | `--brouillons.qwen36_draft_vocab` | `PLI_QWEN36_DRAFT_VOCAB` or `PLI_BROUILLONS_QWEN36_DRAFT_VOCAB` (`TF_QWEN36_DRAFT_VOCAB`) | drapeau | `1` | `pli/families/qwen3_5_moe/family.py:57` |  |  | Qwen3.6 MoE: the MTP draft scores a cut vocabulary (1); 0 scores the full vocabulary |
| `brouillons.qwen36_mtp` | experimental | `--brouillons.qwen36_mtp` | `PLI_QWEN36_MTP` or `PLI_BROUILLONS_QWEN36_MTP` (`TF_QWEN36_MTP`) | texte | vide | `pli/families/qwen3_5_moe/__init__.py:42` |  |  | Qwen3.6 MoE: file of the MTP layer (0: no MTP draft; empty: found next to the model) |
| `brouillons.recall` | recommande | `--brouillons.recall` | `PLI_RECALL` or `PLI_BROUILLONS_RECALL` (`PLI_RAPPEL`) | choix : 1/on/oui/yes | vide | `pli/additions/recall.py:143` | 27b `1` (nom ancien : PLI_RAPPEL) | m1-ultra/qwen3_5 `1` | Recall drafts: continuations copied from the text of finished requests kept in memory; the model verifies them, same text. *[switches.md : stable]* |
| `brouillons.recall_tokens` | experimental | `--brouillons.recall_tokens` | `PLI_RECALL_TOKENS` or `PLI_BROUILLONS_RECALL_TOKENS` (`PLI_RAPPEL_JETONS`) | entier | `1000000` | `pli/additions/recall.py:147` |  |  | Size bound of the Recall registry in tokens; the oldest go first. *[switches.md : reglage-fin]* |
| `brouillons.stack` | recommande | `--brouillons.stack` | `PLI_DRAFT_STACK` or `PLI_BROUILLONS_STACK` (`PLI_BROUILLON_PILE`) | drapeau | `0` | `pli/additions/draft_stack.py:19` | 27b `1` (nom ancien : PLI_BROUILLON_PILE) | m1-ultra/qwen3_5 `1` | DFlash2 draft projections stacked: [q \ *[switches.md : stable]* |
| `brouillons.topk` | recommande | `--brouillons.topk` | `PLI_DRAFT_TOPK` or `PLI_BROUILLONS_TOPK` (`PLI_BROUILLON_TOPK`) | drapeau | `0` | `pli/additions/topk_fast.py:20` | 27b `1` (nom ancien : PLI_BROUILLON_TOPK) | m1-ultra/qwen3_5 `1` | The k best candidates of each row of the draft's lattice in two passes (16 slices per row, then one simdgroup per row); same indices and values, in the same order, as the original kernel. *[switches.md : stable]* |
| `brouillons.vocab` | experimental | `--brouillons.vocab` | `PLI_DRAFT_VOCAB` or `PLI_BROUILLONS_VOCAB` (`TF_DRAFT_VOCAB`) | choix : full | vide | `pli/drafters/dflash_drafter.py:182`<br>`pli/drafters/dflash_drafter.py:205` |  |  | drafts: full scores the full vocabulary with the draft head; empty: the cut vocabulary when the head allows it |

### cache

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cache.checkpoint_bits` | recommande | `--cache.checkpoint_bits` | `PLI_CHECKPOINT_BITS` or `PLI_CACHE_CHECKPOINT_BITS` (`PLI_POINTS_BITS`) | entier | `0` | `pli/additions/checkpoint_bits.py:22` | 27b `4` (nom ancien : PLI_POINTS_BITS) | m1-ultra/qwen3_5 `4` | Checkpoints evicted from memory or written to disk are kept in 4 bits (4: Hadamard rotation, groups of PLI_CHECKPOINT_GROUP) or 8 bits (8) and restored to 16 bits on resume; the checkpoint key carries the format, so a file written in another format is not reused (text can change, resumed turns only). *[switches.md : stable]* |
| `cache.checkpoint_group` | experimental | `--cache.checkpoint_group` | `PLI_CHECKPOINT_GROUP` or `PLI_CACHE_CHECKPOINT_GROUP` (`PLI_POINTS_GROUPE`) | entier | `64` | `pli/additions/checkpoint_bits.py:23` |  |  | PLI_CHECKPOINT_BITS: values per quantization group. *[switches.md : reglage-fin]* |
| `cache.checkpoint_slots` | recommande | `--checkpoint-slots`, `--cache.checkpoint_slots` | `PLI_CACHE_CHECKPOINT_SLOTS` | entier |  | `pli/cli_args.py:124` |  |  | cached conversation prefixes kept in memory (default: 3 per parallel lane, at least 8); with long conversations this, not --prompt-cache-gib, is usually the limit |
| `cache.code_key` | experimental | `--cache.code_key` | `PLI_CODE_KEY` or `PLI_CACHE_CODE_KEY` | drapeau | `1` | `pli/additions/code_key.py:24` |  |  | A fingerprint of PLI's own sources (pli/additions, the prompt path of pli/engine) enters the snapshot key, so a checkpoint computed by other code is not resumed; with it on, the release number leaves the key (a new release that does not change the code keeps its checkpoints; python -m pli.additions.rekey moves older checkpoints to the new key); 0 gives the previous key, release number included. *[switches.md : reglage-fin]* |
| `cache.context` | recommande | `--context`, `--cache.context` | `PLI_CACHE_CONTEXT` | entier |  | `pli/cli_args.py:83` | 27b `229376` |  | prompt plus reply window (default: model config; 0: remove the metadata cap) |
| `cache.disk_reply_end` | recommande (?) | `--cache.disk_reply_end` | `PLI_DISK_REPLY_END` or `PLI_CACHE_DISK_REPLY_END` (`PLI_DISQUE_FIN_REPONSE`) | drapeau | `0` | `pli/server/prompt_fill.py:28` | 27b `1` |  | 1 with PLI_KEEP_REPLY: the disk lookup takes the checkpoint lengths memory takes, so a spilled reply-end checkpoint is read back instead of the prompt being read again. Same state, same text. *[switches.md : reglage-fin]* |
| `cache.fork_min` | recommande | `--cache.fork_min` | `PLI_FORK_MIN` or `PLI_CACHE_FORK_MIN` (`PLI_FOURCHE_MIN`) | entier | `4096` | `pli/server/checkpoints.py:49` |  |  | When a prompt forks from a kept one inside its last message (the same document sent again with another question), the state at the fork point is kept, past N tokens read since the resume; without a resume, the fork is looked for in the kept prompts. 0: off. Same text (a resume gives what a full prefill gives). *[switches.md : stable]* |
| `cache.kv_sharing` | recommande | `--cache.kv_sharing` | `PLI_KV_SHARING` or `PLI_CACHE_KV_SHARING` (`PLI_KV_PARTAGE`) | drapeau | `0` | `pli/additions/kv_sharing.py:23` | 27b `1` (nom ancien : PLI_KV_PARTAGE) | m1-ultra/qwen3_5 `1` | Checkpoints keep the conversation's attention layers and a length instead of a copy of the KV cache (same text). *[switches.md : stable]* |
| `cache.last_message_checkpoint` | recommande | `--cache.last_message_checkpoint` | `PLI_LAST_MESSAGE_CHECKPOINT` or `PLI_CACHE_LAST_MESSAGE_CHECKPOINT` (`PLI_DEBUT_DERNIER`) | entier | `1024` | `pli/server/checkpoints.py:57` | 27b `1024` (nom ancien : PLI_DEBUT_DERNIER) | m1-ultra/qwen3_5 `1024` | Also keeps the state at the start of the prompt's last message (the turn marker that opens the reply, as in ChatML, looked for backwards in the history) when at least N tokens are read there since the resume: the next request that keeps the history but not that message (a question replaced, a reply thrown away, a sub-agent on the same history) starts from there instead of from the previous request's checkpoint. 0: off. 1024 by default since 0.7.84. Same text (a resume gives what a full prefill gives). *[switches.md : stable]* |
| `cache.max_snapshots` | recommande | `--max-snapshots`, `--cache.max_snapshots` | `PLI_CACHE_MAX_SNAPSHOTS` | entier | `3` | `pli/cli_args.py:135` |  |  | system-block snapshots loaded at start |
| `cache.prompt_cache_gib` | recommande | `--prompt-cache-gib`, `--cache.prompt_cache_gib` | `PLI_CACHE_PROMPT_CACHE_GIB` | reel |  | `pli/cli_args.py:121` |  |  | memory for cached conversation prefixes (0: off; default on a Mac: what the weights, a whole-window request and a shared round leave idle, at least an eighth of RAM up to 16) |
| `cache.reread_disk` | recommande | `--cache.reread_disk` | `PLI_REREAD_DISK` or `PLI_CACHE_REREAD_DISK` (`PLI_RELIRE_DISQUE`) | drapeau | `0` | `pli/server/prompt_fill.py:23` | 27b `1` (nom ancien : PLI_RELIRE_DISQUE) | m1-ultra/qwen3_5 `1` | Looks at the disk again at a request's first chunk: a checkpoint evicted (spilled to disk) since the request opened is read back instead of reading the whole prompt again. *[switches.md : stable]* |
| `cache.snapshot_dir` | recommande | `--snapshot-dir`, `--cache.snapshot_dir` | `PLI_CACHE_SNAPSHOT_DIR` | texte | `~/.cache/pli/prefix-snapshots` | `pli/cli_args.py:130` | 27b |  | where system-block and conversation snapshots are kept ('none': in memory only) |
| `cache.snapshot_settings` | experimental | `--cache.snapshot_settings` | `PLI_SNAPSHOT_SETTINGS` or `PLI_CACHE_SNAPSHOT_SETTINGS` (`PLI_INSTANTANE_REGLAGES`) | drapeau | `1` | `pli/cli.py:543` |  |  | A fingerprint of the PLI_* settings enters the snapshot key, so a conversation saved under other settings is not resumed. *[switches.md : reglage-fin]* |
| `cache.snapshots_budget_gb` | experimental | `--cache.snapshots_budget_gb` | `PLI_SNAPSHOTS_BUDGET_GB` or `PLI_CACHE_SNAPSHOTS_BUDGET_GB` | texte |  | `pli/additions/code_key.py:78`<br>`pli/install/storage.py:55` |  |  | disk room (GB) given to the saved prompt snapshots (0: no limit set here) **To check : never read directly in src/ (mentioned : pli/additions/code_key.py:78, pli/install/storage.py:55).** |
| `cache.snapshots_dir` | experimental | `--cache.snapshots_dir` | `PLI_SNAPSHOTS_DIR` or `PLI_CACHE_SNAPSHOTS_DIR` | texte | vide | `pli/install/storage.py:39` |  |  | folder of the saved prompt snapshots (empty: the default folder) |
| `cache.snapshots_keep` | experimental | `--cache.snapshots_keep` | `PLI_SNAPSHOTS_KEEP` or `PLI_CACHE_SNAPSHOTS_KEEP` | entier | `8` | `pli/engine/prefix_snapshots.py:78` | commun `16`; 27b `16` |  | system-block snapshots kept on disk, newest and most recently used first (default 8) |
| `cache.spill_background` | recommande (?) | `--cache.spill_background` | `PLI_SPILL_BACKGROUND` or `PLI_CACHE_SPILL_BACKGROUND` | drapeau | `1` | `pli/additions/spill_writer.py:36` | 27b `1` |  | 1 (default since 0.7.84): an evicted conversation is prepared on the engine thread (reduction, export, evaluated arrays) and written to disk by a thread of its own; the engine waits only for a write a prompt could resume, past PLI_SPILL_BACKGROUND_MAX_GIB of bytes waiting, or at shutdown. Same file, same text. 0: written on the engine thread, the reply being written waits for the disk. *[switches.md : reglage-fin]* |
| `cache.spill_background_max_gib` | experimental | `--cache.spill_background_max_gib` | `PLI_SPILL_BACKGROUND_MAX_GIB` or `PLI_CACHE_SPILL_BACKGROUND_MAX_GIB` | reel | `8` | `pli/additions/spill_writer.py:37` |  |  | PLI_SPILL_BACKGROUND: bytes of spills held in memory while they wait to be written. *[switches.md : reglage-fin]* |
| `cache.spill_gib` | recommande | `--spill-gib`, `--cache.spill_gib` | `PLI_CACHE_SPILL_GIB` | reel | `0.0` | `pli/cli_args.py:127` | 27b `40` |  | write evicted conversation prefixes to disk, up to this many GiB, and read them back on demand instead of prefilling again (0: off; needs --snapshot-dir) |
| `cache.spill_prompt` | recommande | `--cache.spill_prompt` | `PLI_SPILL_PROMPT` or `PLI_CACHE_SPILL_PROMPT` (`PLI_DEVERSE_INVITE`) | drapeau | `1` | `pli/server/checkpoints.py:50` |  |  | An evicted prompt checkpoint goes to disk even when a reply end extends it (a reply end no longer counts as a continuation; a longer prompt still does); 0: the former behaviour. *[switches.md : stable]* |
| `cache.startup_cache` | recommande | `--startup-cache`, `--cache.startup_cache` | `PLI_CACHE_STARTUP_CACHE` | choix : off/on/remeasure | `off` | `pli/cli_args.py:132` | 27b `on` |  | keep the startup measurements (window check, memory probes) on disk and read them back at the next start with the same weights, code and settings ('remeasure': measure and rewrite) |

### memoire

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `memoire.heartbeat_ms` | recommande | `--memoire.heartbeat_ms` | `PLI_HEARTBEAT_MS` or `PLI_MEMOIRE_HEARTBEAT_MS` (`PLI_BATTEMENT_MS`) | reel | `0` | `pli/server/scheduler.py:30` | commun `500` (nom ancien : PLI_BATTEMENT_MS) | m1-ultra/qwen3_5 `500` | Heartbeat between requests: a tiny GPU job every N ms keeps the wired weights resident (Metal releases them after about 2 s idle). 0 = off. *[switches.md : stable]* |
| `memoire.heartbeat_window_s` | experimental | `--memoire.heartbeat_window_s` | `PLI_HEARTBEAT_WINDOW_S` or `PLI_MEMOIRE_HEARTBEAT_WINDOW_S` (`PLI_BATTEMENT_FENETRE_S`) | reel | `600` | `pli/server/scheduler.py:31` |  |  | The heartbeat runs for this many seconds after the last activity. *[switches.md : reglage-fin]* |
| `memoire.memory_limit_gb` | experimental | `--memoire.memory_limit_gb` | `PLI_MEMORY_LIMIT_GB` or `PLI_MEMOIRE_MEMORY_LIMIT_GB` | texte |  | `pli/server/memory_budget.py:76` |  |  | memory limit (GB) given to MLX instead of the share of the machine's RAM computed at start |
| `memoire.mlx_cache_gib` | recommande | `--mlx-cache-gib`, `--memoire.mlx_cache_gib` | `PLI_MEMOIRE_MLX_CACHE_GIB` | reel | `8.0` | `pli/cli_args.py:146` |  |  | MLX's cache of freed buffers |
| `memoire.mlx_max_mb_per_buffer` | recommande | `--memoire.mlx_max_mb_per_buffer` | `MLX_MAX_MB_PER_BUFFER` or `PLI_MEMOIRE_MLX_MAX_MB_PER_BUFFER` | entier |  | `pli/families/deepseek_v4/__init__.py:24`<br>`pli/families/glm5_next/__init__.py:25` (+1) | 27b `500` |  | Most MB of an MLX command buffer. MLX reads it when it starts, before any profile is applied, so it goes in the server's environment; pli setup sets it with --profile m1-ultra. Stable, in production. *[switches.md : machine]* **To check : never read directly in src/ (read by MLX).** |
| `memoire.mlx_max_ops_per_buffer` | recommande | `--memoire.mlx_max_ops_per_buffer` | `MLX_MAX_OPS_PER_BUFFER` or `PLI_MEMOIRE_MLX_MAX_OPS_PER_BUFFER` | entier |  | `pli/families/deepseek_v4/__init__.py:24`<br>`pli/families/glm5_next/__init__.py:25` (+1) | 27b `100` |  | Most operations of an MLX command buffer; in the environment for the same reason. Stable, in production. *[switches.md : machine]* **To check : never read directly in src/ (read by MLX).** |
| `memoire.pass_cache_gib` | recommande | `--pass-cache-gib`, `--memoire.pass_cache_gib` | `PLI_MEMOIRE_PASS_CACHE_GIB` | reel | `16.0` | `pli/cli_args.py:144` |  |  | Mac: MLX's cache of freed buffers during such a pass, where the memory budget has room (at most --mlx-cache-gib: no change) |
| `memoire.ple_on_ssd` | recommande | `--ple-on-ssd`, `--memoire.ple_on_ssd` | `PLI_MEMOIRE_PLE_ON_SSD` | drapeau | `False` | `pli/cli_args.py:150` |  |  | Flash Next: read the n-gram (PLE) tables from the checkpoint on SSD at each lookup instead of holding them in memory. A trade: a few percent of decode speed for about 40 GiB less at peak (the tables are 29.8 GiB); a 128 GB Mac needs it |
| `memoire.ssd_experts` | recommande | `--ssd-experts`, `--memoire.ssd_experts` | `PLI_MEMOIRE_SSD_EXPERTS` | reel |  | `pli/cli_args.py:147` |  |  | stream routed experts from the checkpoint into a GPU pool of this many GiB, for models past the memory budget (the rest stays resident; output is the resident model's) |

### parallele

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `parallele.admit_by_work` | recommande (?) | `--parallele.admit_by_work` | `PLI_ADMIT_BY_WORK` or `PLI_PARALLELE_ADMIT_BY_WORK` (`PLI_ADMISSION_TRAVAIL`) | drapeau | `0` | `pli/server/scheduler.py:303` | 27b `1` (nom ancien : PLI_ADMISSION_TRAVAIL) |  | Admission counts the prompt-reading work measured by PromptMemory instead of the prefill_bytes line. *[switches.md : experimental]* |
| `parallele.admit_small` | recommande | `--parallele.admit_small` | `PLI_ADMIT_SMALL` or `PLI_PARALLELE_ADMIT_SMALL` (`PLI_ADMISSION_PETITES`) | entier | `0` | `pli/server/scheduler.py:301` | 27b `0` (nom ancien : PLI_ADMISSION_PETITES) | m1-ultra/qwen3_5 `8000` | A request of at most N tokens is admitted ahead of a request held back at admission (small requests first). *[switches.md : stable]* |
| `parallele.arbiter` | recommande | `--parallele.arbiter` | `PLI_ARBITER` or `PLI_PARALLELE_ARBITER` (`PLI_ARBITRE`) | drapeau | `0` | `pli/additions/arbiter.py:29` | commun `1` (nom ancien : PLI_ARBITRE) | m1-ultra/common `1` | Cost arbiter: learns the real cost of a round online and picks the copy width and the number of drafts; never changes tokens. *[switches.md : stable]* |
| `parallele.arbiter_min_rows` | experimental | `--parallele.arbiter_min_rows` | `PLI_ARBITER_MIN_ROWS` or `PLI_PARALLELE_ARBITER_MIN_ROWS` (`PLI_ARBITRE_PALIER`) | entier | `0` | `pli/additions/arbiter.py:36` |  |  | A request decoding alone keeps at least N - 1 drafts (N rows) when the draft offers them. *[switches.md : experimental]* |
| `parallele.arbiter_table` | experimental | `--parallele.arbiter_table` | `PLI_ARBITER_TABLE` or `PLI_PARALLELE_ARBITER_TABLE` (`PLI_ARBITRE_TABLE`) | drapeau | `0` | `pli/additions/arbiter.py:31` |  |  | Draft-count costs taken from a table observed in service instead of the arbiter's formula. *[switches.md : experimental]* |
| `parallele.decode_share` | recommande | `--decode-share`, `--parallele.decode_share` | `PLI_PARALLELE_DECODE_SHARE` | reel |  | `pli/cli_args.py:139` | 27b `1` |  | Mac: while prompts prefill, running replies keep moving for this share of each chunk's time, and a new prompt starts at the next chunk (default 0.25; 0: whole prompts first, in order, as 0.3.6.2) |
| `parallele.flash_queued` | experimental | `--parallele.flash_queued` | `PLI_FLASH_QUEUED` or `PLI_PARALLELE_FLASH_QUEUED` (`TF_FLASH_QUEUED`) | drapeau | `1` | `pli/families/qwen4_exp/runtime.py:67` |  |  | Qwen Flash: chained drafts are read in a queue (1); 0 reads each one at once |
| `parallele.lane_tile` | experimental | `--parallele.lane_tile` | `PLI_LANE_TILE` or `PLI_PARALLELE_LANE_TILE` (`TF_LANE_TILE`) | drapeau | `1` | `pli/families/qwen3_5/__init__.py:323`<br>`pli/families/qwen3_5/__init__.py:267` |  |  | parallel rows: weights laid out in tiles for the lane kernels (1); 0 keeps MLX's layout, same results |
| `parallele.parallel` | recommande | `--parallel`, `--parallele.parallel` | `PLI_PARALLELE_PARALLEL` | texte | `auto` | `pli/cli_args.py:136` | 27b `4` |  | requests decoded together, their windows sharing each round's forward: a number, or auto (up to 8, each started only while the projected memory fits the budget) |

### lecture

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lecture.chunk_layers` | recommande | `--lecture.chunk_layers` | `PLI_CHUNK_LAYERS` or `PLI_LECTURE_CHUNK_LAYERS` (`PLI_MORCEAU_COUCHES`) | entier | `0` | `pli/engine/family_prefill.py:73` | commun `4` (nom ancien : PLI_MORCEAU_COUCHES) | m1-ultra/common `4` | While another request decodes, the reading of a prompt chunk yields every N layers (crossed split); same operations, same order. *[switches.md : stable]* |
| `lecture.chunk_tokens` | experimental | `--lecture.chunk_tokens` | `PLI_CHUNK_TOKENS` or `PLI_LECTURE_CHUNK_TOKENS` (`PLI_MORCEAU_JETONS`) | entier | `0` | `pli/engine/family_prefill.py:58` |  |  | While another request decodes, a prompt chunk is read in passes of at most N tokens. *[switches.md : experimental]* |
| `lecture.cpu` | experimental | `--lecture.cpu` | `PLI_PREFILL_CPU` (`PLI_LECTURE_CPU`) | reel | `0` | `pli/additions/relayout.py:114`<br>`pli/families/qwen3_5/prefill_cpu.py:33` |  |  | Share of prompt rows (0 to 0.9) computed on the CPU in 32 bits (text can change). *[switches.md : experimental]* |
| `lecture.cpu_min` | experimental | `--lecture.cpu_min` | `PLI_PREFILL_CPU_MIN` (`PLI_LECTURE_CPU_MIN`) | entier | `256` | `pli/families/qwen3_5/prefill_cpu.py:70` |  |  | Chunk rows below which nothing goes to the CPU. *[switches.md : experimental]* |
| `lecture.cpu_mode` | experimental | `--lecture.cpu_mode` | `PLI_PREFILL_CPU_MODE` (`PLI_LECTURE_CPU_MODE`) | texte | `shifted` | `pli/families/qwen3_5/prefill_cpu.py:60` |  |  | decale or couche: how CPU and GPU rows are scheduled. *[switches.md : experimental]* |
| `lecture.cpu_priority` | experimental | `--lecture.cpu_priority` | `PLI_PREFILL_CPU_PRIORITY` or `PLI_LECTURE_CPU_PRIORITY` (`PLI_LECTURE_CPU_PRIORITE`) | entier | `1` | `pli/families/qwen3_5/prefill_cpu.py:76` |  |  | Priority of the CPU work: 0 high, 1 medium, 2 background. *[switches.md : experimental]* |
| `lecture.flash_prefill` | experimental | `--lecture.flash_prefill` | `PLI_FLASH_PREFILL` or `PLI_LECTURE_FLASH_PREFILL` (`TF_FLASH_PREFILL`) | drapeau | `1` | `pli/kernels/qwen/flash_next/v1/prefill_mm.py:208` |  |  | prompt reading on the GPU's fast path (1); 0 uses the plain path |
| `lecture.interleave_dense` | recommande | `--lecture.interleave_dense` | `PLI_INTERLEAVE_DENSE` or `PLI_LECTURE_INTERLEAVE_DENSE` (`PLI_CROISE_DENSE`) | drapeau | `0` | `pli/families/qwen3_5/family.py:178` | 27b `1` (nom ancien : PLI_CROISE_DENSE) | m1-ultra/qwen3_5 `1` | Allows the crossed split of prompt reading on the dense model (see PLI_CHUNK_LAYERS). *[switches.md : stable]* |
| `lecture.merge_tail` | recommande | `--lecture.merge_tail` | `PLI_MERGE_TAIL` or `PLI_LECTURE_MERGE_TAIL` (`PLI_FONDRE_FIN`) | entier | `0` | `pli/additions/merge_tail.py:25` | commun `16` (nom ancien : PLI_FONDRE_FIN) | m1-ultra/qwen3_5 `16` | When the last checkpoint is at most N tokens before the end of the prompt, those tokens are read in the same pass as the chunk before (text can change). *[switches.md : stable]* |
| `lecture.mlp_int` | experimental | `--lecture.mlp_int` | `PLI_MLP_INT` or `PLI_LECTURE_MLP_INT` (`PLI_MLP_ENT`) | drapeau | `0` | `pli/additions/relayout.py:118` |  |  | MLP path in integers (reads the original weight layout, so PLI_RELAYOUT is not applied). *[switches.md : experimental]* |
| `lecture.prefill_pass` | recommande | `--prefill-pass`, `--lecture.prefill_pass` | `PLI_LECTURE_PREFILL_PASS` | entier | `8` | `pli/cli_args.py:142` |  |  | Mac: prompt chunks one forward takes while a prompt fills alone, for models with a prompt pass (1: one chunk a forward, as 0.5.0) |
| `lecture.rounds_between_prefills` | recommande | `--lecture.rounds_between_prefills` | `PLI_ROUNDS_BETWEEN_PREFILLS` or `PLI_LECTURE_ROUNDS_BETWEEN_PREFILLS` (`PLI_TOURS_ENTRE_LECTURES`) | entier | `32` | `pli/server/scheduler.py:288` | commun `100000` (nom ancien : PLI_TOURS_ENTRE_LECTURES) | m1-ultra/common `100000` | Most decode rounds between two prompt chunks (the upstream engine: 32). *[switches.md : stable]* |
| `lecture.unpack` | recommande | `--lecture.unpack` | `PLI_PREFILL_UNPACK` or `PLI_LECTURE_UNPACK` (`PLI_LECTURE_DEPLIE`) | texte | `0` | `pli/additions/unpack.py:45` | 27b `f16` (nom ancien : PLI_LECTURE_DEPLIE) | m1-ultra/qwen3_5 `f16` | 4-bit weights unpacked before the product in large prompt-reading calls (f16 for projections fed by the normed state, bf16 for the others). *[switches.md : stable]* |
| `lecture.unpack_check` | experimental | `--lecture.unpack_check` | `PLI_PREFILL_UNPACK_CHECK` or `PLI_LECTURE_UNPACK_CHECK` (`PLI_LECTURE_DEPLIE_CONTROLE`) | drapeau | `0` | `pli/additions/unpack.py:47` |  |  | Counts infinite or NaN f16 outputs (forces an evaluation: tests only). *[switches.md : experimental]* |
| `lecture.unpack_kernel` | recommande | `--lecture.unpack_kernel` | `PLI_PREFILL_UNPACK_KERNEL` or `PLI_LECTURE_UNPACK_KERNEL` (`PLI_LECTURE_DEPLIE_NOYAU`) | drapeau | `0` | `pli/additions/unpack.py:49` | 27b `1` (nom ancien : PLI_LECTURE_DEPLIE_NOYAU) | m1-ultra/qwen3_5 `1` | One-pass Metal kernel instead of mx.dequantize for the unpacking; same values. *[switches.md : stable]* |
| `lecture.unpack_mlp` | recommande | `--lecture.unpack_mlp` | `PLI_PREFILL_UNPACK_MLP` or `PLI_LECTURE_UNPACK_MLP` (`PLI_LECTURE_DEPLIE_MLP`) | choix : t | `0` | `pli/additions/unpack.py:48` | 27b `t` (nom ancien : PLI_LECTURE_DEPLIE_MLP) | m1-ultra/qwen3_5 `t` | With f16 unpacking, the dense MLP computed transposed; same bits as the f16 path. *[switches.md : stable]* |
| `lecture.unpack_nn` | recommande | `--lecture.unpack_nn` | `PLI_PREFILL_UNPACK_NN` or `PLI_LECTURE_UNPACK_NN` (`PLI_LECTURE_DEPLIE_NN`) | drapeau | `0` | `pli/additions/unpack.py:50` | 27b `1` (nom ancien : PLI_LECTURE_DEPLIE_NN) | m1-ultra/qwen3_5 `1` | Unpacked bf16 projections (out_proj, o_proj) and the draft's fc, k_proj, v_proj computed in nn form; same bits. *[switches.md : stable]* |
| `lecture.unpack_rows` | experimental | `--lecture.unpack_rows` | `PLI_PREFILL_UNPACK_ROWS` or `PLI_LECTURE_UNPACK_ROWS` (`PLI_LECTURE_DEPLIE_LIGNES`) | entier | `512` | `pli/additions/unpack.py:46` |  |  | Rows from which prompt-reading calls unpack the weights. *[switches.md : reglage-fin]* |
| `lecture.unpack_stack` | experimental | `--lecture.unpack_stack` | `PLI_PREFILL_UNPACK_STACK` or `PLI_LECTURE_UNPACK_STACK` (`PLI_LECTURE_DEPLIE_PILE`) | drapeau | `0` | `pli/additions/unpack.py:51` |  |  | Stacked projections (in_proj_qkv + in_proj_z, q + k + v) in one nn product. *[switches.md : experimental]* |

### attention

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `attention.a1_lsa_map` | recommande | `--attention.a1_lsa_map` | `PLI_A1_LSA_MAP` or `PLI_ATTENTION_A1_LSA_MAP` (`PLI_ANCRE1_LSA`) | texte | vide | `pli/additions/a1_lsa.py:45` | 27b (machine-specific) (nom ancien : PLI_ANCRE1_LSA) |  | A1: distilled map of [Latent Sparse Attention](https://github.com/Prefrontal-AI/latent-sparse-attention) (<layer>.W_Q_idx, <layer>.W_K_idx, release d-lsa-weights-v1, file qwen38_27b__long-16k-1M-heavy-key-and-query-d2048.pt, downloaded and converted by pli setup, or by tools/convert_lsa_map.py). Past PLI_S3B_THRESHOLD, each row of a chunk reads the 10% best scored tiles of 32 keys plus the last 1,024 positions, on the layers the map covers (text can change). Stable with PLI_A1_PREFILL_ONLY=1, PLI_S3B_THRESHOLD=16384 and PLI_S3B_ROWS=4096, all three in the environment (pli setup writes them in the service). *[switches.md : machine]* |
| `attention.a1_max_tiles` | experimental | `--attention.a1_max_tiles` | `PLI_A1_MAX_TILES` or `PLI_ATTENTION_A1_MAX_TILES` (`PLI_A1_GARDES_MAX`) | entier | `0` | `pli/additions/a1_lsa.py:116` |  |  | With PLI_A1_LSA_MAP, most tiles of 32 keys a row reads (0 = no cap). Faster at long context (first token at 146k -22 to -27% instead of -15.6%), but the NLL rises (+0.0046 at 160 tiles, 97k). *[switches.md : experimental]* |
| `attention.a1_prefill_only` | recommande | `--attention.a1_prefill_only` | `PLI_A1_PREFILL_ONLY` or `PLI_ATTENTION_A1_PREFILL_ONLY` (`PLI_ANCRE1_LECTURE_SEULE`) | drapeau | `0` | `pli/additions/a1_lsa.py:49` | 27b `1` (nom ancien : PLI_ANCRE1_LECTURE_SEULE) | m1-ultra/qwen3_5 `1` | With PLI_A1_LSA_MAP, A1 reads prompt chunks only; decode and trees keep the attention of production. Without the map, does nothing. *[switches.md : stable]* |
| `attention.a1_slice` | experimental | `--attention.a1_slice` | `PLI_A1_SLICE` or `PLI_ATTENTION_A1_SLICE` (`PLI_A1_TRANCHE`) | entier | `2048` | `pli/additions/a1_lsa.py:61` |  |  | A1: keys scored per kernel call. *[switches.md : reglage-fin]* |
| `attention.a1_small_slice` | experimental | `--attention.a1_small_slice` | `PLI_A1_SMALL_SLICE` or `PLI_ATTENTION_A1_SMALL_SLICE` (`PLI_A1_PETITE`) | entier | `128` | `pli/additions/a1_lsa.py:62` |  |  | A1: rows below which a chunk is scored in one call. *[switches.md : reglage-fin]* |
| `attention.attec` | recommande (?) | `--attention.attec` | `PLI_ATTENTION_ATTEC` | drapeau | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:16` | 27b `1` | m1-ultra/qwen3_5 `1` | Decode attention for 2 to 16 rows (1,100 keys and more) in one launch at equal bits; on the 27B only a fallback since attm. *[switches.md : stable]* |
| `attention.attm` | recommande | `--attention.attm` | `PLI_ATTENTION_ATTM` | drapeau | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:19` | 27b `1` | m1-ultra/qwen3_5 `1` | PLI's own decode attention (attm, 8 x 8 simdgroup tiles) for every decode row of the 27B, 1 to 32 rows. *[switches.md : stable]* |
| `attention.attm_load` | recommande | `--attention.attm_load` | `PLI_ATTM_LOAD` or `PLI_ATTENTION_ATTM_LOAD` (`PLI_ATTM_CHARGE`) | drapeau | `0` | `pli/additions/attention_attm.py:48` | 27b `1` (nom ancien : PLI_ATTM_CHARGE) | m1-ultra/qwen3_5 `1` | attm lays out the block's keys and values without permutation (stride of 264 half-words) and loads the 8 x 8 fragments with simdgroup_load; same products in the same order: same bits. *[switches.md : stable]* |
| `attention.attm_short` | recommande | `--attention.attm_short` | `PLI_ATTM_SHORT` or `PLI_ATTENTION_ATTM_SHORT` (`PLI_ATTM_COURT`) | entier | `0` | `pli/additions/attention_attm.py:41` | commun `12288` (nom ancien : PLI_ATTM_COURT) | m1-ultra/qwen3_5 `12288` | attm works in 128-key slices for calls of at most N keys (512-key slices above), so short contexts keep the GPU busy. *[switches.md : stable]* |
| `attention.attm_small_keys` | experimental | `--attention.attm_small_keys` | `PLI_ATTM_SMALL_KEYS` or `PLI_ATTENTION_ATTM_SMALL_KEYS` (`PLI_ATTM_PETITES`) | entier | `0` | `pli/additions/attention_attm.py:36` |  |  | attm stores the first N keys in 128-key slices. *[switches.md : experimental]* |
| `attention.attn_direct_p` | experimental | `--attention.attn_direct_p` | `PLI_ATTN_DIRECT_P` or `PLI_ATTENTION_ATTN_DIRECT_P` (`TF_ATTN_DIRECT_P`) | drapeau | `1` | `pli/kernels/qwen/dense/v1/lane_attention.py:128` |  |  | attention kernel: probabilities kept in registers (1); 0 in threadgroup memory, same bits |
| `attention.attn_ns` | experimental | `--attention.attn_ns` | `PLI_ATTN_NS` or `PLI_ATTENTION_ATTN_NS` | entier | `4` | `pli/additions/attention_m1.py:37` |  |  | PLI_ATTENTION=m1: simdgroups per 8-query tile. *[switches.md : experimental]* |
| `attention.attn_rows` | experimental | `--attention.attn_rows` | `PLI_ATTN_ROWS` or `PLI_ATTENTION_ATTN_ROWS` | entier | `16` | `pli/additions/attention_gemm.py:27` |  |  | PLI_ATTENTION=gemm: rows per pass. *[switches.md : experimental]* |
| `attention.attn_rt` | experimental | `--attention.attn_rt` | `PLI_ATTN_RT` or `PLI_ATTENTION_ATTN_RT` | entier | `1` | `pli/additions/attention_m1.py:39` |  |  | PLI_ATTENTION=m1: 8-query tiles per simdgroup. *[switches.md : experimental]* |
| `attention.attn_slices` | experimental | `--attention.attn_slices` | `PLI_ATTN_SLICES` or `PLI_ATTENTION_ATTN_SLICES` (`PLI_ATTN_MORCEAUX`) | texte | `512x0` | `pli/additions/attention_m1.py:31` |  |  | PLI_ATTENTION=m1: key slices as size x count,.... *[switches.md : experimental]* |
| `attention.attn_tiles` | experimental | `--attention.attn_tiles` | `PLI_ATTN_TILES` or `PLI_ATTENTION_ATTN_TILES` (`TF_ATTN_TILES`) | entier | `16` | `pli/kernels/qwen/dense/v1/lane_attention.py:11` |  |  | attention kernel: 16-row tiles per threadgroup sharing key reads (24 overflows; tuning only) |
| `attention.attn_tk` | experimental | `--attention.attn_tk` | `PLI_ATTN_TK` or `PLI_ATTENTION_ATTN_TK` | entier | `64` | `pli/additions/attention_m1.py:33` |  |  | PLI_ATTENTION=m1: keys per softmax step. *[switches.md : experimental]* |
| `attention.f16` | recommande | `--attention.f16` | `PLI_ATTENTION_F16` | drapeau | `0` | `pli/kernels/qwen/dense/v1/prompt_attention.py:33` | 27b `1` | m1-ultra/qwen3_5 `1` | Prompt-reading attention of the 27B with its products in f16 (bits change). *[switches.md : stable]* |
| `attention.f16_heads` | experimental | `--attention.f16_heads` | `PLI_ATTENTION_F16_HEADS` (`PLI_ATTENTION_F16_HC`) | entier | `2` | `pli/kernels/qwen/dense/v1/prompt_attention_f16.py:27` |  |  | Key heads converted to f16 per group in the f16 prompt attention. *[switches.md : reglage-fin]* |
| `attention.f16_min` | experimental | `--attention.f16_min` | `PLI_ATTENTION_F16_MIN` | entier | `16384` | `pli/kernels/qwen/dense/v1/prompt_attention_f16.py:30` |  |  | Key threshold of the f16 prompt attention path. *[switches.md : reglage-fin]* |
| `attention.f16_pv` | experimental | `--attention.f16_pv` | `PLI_ATTENTION_F16_PV` | texte | `32,64,32,2,2` | `pli/kernels/qwen/dense/v1/prompt_attention_f16.py:29` |  |  | Tile (BM, BN, BK, WM, WN) of the P.V product, f16 path. *[switches.md : reglage-fin]* |
| `attention.f16_qk` | experimental | `--attention.f16_qk` | `PLI_ATTENTION_F16_QK` | texte | `64,64,16,2,2` | `pli/kernels/qwen/dense/v1/prompt_attention_f16.py:28` |  |  | Tile of the Q.Kt product, f16 path. *[switches.md : reglage-fin]* |
| `attention.gemm` | recommande | `--attention.gemm` | `PLI_ATTENTION_GEMM` | drapeau | `0` | `pli/kernels/qwen/dense/v1/prompt_attention.py:30` | 27b `1` | m1-ultra/qwen3_5 `1` | Prompt-reading attention products through MLX's steel_gemm_fused kernel with tiles measured on M1 Ultra; same bits as MLX's unfused path. *[switches.md : stable]* |
| `attention.gemm_min` | experimental | `--attention.gemm_min` | `PLI_ATTENTION_GEMM_MIN` | entier | `16384` | `pli/kernels/qwen/dense/v1/prompt_attention_gemm.py:21` |  |  | Key threshold of the tuned GEMM prompt attention path. *[switches.md : reglage-fin]* |
| `attention.gemm_pv` | experimental | `--attention.gemm_pv` | `PLI_ATTENTION_GEMM_PV` | texte | `32,32,32,4,1` | `pli/kernels/qwen/dense/v1/prompt_attention_gemm.py:17` |  |  | Tile of the P.V product up to PLI_ATTENTION_GEMM_PV_THRESHOLD visible keys. *[switches.md : reglage-fin]* |
| `attention.gemm_pv_long` | experimental | `--attention.gemm_pv_long` | `PLI_ATTENTION_GEMM_PV_LONG` (`PLI_ATTENTION_GEMM_PVLONG`) | texte | `16,32,64,2,2` | `pli/kernels/qwen/dense/v1/prompt_attention_gemm.py:18` |  |  | Tile of the P.V product beyond that threshold. *[switches.md : reglage-fin]* |
| `attention.gemm_pv_threshold` | experimental | `--attention.gemm_pv_threshold` | `PLI_ATTENTION_GEMM_PV_THRESHOLD` (`PLI_ATTENTION_GEMM_PVSEUIL`) | entier | `65536` | `pli/kernels/qwen/dense/v1/prompt_attention_gemm.py:19` |  |  | Visible keys where the P.V tile changes. *[switches.md : reglage-fin]* |
| `attention.gemm_qk` | experimental | `--attention.gemm_qk` | `PLI_ATTENTION_GEMM_QK` | texte | `32,64,16,1,2` | `pli/kernels/qwen/dense/v1/prompt_attention_gemm.py:20` |  |  | Tile of the Q.Kt product, GEMM path. *[switches.md : reglage-fin]* |
| `attention.grouped` | experimental | `--attention.grouped` | `PLI_ATTENTION_GROUPED` (`PLI_ATTENTION_GROUPEE`) | drapeau | `0` | `pli/kernels/qwen/dense/v1/prompt_attention.py:13` |  |  | Prompt reading: query heads sharing a key head in one call with an explicit causal mask (more than 16 rows). *[switches.md : experimental]* |
| `attention.mode` | experimental | `--attention.mode` | `PLI_ATTENTION` or `PLI_ATTENTION_MODE` | texte | vide | `pli/kernels/qwen/dense/v1/exact_attention.py:40` |  |  | gemm or m1: windows of 1 to 128 rows through a PLI attention where a row has the same bits alone or in a window. *[switches.md : experimental]* |
| `attention.per_row` | recommande | `--attention.per_row` | `PLI_ATTENTION_PER_ROW` (`PLI_ATTENTION_LIGNE`) | texte | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:22`<br>`pli/kernels/qwen/dense/v1/exact_attention.py:26` | 27b `15000`; 35b `15000` (nom ancien : PLI_ATTENTION_LIGNE, PLI_ATTENTION_LIGNE) | m1-ultra/qwen3_5 `15000`; m1-ultra/qwen3_5_moe `15000` | From N context keys, one MLX attention call per row instead of grouped calls; same bits. *[switches.md : stable]* *Note : threshold N: one call per line once N context keys; 1 = from the first key, so always (the attention.per_row_always flag says the same thing).* **To check : different types depending on the location: drapeau, entier.** |
| `attention.per_row_always` | recommande | `--attention.per_row_always` | `PLI_ATTENTION_PER_ROW_ALWAYS` (pose `PLI_ATTENTION_PER_ROW=1`) | drapeau | `0` | `pli/config/settings.py (traduit vers PLI_ATTENTION_PER_ROW)` |  |  | One MLX attention call per row from the first key (PLI_ATTENTION_PER_ROW=1, said as a flag); refused together with another PLI_ATTENTION_PER_ROW value. Same bits. |
| `attention.reduced` | recommande | `--attention.reduced` | `PLI_ATTENTION_REDUCED` (`PLI_ATTENTION_REDUITE`) | entier | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:59` | 27b `10` (nom ancien : PLI_ATTENTION_REDUITE) | m1-ultra/qwen3_5 `10` | Reduced decode attention beyond PLI_ATTENTION_REDUCED_THRESHOLD keys: reads the N% of 32-key pages with the highest score plus a 1,024-token tail (text can change). *[switches.md : stable]* |
| `attention.reduced_anchor` | recommande | `--attention.reduced_anchor` | `PLI_REDUCED_ANCHOR` or `PLI_ATTENTION_REDUCED_ANCHOR` (`PLI_REDUITE_ANCRE`) | entier | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:122` | commun `32` (nom ancien : PLI_REDUITE_ANCRE) | m1-ultra/qwen3_5 `32` | Reduced attention anchored to positions: a row reads the pages chosen at its anchor max(N * (q // N), request start); text no longer depends on drafts. *[switches.md : stable]* |
| `attention.reduced_attm` | experimental | `--attention.reduced_attm` | `PLI_ATTENTION_REDUCED_ATTM` (`PLI_ATTENTION_REDUITE_ATTM`) | drapeau | `1` | `pli/kernels/qwen/dense/v1/exact_attention.py:66` |  |  | Reduced layers go through attm (0 = older path without attm). *[switches.md : reglage-fin]* |
| `attention.reduced_full_layers` | experimental | `--attention.reduced_full_layers` | `PLI_ATTENTION_REDUCED_FULL_LAYERS` (`PLI_ATTENTION_REDUITE_PLEINES`) | texte | `3,7,59` | `pli/kernels/qwen/dense/v1/exact_attention.py:61` |  |  | Layers always read in full by the reduced attention. *[switches.md : reglage-fin]* |
| `attention.reduced_min_rows` | experimental | `--attention.reduced_min_rows` | `PLI_ATTENTION_REDUCED_MIN_ROWS` (`PLI_ATTENTION_REDUITE_MIN`) | entier | `2` | `pli/kernels/qwen/dense/v1/exact_attention.py:64` |  |  | Fewest rows in a round for the reduction to apply (without the anchor). *[switches.md : reglage-fin]* |
| `attention.reduced_rounds` | recommande | `--attention.reduced_rounds` | `PLI_REDUCED_ROUNDS` or `PLI_ATTENTION_REDUCED_ROUNDS` (`PLI_REDUITE_TOURS`) | entier | `1` | `pli/kernels/qwen/dense/v1/exact_attention.py:72` | commun `4` (nom ancien : PLI_REDUITE_TOURS) | m1-ultra/qwen3_5 `4` | A layer keeps its reduced-attention page choice for K rounds; keys added since are read in full. *[switches.md : stable]* |
| `attention.reduced_threshold` | experimental | `--attention.reduced_threshold` | `PLI_ATTENTION_REDUCED_THRESHOLD` (`PLI_ATTENTION_REDUITE_SEUIL`) | entier | `20000` | `pli/kernels/qwen/dense/v1/exact_attention.py:60` |  |  | Context keys beyond which the reduced attention applies (at least 4,096). *[switches.md : reglage-fin]* |
| `attention.row_attention` | experimental | `--attention.row_attention` | `PLI_ROW_ATTENTION` or `PLI_ATTENTION_ROW_ATTENTION` (`TF_ROW_ATTENTION`) | drapeau | `0` | `pli/kernels/qwen/dense/v1/row_forward.py:22` |  |  | 1: row-exact attention for draft trees; 0: exact attention query by query for chains |
| `attention.s3b` | recommande | `--attention.s3b` | `PLI_S3B` or `PLI_ATTENTION_S3B` | drapeau | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:126` | 27b `1` | m1-ultra/qwen3_5 `1` | S3b: prompt chunks of at most PLI_S3B_ROWS rows past PLI_S3B_THRESHOLD positions go through the anchored reduced attention (PLI_ATTENTION_REDUCED, PLI_REDUCED_ANCHOR); anchors bounded at the start of the request's prefill, full layers read whole (text can change). *[switches.md : stable]* |
| `attention.s3b_rows` | recommande (?) | `--attention.s3b_rows` | `PLI_S3B_ROWS` or `PLI_ATTENTION_S3B_ROWS` (`PLI_S3B_LIGNES`) | entier | `2047` | `pli/kernels/qwen/dense/v1/exact_attention.py:127` | 27b `4096` (nom ancien : PLI_S3B_LIGNES) |  | Largest prompt chunk (rows) that S3b reads through the anchored reduced attention. *[switches.md : reglage-fin]* |
| `attention.s3b_threshold` | recommande | `--attention.s3b_threshold` | `PLI_S3B_THRESHOLD` or `PLI_ATTENTION_S3B_THRESHOLD` (`PLI_S3B_SEUIL`) | entier | `65536` | `pli/kernels/qwen/dense/v1/exact_attention.py:128` | 27b `16384` (nom ancien : PLI_S3B_SEUIL) | m1-ultra/qwen3_5 `65536` | Positions past which S3b applies (at least 4,096). *[switches.md : stable]* |
| `attention.tuning_file` | experimental | `--attention.tuning_file` | `PLI_ATTENTION_TUNING_FILE` (`PLI_ATTENTION_REGLAGE`) | texte | vide | `pli/kernels/qwen/dense/v1/exact_attention.py:375` |  |  | Benches only: file that changes the reduced-attention share at run time. *[switches.md : experimental]* |

### arbres

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arbres.alone` | experimental | `--arbres.alone` | `PLI_TREE_ALONE` or `PLI_ARBRES_ALONE` (`PLI_ARBRE_SEUL`) | drapeau | `0` | `pli/engine/family_depth.py:35` |  |  | Trees only for a request decoding alone; with others, each tree is cut to its main branch, run as a chain. *[switches.md : experimental]* |
| `arbres.attm` | recommande | `--arbres.attm` | `PLI_TREES_ATTM` (`PLI_ARBRES_ATTM`) | drapeau | `0` | `pli/kernels/qwen/dense/v1/row_forward.py:25` | 27b `1` (nom ancien : PLI_ARBRES_ATTM) | m1-ultra/qwen3_5 `1` | Lets the draft propose trees, verified through attm with an ancestor mask; chains keep their path and their bits. PLI_TREE_EXACT gives every node the bits of the same row in a chain. *[switches.md : stable]* |
| `arbres.children` | experimental | `--arbres.children` | `PLI_TREE_CHILDREN` or `PLI_ARBRES_CHILDREN` (`PLI_ARBRE_ENFANTS`) | entier | vide | `pli/drafters/dflash_proposer.py:226` |  |  | Draft tree setting: candidates expanded under each node. *[switches.md : experimental]* |
| `arbres.correct` | experimental | `--arbres.correct` | `PLI_TREE_CORRECT` or `PLI_ARBRES_CORRECT` (`PLI_ARBRE_CORR`) | drapeau | `0` | `pli/engine/family_depth.py:32` |  |  | Corrects the odds of tree nodes by the observed ratio of accepted to expected tokens. *[switches.md : experimental]* |
| `arbres.ctx_max` | experimental | `--arbres.ctx_max` | `PLI_TREE_CTX_MAX` or `PLI_ARBRES_CTX_MAX` (`PLI_ARBRE_CTX_MAX`) | entier | `0` | `pli/families/qwen3_5/dflash_head.py:19` |  |  | Draft trees only below N context positions (0 = everywhere). *[switches.md : experimental]* |
| `arbres.deltanet` | recommande | `--arbres.deltanet` | `PLI_TREE_DELTANET` or `PLI_ARBRES_DELTANET` (`PLI_ARBRE_DN`) | choix : 1/3 | `0` | `pli/kernels/qwen/dense/v1/row_glue.py:227`<br>`pli/kernels/qwen/dense/v1/row_glue.py:230` | 27b `3` (nom ancien : PLI_ARBRE_DN) | m1-ultra/qwen3_5 `3` | DeltaNet recurrence kernel for draft trees of at most 8 nodes. 1: the nodes' states in threadgroup memory, same arithmetic in the same order as the original tree path (same bits); 3: the same, but only the nodes with a child further than the next node keep their state, in at most 4 slots (less threadgroup memory). *[switches.md : stable]* |
| `arbres.edge` | experimental | `--arbres.edge` | `PLI_TREE_EDGE` or `PLI_ARBRES_EDGE` (`PLI_ARBRE_ARETE`) | reel | vide | `pli/drafters/dflash_proposer.py:228` |  |  | Draft tree setting: weight of the pairwise score. *[switches.md : experimental]* |
| `arbres.exact` | recommande | `--arbres.exact` | `PLI_TREE_EXACT` or `PLI_ARBRES_EXACT` (`PLI_ARBRE_EXACT`) | drapeau | `0` | `pli/kernels/qwen/dense/v1/exact_attention.py:274`<br>`pli/kernels/qwen/dense/v1/exact_attention.py:311` (+1) | 27b `1` | m1-ultra/qwen3_5 `1` | Tree attention with the chain's bits for every node: with the draft, the text is the one of decoding one token at a time (5.6.2; 10 answers out of 10 identical, same speed). *[switches.md : stable]* |
| `arbres.exact2` | experimental | `--arbres.exact2` | `PLI_TREE_EXACT2` or `PLI_ARBRES_EXACT2` (`PLI_ARBRE_EXACT2`) | drapeau | `1` | `pli/additions/attention_attm.py:623` |  |  | With PLI_TREE_EXACT, the per-node tails in one kernel call (same bits); 0 keeps the loop over nodes. *[switches.md : experimental]* |
| `arbres.gain_min` | experimental | `--arbres.gain_min` | `PLI_TREE_GAIN_MIN` or `PLI_ARBRES_GAIN_MIN` (`PLI_ARBRE_GAIN_MIN`) | texte | vide | `pli/additions/kflash.py:132` |  |  | A KFlash tree is kept only if its expected tokens exceed those of DFlash2's greedy chain by at least N; otherwise the chain is verified alone. Empty: always the tree. *[switches.md : experimental]* |
| `arbres.hybrid_trees` | recommande | `--arbres.hybrid_trees` | `PLI_HYBRID_TREES` or `PLI_ARBRES_HYBRID_TREES` (`PLI_HYBRIDE_ARBRES`) | drapeau | `0` | `pli/families/qwen3_5_moe/hybrid.py:66` | 27b `1` (nom ancien : PLI_HYBRIDE_ARBRES) | m1-ultra/qwen3_5 `1` | Lets DFlash2 propose trees inside the hybrid (needs PLI_TREES_ATTM or PLI_ROW_ATTENTION). *[switches.md : stable]* |
| `arbres.kflash` | recommande | `--arbres.kflash` | `PLI_KFLASH` or `PLI_ARBRES_KFLASH` | drapeau | `0` | `pli/additions/kflash.py:25` | 27b `1` | m1-ultra/qwen3_5 `1` | Draft trees in KFlash's manner (method from Kapitsa): best-first tree over the draft's probabilities, calibrated per depth and learned online. Needs PLI_TREES_ATTM=1 (and PLI_HYBRID_TREES=1 with the hybrid). The verify stays exact; the tree only decides how many tokens a round keeps. *[switches.md : stable]* |
| `arbres.nodes` | experimental | `--arbres.nodes` | `PLI_TREE_NODES` or `PLI_ARBRES_NODES` (`PLI_ARBRE_NOEUDS`) | entier | `0` | `pli/drafters/dflash_proposer.py:220`<br>`pli/families/qwen3_5/family.py:37` (+2) |  |  | Caps the nodes of a draft tree (7 = 8 rows verified per round). *[switches.md : experimental]* |
| `arbres.noise` | experimental | `--arbres.noise` | `PLI_TREE_NOISE` or `PLI_ARBRES_NOISE` (`PLI_ARBRE_BRUIT`) | reel | vide | `pli/drafters/dflash_proposer.py:229`<br>`pli/drafters/dflash_proposer.py:229` |  |  | Draft tree setting: Gumbel noise weight. *[switches.md : experimental]* |
| `arbres.short_only` | recommande | `--arbres.short_only` | `PLI_TREES_SHORT_ONLY` or `PLI_ARBRES_SHORT_ONLY` (`PLI_ARBRES_COURTES`) | drapeau | `0` | `pli/families/qwen3_5_moe/hybrid.py:41` | 27b `1` (nom ancien : PLI_ARBRES_COURTES) | m1-ultra/qwen3_5 `1` | With PLI_HYBRID_TREES, DFlash2's trees only for short questions (at most PLI_HYBRID_MESSAGES messages); agent sessions keep the chain. *[switches.md : stable]* |
| `arbres.tau` | experimental | `--arbres.tau` | `PLI_TREE_TAU` or `PLI_ARBRES_TAU` (`PLI_ARBRE_TAU`) | reel | vide | `pli/drafters/dflash_proposer.py:227` |  |  | Draft tree setting: temperature of the node scores. *[switches.md : experimental]* |
| `arbres.token_threshold` | recommande | `--arbres.token_threshold` | `PLI_TREES_TOKEN_THRESHOLD` or `PLI_ARBRES_TOKEN_THRESHOLD` (`PLI_ARBRES_SEUIL_JETONS`) | reel | `0` | `pli/families/qwen3_5_moe/hybrid.py:45` | 27b `4.5` (nom ancien : PLI_ARBRES_SEUIL_JETONS) | m1-ultra/qwen3_5 `4.5` | On a short question, the chain stays while the moving average of the tokens kept per round (about ten rounds) reaches N; below N, the tree. *[switches.md : stable]* |

### ane

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ane.block_ids` | experimental | `--ane.block_ids` | `PLI_ANE_BLOCK_IDS` (`PLI_ANE_BLOCS_IDS`) | texte | `1,3` | `pli/additions/ane/ffn.py:63` |  |  | Neural Engine blocks the two programs are pinned on (PLI_ANE_BLOCKS=2). *[switches.md : reglage-fin]* |
| `ane.blocks` | recommande | `--ane.blocks` | `PLI_ANE_BLOCKS` (`PLI_ANE_BLOCS`) | entier | `1` | `pli/additions/ane/ffn.py:54` | 27b `2` (nom ancien : PLI_ANE_BLOCS) | m1-ultra/qwen3_5 `2` | Neural Engine share split into two programs pinned on two Neural Engine blocks (Ultra chips only). *[switches.md : stable]* |
| `ane.ffn` | recommande | `--ane.ffn` | `PLI_ANE_FFN` | drapeau | `0` | `pli/additions/ane/ffn.py:37` | 27b `1` | m1-ultra/qwen3_5 `1` | Part of each dense FFN layer runs on the Neural Engine while the GPU reads the prompt. *[switches.md : stable]* |
| `ane.ffn_min_rows` | experimental | `--ane.ffn_min_rows` | `PLI_ANE_FFN_MIN_ROWS` (`PLI_ANE_FFN_LIGNES`) | entier | `512` | `pli/additions/ane/ffn.py:39` |  |  | Smallest chunk (rows) given a Neural Engine share when PLI_ANE_STEPS is empty; floor 128. *[switches.md : reglage-fin]* |
| `ane.ffn_units` | recommande | `--ane.ffn_units` | `PLI_ANE_FFN_UNITS` (`PLI_ANE_FFN_UNITES`) | entier | `12` | `pli/additions/ane/ffn.py:38` | 27b `18` (nom ancien : PLI_ANE_FFN_UNITES) | m1-ultra/qwen3_5 `18` | Units of 512 FFN channels given to the Neural Engine (used when PLI_ANE_STEPS is empty). *[switches.md : stable]* |
| `ane.heartbeat_ane` | experimental | `--ane.heartbeat_ane` | `PLI_HEARTBEAT_ANE` or `PLI_ANE_HEARTBEAT_ANE` (`PLI_BATTEMENT_ANE`) | drapeau | `0` | `pli/server/scheduler.py:32` |  |  | A Neural Engine keep-awake call at the heartbeat's pace. *[switches.md : experimental]* |
| `ane.keepawake` | recommande | `--ane.keepawake` | `PLI_ANE_KEEPAWAKE` (`PLI_ANE_GARDE`) | drapeau | `0` | `pli/additions/ane/ffn.py:70` | commun `1` (nom ancien : PLI_ANE_GARDE) | m1-ultra/qwen3_5 `1` | Keeps the Neural Engine awake between two shared layers with tiny calls (it slows down after about 2 ms idle). *[switches.md : stable]* |
| `ane.keepawake_ms` | experimental | `--ane.keepawake_ms` | `PLI_ANE_KEEPAWAKE_MS` (`PLI_ANE_GARDE_MS`) | reel | `500` | `pli/additions/ane/ffn.py:71` |  |  | The keep-awake thread stops this many ms after the last shared layer. *[switches.md : reglage-fin]* |
| `ane.pipe` | recommande | `--ane.pipe` | `PLI_ANE_PIPE` | drapeau | `0` | `pli/additions/ane/ffn.py:687` | 27b `1` | m1-ultra/qwen3_5 `1` | prompt chunks read in two staggered halves, the Neural Engine computing one half while the GPU runs the other half's attention (1, needs PLI_ANE_FFN=1 and PLI_ANE_REQUANT_CPU=1) |
| `ane.requant_after` | experimental | `--ane.requant_after` | `PLI_ANE_REQUANT_AFTER` (`PLI_ANE_RQ_APRES`) | drapeau | `0` | `pli/additions/ane/ffn.py:53` |  |  | Starts the CPU requantization of the next layer after the Neural Engine call instead of during it. *[switches.md : experimental]* |
| `ane.requant_cpu` | recommande | `--ane.requant_cpu` | `PLI_ANE_REQUANT_CPU` | drapeau | `0` | `pli/additions/ane/ffn.py:64` | commun `1` | m1-ultra/qwen3_5 `1` | Neural Engine weights requantized on the CPU (NEON) during the previous layer instead of on the GPU; same bits. *[switches.md : stable]* |
| `ane.requant_mode` | experimental | `--ane.requant_mode` | `PLI_ANE_REQUANT_MODE` | entier | `1` | `pli/additions/ane/requant_cpu.py:26` |  |  | Rounding of the CPU requantization: 1 = one rounding after FMA, as the Metal kernel; 0 = two bf16 roundings; +2 forces the scalar path. *[switches.md : reglage-fin]* |
| `ane.requant_threads` | recommande | `--ane.requant_threads` | `PLI_ANE_REQUANT_THREADS` (`PLI_ANE_REQUANT_FILS`) | entier | `8` | `pli/additions/ane/requant_cpu.py:27` | commun `8` (nom ancien : PLI_ANE_REQUANT_FILS) | m1-ultra/qwen3_5 `8` | CPU threads used for that requantization. *[switches.md : stable]* |
| `ane.steps` | recommande | `--ane.steps` | `PLI_ANE_STEPS` (`PLI_ANE_PALIERS`) | texte | vide | `pli/additions/ane/ffn.py:47` | commun `256:14,512:26,1536:18` (nom ancien : PLI_ANE_PALIERS) | m1-ultra/qwen3_5 `256:14,512:26,1536:18` | Neural Engine units by chunk size, as rows:units,...; one program set per step, each for chunks of at least that many rows. *[switches.md : stable]* |

### gen

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gen.actif` | recommande | `--gen.actif` | `PLI_GEN` or `PLI_GEN_ACTIF` | drapeau |  | `pli/gen/config.py:58`<br>`pli/gen/parent.py:501` (+1) | 27b `1` |  | 1 turns on image, voice and video generation (needs PLI_GEN_CONFIG) |
| `gen.attente_memoire_s` | experimental | `--gen.attente_memoire_s` | `PLI_GEN_ATTENTE_MEMOIRE_S` | reel | `1800` | `pli/gen/child_video.py:430` |  |  | longest wait (s) for enough free memory before a generation is refused |
| `gen.besoin` | experimental | `--gen.besoin` | `PLI_GEN_BESOIN` | texte | vide | `pli/gen/child_video.py:427` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. file where a generation child writes the memory it needs |
| `gen.cache_go` | experimental | `--gen.cache_go` | `PLI_GEN_CACHE_GO` | reel | `2` | `pli/gen/general_memory.py:238` |  |  | prompt cache (GB) the text model keeps while a generation runs |
| `gen.catalogue_prive` | experimental | `--gen.catalogue_prive` | `PLI_GEN_CATALOGUE_PRIVE` | texte | vide | `pli/gen/config.py:206`<br>`pli/gen/private_catalog.py:50` |  |  | PLI 5: TOML files of private LoRA (separated by :), added to the image and video catalogues; a name that is already public is refused at startup. Give it through the catalogue_prive key of PLI_GEN_CONFIG (child processes only): in the server's environment it would change the checkpoint key. See docs/usage-expert.md, « Private LoRA catalog ». *[switches.md : reglage-fin]* |
| `gen.config` | recommande | `--gen.config` | `PLI_GEN_CONFIG` | texte | vide | `pli/gen/config.py:134`<br>`pli/gen/parent.py:500` (+4) | 27b (machine-specific) |  | path of the JSON file that lists the generation families (image, voice, video) and their models |
| `gen.drapeau` | experimental | `--gen.drapeau` | `PLI_GEN_DRAPEAU` | texte | vide | `pli/gen/child_audio.py:1239`<br>`pli/gen/child_image.py:1774` (+2) |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. flag file that tells a child its generation is running |
| `gen.drapeau_autres` | experimental | `--gen.drapeau_autres` | `PLI_GEN_DRAPEAU_AUTRES` | texte | vide | `pli/gen/child_video.py:422` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. flag file of the other generations running |
| `gen.engine_wait_s` | experimental | `--gen.engine_wait_s` | `PLI_GEN_ENGINE_WAIT_S` | reel | `60` | `pli/gen/general_memory.py:240` |  |  | PLI 5.6.3: how long freeing or capping the LLM for a generation child waits for the LLM to be idle (seconds; 5 before 5.6.3). Past it, nothing is freed and the child starts anyway. *[switches.md : reglage-fin]* |
| `gen.equite` | experimental | `--gen.equite` | `PLI_GEN_EQUITE` | drapeau | `1` | `pli/gen/child_audio.py:288`<br>`pli/gen/child_image.py:691` (+1) |  |  | fairness between text and generations: 1 on, 0 off (a generation then runs to its end) |
| `gen.equite_points` | experimental | `--gen.equite_points` | `PLI_GEN_EQUITE_POINTS` | entier | `3` | `pli/gen/child_audio.py:287`<br>`pli/gen/child_image.py:690` (+1) |  |  | fairness: text requests waiting that make a generation pause |
| `gen.equite_tranche_max_s` | experimental | `--gen.equite_tranche_max_s` | `PLI_GEN_EQUITE_TRANCHE_MAX_S` | reel | `600` | `pli/gen/child_audio.py:288`<br>`pli/gen/child_image.py:691` (+1) |  |  | fairness: longest slice (s) a generation keeps before text gets its turn |
| `gen.equite_tranche_s` | experimental | `--gen.equite_tranche_s` | `PLI_GEN_EQUITE_TRANCHE_S` | reel | `30` | `pli/gen/child_audio.py:287`<br>`pli/gen/child_image.py:690` (+1) |  |  | fairness: slice (s) a generation runs before checking the waiting text |
| `gen.etages` | experimental | `--gen.etages` | `PLI_GEN_ETAGES` | texte |  | `pli/gen/supervisor.py:1154` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. resident blocks for the engines that load by stages **To check : never read directly in src/ (mentioned : pli/gen/supervisor.py:1154).** |
| `gen.garde_journal` | recommande (?) | `--gen.garde_journal` | `PLI_GEN_GARDE_JOURNAL` | texte |  | `pli/gen/guard.py:491` | 27b (machine-specific) |  | file where the generation guard writes its refusals (empty: no file) |
| `gen.garde_llm` | experimental | `--gen.garde_llm` | `PLI_GEN_GARDE_LLM` | drapeau |  | `pli/gen/guard.py:492`<br>`pli/webui/server.py:588` |  |  | 1: the generation guard also asks the general model for a second opinion on real persons |
| `gen.garde_llm_delai_s` | experimental | `--gen.garde_llm_delai_s` | `PLI_GEN_GARDE_LLM_DELAI_S` | reel | `(calculated: SECOND_OPINION_DELAY_S)` | `pli/gen/guard.py:427` |  |  | longest wait (s) for the general model's second opinion |
| `gen.garde_noms` | experimental | `--gen.garde_noms` | `PLI_GEN_GARDE_NOMS` | texte |  | `pli/gen/guard.py:491`<br>`pli/webui/server.py:587` |  |  | file of real persons' names the generation guard refuses **To check : different types depending on the location: drapeau, texte.** |
| `gen.marge_go` | experimental | `--gen.marge_go` | `PLI_GEN_MARGE_GO` | reel | `2` | `pli/gen/general_memory.py:237` |  |  | memory margin (GB) kept free when the text model makes room for a generation |
| `gen.pids` | experimental | `--gen.pids` | `PLI_GEN_PIDS` | texte |  | `pli/gen/supervisor.py:403` |  |  | folder of the generation children's process files (empty: in the temporary folder) |
| `gen.reserve_go` | experimental | `--gen.reserve_go` | `PLI_GEN_RESERVE_GO` | reel | `(calculated: DEFAULT_RESERVE_GB)` | `pli/gen/config.py:140`<br>`pli/gen/supervisor.py:377` |  |  | memory (GB) kept for macOS when generations run (default: the families file, or PLI's default) |
| `gen.sorties` | experimental | `--gen.sorties` | `PLI_GEN_SORTIES` | texte | vide | `pli/gen/child_image.py:1770` |  |  | folder that keeps a copy of each image made (empty: no copy) |

### gen.voix

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gen.voix.drapeau_audio` | experimental | `--gen.voix.drapeau_audio` | `PLI_GEN_DRAPEAU_AUDIO` or `PLI_GEN_VOIX_DRAPEAU_AUDIO` | texte | vide | `pli/gen/child_video.py:426` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. flag file of a running listening (speech to text) |
| `gen.voix.drapeau_voix` | experimental | `--gen.voix.drapeau_voix` | `PLI_GEN_DRAPEAU_VOIX` or `PLI_GEN_VOIX_DRAPEAU_VOIX` | texte | vide | `pli/gen/child_video.py:424` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. flag file of a running voice |
| `gen.voix.voix_octets` | experimental | `--gen.voix.voix_octets` | `PLI_GEN_VOIX_OCTETS` or `PLI_GEN_VOIX_VOIX_OCTETS` | entier | `0` | `pli/gen/child_video.py:428` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. memory (bytes) the voice model takes |
| `gen.voix.voix_reserve_octets` | experimental | `--gen.voix.voix_reserve_octets` | `PLI_GEN_VOIX_RESERVE_OCTETS` or `PLI_GEN_VOIX_VOIX_RESERVE_OCTETS` | entier | `0` | `pli/gen/child_video.py:429` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. memory (bytes) kept for the voice assistant |

### gen.video

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gen.video.drapeau_video` | experimental | `--gen.video.drapeau_video` | `PLI_GEN_DRAPEAU_VIDEO` or `PLI_GEN_VIDEO_DRAPEAU_VIDEO` | texte | vide | `pli/gen/child_video.py:425` |  |  | Internal: set by the generation supervisor for its children; not to be set by hand. flag file of a running video |
| `gen.video.video_avec_general` | experimental | `--gen.video.video_avec_general` | `PLI_GEN_VIDEO_AVEC_GENERAL` or `PLI_GEN_VIDEO_VIDEO_AVEC_GENERAL` | drapeau |  | `pli/gen/routes.py:58` |  |  | 1: a video runs even while the general model is loaded (otherwise refused without SSD streaming) |

### taches

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `taches.actives` | experimental | `--taches.actives` | `PLI_TASKS` or `PLI_TACHES_ACTIVES` | texte | vide | `pli/tasks/__init__.py:236` | 27b `prune,falcon` |  | Background tasks PLI runs itself in the quiet moments of service, comma-separated: prune (session snapshots), drafter (DFlash2 drafter changed between two requests, judged in service). Empty: none. *[switches.md : experimental]* |
| `taches.calm_s` | experimental | `--taches.calm_s` | `PLI_TASKS_CALM_S` or `PLI_TACHES_CALM_S` | texte | `30.0` | `pli/tasks/__init__.py:245` |  |  | Seconds without engine activity before a background step runs. *[switches.md : experimental]* |
| `taches.drafter_drop` | experimental | `--taches.drafter_drop` | `PLI_TASKS_DRAFTER_DROP` or `PLI_TACHES_DRAFTER_DROP` | texte | `0.03` | `pli/tasks/drafter.py:89` |  |  | drafter: relative drop of the share of drafted tokens that brings the previous drafter back. *[switches.md : experimental]* |
| `taches.drafter_file` | experimental | `--taches.drafter_file` | `PLI_TASKS_DRAFTER_FILE` or `PLI_TACHES_DRAFTER_FILE` | texte | vide | `pli/tasks/drafter.py:86`<br>`pli/tasks/falcon.py:277` | 27b (machine-specific) |  | drafter: file naming (first line) the drafter folder to serve; written by FALCON B. *[switches.md : experimental]* |
| `taches.drafter_min_days` | experimental | `--taches.drafter_min_days` | `PLI_TASKS_DRAFTER_MIN_DAYS` or `PLI_TACHES_DRAFTER_MIN_DAYS` | texte | `3.0` | `pli/tasks/drafter.py:87` |  |  | drafter: days a newly served drafter is watched before it is judged or replaced. *[switches.md : experimental]* |
| `taches.drafter_min_requests` | experimental | `--taches.drafter_min_requests` | `PLI_TASKS_DRAFTER_MIN_REQUESTS` or `PLI_TACHES_DRAFTER_MIN_REQUESTS` | entier | `50` | `pli/tasks/drafter.py:88` |  |  | drafter: requests per size both drafters need for a size to count in the comparison. *[switches.md : experimental]* |
| `taches.falcon_anchors` | experimental | `--taches.falcon_anchors` | `PLI_TASKS_FALCON_ANCHORS` or `PLI_TACHES_FALCON_ANCHORS` | entier | `256` | `pli/tasks/falcon.py:274` |  |  | falcon: anchors drawn per training conversation. *[switches.md : experimental]* |
| `taches.falcon_anchors_control` | experimental | `--taches.falcon_anchors_control` | `PLI_TASKS_FALCON_ANCHORS_CONTROL` or `PLI_TACHES_FALCON_ANCHORS_CONTROL` | entier | `128` | `pli/tasks/falcon.py:275` |  |  | falcon: anchors drawn per control conversation. *[switches.md : experimental]* |
| `taches.falcon_base_file` | experimental | `--taches.falcon_base_file` | `PLI_TASKS_FALCON_BASE_FILE` or `PLI_TACHES_FALCON_BASE_FILE` | texte | vide | `pli/tasks/falcon.py:278` | 27b (machine-specific) |  | falcon: file naming the drafter a cycle starts from. *[switches.md : experimental]* |
| `taches.falcon_chunk` | experimental | `--taches.falcon_chunk` | `PLI_TASKS_FALCON_CHUNK` or `PLI_TACHES_FALCON_CHUNK` | entier | `512` | `pli/tasks/falcon.py:273` |  |  | falcon: tokens of the 27B read per step. *[switches.md : experimental]* |
| `taches.falcon_control` | experimental | `--taches.falcon_control` | `PLI_TASKS_FALCON_CONTROL` or `PLI_TACHES_FALCON_CONTROL` | entier | `12` | `pli/tasks/falcon.py:272` |  |  | falcon: control conversations per cycle. *[switches.md : experimental]* |
| `taches.falcon_dir` | experimental | `--taches.falcon_dir` | `PLI_TASKS_FALCON_DIR` or `PLI_TACHES_FALCON_DIR` | texte | vide | `pli/tasks/falcon.py:257` | 27b (machine-specific) |  | falcon: folder of courant.txt, historique.jsonl, preparer_falcon.py and the cycles. *[switches.md : experimental]* |
| `taches.falcon_every_h` | experimental | `--taches.falcon_every_h` | `PLI_TASKS_FALCON_EVERY_H` or `PLI_TACHES_FALCON_EVERY_H` | texte | `24.0` | `pli/tasks/falcon.py:269` |  |  | falcon: hours between two cycles. *[switches.md : experimental]* |
| `taches.falcon_hours` | experimental | `--taches.falcon_hours` | `PLI_TASKS_FALCON_HOURS` or `PLI_TACHES_FALCON_HOURS` | texte | `1-7` | `pli/tasks/falcon.py:268` | 27b `3-7` |  | falcon: local hours (start-end) where an adjustment cycle may start; it then goes on in any quiet moment. *[switches.md : experimental]* |
| `taches.falcon_sessions` | experimental | `--taches.falcon_sessions` | `PLI_TASKS_FALCON_SESSIONS` or `PLI_TACHES_FALCON_SESSIONS` | entier | `60` | `pli/tasks/falcon.py:271` |  |  | falcon: training conversations at most per cycle. *[switches.md : experimental]* |
| `taches.falcon_shadow` | experimental | `--taches.falcon_shadow` | `PLI_TASKS_FALCON_SHADOW` or `PLI_TACHES_FALCON_SHADOW` | drapeau | `0` | `pli/tasks/falcon.py:276` | 27b `1` |  | falcon: 1 = beside the night job, without taking its place (own folder, night job's current drafter as base, nothing proposed to drafter), so both gains can be compared. *[switches.md : experimental]* |
| `taches.falcon_since_h` | experimental | `--taches.falcon_since_h` | `PLI_TASKS_FALCON_SINCE_H` or `PLI_TACHES_FALCON_SINCE_H` | texte | `26.0` | `pli/tasks/falcon.py:270` |  |  | falcon: hours of recent requests used for training. *[switches.md : experimental]* |
| `taches.falcon_tokens` | experimental | `--taches.falcon_tokens` | `PLI_TASKS_FALCON_TOKENS` or `PLI_TACHES_FALCON_TOKENS` | texte | vide | `pli/tasks/falcon.py:258` |  |  | falcon: folder of the kept tokens. *[switches.md : experimental]* |
| `taches.falcon_zlab` | experimental | `--taches.falcon_zlab` | `PLI_TASKS_FALCON_ZLAB` or `PLI_TACHES_FALCON_ZLAB` | texte | vide | `pli/tasks/falcon.py:260` |  |  | falcon: reference drafter of the gains. *[switches.md : experimental]* |
| `taches.log` | experimental | `--taches.log` | `PLI_TASKS_LOG` or `PLI_TACHES_LOG` | texte | vide | `pli/tasks/__init__.py:245` | 27b (machine-specific) |  | Journal of the background tasks, one JSON line per event. *[switches.md : experimental]* |
| `taches.max_errors` | experimental | `--taches.max_errors` | `PLI_TASKS_MAX_ERRORS` or `PLI_TACHES_MAX_ERRORS` | entier | `3` | `pli/tasks/__init__.py:248` |  |  | Errors in a row that switch a background task off until restart. *[switches.md : experimental]* |
| `taches.memory_fraction` | experimental | `--taches.memory_fraction` | `PLI_TASKS_MEMORY_FRACTION` or `PLI_TACHES_MEMORY_FRACTION` | texte | `0.9` | `pli/tasks/__init__.py:247` |  |  | A step that needs memory waits while MLX's active memory plus its need passes this share of the recommended working set. *[switches.md : experimental]* |
| `taches.prune_cap_gb` | experimental | `--taches.prune_cap_gb` | `PLI_TASKS_PRUNE_CAP_GB` or `PLI_TACHES_PRUNE_CAP_GB` | texte | `60.0` | `pli/tasks/prune.py:66`<br>`pli/tasks/prune.py:68` |  |  | prune: past this size for the whole folder, the least recently used snapshots go. *[switches.md : experimental]* **To check : different defaults depending on the location: '', '60.0'.** |
| `taches.prune_cap_percent` | experimental | `--taches.prune_cap_percent` | `PLI_TASKS_PRUNE_CAP_PERCENT` or `PLI_TACHES_PRUNE_CAP_PERCENT` | texte | `0.0` | `pli/tasks/prune.py:67` | 27b `50` |  | prune: the cap as a share (%) of the space the folder may use: disk free space plus the folder's size, read at each pass; with PLI_TASKS_PRUNE_CAP_GB set too, the smaller. *[switches.md : experimental]* |
| `taches.prune_days` | experimental | `--taches.prune_days` | `PLI_TASKS_PRUNE_DAYS` or `PLI_TACHES_PRUNE_DAYS` | texte | `7.0` | `pli/tasks/prune.py:65` |  |  | prune: a snapshot unused for this many days is deleted. *[switches.md : experimental]* |
| `taches.prune_dir` | experimental | `--taches.prune_dir` | `PLI_TASKS_PRUNE_DIR` or `PLI_TACHES_PRUNE_DIR` | texte | vide | `pli/tasks/prune.py:61` |  |  | Folder pruned by the prune task (default: the session-snapshot folder beside --snapshot-dir). *[switches.md : experimental]* |
| `taches.prune_every_s` | experimental | `--taches.prune_every_s` | `PLI_TASKS_PRUNE_EVERY_S` or `PLI_TACHES_PRUNE_EVERY_S` | texte | `86400.0` | `pli/tasks/prune.py:69` |  |  | prune: seconds between two passes (once a day, as the cron it replaces). *[switches.md : experimental]* |
| `taches.state` | experimental | `--taches.state` | `PLI_TASKS_STATE` or `PLI_TACHES_STATE` | texte | vide | `pli/tasks/__init__.py:246` | 27b (machine-specific) |  | Folder of the background tasks' progress (one JSON file per task), read back at start. *[switches.md : experimental]* |

### reseau

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `reseau.allowed_hosts` | recommande | `--reseau.allowed_hosts` | `PLI_ALLOWED_HOSTS` or `PLI_RESEAU_ALLOWED_HOSTS` (`PLI_HOTES_ADMIS`) | texte | vide | `pli/server/host_guard.py:75` | commun (machine-specific) (nom ancien : PLI_HOTES_ADMIS) |  | Extra host names admitted by the Host/Origin guard (for example the machine's LAN name). *[switches.md : machine]* |
| `reseau.api_key` | recommande | `--api-key`, `--reseau.api_key` |  | liste | `[]` | `pli/cli_args.py:65` |  |  | require this API key; repeat for more keys **To check : variable derived from key (PLI_RESEAU_API_KEY) already taken by expert.reseau_api_key : not accepted.** |
| `reseau.api_key_file` | recommande | `--api-key-file`, `--reseau.api_key_file` |  | texte |  | `pli/cli_args.py:66` |  |  | restricted key file, one key or label: key per line; # comments **To check : variable derived from key (PLI_RESEAU_API_KEY_FILE) already taken by expert.reseau_api_key_file : not accepted.** |
| `reseau.bench_api_key` | experimental | `--reseau.bench_api_key` | `PLI_API_KEY` or `PLI_RESEAU_BENCH_API_KEY` | texte | vide | `pli/bench/pli_bench.py:336`<br>`pli/server/authentication.py:148` |  |  | API key the bench and the tools send to the server (bearer); never printed |
| `reseau.host` | recommande | `--host`, `--reseau.host` | `PLI_RESEAU_HOST` | texte | `127.0.0.1` | `pli/cli_args.py:47` |  |  | address to listen on (0.0.0.0: every interface) |
| `reseau.host_guard` | recommande | `--reseau.host_guard` | `PLI_HOST_GUARD` or `PLI_RESEAU_HOST_GUARD` (`PLI_GARDE_HOTE`) | choix : 1/on/oui/yes | vide | `pli/server/host_guard.py:73` | commun `1` (nom ancien : PLI_GARDE_HOTE) | m1-ultra/common `1` | Host/Origin guard: 403 for a non-local Host on a local address, or an Origin whose host is not admitted. *[switches.md : stable]* |
| `reseau.keep_reply` | recommande | `--reseau.keep_reply` | `PLI_KEEP_REPLY` or `PLI_RESEAU_KEEP_REPLY` (`PLI_GARDE_REPONSE`) | drapeau | `0` | `pli/engine/family_prefill.py:11`<br>`pli/engine/lane_engine.py:12` (+2) | commun `1` (nom ancien : PLI_GARDE_REPONSE) | m1-ultra/common `1` | Keeps the reply for the next agent turn: the chat template keeps the empty think block, the engine keeps the decoded state (text can change). *[switches.md : stable]* |
| `reseau.metrics_open` | recommande | `--metrics-open`, `--reseau.metrics_open` | `PLI_RESEAU_METRICS_OPEN` | drapeau | `False` | `pli/cli_args.py:67` |  |  | allow metrics without an API key |
| `reseau.multi` | recommande | `--multi`, `--reseau.multi` | `PLI_RESEAU_MULTI` | texte |  | `pli/cli_args.py:53` |  |  | PLI 6: take the place of llama-swap on this address: the parent of --supervise (implied) also runs the other models named in CONFIG.toml (the router model), routes by model name and alias, checks the API key on every route and answers /running, /unload and /upstream/<model>/... (docs/without-llama-swap.md) |
| `reseau.no_update_check` | obsolete | `--no-update-check`, `--reseau.no_update_check` | `PLI_RESEAU_NO_UPDATE_CHECK` | drapeau | `False` | `pli/cli_args.py:155` |  |  | kept for compatibility: PLI never asks GitHub for a newer release (also PLI_NO_UPDATE_CHECK=1) |
| `reseau.no_update_check_env` | obsolete | `--reseau.no_update_check_env` | `PLI_NO_UPDATE_CHECK` or `PLI_RESEAU_NO_UPDATE_CHECK_ENV` | texte | vide | `pli/update.py:79` |  |  | 1: no check for a new PLI version |
| `reseau.port` | recommande | `--port`, `--reseau.port` | `PLI_RESEAU_PORT` | entier | `8080` | `pli/cli_args.py:48` |  |  | port to listen on (default: 8080) |
| `reseau.supervise` | recommande | `--supervise`, `--reseau.supervise` |  | drapeau | `False` | `pli/cli_args.py:49` | 27b |  | PLI 5.8: keep this address in a parent process and run the model as its child, so that PLI itself sets the model aside for an image, voice or video generation and brings it back (needs PLI_GEN=1 and a "service" key in PLI_GEN_CONFIG; docs/usage-expert.md) **To check : variable derived from key (PLI_RESEAU_SUPERVISE) already taken by expert.reseau_supervise : not accepted.** |
| `reseau.supervise_idle_timeout` | recommande | `--supervise-idle-timeout`, `--reseau.supervise_idle_timeout` | `PLI_RESEAU_SUPERVISE_IDLE_TIMEOUT` | reel | `1800.0` | `pli/cli_args.py:58` |  |  | with --supervise: longest silence of the model process while a request is answered (per read, not a total: long generations and streams are fine); then the request is cut (504) and its place in the gate is given back; 0 = no limit. The model sends nothing during a prefill, so keep it above the longest prefill |
| `reseau.web` | recommande | `--web`, `--reseau.web` | `PLI_RESEAU_WEB` | drapeau | `False` | `pli/cli_args.py:68` |  |  | serve the settings and monitoring page at /ui (changes need the page's token; see docs/web-ui.md) |
| `reseau.web_token_file` | recommande | `--web-token-file`, `--reseau.web_token_file` | `PLI_RESEAU_WEB_TOKEN_FILE` | texte |  | `pli/cli_args.py:71` |  |  | with --web, the file holding the page's token (default: ~/.config/pli/web-token, created on first use) |

### journal

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `journal.anchor_log` | experimental | `--journal.anchor_log` | `PLI_ANCHOR_LOG` or `PLI_JOURNAL_ANCHOR_LOG` (`PLI_ANCRE_JOURNAL`) | drapeau |  | `pli/kernels/qwen/dense/v1/exact_attention.py:137` |  |  | Logs the reasons of the anchored reduced attention. *[switches.md : experimental]* |
| `journal.ane_stats` | experimental | `--journal.ane_stats` | `PLI_ANE_STATS` or `PLI_JOURNAL_ANE_STATS` (`PLI_ANE_RELEVE`) | texte | vide | `pli/additions/ane/ffn.py:76` |  |  | Writes cumulative Neural Engine time and CPU requantization time to a file every 0.5 s (load survey). *[switches.md : experimental]* |
| `journal.arbiter_log` | experimental | `--journal.arbiter_log` | `PLI_ARBITER_LOG` or `PLI_JOURNAL_ARBITER_LOG` (`PLI_ARBITRE_JOURNAL`) | texte | vide | `pli/additions/arbiter.py:30` |  |  | Log file of the arbiter. *[switches.md : experimental]* |
| `journal.auto_log` | experimental | `--journal.auto_log` | `PLI_AUTO_LOG` or `PLI_JOURNAL_AUTO_LOG` | chemin |  | `pli/gen/context_profiles.py:81` |  |  | Where PLI-auto writes its observations (per conversation: the profile planned for the first message, the tools called later; no message text). Default: ~/.config/pli/pli-auto.jsonl, rotated past 20 MB. |
| `journal.checkpoint_log` | recommande (?) | `--journal.checkpoint_log` | `PLI_CHECKPOINT_LOG` or `PLI_JOURNAL_CHECKPOINT_LOG` (`PLI_POINTS_JOURNAL`) | drapeau | `0` | `pli/server/checkpoints.py:15` | 27b `1` (nom ancien : PLI_POINTS_JOURNAL) |  | Writes checkpoint_kept, checkpoint_evicted and checkpoint_refused events to the PLI_EVENTS log. *[switches.md : experimental]* |
| `journal.checkpoint_trace` | experimental | `--journal.checkpoint_trace` | `PLI_CHECKPOINT_TRACE` or `PLI_JOURNAL_CHECKPOINT_TRACE` | drapeau |  | `pli/server/prompt_fill.py:44`<br>`pli/server/prompt_memory.py:295` |  |  | 1: at each resume, the log lists the conversation checkpoints held and which ones the prompt could use (a chunk start), and a memory refusal its terms. For diagnosis; off by default. |
| `journal.copy_log` | recommande (?) | `--journal.copy_log` | `PLI_COPY_LOG` or `PLI_JOURNAL_COPY_LOG` (`PLI_COPIE_JOURNAL`) | texte | vide | `pli/engine/lane_family.py:28` | 27b (machine-specific) |  | jsonl file: each round writes its kind and the tokens it gave; a copy round also writes the copy, the head's queued chain and the match length (to choose offline when the copy should go first). The choice itself does not change. *[switches.md : experimental]* |
| `journal.copy_log_max_mb` | experimental | `--journal.copy_log_max_mb` | `PLI_COPY_LOG_MAX_MB` or `PLI_JOURNAL_COPY_LOG_MAX_MB` | entier | `50` | `pli/engine/lane_family.py:32` |  |  | Size in MB past which pli-copie.jsonl (the copy log of the requests) is rotated to .1, so it never grows without end. Default: 50. |
| `journal.draft_capture` | experimental | `--journal.draft_capture` | `PLI_DRAFT_CAPTURE` or `PLI_JOURNAL_DRAFT_CAPTURE` (`TF_DRAFT_CAPTURE`) | texte | vide | `pli/drafters/dflash_proposer.py:245` |  |  | debugging: folder where the draft's inputs are captured per stream (empty: off) |
| `journal.draft_log` | experimental | `--journal.draft_log` | `PLI_DRAFT_LOG` or `PLI_JOURNAL_DRAFT_LOG` (`TF_DRAFT_LOG`) | texte | vide | `pli/families/qwen3_5/dflash_head.py:127` |  |  | debugging: file of one line per draft round (empty: off) |
| `journal.draft_profile` | experimental | `--journal.draft_profile` | `PLI_DRAFT_PROFILE` or `PLI_JOURNAL_DRAFT_PROFILE` (`TF_DRAFT_PROFILE`) | drapeau | vide | `pli/drafters/dflash_proposer.py:18` |  |  | debugging: 1 prints where the draft's host time goes, every 200 lattices |
| `journal.events` | recommande (?) | `--journal.events` | `PLI_EVENTS` or `PLI_JOURNAL_EVENTS` (`PLI_EVENEMENTS`) | texte | vide | `pli/additions/events.py:31`<br>`pli/gen/activity.py:39` (+4) | commun (machine-specific) (nom ancien : PLI_EVENEMENTS) |  | Path of the event journal: one JSON line per scheduler action, with the conversation, no message content. *[switches.md : machine]* |
| `journal.events_max_mb` | experimental | `--journal.events_max_mb` | `PLI_EVENTS_MAX_MB` or `PLI_JOURNAL_EVENTS_MAX_MB` (`PLI_EVENEMENTS_MAX_MO`) | entier | `50` | `pli/additions/events.py:33` |  |  | The event journal rotates to <file>.1 beyond this size in MB. *[switches.md : reglage-fin]* |
| `journal.family_profile` | experimental | `--journal.family_profile` | `PLI_FAMILY_PROFILE` or `PLI_JOURNAL_FAMILY_PROFILE` (`TF_FAMILY_PROFILE`) | drapeau | vide | `pli/engine/family_common.py:9` |  |  | debugging: 1 logs the mean host time of each phase of a round |
| `journal.family_round_log` | experimental | `--journal.family_round_log` | `PLI_FAMILY_ROUND_LOG` or `PLI_JOURNAL_FAMILY_ROUND_LOG` (`TF_FAMILY_ROUND_LOG`) | texte | vide | `pli/engine/family_common.py:11` |  |  | debugging: file of one line per round (position, kind, rows kept, ms; empty: off) |
| `journal.hybrid_log` | experimental | `--journal.hybrid_log` | `PLI_HYBRID_LOG` or `PLI_JOURNAL_HYBRID_LOG` (`PLI_HYBRIDE_JOURNAL`) | texte | vide | `pli/families/qwen3_5_moe/hybrid.py:73` |  |  | File logging each switch of the hybrid draft. *[switches.md : experimental]* |
| `journal.lattice_log` | experimental | `--journal.lattice_log` | `PLI_LATTICE_LOG` or `PLI_JOURNAL_LATTICE_LOG` (`PLI_TREILLIS_JOURNAL`) | texte | vide | `pli/additions/lattice_log.py:14` |  |  | Folder of the log of the DFlash2 lattices served by the head, to replay offline the chain, the trees and the candidates' ceiling on the same text. Nothing changes in the computation or in the text. *[switches.md : experimental]* |
| `journal.log_probes` | experimental | `--journal.log_probes` | `PLI_LOG_PROBES` or `PLI_JOURNAL_LOG_PROBES` | drapeau |  | `pli/server/access_log.py:20` |  |  | 1: the access log also shows the health probes of this machine |
| `journal.log_times` | recommande (?) | `--journal.log_times` | `PLI_LOG_TIMES` or `PLI_JOURNAL_LOG_TIMES` (`PLI_HEURES`) | drapeau | `0` | `pli/server/app.py:22`<br>`pli/server/scheduler.py:698` (+1) | commun `1` (nom ancien : PLI_HEURES) | m1-ultra/common `1` | Arrival and end time added at the end of each request's done log line. *[switches.md : stable]* **To check : different defaults depending on the location: '', '0'.** |
| `journal.no_live` | experimental | `--journal.no_live` | `PLI_NO_LIVE` or `PLI_JOURNAL_NO_LIVE` | drapeau |  | `pli/server/live.py:315` |  |  | 1: no live status line in the terminal |
| `journal.prefill_cpu_trace` | experimental | `--journal.prefill_cpu_trace` | `PLI_PREFILL_CPU_TRACE` or `PLI_JOURNAL_PREFILL_CPU_TRACE` (`PLI_LECTURE_CPU_TRACE`) | drapeau | `0` | `pli/families/qwen3_5/prefill_cpu.py:49` |  |  | One log line per chunk with the CPU share's times. *[switches.md : experimental]* |
| `journal.request_log` | experimental | `--journal.request_log` | `PLI_REQUEST_LOG` or `PLI_JOURNAL_REQUEST_LOG` | texte | vide | `pli/server/http.py:32` |  |  | file where every request body is appended (one JSON a line), for exact replays (empty: off; holds prompts) |
| `journal.round_profile` | experimental | `--journal.round_profile` | `PLI_ROUND_PROFILE` or `PLI_JOURNAL_ROUND_PROFILE` (`PLI_PROFIL_TOUR`) | drapeau | `0` | `pli/additions/round_profile.py:14` |  |  | Where the time of a decode round goes: one [PLI] round profile line per kind of round with the mean time of each step (verification, head, draw, next draft...). Each step is evaluated at its end, so rounds are a little longer; same operations, same order, the text does not change. *[switches.md : experimental]* |
| `journal.round_profile_bucket` | experimental | `--journal.round_profile_bucket` | `PLI_ROUND_PROFILE_BUCKET` or `PLI_JOURNAL_ROUND_PROFILE_BUCKET` (`PLI_PROFIL_TOUR_TRANCHE`) | entier | `0` | `pli/additions/round_profile.py:16` |  |  | PLI_ROUND_PROFILE: kinds of round also split by context bucket of N tokens (0 = not split). *[switches.md : experimental]* |
| `journal.round_profile_n` | experimental | `--journal.round_profile_n` | `PLI_ROUND_PROFILE_N` or `PLI_JOURNAL_ROUND_PROFILE_N` (`PLI_PROFIL_TOUR_N`) | entier | `200` | `pli/additions/round_profile.py:15` |  |  | PLI_ROUND_PROFILE: rounds between two lines, per kind. *[switches.md : experimental]* |
| `journal.trace` | experimental | `--journal.trace` | `PLI_TRACE` or `PLI_JOURNAL_TRACE` | texte | vide | `pli/additions/trace.py:36` |  |  | Step trace file, on from the start (benches, tests). *[switches.md : experimental]* |
| `journal.trace_dir` | recommande (?) | `--journal.trace_dir` | `PLI_TRACE_DIR` or `PLI_JOURNAL_TRACE_DIR` (`PLI_TRACE_DOSSIER`) | texte | vide | `pli/additions/trace.py:37` | commun (machine-specific) (nom ancien : PLI_TRACE_DOSSIER) |  | Directory of the step trace, off until switched on with python -m pli.additions.trace on [--duration 24h] (no restart). *[switches.md : machine]* |
| `journal.trace_layers` | experimental | `--journal.trace_layers` | `PLI_TRACE_LAYERS` or `PLI_JOURNAL_TRACE_LAYERS` (`PLI_TRACE_COUCHES`) | drapeau | `0` | `pli/additions/trace_layers.py:25` |  |  | With the trace on, one line per chunk with the attention, DeltaNet and FFN times (slows reading). *[switches.md : experimental]* |
| `journal.trace_max_mb` | experimental | `--journal.trace_max_mb` | `PLI_TRACE_MAX_MB` or `PLI_JOURNAL_TRACE_MAX_MB` (`PLI_TRACE_MAX_MO`) | entier | `500` | `pli/additions/trace.py:39` |  |  | The step trace rotates to <file>.1 beyond this size in MB. *[switches.md : reglage-fin]* |
| `journal.tree_trace` | experimental | `--journal.tree_trace` | `PLI_TREE_TRACE` or `PLI_JOURNAL_TREE_TRACE` (`TF_TREE_TRACE`) | texte | vide | `pli/drafters/dflash_proposer.py:243` |  |  | debugging: file where the draft trees are appended (empty: off) |

### expert

| Key | Status | Option | Variable (old names) | Type | Default | Read at | Production | m1-ultra profile | Aide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `expert.bonjour` | experimental | `--expert.bonjour` | `PLI_BONJOUR` or `PLI_EXPERT_BONJOUR` | drapeau |  | `pli/gen/multi.py:1385` |  |  | 1: announce the server on the local network with Bonjour, for pli mobile and the ants |
| `expert.cli_style` | experimental | `--expert.cli_style` | `PLI_CLI_STYLE` or `PLI_EXPERT_CLI_STYLE` | texte |  | `pli/style.py:41`<br>`pli/style.py:41` |  |  | terminal output: auto, plain or rich (default: the settings file, else auto) |
| `expert.config` | experimental | `--expert.config` | `PLI_CONFIG` or `PLI_EXPERT_CONFIG` | texte |  | `pli/style.py:29`<br>`pli/webui/__init__.py:60` (+4) |  |  | path of the settings file (default ~/.config/pli/pli.toml) **To check : different types depending on the location: chemin, drapeau, texte.** |
| `expert.download_connections` | experimental | `--expert.download_connections` | `PLI_DOWNLOAD_CONNECTIONS` or `PLI_EXPERT_DOWNLOAD_CONNECTIONS` | entier | `2` | `pli/install/add_models.py:25` |  |  | parallel connections for a model download (1 to 16) |
| `expert.equite` | experimental | `--expert.equite` | `PLI_EQUITE` or `PLI_EXPERT_EQUITE` | drapeau | `1` | `pli/gen/child_audio.py:286`<br>`pli/gen/child_image.py:689` (+1) |  |  | fairness between the main model's requests: 1 on, 0 off |
| `expert.equite_points` | experimental | `--expert.equite_points` | `PLI_EQUITE_POINTS` or `PLI_EXPERT_EQUITE_POINTS` | entier | `3` | `pli/gen/child_audio.py:285`<br>`pli/gen/child_image.py:688` (+1) |  |  | fairness: requests waiting that make a long turn pause |
| `expert.equite_tranche_max_s` | experimental | `--expert.equite_tranche_max_s` | `PLI_EQUITE_TRANCHE_MAX_S` or `PLI_EXPERT_EQUITE_TRANCHE_MAX_S` | reel | `600` | `pli/gen/child_audio.py:286`<br>`pli/gen/child_image.py:689` (+1) |  |  | fairness: longest slice (s) a turn keeps before the others |
| `expert.equite_tranche_s` | experimental | `--expert.equite_tranche_s` | `PLI_EQUITE_TRANCHE_S` or `PLI_EXPERT_EQUITE_TRANCHE_S` | reel | `30` | `pli/gen/child_audio.py:285`<br>`pli/gen/child_image.py:688` (+1) |  |  | fairness: slice (s) a turn runs before checking the waiting requests |
| `expert.expert_stats` | experimental | `--expert.expert_stats` | `PLI_EXPERT_STATS` or `PLI_EXPERT_EXPERT_STATS` | texte |  | `pli/families/inkling2/lane.py:289`<br>`pli/families/inkling2/lane.py:291` |  |  | MoE (Inkling): file where the experts used by the traffic are counted (empty: off; experimental, crashes Inkling in 7.6) |
| `expert.f16_clamp` | experimental | `--expert.f16_clamp` | `PLI_F16_CLAMP` or `PLI_EXPERT_F16_CLAMP` (`PLI_F16_ECRETE`) | drapeau | `0` | `pli/additions/attention_attm.py:28`<br>`pli/kernels/qwen/dense/v1/prompt_attention_f16.py:31` |  |  | Clamps Q, K and V to +-65280 before the f16 conversion. *[switches.md : experimental]* |
| `expert.flash_dense` | experimental | `--expert.flash_dense` | `PLI_FLASH_DENSE` or `PLI_EXPERT_FLASH_DENSE` (`TF_FLASH_DENSE`) | texte |  | `pli/families/qwen4_exp/decode.py:84`<br>`pli/families/qwen4_exp/decode.py:165` |  |  | Qwen Flash dense layers: lane, rows, simd or matrix (empty: lane with tensor units, else rows) |
| `expert.flash_dflash_drafts` | experimental | `--expert.flash_dflash_drafts` | `PLI_FLASH_DFLASH_DRAFTS` or `PLI_EXPERT_FLASH_DFLASH_DRAFTS` | entier | `0` | `pli/families/qwen4_exp/dflash.py:103` |  |  | Qwen4 with the DFlash2 draft: most drafted tokens checked per round (default 4; 3 to 7 measured, 4 is best on sampled code) |
| `expert.flash_fused` | experimental | `--expert.flash_fused` | `PLI_FLASH_FUSED` or `PLI_EXPERT_FLASH_FUSED` (`TF_FLASH_FUSED`) | drapeau | `1` | `pli/families/qwen4_exp/model.py:479` |  |  | Qwen Flash: fused decode (1); 0 the plain decode |
| `expert.free_margin_gb` | experimental | `--expert.free_margin_gb` | `PLI_FREE_MARGIN_GB` or `PLI_EXPERT_FREE_MARGIN_GB` | texte |  | `pli/install/storage.py:51` |  |  | disk room (GB) left free when PLI writes snapshots or models **To check : never read directly in src/ (mentioned : pli/install/storage.py:51).** |
| `expert.glm_router_tg` | experimental | `--expert.glm_router_tg` | `PLI_GLM_ROUTER_TG` or `PLI_EXPERT_GLM_ROUTER_TG` | texte | vide | `pli/kernels/glm/flash/v1/moe.py:20` |  |  | GLM-5 flash router: threads a group of the kernel whose simdgroup 0 computes while the others fetch (0: the 32-thread kernel). The size only spreads the reads; a pipeline that cannot take it runs with the most threads the GPU allows. On an M1 Ultra the 32-thread kernel is 3 to 4 times faster. *[switches.md : reglage-fin]* |
| `expert.half_close_keeps` | experimental | `--expert.half_close_keeps` | `PLI_HALF_CLOSE_KEEPS` or `PLI_EXPERT_HALF_CLOSE_KEEPS` | drapeau |  | `pli/gen/parent.py:95` |  |  | 1: a client that only closed its sending still gets the answer (5.8 rule); default: it is a departure |
| `expert.inkling_draft_cap` | experimental | `--expert.inkling_draft_cap` | `PLI_INKLING_DRAFT_CAP` or `PLI_EXPERT_INKLING_DRAFT_CAP` | choix : after | `after` | `pli/families/inkling2/draft.py:75` |  |  | Inkling draft: after drops the logit softcap when the draft was made for it (after); other values keep it |
| `expert.inkling_draft_embed` | experimental | `--expert.inkling_draft_embed` | `PLI_INKLING_DRAFT_EMBED` or `PLI_EXPERT_INKLING_DRAFT_EMBED` | choix : raw | `norm` | `pli/families/inkling2/draft.py:31` |  |  | Inkling draft: norm reads normalized embeddings, raw the raw ones |
| `expert.lane_kernels` | experimental | `--lane-kernels`, `--expert.lane_kernels` | `PLI_EXPERT_LANE_KERNELS` | choix : auto/on/off | `auto` | `pli/cli_args.py:119` |  |  | lane kernels for Qwen3.8 dense (auto: on GPUs with tensor units) |
| `expert.lora_text` | experimental | `--expert.lora_text` | `PLI_LORA_TEXT` or `PLI_EXPERT_LORA_TEXT` | texte | vide | `pli/additions/lora_text.py:35` |  |  | folder of an mlx-lm text LoRA (adapters.safetensors) served without fusing it into the weights |
| `expert.minicpm5_draft_bits` | experimental | `--expert.minicpm5_draft_bits` | `PLI_MINICPM5_DRAFT_BITS` or `PLI_EXPERT_MINICPM5_DRAFT_BITS` | entier | `8` | `pli/families/minicpm5_moe/model.py:487` |  |  | MiniCPM5: bits of the DSpark draft model's layers (8; 0 keeps bf16) |
| `expert.minicpm5_draft_head_bits` | experimental | `--expert.minicpm5_draft_head_bits` | `PLI_MINICPM5_DRAFT_HEAD_BITS` or `PLI_EXPERT_MINICPM5_DRAFT_HEAD_BITS` | entier | `4` | `pli/families/minicpm5_moe/model.py:261` |  |  | MiniCPM5: bits of the copy of the output head the DSpark draft model uses (4) |
| `expert.minicpm5_lazy_absorb` | experimental | `--expert.minicpm5_lazy_absorb` | `PLI_MINICPM5_LAZY_ABSORB` or `PLI_EXPERT_MINICPM5_LAZY_ABSORB` | drapeau | `1` | `pli/families/minicpm5_moe/model.py:26` |  |  | MiniCPM5: rows of rounds without drafts are held back and given to the draft model in one batch before its next draft (1; 0 gives them every round, as before 04/12/2026) |
| `expert.minicpm5_rows` | experimental | `--expert.minicpm5_rows` | `PLI_MINICPM5_ROWS` or `PLI_EXPERT_MINICPM5_ROWS` | drapeau | `1` | `pli/families/minicpm5_moe/model.py:248` |  |  | MiniCPM5: row-exact decoding kernels for verification windows (1; 0 keeps mlx_lm's modules, one row a round) |
| `expert.mlx_float_xsum` | experimental | `--expert.mlx_float_xsum` | `PLI_MLX_FLOAT_XSUM` or `PLI_EXPERT_MLX_FLOAT_XSUM` | texte | vide | `pli/kernels/mlx_sums.py:27` |  |  | PLI's row kernels sum each lane's inputs as the installed MLX's one-row quantized matmul does: in bf16 runs up to MLX 0.32.3, in fp32 from 0.32.4. 1 or 0 forces fp32 or bf16 runs (tests, or an MLX build whose version says nothing). *[switches.md : reglage-fin]* |
| `expert.mlx_row_chunks` | experimental | `--expert.mlx_row_chunks` | `PLI_MLX_ROW_CHUNKS` or `PLI_EXPERT_MLX_ROW_CHUNKS` | drapeau | `1` | `pli/kernels/mlx_rows.py:45` |  |  | 1: few-row products of models run on MLX's own layers (LFM2-MoE) give each row its one-row bits: quantized products of 4 to 16 rows (MLX 0.32.5 tiles them, qmv_mma) cut into calls of 3 rows (2 on non-Ultra M1 to M3, 1 on M4 and newer), unquantized ones a row at a time. 0: MLX's own calls (the verify windows then stop where the load check finds a difference). *[switches.md : reglage-fin]* |
| `expert.models_dir` | experimental | `--expert.models_dir` | `PLI_MODELS_DIR` or `PLI_EXPERT_MODELS_DIR` | texte | vide | `pli/install/storage.py:34` |  |  | folder where PLI looks for and downloads models (empty: the default) |
| `expert.moe_rows` | experimental | `--expert.moe_rows` | `PLI_MOE_ROWS` or `PLI_EXPERT_MOE_ROWS` (`TF_MOE_ROWS`) | texte | `batched` | `pli/kernels/qwen/dense/v1/row_forward.py:288` |  |  | Qwen3.6 MoE rows: batched (one call for all rows) or rows (each alone) |
| `expert.old_keys` | experimental | `--expert.old_keys` | `PLI_OLD_KEYS` or `PLI_EXPERT_OLD_KEYS` | drapeau | `0` | `pli/compat_keys.py:401` | 27b (machine-specific) |  | 1: PLI also writes the French names of 7.6 next to the English ones (health, events, replies, files), for readers not yet moved to 7.7; 0 (default): English names only. The old names are read in any case |
| `expert.origine` | experimental | `--expert.origine` | `PLI_ORIGINE` or `PLI_EXPERT_ORIGINE` | drapeau | `1` | `pli/server/origin.py:23` |  |  | who sent each request and an excerpt, in memory only, for the dashboard (1); 0 keeps nothing |
| `expert.pairing_dir` | experimental | `--expert.pairing_dir` | `PLI_PAIRING_DIR` or `PLI_EXPERT_PAIRING_DIR` | chemin | `~/.config/pli/appairage` | `pli/pairing.py:47` |  |  | folder of the pairing keys and certificates (pli mobile, ants) |
| `expert.priority_aging_s` | experimental | `--expert.priority_aging_s` | `PLI_PRIORITY_AGING_S` or `PLI_EXPERT_PRIORITY_AGING_S` | reel | `0` | `pli/server/scheduler.py:103` |  |  | Seconds a level-3 (background) request may wait in the queue before it is served as level 2 (0: never). Taken from Rapid-MLX 1.1.0 (30 s) and Splash 1.7.2 (10 s): a steady stream of level-2 requests no longer keeps it waiting for ever. Order of admission only, same text; level 1 still goes first. *[switches.md : experimental]* |
| `expert.qwen4_load_bits` | experimental | `--expert.qwen4_load_bits` | `PLI_QWEN4_LOAD_BITS` or `PLI_EXPERT_QWEN4_LOAD_BITS` | entier | `4` | `pli/families/qwen4_exp/model.py:461` |  |  | Qwen4: an unquantized checkpoint is rounded at load to this many bits, MLX affine (4; 0 keeps it as stored, without the fused decode) |
| `expert.qwen4_load_group` | experimental | `--expert.qwen4_load_group` | `PLI_QWEN4_LOAD_GROUP` or `PLI_EXPERT_QWEN4_LOAD_GROUP` | entier | `64` | `pli/families/qwen4_exp/model.py:462` |  |  | Qwen4: group size of the rounding at load of an unquantized checkpoint (64) |
| `expert.read_after_summary` | experimental | `--expert.read_after_summary` | `PLI_READ_AFTER_SUMMARY` or `PLI_EXPERT_READ_AFTER_SUMMARY` | drapeau | `1` | `pli/server/single_read.py:36` |  |  | a long prompt that follows a summary by the client is read first among the long ones (1); 0 off |
| `expert.read_floor_gb` | experimental | `--expert.read_floor_gb` | `PLI_READ_FLOOR_GB` or `PLI_EXPERT_READ_FLOOR_GB` | reel | `4` | `pli/server/single_read.py:33` |  |  | below this free memory (GB), one long prompt reading at a time; short prompts still pass (0: off) |
| `expert.read_long` | experimental | `--expert.read_long` | `PLI_READ_LONG` or `PLI_EXPERT_READ_LONG` | reel | `8192` | `pli/server/single_read.py:32` |  |  | tokens left to read from which a prompt reading is long |
| `expert.read_once` | experimental | `--expert.read_once` | `PLI_READ_ONCE` or `PLI_EXPERT_READ_ONCE` | drapeau | `1` | `pli/server/single_read.py:31` |  |  | a long prompt that extends one being read waits for it, then resumes from its stored prefix (1); 0 off |
| `expert.read_slow_ratio` | experimental | `--expert.read_slow_ratio` | `PLI_READ_SLOW_RATIO` or `PLI_EXPERT_READ_SLOW_RATIO` | reel | `0.5` | `pli/server/single_read.py:34` |  |  | a chunk read under this share of the usual speed is slow |
| `expert.read_slow_s` | experimental | `--expert.read_slow_s` | `PLI_READ_SLOW_S` or `PLI_EXPERT_READ_SLOW_S` | reel | `30` | `pli/server/single_read.py:35` |  |  | seconds of slow chunks after which a reading is slowed (no new long reading meanwhile) |
| `expert.relayout` | recommande | `--expert.relayout` | `PLI_RELAYOUT` or `PLI_EXPERT_RELAYOUT` (`PLI_RANGE`) | drapeau | `0` | `pli/additions/relayout.py:39` | 27b `1` (nom ancien : PLI_RANGE) | m1-ultra/qwen3_5 `1` | 27B weights and scales re-laid out for the decode kernel; each matrix is checked at load (same bits required, else it keeps its layout). *[switches.md : stable]* |
| `expert.relayout_draft` | recommande | `--expert.relayout_draft` | `PLI_RELAYOUT_DRAFT` or `PLI_EXPERT_RELAYOUT_DRAFT` (`PLI_RANGE_BROUILLON`) | drapeau | `0` | `pli/additions/relayout.py:219` | 27b `1` (nom ancien : PLI_RANGE_BROUILLON) | m1-ultra/qwen3_5 `1` | Also relays out the draft's projections that read only the 8 rows of the block (q_proj, o_proj, gate, up, down, kernel_projection); each matrix checked at the same bits. Same drafts, same text. *[switches.md : stable]* |
| `expert.reseau_api_key` | experimental | `--expert.reseau_api_key` | `PLI_RESEAU_API_KEY` or `PLI_EXPERT_RESEAU_API_KEY` | texte |  | `pli/webui/__init__.py:19` |  |  | API key the server asks for (prefer PLI_RESEAU_API_KEY_FILE: a variable can be read by other processes) **To check : never read directly in src/ (mentioned : pli/webui/__init__.py:19).** |
| `expert.reseau_api_key_file` | experimental | `--expert.reseau_api_key_file` | `PLI_RESEAU_API_KEY_FILE` or `PLI_EXPERT_RESEAU_API_KEY_FILE` | texte |  | `pli/webui/__init__.py:19` |  |  | file holding the API keys the server asks for **To check : never read directly in src/ (mentioned : pli/webui/__init__.py:19).** |
| `expert.reseau_supervise` | experimental | `--expert.reseau_supervise` | `PLI_RESEAU_SUPERVISE` or `PLI_EXPERT_RESEAU_SUPERVISE` | texte |  | `pli/gen/parent.py:474` |  |  | Internal: marks the child run by a supervising parent; not to be set by hand **To check : never read directly in src/ (mentioned : pli/gen/parent.py:474).** |
| `expert.startup_cache` | experimental | `--expert.startup_cache` | `PLI_STARTUP_CACHE` or `PLI_EXPERT_STARTUP_CACHE` | texte | `0` | `pli/server/startup_cache.py:33` |  |  | PLI 5.6.3: startup measurements kept on disk, like pli serve --startup-cache on (1 or on; remeasure). Prefer the option: a PLI_* variable enters the settings fingerprint, so saved conversations would not be resumed. PLI_STARTUP_CACHE_DIR (default ~/.cache/pli/startup) holds one JSON file per key. *[switches.md : reglage-fin]* |
| `expert.startup_cache_dir` | experimental | `--expert.startup_cache_dir` | `PLI_STARTUP_CACHE_DIR` or `PLI_EXPERT_STARTUP_CACHE_DIR` | chemin | `~/.cache/pli/startup` | `pli/server/startup_cache.py:36` |  |  | folder of the startup cache (measures kept from one start to the next) |
| `expert.startup_load` | experimental | `--expert.startup_load` | `PLI_STARTUP_LOAD` or `PLI_EXPERT_STARTUP_LOAD` | texte |  | `pli/gen/multi.py:195` |  |  | multi: models started at launch, comma-separated (empty: none), for this start only; overrides [startup] load |
| `expert.startup_main` | experimental | `--expert.startup_main` | `PLI_STARTUP_MAIN` or `PLI_EXPERT_STARTUP_MAIN` | texte |  | `pli/gen/multi.py:182` |  |  | multi: main model at launch for this start only (main, last, none or an exclusive model); overrides [startup] main |
| `expert.startup_remeasure` | experimental | `--expert.startup_remeasure` | `PLI_STARTUP_REMEASURE` or `PLI_EXPERT_STARTUP_REMEASURE` | drapeau | `0` | `pli/server/startup_cache.py:35` |  |  | 1: measure again at start instead of reading the startup cache |
| `expert.stream_keepalive_s` | experimental | `--expert.stream_keepalive_s` | `PLI_STREAM_KEEPALIVE_S` or `PLI_EXPERT_STREAM_KEEPALIVE_S` | reel | `15` | `pli/server/http.py:493` |  |  | seconds between two keep-alive comments in a stream while nothing is written (0: none) |
| `expert.system_prefix` | experimental | `--expert.system_prefix` | `PLI_SYSTEM_PREFIX` or `PLI_EXPERT_SYSTEM_PREFIX` | texte | vide | `pli/server/messages.py:39` |  |  | Text put before the system message of chat requests (OpenAI, Responses, Anthropic); a request with none gets it as its system message. Not read by the choose route. Use: a served model's identity and role. Empty, the default: nothing added. |
| `expert.tiles_per_group` | recommande | `--expert.tiles_per_group` | `PLI_TILES_PER_GROUP` or `PLI_EXPERT_TILES_PER_GROUP` (`PLI_PAVES_PAR_GROUPE`) | entier | `2` | `pli/kernels/qwen/dense/v1/simd_qmm.py:14` | commun `1` (nom ancien : PLI_PAVES_PAR_GROUPE) | m1-ultra/qwen3_5 `1` | 8-row tiles per threadgroup in the exact row kernel (1 instead of the upstream engine's 2); same bits. *[switches.md : stable]* |
| `expert.tls_names` | experimental | `--expert.tls_names` | `PLI_TLS_NAMES` or `PLI_EXPERT_TLS_NAMES` | texte | vide | `pli/pairing.py:64` |  |  | names and addresses written in the TLS certificate, comma-separated (the clients check them) |
| `expert.tls_port` | experimental | `--expert.tls_port` | `PLI_TLS_PORT` or `PLI_EXPERT_TLS_PORT` | texte | vide | `pli/gen/multi.py:1364`<br>`pli/pairing.py:151` (+3) |  |  | port of the HTTPS listener (empty: no HTTPS) |
| `expert.v8` | recommande | `--expert.v8` | `PLI_V8` or `PLI_EXPERT_V8` | drapeau | `0` | `pli/kernels/qwen/dense/v1/qmm8.py:20` | 27b `1` | m1-ultra/qwen3_5 `1` | Kapitsa's 8-row verify GEMM for 4-bit, group-64 weights, for every call of at most 128 rows; row-exact (text can change against simd_qmm). *[switches.md : stable]* |
| `expert.v8_prep2` | recommande | `--expert.v8_prep2` | `PLI_V8_PREP2` or `PLI_EXPERT_V8_PREP2` | drapeau | `0` | `pli/kernels/qwen/dense/v1/qmm8.py:167` | 27b `1` | m1-ultra/qwen3_5 `1` | The 8-row tables of PLI_V8 prepared over ceil(G / 8) threadgroups per row instead of one; same computation: same bits. *[switches.md : stable]* |
| `expert.xf_bf16` | recommande | `--expert.xf_bf16` | `PLI_XF_BF16` or `PLI_EXPERT_XF_BF16` | drapeau | `0` | `pli/kernels/qwen/dense/v1/simd_qmm.py:21` | 27b `1` | m1-ultra/qwen3_5 `1` | Input fragments of the 2 to 8-row kernel stored as bf16 pairs instead of fp32 pairs; same bits, half the bytes read. *[switches.md : stable]* |

### JSON keys for generation (gen, gen.voix, gen.image, gen.video, gen.lora)

File passed via `PLI_GEN_CONFIG` (pli-gen.json) and files it names (voix, catalogues). `<nom>`: free name (family, model, voix, LoRA).

| Family | File | Key | Type | Read at | Example from repo | Production |
| --- | --- | --- | --- | --- | --- | --- |
| gen | pli-gen.json | `disk_read` | objet | `pli/gen/child_image.py:489`<br>`pli/gen/child_image.py:1019` | oui |  |
| gen | pli-gen.json | `disk_read.image` | drapeau | `pli/gen/child_image.py:224`<br>`pli/gen/child_image.py:225` | oui |  |
| gen | pli-gen.json | `disk_read.video` | drapeau | `pli/gen/child_video.py:246`<br>`pli/gen/child_video.py:247` | oui |  |
| gen | pli-gen.json | `families` | objet | `pli/gen/config.py:63`<br>`pli/gen/ollama.py:208` | oui | oui |
| gen | pli-gen.json | `families.<nom>.argv` | liste | `pli/gen/config.py:6`<br>`pli/gen/config.py:9` | oui | oui |
| gen | pli-gen.json | `families.<nom>.memory_gb` | entier | `pli/gen/child_audio.py:648`<br>`pli/gen/child_audio.py:1045` | oui | oui |
| gen | pli-gen.json | `families.<nom>.port` | entier | `pli/gen/child.py:37`<br>`pli/gen/config.py:7` | oui | oui |
| gen | pli-gen.json | `families.<nom>.relais_delai_s` | entier | `pli/gen/config.py:77` | oui | oui |
| gen | pli-gen.json | `families.<nom>.reserve_gb` | entier | `pli/gen/config.py:82`<br>`pli/gen/config.py:83` | non | oui |
| gen | pli-gen.json | `families.<nom>.sante_delai_s` | entier | `pli/gen/config.py:7`<br>`pli/gen/config.py:76` | oui | oui |
| gen | pli-gen.json | `families.<nom>.unload_delay_s` | entier | `pli/gen/config.py:75`<br>`pli/gen/config.py:80` | oui | oui |
| gen | pli-gen.json | `private_catalog` | texte | `pli/gen/config.py:201` | non | oui |
| gen | pli-gen.json | `reserve_gb` | entier | `pli/gen/config.py:82`<br>`pli/gen/config.py:83` | oui | oui |
| gen | pli-gen.json | `room_file` | texte | `pli/gen/config.py:165`<br>`pli/gen/config.py:166` | non | oui |
| gen | pli-gen.json | `room_wait_s` | entier | `pli/gen/config.py:169`<br>`pli/gen/config.py:170` | non | oui |
| gen | pli-gen.json | `swap_available_min_gb` | entier | `pli/gen/config.py:145`<br>`pli/gen/config.py:146` | non | oui |
| gen | pli-gen.json | `swap_threshold_mb` | entier | `pli/gen/config.py:143`<br>`pli/gen/config.py:144` | non | oui |
| gen | pli-gen.json | `video_parallel_general` | entier | `pli/gen/config.py:147`<br>`pli/gen/config.py:148` | non | oui |
| gen | pli-gen.json | `video_pause_voix` | drapeau | `pli/gen/config.py:153` | non | oui |
| gen | voix.json | `default` | objet | `pli/gen/child_audio.py:1036`<br>`pli/gen/child_audio.py:1113` | oui |  |
| gen | voix.json | `default.*` | texte | `pli/gen/child_audio.py:78`<br>`pli/gen/child_audio.py:80` | oui |  |
| gen | voix.json | `default.drama3` | texte | `pli/gen/child_audio.py:8`<br>`pli/gen/child_audio.py:72` | oui |  |
| gen | voix.json | `voice` | objet | `pli/gen/activity.py:43`<br>`pli/gen/child_audio.py:10` | oui | oui |
| gen | voix.json | `voice.<nom>.alias` | liste | `pli/gen/child_audio.py:79`<br>`pli/gen/child_audio.py:1049` | oui | oui |
| gen | voix.json | `voice.<nom>.directory` | texte | `pli/gen/child_audio.py:483`<br>`pli/gen/child_video.py:319` | non | oui |
| gen | voix.json | `voice.<nom>.lang_code` | texte | `pli/gen/child_audio.py:10`<br>`pli/gen/child_audio.py:13` | oui | oui |
| gen | voix.json | `voice.<nom>.memory_gb` | entier | `pli/gen/child_audio.py:648`<br>`pli/gen/child_audio.py:1045` | oui | oui |
| gen | voix.json | `voice.<nom>.model` | texte | `pli/gen/child_audio.py:82`<br>`pli/gen/child_audio.py:83` | oui | oui |
| gen | voix.json | `voice.<nom>.python` | texte | `pli/gen/child_audio.py:11`<br>`pli/gen/child_audio.py:486` | non | oui |
| gen | voix.json | `voice.<nom>.references` | liste | `pli/gen/child_audio.py:9`<br>`pli/gen/child_audio.py:13` | oui | oui |
| gen | voix.json | `voice.<nom>.repo` | texte | `pli/gen/child_audio.py:8`<br>`pli/gen/child_audio.py:13` | non | oui |
| gen | voix.json | `voice.<nom>.resident` | drapeau | `pli/gen/child_audio.py:786`<br>`pli/gen/child_audio.py:823` | non | oui |
| gen | voix.json | `voice.<nom>.threads` | entier | `pli/gen/child_audio.py:486` | non | oui |
| gen | voix.json | `voice.<nom>.voice` | texte | `pli/gen/activity.py:43`<br>`pli/gen/child_audio.py:10` | oui | oui |
| gen.image | catalogue-image.json | `default` | texte | `pli/gen/child_audio.py:1036`<br>`pli/gen/child_audio.py:1113` | oui | oui |
| gen.image | catalogue-image.json | `models` | objet | `pli/gen/child_image.py:231`<br>`pli/gen/child_image.py:476` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.cache_limit_gb` | entier | `pli/gen/child_image.py:1119`<br>`pli/gen/child_image.py:1231` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.class` | texte | `pli/gen/child_image.py:237`<br>`pli/gen/child_image.py:248` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.edit_guidance` | reel | `pli/gen/child_image.py:250`<br>`pli/gen/child_image.py:251` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.edit_memory_gb` | entier | `pli/gen/child_image.py:241`<br>`pli/gen/child_image.py:662` | non | oui |
| gen.image | catalogue-image.json | `models.<nom>.edit_steps` | entier | `pli/gen/child_image.py:244`<br>`pli/gen/child_image.py:245` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.guidance` | reel | `pli/gen/child_image.py:34`<br>`pli/gen/child_image.py:64` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.low_ram` | drapeau | `pli/gen/child_image.py:35`<br>`pli/gen/child_image.py:268` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.memory_gb` | entier | `pli/gen/child_audio.py:648`<br>`pli/gen/child_audio.py:1045` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.paquet` | texte | `pli/gen/child_image.py:273`<br>`pli/gen/child_image.py:1202` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.path` | texte | `pli/gen/child_image.py:239`<br>`pli/gen/child_image.py:295` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.precision` | texte | `pli/gen/child_image.py:270`<br>`pli/gen/child_image.py:1155` | non | oui |
| gen.image | catalogue-image.json | `models.<nom>.quantize` | entier | `pli/gen/child_image.py:34`<br>`pli/gen/child_image.py:261` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.release_encoder` | drapeau | `pli/gen/child_image.py:1121` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.scheduler` | texte | `pli/gen/child_image.py:256`<br>`pli/gen/child_image.py:314` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.size` | texte | `pli/gen/child_image.py:258`<br>`pli/gen/child_image.py:320` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.steps` | entier | `pli/gen/child_image.py:277`<br>`pli/gen/child_image.py:504` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.stream_depth` | entier | `pli/gen/child_image.py:291`<br>`pli/gen/child_image.py:292` | oui |  |
| gen.image | catalogue-image.json | `models.<nom>.stream_disk` | drapeau | `pli/gen/child_image.py:263`<br>`pli/gen/child_image.py:264` | oui |  |
| gen.image | catalogue-image.json | `models.<nom>.stream_memory_gb` | entier | `pli/gen/child_image.py:289`<br>`pli/gen/child_image.py:654` | oui |  |
| gen.image | catalogue-image.json | `models.<nom>.surface_min` | entier | `pli/gen/child_image.py:286`<br>`pli/gen/child_image.py:1410` | oui |  |
| gen.image | catalogue-image.json | `models.<nom>.targets` | liste | `pli/gen/child_image.py:259`<br>`pli/gen/child_image.py:317` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.targets.[].model` | texte | `pli/gen/child_audio.py:82`<br>`pli/gen/child_audio.py:83` | oui | oui |
| gen.image | catalogue-image.json | `models.<nom>.targets.[].source` | texte | `pli/gen/child_image.py:36`<br>`pli/gen/child_image.py:1732` | oui | oui |
| gen.video | catalogue-video.json | `cache_go` | entier | `pli/gen/child_video.py:56`<br>`pli/gen/child_video.py:73` | oui | oui |
| gen.video | catalogue-video.json | `cache_merges` | texte | `pli/gen/child_video.py:314`<br>`pli/gen/child_video.py:522` | oui | oui |
| gen.video | catalogue-video.json | `default` | texte | `pli/gen/child_audio.py:1036`<br>`pli/gen/child_audio.py:1113` | oui | oui |
| gen.video | catalogue-video.json | `fusion` | objet | `pli/gen/child_video.py:30`<br>`pli/gen/child_video.py:66` | oui | oui |
| gen.video | catalogue-video.json | `fusion.margin_gb` | entier | `pli/gen/child_video.py:317`<br>`pli/gen/child_video.py:581` | oui | oui |
| gen.video | catalogue-video.json | `fusion.python` | texte | `pli/gen/child_audio.py:11`<br>`pli/gen/child_audio.py:486` | oui | oui |
| gen.video | catalogue-video.json | `fusion.script` | texte | `pli/gen/child_video.py:65`<br>`pli/gen/child_video.py:74` | oui | oui |
| gen.video | catalogue-video.json | `fusion.size_gb` | entier | `pli/gen/child_video.py:316`<br>`pli/gen/child_video.py:543` | oui | oui |
| gen.video | catalogue-video.json | `fusions` | liste | `pli/gen/child_video.py:54`<br>`pli/gen/child_video.py:73` | oui | oui |
| gen.video | catalogue-video.json | `h3` | texte | `pli/gen/child_video.py:69`<br>`pli/gen/child_video.py:70` | oui | oui |
| gen.video | catalogue-video.json | `lora_native` | objet | `pli/gen/child_video.py:304`<br>`pli/gen/child_video.py:503` | oui | oui |
| gen.video | catalogue-video.json | `lora_native.directory` | texte | `pli/gen/child_audio.py:483`<br>`pli/gen/child_video.py:319` | oui | oui |
| gen.video | catalogue-video.json | `lora_native.python` | texte | `pli/gen/child_audio.py:11`<br>`pli/gen/child_audio.py:486` | oui |  |
| gen.video | catalogue-video.json | `lora_native.script` | texte | `pli/gen/child_video.py:65`<br>`pli/gen/child_video.py:74` | oui |  |
| gen.video | catalogue-video.json | `merges_dir` | texte | `pli/gen/child_video.py:313`<br>`pli/gen/child_video.py:528` | oui | oui |
| gen.video | catalogue-video.json | `models` | objet | `pli/gen/child_image.py:231`<br>`pli/gen/child_image.py:476` | oui | oui |
| gen.video | catalogue-video.json | `models.<nom>.memory_gb` | entier | `pli/gen/child_audio.py:648`<br>`pli/gen/child_audio.py:1045` | oui | oui |
| gen.video | catalogue-video.json | `models.<nom>.path` | texte | `pli/gen/child_image.py:239`<br>`pli/gen/child_image.py:295` | oui | oui |
| gen.video | catalogue-video.json | `models.<nom>.resident_memory_gb` | entier | `pli/gen/child_video.py:262`<br>`pli/gen/child_video.py:480` | oui | oui |
| gen.video | catalogue-video.json | `ssd_streaming` | drapeau | `pli/gen/child_video.py:5`<br>`pli/gen/child_video.py:69` | oui | oui |
| gen.lora | catalogue-image.json | `lora` | objet | `pli/gen/activity.py:43`<br>`pli/gen/activity.py:52` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.base` | liste | `pli/gen/child_image.py:63`<br>`pli/gen/child_image.py:297` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.edit_only` | drapeau | `pli/gen/child_image.py:309`<br>`pli/gen/child_image.py:311` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.force` | reel | `pli/gen/child_image.py:63`<br>`pli/gen/child_image.py:515` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.guidance` | reel | `pli/gen/child_image.py:34`<br>`pli/gen/child_image.py:64` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.path` | texte | `pli/gen/child_image.py:239`<br>`pli/gen/child_image.py:295` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.scheduler` | texte | `pli/gen/child_image.py:256`<br>`pli/gen/child_image.py:314` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.steps` | entier | `pli/gen/child_image.py:277`<br>`pli/gen/child_image.py:504` | oui | oui |
| gen.lora | catalogue-image.json | `lora.<nom>.targets` | liste | `pli/gen/child_image.py:259`<br>`pli/gen/child_image.py:317` | oui |  |
| gen.lora | catalogue-image.json | `lora.<nom>.targets.[].model` | texte | `pli/gen/child_audio.py:82`<br>`pli/gen/child_audio.py:83` | oui |  |
| gen.lora | catalogue-image.json | `lora.<nom>.targets.[].source` | texte | `pli/gen/child_image.py:36`<br>`pli/gen/child_image.py:1732` | oui |  |
| gen.lora | catalogue-video.json | `lora` | objet | `pli/gen/activity.py:43`<br>`pli/gen/activity.py:52` | oui | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.base` | liste | `pli/gen/child_image.py:63`<br>`pli/gen/child_image.py:297` | oui | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.defaults` | objet | `pli/gen/child_image.py:319`<br>`pli/gen/child_image.py:528` | non | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.defaults.seconds` | entier | `pli/gen/child_video.py:293`<br>`pli/gen/child_video.py:388` | non | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.defaults.size` | texte | `pli/gen/child_image.py:258`<br>`pli/gen/child_image.py:320` | non | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.force` | reel | `pli/gen/child_image.py:63`<br>`pli/gen/child_image.py:515` | oui | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.mode` | texte | `pli/gen/child_video.py:71`<br>`pli/gen/child_video.py:286` | oui | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.path` | texte | `pli/gen/child_image.py:239`<br>`pli/gen/child_image.py:295` | oui | oui |
| gen.lora | catalogue-video.json | `lora.<nom>.steps` | entier | `pli/gen/child_image.py:277`<br>`pli/gen/child_image.py:504` | oui | oui |

### Statuts

| Status | Settings | Of which deployed in reference production |
| --- | --: | --: |
| recommande | 131 | 93 |
| experimental | 233 | 0 |
| obsolete | 3 | 0 |

Doubtful cases (marked « (?) » in the tables): proposed status, to be confirmed.

- `modele.tool_grammar` (`PLI_TOOL_GRAMMAR`): proposed **recommande**; in production, but docs/switches.md classes it « reglage-fin ».
- `brouillons.falcon_tokens` (`PLI_FALCON_TOKENS`): proposed **recommande**; in production, but docs/switches.md classes it « experimental ».
- `brouillons.falcon_tokens_days` (`PLI_FALCON_TOKENS_DAYS`): proposed **recommande**; in production, but docs/switches.md classes it « experimental ».
- `cache.disk_reply_end` (`PLI_DISK_REPLY_END`): proposed **recommande**; in production, but docs/switches.md classes it « reglage-fin ».
- `cache.spill_background` (`PLI_SPILL_BACKGROUND`): proposed **recommande**; in production, but docs/switches.md classes it « reglage-fin ».
- `parallele.admit_by_work` (`PLI_ADMIT_BY_WORK`): proposed **recommande**; in production, but docs/switches.md classes it « experimental ».
- `attention.attec` (`PLI_ATTENTION_ATTEC`): proposed **recommande**; in production, but only as a fallback (another setting is used first).
- `attention.s3b_rows` (`PLI_S3B_ROWS`): proposed **recommande**; in production, but docs/switches.md classes it « reglage-fin ».
- `gen.garde_journal` (`PLI_GEN_GARDE_JOURNAL`): proposed **recommande**; in production, but only used for logging or capturing (no effect on computation).
- `journal.checkpoint_log` (`PLI_CHECKPOINT_LOG`): proposed **recommande**; in production, but docs/switches.md classes it « experimental ».
- `journal.copy_log` (`PLI_COPY_LOG`): proposed **recommande**; in production, but docs/switches.md classes it « experimental ».
- `journal.events` (`PLI_EVENTS`): proposed **recommande**; in production, but only used for logging or capturing (no effect on computation).
- `journal.log_times` (`PLI_LOG_TIMES`): proposed **recommande**; in production, but only used for logging or capturing (no effect on computation).
- `journal.trace_dir` (`PLI_TRACE_DIR`): proposed **recommande**; in production, but only used for logging or capturing (no effect on computation).

### Dead, duplicate or inconsistent settings (automatic survey)

- `cache.snapshots_budget_gb` (`PLI_SNAPSHOTS_BUDGET_GB`) : never read directly in src/ (mentioned : pli/additions/code_key.py:78, pli/install/storage.py:55).
- `memoire.mlx_max_mb_per_buffer` (`MLX_MAX_MB_PER_BUFFER`) : never read directly in src/ (read by MLX).
- `memoire.mlx_max_ops_per_buffer` (`MLX_MAX_OPS_PER_BUFFER`) : never read directly in src/ (read by MLX).
- `attention.per_row` (`PLI_ATTENTION_PER_ROW`) : different types depending on the location: drapeau, entier.
- `gen.etages` (`PLI_GEN_ETAGES`) : never read directly in src/ (mentioned : pli/gen/supervisor.py:1154).
- `gen.garde_noms` (`PLI_GEN_GARDE_NOMS`) : different types depending on the location: drapeau, texte.
- `taches.prune_cap_gb` (`PLI_TASKS_PRUNE_CAP_GB`) : different defaults depending on the location: '', '60.0'.
- `reseau.api_key` (`--api-key`) : variable derived from key (PLI_RESEAU_API_KEY) already taken by expert.reseau_api_key : not accepted.
- `reseau.api_key_file` (`--api-key-file`) : variable derived from key (PLI_RESEAU_API_KEY_FILE) already taken by expert.reseau_api_key_file : not accepted.
- `reseau.supervise` (`--supervise`) : variable derived from key (PLI_RESEAU_SUPERVISE) already taken by expert.reseau_supervise : not accepted.
- `journal.log_times` (`PLI_LOG_TIMES`) : different defaults depending on the location: '', '0'.
- `expert.config` (`PLI_CONFIG`) : different types depending on the location: chemin, drapeau, texte.
- `expert.free_margin_gb` (`PLI_FREE_MARGIN_GB`) : never read directly in src/ (mentioned : pli/install/storage.py:51).
- `expert.reseau_api_key` (`PLI_RESEAU_API_KEY`) : never read directly in src/ (mentioned : pli/webui/__init__.py:19).
- `expert.reseau_api_key_file` (`PLI_RESEAU_API_KEY_FILE`) : never read directly in src/ (mentioned : pli/webui/__init__.py:19).
- `expert.reseau_supervise` (`PLI_RESEAU_SUPERVISE`) : never read directly in src/ (mentioned : pli/gen/parent.py:474).

<!-- fin inventaire -->
