# PLI without llama-swap (`--multi`)

Step 1 of the PLI 6 work, 18/11/2026, written on the `sans-llamaswap` branch. Without `--multi`, PLI behaves exactly as
in 5.8.0.

## Goal

llama-swap used to hold c3po's port 8080, check the API key, route by model name, start and stop the engines, and answer
the `/running`, `/unload` and `/upstream/...` routes the scripts read. Behind it, three stages carried the 27B:
`relais.py` (port 10002), the PLI parent `--supervise` (11002) and the child model (12002).

`pli serve MODEL ... --multi CONFIG.toml` puts **a single PLI parent process on the public port** that does all of this.

```
clients (Hermes, Shyrka, coding agents, scripts)
        │  http://c3po:8080  + API key (Bearer or x-api-key)
        ▼
┌──────────────────────────── PLI parent (--multi) ────────────────────────────┐
│ key on every route · routing by name/alias · rewrites (filters)              │
│ /running /unload /api/models/unload[/m] /upstream/<m>/... /v1/models /health │
│                                                                              │
│  gate with priorities 1/2/3  ──►  27B: PLI child (internal port 12002)       │
│  generation supervisor           set aside for image/voice/video, resumed    │
│  (unchanged, as --supervise)                                                 │
│                                                                              │
│  direct relay (no gate) ──────►  router: supervised external process         │
│                                  (mlx_lm.server, internal port 10001)        │
└──────────────────────────────────────────────────────────────────────────────┘
```

## What each part does

**1. Two supervised models.**
- The 27B is the model of the command line: the child and the supervisor of `--supervise` (`gen/parent.py`,
  `gen/child.py`, `gen/gate.py`), unchanged. `--multi` implies `--supervise`.
- The other models are described in the TOML (`[[modele]]`): either `type = "externe"` (a command, an internal port, a
  health route: `mlx_lm.server` at the time), or `type = "pli"` (a PLI child, for instance the `lfm2_moe` family: PLI
  builds the line `python -m pli serve MODEL ARGS --host 127.0.0.1 --port N`). Code: `gen/external.py`.
- **Independence**: setting the 27B aside (image, voice or video generation) neither stops nor touches the router, and
  the other way round. One exception, chosen in writing: `avec_principal = true` on a model stops it with the 27B and
  restarts it with it (an explicit memory decision; off by default).
- An external process is started in its own session, with a minimal environment (PATH, HOME, LANG, TMPDIR, USER + the
  `env` table of the TOML): the `PLI_*` and `MLX_*` set for the 27B do not leak into `mlx_lm`. Its pid is written in
  `dossier_etat`: a parent killed without warning leaves no orphan (it is stopped at the next start).
- An external process that dies is started again at once. After three failed starts in a row it is given up until the
  next request, **without stopping the parent** (only a failure of the 27B stops the parent, as in 5.8.0). A request for a
  stopped model loads it on demand and waits (`attente_chargement_s`, 900 s), then 503 with `Retry-After`.
- PLI 7.2.1: `memoire_go` (GB it needs, 0 by default) is compared with the free memory minus the reading floor before a
  start, and `arret_inactif_s` stops it after that many seconds without a request.

**2. Routing and rewrites** (`gen/multi.py`, `gen/filters.py`).
- The name comes from the `model` field of the JSON body; names and aliases of the config. No name: the 27B. Unknown
  name: 400, nothing sent.
- `[principal.parametres.<requested name>]` = llama-swap's `filters.setParamsByID`: dotted keys
  (`"chat_template_kwargs.enable_thinking" = false`), a `?` at the end of a key = "only if the request does not carry it"
  (same rules as llama-swap's documentation: `0`, `false`, `""`, `null` count as set; the `model` field is never
  touched). `nom_amont` replaces the name sent to the server (the router's `useModelName: default_model`).
- `fondre_system` (true for the 27B) and `rappel_fichier` take over `relais.py` for `/v1/messages`: `system` messages in
  the middle of a conversation are merged into the previous user turn; the reminder line is added as long as the file
  `rappel.actif` exists. `relais.py` is no longer needed.
- The stream (SSE) is relayed byte for byte, without a buffer, with the same cut on silence as
  `--supervise-idle-timeout`.

**3. API key.** `--api-key-file` (the `llama.key` file, mode 600, one line) as for PLI. Unlike the general server,
**every** route is protected (`/running`, `/unload`, `/upstream`, `/health`...), as with llama-swap: without it `/unload`
would be open. `Authorization: Bearer` and `x-api-key` work; refusal: 401, JSON
`{"src":"pli","error":{"message":"unauthorized: invalid or missing API key","type":"authentication_error","param":null,"code":"unauthorized"}}`.
The internal 27B child (127.0.0.1) does not receive the key options.

**4. Routes the scripts read** (forms checked on the llama-swap in service on 18/11/2026 by read-only calls, and in its
code, repository `mostlygeek/llama-swap`, `internal/server/api.go`):

| Route | Reply |
| --- | --- |
| `GET /running` | `{"running":[{"model","state","cmd","proxy","ttl","name","description"}]}`, **compact JSON** (the `grep '"state":"ready"'` of `commun-pli.sh` depends on it), sorted by model. States: `ready`, `starting`, `stopping`. A stopped model is not listed. |
| `GET /unload`, `POST /api/models/unload` | stop everything; `OK` (text) / `{"msg":"ok"}` |
| `POST /api/models/unload/<model or alias>` | one model; `OK`, or 404 `model not found` |
| `GET /upstream/<model or alias>/<path>` (and POST) | the path is sent as is to the model's server (loaded if needed). For the 27B, `/health` is the parent's (`live`, `gen`, `general_etat`, 503 before the first load): it is what `occupe()` reads |
| `/upstream/aiguilleur/slots` | 404, as `mlx_lm.server` (counted "not busy" by the scripts) |
| `GET /v1/models` | every name and alias, with `status` loaded / not loaded |
| `GET /health` | `OK` (text) |

The 27B stays `ready` in `/running` while a generation holds it aside, as llama-swap showed it (the parent answers):
`occupe()` sees it through `general_etat.etat` (`de_cote`, `reprise`) and through `en_attente`.

**5. `--supervise` behaviour kept**: gate with priorities (Shyrka 1, a person 2, background 3), set-aside for a
generation short of memory, wait for the running requests (`attente_requetes_s`), resume when no generation holds the
room any more, requests kept in the gate meanwhile. A requested `/unload` is different: it closes the gate, stops the
27B (waiting for the requests, `decharge_attente_s`, 300 s, else 503) and **loads it again at the next request**, as
llama-swap did.

**6. Started by launchd, simple rollback.** The `fr.fenix.protocole` service does not change (same label, same plist,
same sudo rights: `kickstart -k` still works). What changes is what `~/serveurs/protocole/lancer.sh` starts:

- switch: `cp lancer.sh lancer.sh.llama-swap`, then `lancer.sh` = `docs/multi.lancer.exemple.sh` (it reads `pli.env`,
  `pli-27b.env`, then runs `pli serve MODEL ... --multi multi.toml --api-key-file llama.key --host 0.0.0.0 --port 8080`),
  then `sudo launchctl kickstart -k system/fr.fenix.protocole`;
- rollback: `cp lancer.sh.llama-swap lancer.sh`, the same `kickstart -k`. llama-swap's `config.yaml` stays as it is, the
  old scripts (`pli.sh`, `lfm.sh`) too: the rollback puts back exactly the state before.

## Remaining differences in behaviour

1. **Loading state**: llama-swap (`sendLoadingState: true`) sends a loading state in the streams while a model starts.
   Here the request waits silently (in the gate for the 27B, up to 3600 s; 900 s for an external model). A client with a
   short timeout may give up. Lead: send a patience SSE.
2. **Groups and swapping**: llama-swap can unload one model to load another (exclusive group). Here one main PLI model,
   plus independent external ones. Serving a second large PLI model in turns is not done (next step).
3. **Restart**: an external process that dies is started again at once (llama-swap waited for the next request); a POST
   running at that moment gets a 502 and is never replayed.
4. **Nothing of llama-swap's interface**: `/ui`, `/logs`, `/api/events`, `/metrics`, `/api/models/pause|resume`,
   `/api/activity`.
5. **Key**: Basic is not handled; header `WWW-Authenticate: Bearer` instead of `Basic realm`.
6. **`/v1/models`**: same ids and aliases, but `owned_by` = `pli` and `meta.pli` in place of `meta.llamaswap`.
7. **Unknown name**: 400 `could not find real modelID for X`; llama-swap's exact form was not checked. No name: the 27B
   (llama-swap refuses).
8. **`/unload` during a generation that holds the 27B aside**: the supervisor starts it again at the end of the
   generation. In practice `decharger()` already waits for `occupe` to be 0 before calling `/unload`.
9. **Logs**: no more `proxy,upstream` output from llama-swap. The parent writes on its output (`protocole.log`); the 27B
   child inherits that output; an external model can have `journal = "file"`.
10. **Stop**: launchd leaves 20 s before SIGKILL by default; the 27B needs up to 90 s to write its conversations. Always
    `/unload` before `kickstart` (`decharger` already does); recommended: `ExitTimeOut` 150 in the plist (sudo, once).
11. **Ports**: 10001, 10002, 11002, 12002 no longer serve the same way (the router on 10001 with the example TOML; the
    27B child on `service.enfant.port`, 12002 in `pli-gen-sup.json`).

## What the scripts had to change

- `commun-pli.sh`: `clients()` (`pgrep -x llama-swap` + `lsof` of port 8080): give the parent's pid
  (`pgrep -f 'pli serve.*--multi'`). `decharger()`: wait for `{"running":[]}` from `/running` instead of
  `pgrep -f "pli serve"` (the parent stays alive: the pattern would never drop to zero). `orphelins()` /
  `tuer_orphelins()`: the `pli.sh` / `modele.sh` patterns are obsolete.
- `coupure-c3po.sh` (r2d2): the same `clients()`, and the line
  `pgrep -f "llama-swap -config|--port 100[0-9][0-9]|pli serve|protocole/relais.py"` to replace with an empty
  `/running`.
- Dashboard: `direct-c3po.py` (`pgrep -f "llama-swap -config"`, `tail -F` of llama-swap's log, pid of the llama-server
  child), `maj-moteurs-c3po.py` (type `llama-swap`, pattern `llama-swap -config`, role "protocole"). `/running` and
  `/upstream/<m>/health` need nothing.
- Nothing to change: Hermes (`base_url http://c3po:8080/v1`), `shyrka-api.py` (model `expert`, `/v1/completions` to the
  router), `proto_ok`, `modele_pret`, `relancer_service`, `occupe`.
- To stop at the switch: `relais.py` (replaced); `pli.sh 27b` and `lfm.sh` are no longer started by llama-swap (`lfm.sh`
  can stay the router's command).

## Proposed copies of the scripts

`deploiement/sans-llamaswap/`: a modified copy of each script, with its readable `.diff` against the original read on
18/11/2026. Each copy keeps the old method as a fallback: `est_pli` (the process listening on the port of `$U` has
`--multi` in its command line) chooses; llama-swap present or nobody listening = the old behaviour.

- `commun-pli.sh` (c3po, `~/serveurs/protocole/`): `clients()` (pid of the port's listener), `decharger()` (waits for
  `{"running":[]}` when PLI answers). `orphelins()` / `tuer_orphelins()` unchanged (the `pli.sh` / `modele.sh` patterns:
  irrelevant with PLI, they find nothing; an external model's orphan is taken back through PLI's pid file).
- `coupure-c3po.sh` (r2d2, `banc/`): has neither `clients()` nor `orphelins()` (unlike what the previous section says);
  adapted: `couper()` waits for an empty `/running` after `/unload` when PLI answers (the 27B writes its conversations for
  up to 90 s, launchd leaves only 20 s), process patterns added (`serve .*--multi`) without removing any.
- `direct-c3po.py`: `pgrep -x llama-swap` (the `pgrep -f` found itself in the SSH line), pid of the PLI parent without
  llama-swap, `RE_PORT` that leaves out the `--multi` parent (its `/health` needs the key) but keeps its children.
- `maj-moteurs-c3po.py`: `protocole_pli()`; with PLI on 8080, the llama-swap line is no longer updated nor restarted.

Rehearsal (queue passage `pli-multi-repet`, r2d2's banc/): see `pli-multi-repet.sh`.

## The TOML file

See `docs/multi.exemple.toml` (a translation of the former `config.yaml`). Keys: `[multi]` (`attente_chargement_s`,
`decharge_attente_s`, `rappel_fichier`, `dossier_etat`), `[principal]` (`nom`, `alias`, `titre`, `description`,
`parametres`, `fondre_system`, `nom_amont`), `[[modele]]` (`nom`, `alias`, `type`, `port`, `commande` or
`modele`+`args`, `sante`, `env`, `journal`, `nom_amont`, `charger_au_demarrage`, `avec_principal`, `attente_pret_s`,
`arret_s`, `echecs_max`, `memoire_go`, `arret_inactif_s`).

## Tests (without a model)

`tests/test_gen_multi.py`: a fake 27B (`tests/gen_fake_general.py`, the parent's child) and a fake OpenAI server
(`tests/gen_fake_openai.py`, external). Covers: routing by name and alias, unknown name, key refused/accepted on every
route (no `/unload` run without the key), forms of `/running`, `/v1/models`, `/upstream/...`, SSE stream without a
buffer, external process killed (kill -9, dead in the middle of a request, one that does not start), orphan of a killed
parent, minimal environment, set-aside of the 27B that does not touch the router (and `avec_principal`), global `/unload`
and by alias, load on demand, wait for requests, parameters by alias, `system` merge, filters alone, config errors, full
process with a key file and a clean stop on SIGTERM. `tests/test_external_memory.py`: the memory rule of 7.2.1.

Not tested (needs the real pieces): the real 27B, the real `mlx_lm.server`, launchd, the queue and dashboard scripts
against the new server, the 27B's memory with the router resident, a real client (Hermes, Claude Code) end to end.

## Switch plan (as proposed on 18/11/2026)

1. Dry run without touching production, once the queue has no passage that cuts production: start the parent on port
   8081 with a copy of `multi.toml` (router on 10101) and the test `PLI_GEN_CONFIG`, **a very small model in place of the
   27B** (no room for two 27B), and replay `commun-pli.sh` by hand (`occupe`, `decharger`, `modele_pret`) against port 8081.
2. Adapt the scripts of the previous section (keeping the old patterns as a fallback while llama-swap can come back).
3. A short window, production idle: `decharger`, replace `lancer.sh`, `kickstart -k`, wait for `/running` = two `ready`,
   a 4-token request on `expert` and on `aiguilleur`, `occupe` = 0, a `/v1/audio/speech` (set-aside then resume), a
   Claude Code and a Hermes conversation.
4. Rollback if a point fails: put back `lancer.sh.llama-swap`, `kickstart -k`, check `/running`. The 27B's conversations
   (`--snapshot-dir`) are the same in both modes.
