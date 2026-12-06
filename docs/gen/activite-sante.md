# What voice, image and video generations are doing (`/health` and events)

PLI 5.8.4. Source: `src/pli/gen/activity.py` (the class), copied into `child_audio.py` and
`child_image.py` (standalone children); used by `child_video.py` and read by `superviseur.etat_general()`.

## `/health`, key `gen`, one entry per family (`audio`, `image`, `video`)

Unchanged: `etat`, `pid`, `dernier_usage`, `memoire_octets`, `modele` (name asked by the client), `actifs`. Added:

| key | meaning |
|---|---|
| `etat` | `arrete`, `demarrage` (launch: room making then process), `chargement` (weights), `fusion_lora`, `calcule`, `pret` |
| `tache` | `synthese`, `transcription`, `image`, `retouche`, `video`: the request in progress, else the last one |
| `modele_reel`, `modele_chemin` | what the child really has loaded (`drama3`, `kokoro`, `qwen3-asr-0.6b`, `qwen21`, `minimax-h3`) and its short path or repository; `null` if nothing is loaded |
| `voix` | voice of a synthesis (name of the voice catalogue) |
| `lora` | names of the LoRA applied (video: those of the job) |
| `etape` | `{"nom", "fait", "total"}` or `null`; `total` is `null` when unknown |
| `depuis` | epoch of the start of the current state |
| `activite_age_s` | only if the child did not answer: its last reading (at most 30 s old) is shown, with its age |

Steps by family: voice `poids` (n of N batches), `preparation` (Drama 3: codec and reference voice), `trames` (Drama 3 frames) or
`segments` (Kokoro, Qwen3-TTS); transcription: none; image `poids`, `lora` (n of N files), `encodage`, `diffusion` (n of N steps),
`decodage`; video `telechargement`, `lora`, `fusion`, then the phases of h3 (`load transformer core`, `refine text`, `denoise`...).
Image: the state is `fusion_lora` while mflux applies the LoRA (two of its functions are wrapped during the loading);
`chargement` comes back for the rest of the loading.

`/health` does not take the family lock: while a child starts or loads, it answers at once (the supervisor asks each child
`GET /activite` with a 0.4 s timeout, in parallel, and reuses a reading for 0.15 s; a request that ends makes the next reading fresh).

## Events (`PLI_EVENTS`, same file and format as the text events)

One line per stage of a request: `gen_arrival` (supervisor: `modele_demande`, the name asked), `gen_load_start`, `gen_load_end`
(`duree`), `gen_lora_start`, `gen_lora_end` (`duree`), `gen_start`, `gen_step` (`etape`, at most one a second),
`gen_done` (`duree`, `octets`; image also `largeur`, `hauteur`, `etapes`), `gen_cancelled`, `gen_failed` (`type`),
`gen_refused` (`type`: `memoire`...). Common fields: `t`, `m` (= `modele_reel`), `a`, `req` (`gen-...`, the supervisor passes it
to the child in the `X-PLI-Req` header; a video job keeps it), `famille`, `tache`, `modele_reel`, `lora`. Never the text of a
request. Readings (GET) write nothing.

## Example

`gen.image` during the loading of Qwen-Image 2.1 with a LoRA, then during the diffusion (shape of the real answers; values illustrative):

```json
{"etat": "fusion_lora", "pid": 41234, "dernier_usage": 1795037000.1, "memoire_octets": 12884901888, "modele": "qwen21", "actifs": 1,
 "tache": "image", "modele_reel": "qwen21", "modele_chemin": "Qwen-Image-2.1-mflux-8bit", "voix": null,
 "lora": ["lightning-v1"], "etape": {"nom": "lora", "fait": 0, "total": 1}, "depuis": 1795037012.4}

{"etat": "calcule", "pid": 41234, "dernier_usage": 1795037000.1, "memoire_octets": 12884901888, "modele": "qwen21", "actifs": 1,
 "tache": "image", "modele_reel": "qwen21", "modele_chemin": "Qwen-Image-2.1-mflux-8bit", "voix": null,
 "lora": ["lightning-v1"], "etape": {"nom": "diffusion", "fait": 3, "total": 4}, "depuis": 1795037031.9}
```

An event line:

```json
{"t":1795037040.2,"m":"qwen21","a":"gen_done","req":"gen-3f9c1a7b20de","famille":"image","tache":"image","modele_reel":"qwen21","lora":["lightning-v1"],"duree":41.3,"octets":612345,"largeur":512,"hauteur":512,"etapes":4}
```
