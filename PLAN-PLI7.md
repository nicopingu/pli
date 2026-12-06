# PLI 7 plan

Branch `pli-7` (from `pli-6` at 6.1.4, f86c0d0). Version 7.0.0 carries the 6.2 content and the PLI 7 scope agreed on
24/11/2026, delivered in the night of 25 to 26/11/2026 without benches (the bench queue was busy with Heretic-MLX):
everything below is checked by functional tests only, unless a measurement is named.

## Delivered in 7.0.0

| Part | What | Checked by |
| --- | --- | --- |
| 6.2 | Router classifies in the background, the main model answers every turn (`aiguillage_mode = "classer"`); image, voice or video route warms that engine if it fits as is | unit tests; pose test (all turns served by the 27B, decisions journaled) |
| 6.2 | Canvas of an image chosen by the request (`canvas`), every image engine; page try space; Hermes `image-c3po --toile` | unit tests |
| 6.2 (P2) | `POST /v1/pli/prefill` and the Hermes plugin `pli-prefill` | unit tests; pose test |
| 6.2 | Voice marked `residente` wired while loaded (the router is already wired at load) | unit tests |
| 6.2 (lots 3, 3b, 4, 5) | `pli` alone opens the page; `pli tiers`; `pli models add`; `pli connect` | unit tests; `pli tiers` run on c3po (all programs found) |
| 7 | Memory negotiated with the children (`GET /memoire`, `POST /reduire`) before stopping anything | unit tests with simulated children; routes answered by the real children in simulated mode |
| 7 | Storage: models and snapshots folders, snapshot budget, free margin, `pli disques`; startup cache keyed by sources, not by release | unit tests; `pli disques` run on c3po (internal 3.8 GB/s read, Intenso 0.7 GB/s) |
| 7 | MLX video engine (PipeNetwork port) behind h3.c's command line, text encoder in its own process and quantizable, LoRA beside the matmuls; catalogue `h3` / `h3_args` | tiny DiT tests (forward, LoRA arithmetic, progress), command-line tests |
| 7 | LoRA and model search (Civitai, Hugging Face) under the age rule; `pli lora search`; Search tab | unit tests; live search run on c3po |
| 7 | pli ant (`type = "reseau"`, `ant_vers`) | unit tests with a local stand-in for luke |
| 7 | pli mobile pairing (PIN, pinned certificate, `PLI_TLS_PORT`, Bonjour) | unit tests (TLS handshake, fingerprint, key accepted by the key store) |
| 7 | `pli heretic` (outside program, AGPL) | unit tests; finds heretic-mlx on c3po |

## Not done yet (in order)

1. **MLX video engine with the real weights**: one run in a window without benches (512x512, 22 frames, 8 steps,
   `--te-bits 4`, then with a LoRA). Measure time per step and peak against h3.c. Its catalogue entry `h3mlx` asks for
   40 GB: with the 27B resident, it is refused until there is room.
2. **Anionex as a second h3image engine**: after Nicolas's last tests (26/11) decide whether it is faster; if yes, code
   it in PLI (per-request choice, felix-ab stays the default until he has seen the images).
3. **Start snapshots of the generation models** (image, voice, video, with or without LoRA): measure what a reload
   costs first.
4. **Small requests on CPU and Neural Engine** during a heavy GPU job: the bench comes first (router under 0.5 s, video
   loses less than 5 %).
5. **h3.c command channel** to switch a running video to disk reads (the memory manager's last flexible part).
6. **French draft vocabulary for DFlash2** (inference-optimization-playbook: Russian 32 % → 54 % acceptance without
   training), and the verify-width bench (rows 1, 2, 4, 8, 16) suggested by the ingine-batch comparison.
7. **Router to retest**: LFM3-1.7B against LFM2.5 (speed, routing accuracy, tool calls, refusals), 26/11 afternoon.
8. Lot 11 (public release preparation) before anything goes to GitHub, with Nicolas's agreement: English everywhere
   (the Hermes plugin template is in French), no personal data, private LoRA never in the repository.

## Rules kept

The rules of PLAN-PLI6.md still hold: nothing on GitHub without Nicolas's agreement; the minors guard cannot be changed
from anywhere; the 27B is never unloaded (`inactivite_s = 0` since 25/11); the engine never forces a rendering mode;
Heretic stays an outside program; everything that loads a model on c3po goes through the bench queue.
