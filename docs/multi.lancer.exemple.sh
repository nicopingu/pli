#!/bin/bash
# PLI 6: to put in place of ~/serveurs/protocole/lancer.sh (the LaunchDaemon fr.fenix.protocole starts it, as before).
# Rollback: put lancer.sh.llama-swap back in its place, then "sudo launchctl kickstart -k system/fr.fenix.protocole".
# The 27B's settings come from pli.env and pli-27b.env, as with pli.sh; the API key stays ~/serveurs/llama.key (mode 600).
set -eu
B=/Users/c3po/serveurs
cd $B/protocole
export HF_HUB_OFFLINE=1 PLI_NO_UPDATE_CHECK=1 PYTHONUNBUFFERED=1
if [ -f $B/pli/pli.env ]; then set -a; . $B/pli/pli.env; set +a; fi
if [ -f $B/pli/pli-27b.env ]; then set -a; . $B/pli/pli-27b.env; set +a; fi   # PLI_GEN=1, PLI_GEN_CONFIG=...pli-gen-sup.json...
exec /Users/c3po/venvs/pli/bin/pli serve /Users/c3po/modeles-mlx/Sabi-Noema-MLX-4bit-gptq2 --name qwen3.8-27b \
  --alias expert --alias expert-pense --alias rapide --alias code --alias deleg --alias pense --alias difficile \
  --context 229376 --parallel 4 --no-thinking --vision --decode-share 1 \
  --drafter /Users/c3po/modeles-mlx/dflash2-servi-20261116-0150 \
  --snapshot-dir $B/pli/27b --spill-gib 40 --startup-cache on \
  --multi $B/protocole/multi.toml --api-key-file $B/llama.key --host 0.0.0.0 --port 8080 --no-update-check
