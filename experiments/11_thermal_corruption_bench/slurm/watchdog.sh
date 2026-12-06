#!/usr/bin/env bash
# Restart the node-1 salloc loop if both tmux and its SLURM job are gone.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$EXP/../.." && pwd)"
source "$EXP/logs/node.env"
CHAIN_DIR="$EXP/logs/chain"; mkdir -p "$CHAIN_DIR"
LOG="$CHAIN_DIR/watchdog.log"
log() { echo "$(date -Is) $*" >> "$LOG"; }
for s in ALL_DONE PAUSE BLOCKED CRASHED QUOTA_LOW; do
  [[ -f "$CHAIN_DIR/$s" ]] && { log "$s present; no restart"; exit 0; }
done
if tmux has-session -t nqa 2>/dev/null; then log "tmux nqa alive"; exit 0; fi
if squeue -u "$USER" -h -n nqa 2>/dev/null | grep -q .; then
  log "slurm nqa alive; no restart"; exit 0
fi
log "no tmux and no nqa job; restarting"
tmux new -d -s nqa "cd $REPO && bash $EXP/slurm/run_salloc_chain.sh 2>&1 | tee -a $EXP/logs/chain/salloc_chain.log"
