#!/usr/bin/env bash
# Host-side loop for tmux: salloc 24 h, run the queue under per-item srun,
# then start a fresh allocation on a time-guard exit (3). Never scancel.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$EXP/../.." && pwd)"
source "$EXP/logs/node.env"
CHAIN_DIR="$EXP/logs/chain"; mkdir -p "$CHAIN_DIR"
MAX_LINKS="${MAX_LINKS:-60}"
LINK="${CHAIN_LINK:-0}"

exec 9>"$CHAIN_DIR/queue.lock"
flock -n 9 || { echo "another salloc launcher holds the lock; exiting"; exit 0; }
echo 0 > "$CHAIN_DIR/crashes"

while :; do
  [[ -f "$CHAIN_DIR/PAUSE" ]] && { echo "[loop] PAUSE present"; break; }
  [[ -f "$CHAIN_DIR/ALL_DONE" ]] && { echo "[loop] ALL_DONE present"; break; }
  [[ -f "$CHAIN_DIR/BLOCKED" ]] && { echo "[loop] BLOCKED present"; break; }
  [[ -f "$CHAIN_DIR/CRASHED" ]] && { echo "[loop] CRASHED present"; break; }
  [[ -f "$CHAIN_DIR/QUOTA_LOW" ]] && { echo "[loop] QUOTA_LOW present"; break; }
  (( LINK >= MAX_LINKS )) && { echo "[loop] MAX_LINKS=$MAX_LINKS reached"; break; }

  if command -v quota >/dev/null 2>&1; then
    used=$(quota -s 2>/dev/null | awk '$1 ~ /^[0-9]+G$/ {print $1; exit}' | tr -d G)
    lim=$(quota -s 2>/dev/null | awk '$1 ~ /^[0-9]+G$/ {print $3; exit}' | tr -d G)
    if [[ -n "$used" && -n "$lim" ]] && (( lim - used < 5 )); then
      echo "[loop] quota low (${used}G used / ${lim}G limit); stopping"
      touch "$CHAIN_DIR/QUOTA_LOW"; break
    fi
  fi
  echo "=== salloc link $LINK $(date -Is) ==="
  rm -f "$CHAIN_DIR/salloc_rc"
  salloc --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G \
         --time=24:00:00 --ntasks=1 --job-name=nqa --nodelist="$PIN_NODE" \
         bash "$EXP/slurm/salloc_chain.sh"
  salloc_status=$?
  if [[ -f "$CHAIN_DIR/salloc_rc" ]]; then
    rc=$(cat "$CHAIN_DIR/salloc_rc")
  else
    rc=3   # allocation ended without a rc (time limit/kill): resume next link
  fi
  echo "=== salloc link $LINK exit $rc (salloc $salloc_status) $(date -Is) ==="
  case $rc in
    0) touch "$CHAIN_DIR/ALL_DONE"; break ;;
    3) LINK=$((LINK + 1)) ;;
    4) touch "$CHAIN_DIR/BLOCKED"; echo "[loop] BLOCKED: needs a human; see STATUS.md"; break ;;
    *) n=$(cat "$CHAIN_DIR/crashes" 2>/dev/null || echo 0)
       echo $((n + 1)) > "$CHAIN_DIR/crashes"; LINK=$((LINK + 1))
       if (( n + 1 >= 3 )); then
         touch "$CHAIN_DIR/CRASHED"; echo "[loop] 3 consecutive crashes"; break
       fi ;;
  esac
done
echo "[loop] finished $(date -Is)"
