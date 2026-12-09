#!/usr/bin/env bash
# exp-15 pre-queued allocation entry point (node 1; FIFO-safe, no self-resubmit).
set -uo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
other=$(squeue -u "$USER" -h -n nqa -t RUNNING -o "%i" 2>/dev/null | tr -d ' ' | grep -vx "${SLURM_JOB_ID:-}" || true)
if [[ -n "$other" ]]; then echo "[queued_alloc] another nqa running ($other); exit 0"; exit 0; fi
mkdir -p experiments/15_matched_privilege/logs/chain
if ! flock -n experiments/15_matched_privilege/logs/chain/queue.lock -c true 2>/dev/null; then
  echo "[queued_alloc] lock held; exit 0"; exit 0
fi
unset JOB_END_EPOCH DIRKD_JOB_END_FROM_ALLOC CHAIN_LINK
export MAX_LINKS=1
exec bash experiments/15_matched_privilege/slurm/alloc_n1.sh
