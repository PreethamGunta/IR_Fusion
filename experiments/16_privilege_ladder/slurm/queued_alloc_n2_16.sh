#!/usr/bin/env bash
# exp-16 pre-queued allocation entry point (node 2; FIFO-safe, no self-resubmit).
set -uo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
other=$(squeue -u "$USER" -h -n nqb -t RUNNING -o "%i" 2>/dev/null | tr -d ' ' | grep -vx "${SLURM_JOB_ID:-}" || true)
if [[ -n "$other" ]]; then echo "[queued_alloc] another nqb running ($other); exit 0"; exit 0; fi
mkdir -p experiments/16_privilege_ladder/logs/chain
if ! flock -n experiments/16_privilege_ladder/logs/chain/queue.lock -c true 2>/dev/null; then
  echo "[queued_alloc] lock held; exit 0"; exit 0
fi
unset JOB_END_EPOCH DIRKD_JOB_END_FROM_ALLOC CHAIN_LINK
export MAX_LINKS=1
exec bash experiments/16_privilege_ladder/slurm/alloc_n2.sh
