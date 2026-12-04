#!/usr/bin/env bash
# Run the experiment-12 chain *inside an existing salloc/tmux allocation*.
#
#   salloc --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=24:00:00
#   bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
#
# It derives JOB_END_EPOCH from the allocation's EndTime (so the trainer's time
# guard stops before SLURM kills the step) and starts the standard chain.  The
# chain resubmits a successor `sbatch` job (afterany:<this job>) for the next
# 24 h link, so work continues after the allocation ends.
set -euo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
EXP=experiments/12_degraded_ir_distill
: "${SLURM_JOB_ID:?run this inside the salloc allocation (tmux pane)}"
END=$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' \
      | sed -n 's/^EndTime=//p' | head -1)
if [[ -z "${END:-}" || "$END" == "Unknown" ]]; then
  echo "cannot read EndTime for job $SLURM_JOB_ID" >&2; exit 1
fi
END_EPOCH=$(date -d "$END" +%s)
export SLURM_SUBMIT_DIR="$REPO"
export JOB_END_EPOCH=$(( END_EPOCH - 120 ))
export CHAIN_LINK=0
echo "[alloc] job $SLURM_JOB_ID ends $END; JOB_END_EPOCH=$JOB_END_EPOCH"
exec bash "$EXP/slurm/chain.sbatch"
