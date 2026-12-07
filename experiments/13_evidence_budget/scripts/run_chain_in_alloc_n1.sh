#!/usr/bin/env bash
# Run the node-1 multi-queue chain inside an existing salloc/tmux allocation.
#
#   # in the tmux pane that owns the salloc:
#   echo $SLURM_JOB_ID
#   bash experiments/13_evidence_budget/scripts/run_chain_in_alloc_n1.sh
#
# Re-executes itself under `srun --jobid=<allocation>` so every GPU process is
# inside a step (site daemon).  Derives JOB_END_EPOCH from the allocation
# EndTime.  The successor link is an ordinary `sbatch` job.
set -euo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"

if [[ "${MQ_UNDER_SRUN:-}" != "1" ]]; then
  : "${SLURM_JOB_ID:?run this inside the salloc allocation (tmux pane)}"
  export MQ_UNDER_SRUN=1
  SRUN_ARGS=${SRUN_ARGS:---ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-16} --gres=gpu:1}
  echo "[alloc] re-launching under srun --jobid=$SLURM_JOB_ID $SRUN_ARGS"
  # shellcheck disable=SC2086
  exec srun --jobid="$SLURM_JOB_ID" $SRUN_ARGS --export=ALL bash "$0"
fi

END=$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' \
      | sed -n 's/^EndTime=//p' | head -1)
if [[ -z "${END:-}" || "$END" == "Unknown" ]]; then
  echo "cannot read EndTime for job $SLURM_JOB_ID" >&2; exit 1
fi
END_EPOCH=$(date -d "$END" +%s)
export SLURM_SUBMIT_DIR="$REPO"
export JOB_END_EPOCH=$(( END_EPOCH - 120 ))
export MQ_JOB_END_FROM_ALLOC=1
export MQ_UNDER_SRUN=1
export CHAIN_LINK=0
echo "[alloc] step ${SLURM_STEP_ID:-?} of job $SLURM_JOB_ID ends $END; " \
     "JOB_END_EPOCH=$JOB_END_EPOCH"
exec bash experiments/13_evidence_budget/slurm/chain_n1.sbatch
