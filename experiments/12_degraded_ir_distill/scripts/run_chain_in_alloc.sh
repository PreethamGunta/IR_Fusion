#!/usr/bin/env bash
# Run the experiment-12 chain inside an existing salloc/tmux allocation.
#
#   # in the tmux pane that owns the allocation:
#   echo $SLURM_JOB_ID
#   bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
#
# The script re-executes itself under `srun --jobid=<allocation>` so every
# training process is inside an srun step.  This is required on sites whose
# daemon kills GPU processes started directly from the allocation shell.
#
# If the site rejects a step-level GRES request, override the step arguments:
#   SRUN_ARGS="--ntasks=1 --cpus-per-task=16" bash .../run_chain_in_alloc.sh
set -euo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"

if [[ "${DIRKD_UNDER_SRUN:-}" != "1" ]]; then
  : "${SLURM_JOB_ID:?run this inside the salloc allocation (tmux pane)}"
  export DIRKD_UNDER_SRUN=1
  SRUN_ARGS=${SRUN_ARGS:---ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-16} --gres=gpu:1}
  echo "[alloc] re-launching under srun --jobid=$SLURM_JOB_ID $SRUN_ARGS"
  # shellcheck disable=SC2086
  exec srun --jobid="$SLURM_JOB_ID" $SRUN_ARGS --export=ALL bash "$0"
fi

EXP=experiments/12_degraded_ir_distill
END=$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' \
      | sed -n 's/^EndTime=//p' | head -1)
if [[ -z "${END:-}" || "$END" == "Unknown" ]]; then
  echo "cannot read EndTime for job $SLURM_JOB_ID" >&2; exit 1
fi
END_EPOCH=$(date -d "$END" +%s)
export SLURM_SUBMIT_DIR="$REPO"
export JOB_END_EPOCH=$(( END_EPOCH - 120 ))
export DIRKD_JOB_END_FROM_ALLOC=1
export CHAIN_LINK=0
echo "[alloc] step ${SLURM_STEP_ID:-?} of job $SLURM_JOB_ID ends $END; " \
     "JOB_END_EPOCH=$JOB_END_EPOCH"
exec bash "$EXP/slurm/chain.sbatch"
