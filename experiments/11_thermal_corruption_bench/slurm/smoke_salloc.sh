#!/usr/bin/env bash
# Thorough salloc+srun smoke. Run as:
#   salloc --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G \
#          --time=00:30:00 --ntasks=1 --job-name=qsm \
#          bash experiments/11_thermal_corruption_bench/slurm/smoke_salloc.sh
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$EXP/../.." && pwd)"
source "$EXP/logs/node.env"
mkdir -p "$EXP/results/smoke" "$EXP/results/eval" "$EXP/logs/chain"
STATUS="$EXP/results/smoke/salloc_smoke_status.txt"
: > "$STATUS"
FAIL=0
export SLURM_JOB_ID="${SLURM_JOB_ID:?must be run under salloc}"
export JOB_END_EPOCH=$(( $(date +%s) + 30*60 - 60 ))

run() {
  local name="$1"; shift
  local t0; t0=$(date +%s)
  echo "=== $name ==="
  srun --jobid="$SLURM_JOB_ID" --ntasks=1 --cpus-per-task=16 \
       --kill-on-bad-exit=1 "$@"
  local rc=$?
  echo "$name rc=$rc $(( $(date +%s) - t0 ))s" | tee -a "$STATUS"
  [[ $rc -ne 0 ]] && FAIL=1
  return 0
}

echo "=== salloc smoke job $SLURM_JOB_ID on $(hostname -s) $(date -Is) ==="
run gpu bash -lc "nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv"
run torch "$PY" -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"

# Selection must skip the three finished training runs.
echo "=== queue dry-run ===" | tee -a "$STATUS"
TC_SRUN_JOBID="$SLURM_JOB_ID" "$PY" "$EXP/scripts/queue_runner.py" \
  --queue "$EXP/slurm/queue_n1.yaml" --status "$EXP/STATUS.md" --dry-run \
  | tee -a "$STATUS"
rc=${PIPESTATUS[0]}; [[ $rc -ne 0 ]] && FAIL=1

# The path that failed with gfdata: dual-IR E14, one epoch.
run dualir_smoke "$PY" "$EXP/src/controls/train_control.py" \
  --name smoke_dualir --mode pair --fuse E14 --dual-mode irir --seed 0 \
  --data "$REPO/experiments/09_graph_fusion/configs/dronevehicle_v2_paired.yaml" \
  --rgb-yaml "$REPO/experiments/09_graph_fusion/configs/dronevehicle_v2_ir.yaml" \
  --epochs 1 --patience 1 --close-mosaic 10 --optimizer MuSGD --workers 8 \
  --project "$EXP/runs/smoke"

# Evaluate the three finished seeds (no re-training).
for s in 0 1 2; do
  run "eval_s$s" "$PY" "$EXP/src/tbench/eval_corrupt.py" \
    --weights "$EXP/runs/e00fix_s$s/weights/best.pt" \
    --split val --protocol clean --dataset-root "$DV_ROOT" \
    --gt "$REPO/experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json" \
    --out "$EXP/results/eval/e00fix_s${s}_val_clean.json" \
    --run "e00fix_s$s" --workers 12
done

run seed_spread "$PY" "$EXP/scripts/seed_spread.py" \
  --run "s0=$EXP/results/eval/e00fix_s0_val_clean.json" \
  --run "s1=$EXP/results/eval/e00fix_s1_val_clean.json" \
  --run "s2=$EXP/results/eval/e00fix_s2_val_clean.json" \
  --out "$EXP/results/seed_spread.json" \
  --report "$EXP/reports/P1a_seed_spread.md"

run handoff_s0 "$PY" "$EXP/scripts/handoff.py" \
  --run "$EXP/runs/e00fix_s0" --name e00fix_s0
if [[ -f "$HANDOFF/node1/e00fix_s0/best.pt" ]]; then
  touch "$EXP/results/handoff_e00fix_s0.done"
  echo "handoff marker written" | tee -a "$STATUS"
else
  echo "handoff did NOT produce best.pt" | tee -a "$STATUS"
  FAIL=1
fi

if [[ -f "$EXP/runs/smoke/smoke_dualir/DONE" ]]; then
  touch "$EXP/logs/chain/dualir_smoke_ok"
  echo 0 > "$EXP/logs/chain/crashes"
  echo "dual-IR smoke marker written" | tee -a "$STATUS"
else
  echo "dual-IR smoke did NOT produce DONE" | tee -a "$STATUS"
  FAIL=1
fi

echo "=== salloc smoke summary ==="
cat "$STATUS"
if [[ $FAIL -ne 0 ]]; then echo "SMOKE FAILED"; exit 4; fi
echo "SMOKE PASSED"
exit 0
