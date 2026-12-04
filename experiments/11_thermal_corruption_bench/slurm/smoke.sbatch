#!/usr/bin/env bash
#SBATCH --job-name=qsm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --nodelist=ub
#SBATCH --output=experiments/11_thermal_corruption_bench/logs/slurm/%x_%j.out
# Smoke test only. This is NOT the chain job and does not touch queue_n1.yaml.
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:?submit from repo root}"; cd "$REPO" || exit 1
EXP=experiments/11_thermal_corruption_bench
source "$EXP/logs/node.env"
mkdir -p "$REPO/$EXP/results/smoke" "$REPO/$EXP/results/eval" "$REPO/$EXP/results/engines" "$EXP/logs/slurm"
STATUS="$REPO/$EXP/results/smoke/status.txt"
: > "$STATUS"
export JOB_END_EPOCH=$(( $(date +%s) + 2*3600 - 120 ))

echo "=== smoke job $SLURM_JOB_ID on $(hostname -s) $(date -Is) ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv

run() {  # name, then command; records rc and wall time; never aborts the job
  local name="$1"; shift
  local t0; t0=$(date +%s)
  echo "=== $name ==="
  "$@"; local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  echo "$name rc=$rc ${dt}s" | tee -a "$STATUS"
}

run preflight "$PY" "$EXP/scripts/preflight.py" --out "$REPO/$EXP/results/preflight.json"

run pytest_exp11 "$PY" -m pytest "$EXP/tests" -q
run pytest_legacy bash -lc "PYTHONPATH=$REPO/experiments/09_graph_fusion/src:$REPO/experiments/10_ir_distillation/src $PY -m pytest experiments/09_graph_fusion/tests experiments/10_ir_distillation/tests -q" \
  || true

run lock_e00 "$PY" "$EXP/src/tbench/make_lock_tc.py" \
  --exp e00_ir \
  --weights "$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt" \
  --run-dir "$REPO/experiments/09_graph_fusion/runs/e00_ir" \
  --split val --protocol clean --selection-metric val_clean_AP \
  --selection-value 0.58757 --results-dir "$REPO/$EXP/results"

run e00_val_clean "$PY" "$EXP/src/tbench/eval_corrupt.py" \
  --weights "$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt" \
  --split val --protocol clean --dataset-root "$DV_ROOT" \
  --gt "$REPO/experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json" \
  --out "$REPO/$EXP/results/eval/e00_ir_val_clean.json" --run e00_ir --workers 12

run e00_test_clean "$PY" "$EXP/src/tbench/eval_corrupt.py" \
  --weights "$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt" \
  --split test --protocol clean --lock "$REPO/$EXP/results/LOCK_e00_ir.json" \
  --dataset-root "$DV_ROOT" \
  --gt "$REPO/experiments/09_graph_fusion/results/gt/dv_v2_ir_test.json" \
  --out "$REPO/$EXP/results/eval/e00_ir_test_clean.json" --run e00_ir --workers 12

run e00_paired_clean "$PY" "$EXP/src/tbench/eval_paired_corrupt.py" \
  --split val --out "$REPO/$EXP/results/eval/e00_ir_val_paired.json" \
  --ir-conditions clean --rgb-modes clean \
  --models "e00=$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt:3"

run corrupt_limit8 "$PY" "$EXP/src/tbench/eval_corrupt.py" \
  --weights "$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt" \
  --split val --protocol full --limit 8 \
  --conditions fam:D1_netd:sev:3,fam:S2_crossover:sev:3 \
  --dataset-root "$DV_ROOT" \
  --gt "$REPO/experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json" \
  --out "$REPO/$EXP/results/smoke/e00_limit8.json" --run smoke_e00 \
  --preds-dir "$REPO/$EXP/results/preds/smoke/e00" --workers 4

run train_smoke "$PY" "$EXP/src/controls/train_control.py" \
  --name smoke_tiny --mode ir \
  --data "$REPO/experiments/09_graph_fusion/configs/dronevehicle_v2_ir.yaml" \
  --epochs 1 --patience 1 --close-mosaic 10 --workers 8 \
  --project "$REPO/$EXP/runs/smoke"

run timing_e00 "$PY" "$EXP/src/controls/train_control.py" \
  --name timing_e00 --mode ir \
  --data "$REPO/experiments/09_graph_fusion/configs/dronevehicle_v2_ir.yaml" \
  --epochs 2 --patience 2 --close-mosaic 10 --workers 8 \
  --project "$REPO/$EXP/runs"

run report_timing "$PY" "$EXP/scripts/report_timing.py" \
  --out "$REPO/$EXP/results/timing.json"

run characterise "$PY" "$EXP/scripts/characterise_dv.py" --limit 20 \
  --out "$REPO/$EXP/results/characterise_dv_smoke.json"
run severity_tables "$PY" "$EXP/scripts/severity_tables.py" --limit 5 \
  --out "$REPO/$EXP/results/severity_smoke.json"
run uniri_split "$PY" "$EXP/scripts/uniri_clear_split.py" \
  --out "$REPO/$EXP/results/uniri_clear_split.json"
run dvc_prepare "$PY" "$EXP/scripts/dvc_prepare.py" \
  --out "$REPO/$EXP/results/dvc_status.json"
run trt_expected_blocked "$PY" "$EXP/scripts/export_trt.py" \
  --weights "$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt" \
  --half --out "$REPO/$EXP/results/engines/e00_fp16.engine"
run similarity_smoke "$PY" "$EXP/src/tbench/similarity.py" --limit 4 \
  --out "$REPO/$EXP/results/smoke/similarity.json"
run spectral_smoke "$PY" "$EXP/src/tbench/spectral.py" \
  --weights "$REPO/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt" \
  --limit 4 --freqs 4,16 --angles 0 --out "$REPO/$EXP/results/smoke/spectral.json"
run handoff_smoke "$PY" "$EXP/scripts/handoff.py" --run "$REPO/$EXP/runs/smoke/smoke_tiny" \
  --name smoke_tiny --dest-root "$REPO/$EXP/results/smoke/handoff"

run repro_gate "$PY" "$EXP/scripts/check_repro.py" \
  --val "$REPO/$EXP/results/eval/e00_ir_val_clean.json" \
  --test "$REPO/$EXP/results/eval/e00_ir_test_clean.json" \
  --paired "$REPO/$EXP/results/eval/e00_ir_val_paired.json"

echo "=== smoke summary ==="
cat "$STATUS"
echo "=== done $(date -Is) ==="
exit 0
