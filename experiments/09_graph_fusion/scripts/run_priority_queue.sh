#!/usr/bin/env bash
# Priority queue P0..P6 for the 2026-11-27 BTP run.
#
#   bash scripts/run_priority_queue.sh <JOBID> [--stages p0,p1,...] [--dry-run]
#
# Design rules (binding):
#   * every step uses --ntasks=1  (32-CPU allocations otherwise run duplicates)
#   * one training at a time; every GPU step checks our user's GPU memory first
#   * CPU-only steps pass --gres=none --overlap
#   * resumes are automatic: train_unified_v2.py resumes from last.pt
#   * stage markers in logs/queue/ make re-runs idempotent; training markers are
#     split from evaluation markers so a failed eval never re-trains
#   * a 24 h cut kills the shell; last.pt + markers make the next run continue
set -euo pipefail

EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EXP"
PY=/home2/home/preetham_g/.conda/envs/gateir/bin/python
export PYTHONPATH="$EXP/src:$EXP/testbed_gfyolo"

JOBID="${1:?usage: run_priority_queue.sh JOBID [--stages p0,p1] [--dry-run]}"
shift || true
STAGES="p0,p1,p2,p3,p4,p5,p6"
DRY=0
REFRESH_FIGURES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stages) STAGES="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --refresh-figures) REFRESH_FIGURES=1; shift ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done

QD="$EXP/logs/queue"
mkdir -p "$QD" "$EXP/paper/figures/qualitative" "$EXP/results/preds"
LOG="$QD/queue_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

GT="$EXP/results/gt/dv_v2_ir_test.json"
GT_FLIR="$EXP/results/gt/flir3_ir_test.json"
MAX_MIB=2500

say() { echo "[queue $(date -u +%H:%M:%S)] $*"; }
marker() { echo "$QD/$1.done"; }
is_done() { [[ -f "$(marker "$1")" ]]; }
mark() { (( DRY )) && return 0; date -u > "$(marker "$1")"; }

run_gpu() {
  if (( DRY )); then
    echo "+ srun --jobid=$JOBID --ntasks=1 --overlap --cpus-per-task=8 $*"
    return 0
  fi
  srun --jobid="$JOBID" --ntasks=1 --overlap --cpus-per-task=8 "$@"
}
run_cpu() {
  if (( DRY )); then
    echo "+ srun --jobid=$JOBID --ntasks=1 --gres=none --overlap --cpus-per-task=8 $*"
    return 0
  fi
  srun --jobid="$JOBID" --ntasks=1 --gres=none --overlap --cpus-per-task=8 "$@"
}

guard_gpu() {
  (( DRY )) && return 0
  local used i
  for i in $(seq 1 40); do
    used="$(srun --jobid="$JOBID" --ntasks=1 --cpus-per-task=1 --overlap bash -c '
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null |
      while IFS=, read -r pid mem; do
        pid=${pid// /}; u=$(ps -o user= -p "$pid" 2>/dev/null | tr -d " ")
        [ "$u" = "$USER" ] && echo "${mem// /}"
      done' 2>/dev/null | awk '{s+=$1} END {print s+0}')"
    if (( used <= MAX_MIB )); then return 0; fi
    say "GPU busy (${used} MiB); waiting 15 s ($i/40)"
    sleep 15
  done
  say "REFUSING GPU step: our user still holds ${used} MiB (> ${MAX_MIB})"
  return 1
}

# ---------------------------------------------------------------- helpers
train_pair() {  # name project fuse seed extra...
  local name=$1 proj=$2 fuse=$3 seed=$4; shift 4
  if is_done "train_$name"; then say "skip train $name (marker)"; return 0; fi
  if [[ -f "$proj/$name/ref_meta.json" && ! -f "$proj/$name/weights/last.pt" ]]; then
    say "skip train $name (already complete)"; mark "train_$name"; return 0
  fi
  guard_gpu
  say "TRAIN $name (fuse=$fuse seed=$seed project=$proj)"
  run_gpu "$PY" scripts/train_unified_v2.py \
    --name "$name" --mode pair --fuse "$fuse" --project "$proj" \
    --data configs/dronevehicle_v2_paired.yaml \
    --rgb-yaml configs/dronevehicle_v2_rgb.yaml \
    --epochs 100 --close-mosaic 10 --workers 8 --seed "$seed" "$@"
  mark "train_$name"
}

train_ir() {  # name data seed
  local name=$1 data=$2 seed=$3
  if is_done "train_$name"; then say "skip train $name (marker)"; return 0; fi
  if [[ -f "runs/$name/ref_meta.json" && ! -f "runs/$name/weights/last.pt" ]]; then
    say "skip train $name (already complete)"; mark "train_$name"; return 0
  fi
  guard_gpu
  say "TRAIN $name (IR-only, seed=$seed)"
  run_gpu "$PY" scripts/train_unified_v2.py \
    --name "$name" --mode ir --project runs --data "$data" \
    --epochs 100 --close-mosaic 10 --workers 8 --seed "$seed"
  mark "train_$name"
}

export_preds() {  # name project kind(dv|flir) [arch: pair|ir]
  local name=$1 proj=$2 kind=$3 arch=${4:-pair}
  local out="$EXP/results/preds/${name}_test.json"
  if [[ -f "$out" ]]; then say "skip export $name (exists)"; return 0; fi
  guard_gpu
  local -a droot=()
  [[ "$kind" == flir ]] && droot=(--dataset-root data/flir3/warp)
  if [[ "$arch" == ir ]]; then
    run_gpu "$PY" scripts/predict_export.py --run "$name" --project "$proj" \
      --modality ir --split test "${droot[@]}" --out "$out"
  else
    run_gpu "$PY" scripts/predict_export_paired.py --run "$name" --project "$proj" \
      --split test "${droot[@]}" --out "$out"
  fi
  say "exported $out"
}

lock_eval() {  # name project gt
  local name=$1 proj=$2 gt=$3
  local best; best="$("$PY" scripts/best_ap.py "$name")"
  if [[ "$best" == "0" ]]; then
    if (( DRY )); then best="<val>"; else
      say "ERROR: no val metric for $name"; return 1
    fi
  fi
  if [[ ! -f "results/LOCK_${name}.json" ]]; then
    run_cpu "$PY" scripts/make_lock.py --exp "$name" \
      --config "$proj/$name/ref_meta.json" \
      --checkpoint "$proj/$name/weights/best.pt" --val-metric "$best"
  fi
  if [[ ! -f "results/${name}_test_metrics.json" ]]; then
    run_cpu "$PY" scripts/final_eval.py --exp "$name" --gt "$gt" \
      --preds "results/preds/${name}_test.json" \
      --out "results/${name}_test_metrics.json"
  fi
  say "locked+evaluated $name (val $best)"
}

boot() {  # out gt ref model_specs...
  local out=$1 gt=$2 ref=$3; shift 3
  if [[ -f "$out" ]]; then say "skip bootstrap $(basename "$out")"; return 0; fi
  run_cpu "$PY" scripts/paired_bootstrap.py --gt "$gt" --ref "$ref" \
    "$@" --n 500 --out "$out"
}

eval_dv() {  # name project
  local name=$1 proj=$2
  export_preds "$name" "$proj" dv pair
  lock_eval "$name" "$proj" "$GT"
  boot "$EXP/results/bootstrap_${name}_vs_e00.json" "$GT" e00 \
    --model "e00=$EXP/results/preds/e00_ir_test.json" \
    --model "$name=$EXP/results/preds/${name}_test.json"
  boot "$EXP/results/bootstrap_${name}_vs_e30.json" "$GT" e30 \
    --model "e30=$EXP/results/preds/e30_v2_100ep_test.json" \
    --model "$name=$EXP/results/preds/${name}_test.json"
}

# ---------------------------------------------------------------- stages
stage_p0() {
  say "P0: presentation diagnostics"
  if [[ ! -f results/profiling_a100.json ]]; then
    guard_gpu
    run_gpu "$PY" scripts/profile_models.py --out results/profiling_a100.json \
      --warmup 50 --iters 200
  else say "skip profiling (results/profiling_a100.json exists)"; fi

  if [[ ! -f results/degradation_stress_test.json ]]; then
    guard_gpu
    run_gpu "$PY" scripts/degradation_stress_test.py \
      --out results/degradation_stress_test.json
  else say "skip stress test (json exists)"; fi

  local n; n=$(find paper/figures/qualitative -maxdepth 1 -name '*.png' | wc -l)
  if (( n < 8 )); then
    guard_gpu
    run_gpu "$PY" scripts/make_qualitative_figures.py \
      --n-day 4 --n-night 4 --outdir paper/figures/qualitative
  else say "skip qualitative ($n panels exist)"; fi

  if (( REFRESH_FIGURES )); then
    run_cpu "$PY" paper/make_figures.py
  fi
  mark p0
  say "P0 done"
}

stage_p1() {
  say "P1: resume e30seed1 (54/100 stored)"
  train_pair e30seed1_v2_100ep runs_g2 E30 1 --d 128
  eval_dv e30seed1_v2_100ep runs_g2
  mark p1
  say "P1 done"
}

stage_p2() {
  say "P2: E21 cross-attention, full budget"
  train_pair e21_v2_100ep runs E21 0 --d 128
  eval_dv e21_v2_100ep runs
  mark p2
  say "P2 done"
}

stage_p3() {
  say "P3: E14 gated residual, full budget"
  train_pair e14_v2_100ep runs E14 0
  eval_dv e14_v2_100ep runs
  mark p3
  say "P3 done"
}

stage_p4() {
  say "P4: FLIR3 multi-dataset (E00 vs E30)"
  if [[ ! -f "$GT_FLIR" ]]; then
    run_cpu "$PY" scripts/make_coco_gt.py --dataset-root data/flir3/warp \
      --modality ir --splits val test --classes person,car,bicycle \
      --out-prefix results/gt/flir3_ir
  fi
  train_ir e00_flir3 configs/flir3_warp_ir.yaml 0
  if is_done train_e30_flir3; then
    say "skip train e30_flir3 (marker)"
  elif [[ -f runs/e30_flir3/ref_meta.json && ! -f runs/e30_flir3/weights/last.pt ]]; then
    say "skip train e30_flir3 (complete)"; mark train_e30_flir3
  else
    guard_gpu
    say "TRAIN e30_flir3 (fuse=E30, 3 classes)"
    run_gpu "$PY" scripts/train_unified_v2.py \
      --name e30_flir3 --mode pair --fuse E30 --d 128 --project runs \
      --data configs/flir3_warp_paired.yaml \
      --rgb-yaml configs/flir3_warp_rgb.yaml \
      --epochs 100 --close-mosaic 10 --workers 8 --seed 0
    mark train_e30_flir3
  fi
  export_preds e00_flir3 runs flir ir
  export_preds e30_flir3 runs flir pair
  lock_eval e00_flir3 runs "$GT_FLIR"
  lock_eval e30_flir3 runs "$GT_FLIR"
  boot "$EXP/results/bootstrap_e30_flir3_vs_e00_flir3.json" "$GT_FLIR" e00_flir3 \
    --model "e00_flir3=$EXP/results/preds/e00_flir3_test.json" \
    --model "e30_flir3=$EXP/results/preds/e30_flir3_test.json"
  mark p4
  say "P4 done"
}

stage_p5() {
  say "P5: E22 parameter-matched intra-modal control"
  train_pair e22_v2_100ep runs E22 0 --d 128
  eval_dv e22_v2_100ep runs
  mark p5
  say "P5 done"
}

stage_p6() {
  say "P6: seed 2 of E30 (spillover)"
  train_pair e30seed2_v2_100ep runs_g2 E30 2 --d 128
  eval_dv e30seed2_v2_100ep runs_g2
  mark p6
  say "P6 done"
}

# ---------------------------------------------------------------- main
say "queue start: job=$JOBID stages=$STAGES dry_run=$DRY"
IFS=',' read -r -a WANT <<< "$STAGES"
for s in "${WANT[@]}"; do
  case "$s" in
    p0) stage_p0 ;;
    p1) stage_p1 ;;
    p2) stage_p2 ;;
    p3) stage_p3 ;;
    p4) stage_p4 ;;
    p5) stage_p5 ;;
    p6) stage_p6 ;;
    *) echo "unknown stage: $s"; exit 2 ;;
  esac
done
say "queue finished"
