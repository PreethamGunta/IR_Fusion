# Day-0 runbook (node 1) — execute only after the user approves

The code, params, queue and gates are in place. **Nothing has been submitted.**
Do not create the tmux session or call `sbatch` until the user says go.

All commands run from the repo root:

```bash
cd /home2/home/preetham_g/gate_ir_release
source experiments/11_thermal_corruption_bench/logs/node.env
```

## 1. Allocate one GPU (do not cancel it)

```bash
salloc --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G \
       --time=24:00:00 --job-name=nqa
# in another shell, read the id from `squeue -u $USER`; then:
srun --jobid=<JOBID> --ntasks=1 nvidia-smi \
  --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
```

Record the four fields in `STATUS.md §1`. If compute capability is 12.x, stop:
cu126 has no sm_120 kernels and a cu128 env is required.

## 2. Contract tests (strict for exp 11, tolerant for legacy)

```bash
$PY -m pytest experiments/11_thermal_corruption_bench/tests -q
$PY -m pytest experiments/09_graph_fusion/tests experiments/10_ir_distillation/tests -q \
  | tee experiments/11_thermal_corruption_bench/logs/day0_legacy_pytest.log
```

Expected: `test_tcorrupt` (determinism, no global RNG, immutability, shapes,
channel replication, box-aware error, monotone severity, ≤15 ms/frame, frozen
eval_spec, SHA identity), `test_tbench` (E00 clean refs, GT-as-pred AP=1,
resume, bootstrap drift, Holm, LOCK refusal), `test_chain` (SBATCH placement,
queue shape, blocked-item skipping, forced recipe, dual-view boxes/RNG).
A failing `test_unified.py` V1/quarantined-loader test is acceptable; record it.
If any **exp 11** test fails, stop and debug.

## 3. Timing run (2 epochs)

```bash
srun --jobid=<JOBID> --ntasks=1 $PY \
  experiments/11_thermal_corruption_bench/src/controls/train_control.py \
  --name timing_e00 --mode ir \
  --data experiments/09_graph_fusion/configs/dronevehicle_v2_ir.yaml \
  --epochs 2 --patience 100 --close-mosaic 10 --workers 8 \
  --project "$REPO/experiments/11_thermal_corruption_bench/runs"
```

Take the **second** epoch's wall time `t_node` (minutes) from
`runs/timing_e00/results.csv` (`time` column) or the timestamps. Then
`r = t_node / 2.4`. Write `r` and the GPU line into `STATUS.md §1` and create:

```bash
touch experiments/11_thermal_corruption_bench/logs/day0_timing_done
```

## 4. Harness reproduction gate (before any corrupted number)

```bash
# lock E00 (val selection value is a control, not a choice)
srun --jobid=<JOBID> --ntasks=1 $PY \
  experiments/11_thermal_corruption_bench/src/tbench/make_lock_tc.py \
  --exp e00_ir \
  --weights experiments/09_graph_fusion/runs/e00_ir/weights/best.pt \
  --run-dir experiments/09_graph_fusion/runs/e00_ir \
  --split val --protocol clean --selection-metric val_clean_AP \
  --selection-value 0.58757 \
  --results-dir experiments/11_thermal_corruption_bench/results

# val clean (target 0.58757 ±0.0005)
srun --jobid=<JOBID> --ntasks=1 $PY \
  experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py \
  --weights experiments/09_graph_fusion/runs/e00_ir/weights/best.pt \
  --split val --protocol clean \
  --dataset-root "$DV_ROOT" \
  --gt experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json \
  --out experiments/11_thermal_corruption_bench/results/eval/e00_ir_val_clean.json \
  --run e00_ir --workers 12

# test clean (target 0.57828 ±0.0002, requires the LOCK)
srun --jobid=<JOBID> --ntasks=1 $PY \
  experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py \
  --weights experiments/09_graph_fusion/runs/e00_ir/weights/best.pt \
  --split test --protocol clean \
  --lock experiments/11_thermal_corruption_bench/results/LOCK_e00_ir.json \
  --dataset-root "$DV_ROOT" \
  --gt experiments/09_graph_fusion/results/gt/dv_v2_ir_test.json \
  --out experiments/11_thermal_corruption_bench/results/eval/e00_ir_test_clean.json \
  --run e00_ir --workers 12

# square-letterbox paired path (record; internal audit ≈0.5883)
srun --jobid=<JOBID> --ntasks=1 $PY \
  experiments/11_thermal_corruption_bench/src/tbench/eval_paired_corrupt.py \
  --split val \
  --out experiments/11_thermal_corruption_bench/results/eval/e00_ir_val_paired.json \
  --ir-conditions clean --rgb-modes clean \
  --models e00=experiments/09_graph_fusion/runs/e00_ir/weights/best.pt:3

# gate (exits 4 = BLOCKED if either target misses)
srun --jobid=<JOBID> --ntasks=1 $PY \
  experiments/11_thermal_corruption_bench/scripts/check_repro.py \
  --val  experiments/11_thermal_corruption_bench/results/eval/e00_ir_val_clean.json \
  --test experiments/11_thermal_corruption_bench/results/eval/e00_ir_test_clean.json \
  --paired experiments/11_thermal_corruption_bench/results/eval/e00_ir_val_paired.json
```

`t_cond_val` = the `wall_s` field of `e00_ir_val_clean.json` / 60 (minutes).
Write it into `STATUS.md §1`.

## 5. API freeze

After the tests pass and the reproduction gate is PASS:

```bash
git add experiments/11_thermal_corruption_bench/src/tcorrupt/API_FROZEN
```

Create `src/tcorrupt/API_FROZEN` with:

```
API_VERSION=1.0
commit=<git rev-parse HEAD after the freeze commit>
frozen_utc=<ISO timestamp>
```

Commit, then tell node 2 the SHA. Do not create git tags.

## 6. Launch the chain once (STOP HERE until approved)

```bash
mkdir -p experiments/11_thermal_corruption_bench/logs/{slurm,chain}
squeue -u $USER -h -n nqa    # must be empty; a pending job means wait
tmux new -d -s nqa "cd /home2/home/preetham_g/gate_ir_release && \
  sbatch --nodelist=$PIN_NODE experiments/11_thermal_corruption_bench/slurm/chain.sbatch"
```

Do not submit a second chain. Do not `scancel` the allocation. Pause with:

```bash
touch experiments/11_thermal_corruption_bench/logs/chain/PAUSE
```

## 7. Monitor

```bash
squeue -u $USER
tail -f experiments/11_thermal_corruption_bench/logs/slurm/nqa_<jobid>.out
cat experiments/11_thermal_corruption_bench/STATUS.md
```

The chain resubmits itself after `afterany` (max 60 links), resumes only its own
`last.pt`, and stops on exit 4 (BLOCKED) or three consecutive crashes.
