# Run experiment 12 on a new node

Everything is committed; `configs/`, `refs/`, `logs/`, `runs/`, `results/` are
node-local (gitignored) and are created by the bootstrap step.

## 0. On the current node

```bash
git add -A experiments/12_degraded_ir_distill   # only your own files!
git status                                      # no *.pt, no data/, no runs/
git commit -m "12: ..."
git push
```

Then on the new node:

## 1. Get the code

```bash
cd /path/to/work
git clone git@github.com:PreethamGunta/IR_Fusion.git gate_ir_release
cd gate_ir_release
# or, if the clone already exists:
# git pull --no-rebase --ff-only
```

`experiments/12_degraded_ir_distill/logs/node.env` is **not** in git (correct);
step 3 writes it.

## 2. Environment (the exp10 node is already set up)

```bash
source /opt/miniforge/etc/profile.d/conda.sh && conda activate gateir
python -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__)"
python -c "import pycocotools" || pip install pycocotools==2.0.11
python -c "import av" || pip install av==18.1.1          # T2_h264 in every eval
python experiments/12_degraded_ir_distill/scripts/check_env.py
```

Expected: `torch 2.14.0+cu126`, `ultralytics 8.4.138`. If the GPU is Blackwell
(compute 12.x) use the cu128 build instead and record it.

## 3. Bootstrap the node (login level, once)

Get the compute-node name from your allocation (`hostname -s` in the salloc
pane), then:

```bash
python experiments/12_degraded_ir_distill/scripts/bootstrap_node.py \
    --pin-node <COMPUTE_NODE> --download --install-deps
```

Optional flags if the paths differ from the defaults:

```bash
    --dv-root  /abs/path/to/dronevehicle_v2/yolo
    --src-runs /abs/path/to/09_graph_fusion/runs
    --handoff  /abs/path/to/thermalchain_handoff
```

It writes `logs/node.env`, generates `configs/dv_{ir,rgb}.yaml`, copies
E00/E14/E30 checkpoints into `refs/`, checks/downloads `yolo12s/m/n/26s`,
generates the COCO val GT if missing, and checks `pycocotools`, the DV tree and
the `tcorrupt` contract. It prints PASS/WARN/BLOCKED and writes
`logs/bootstrap.json`. `BLOCKED` means stop and read the message.

## 4. Smoke test (CPU, ~45–60 s, safe next to any running job)

```bash
python experiments/12_degraded_ir_distill/scripts/smoke_pipeline.py
```

It must end with `READY: all smoke checks passed`. It runs the unit tests, a
real 1-epoch `gt` and 1-epoch KD arm `b` on 24 frames at imgsz 128 on CPU,
checks `ref_meta.json`/`DONE`/`kd_log.csv`/stock `best.pt`, the resume
short-circuit, the 9-channel fused-teacher path, a queue dry-run and
machine-path hygiene. It sets `CUDA_VISIBLE_DEVICES=""`, so it never touches a
GPU (safe next to a running job or a non-srun GPU-process daemon). The chain
then runs two GPU smokes (`gt`+`b`, then the 9-channel `c`) and records `t_kd`
from the latter before any long run.

## 5. Start the chain

**Inside your existing salloc/tmux allocation (recommended):**

```bash
echo $SLURM_JOB_ID          # must print an id in the pane that owns the salloc
bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
```

The wrapper **re-executes itself under `srun --jobid=<allocation>`** (with
`--gres=gpu:1`), so every training process is inside an srun step. This is
required on sites whose daemon kills GPU processes started directly from the
allocation shell. It derives `JOB_END_EPOCH` from the allocation's `EndTime`,
then runs the standard chain; the chain resubmits a successor `sbatch` job
(`afterany:<this job>`) for the next 24 h link.

If your site rejects step-level GRES, override the step arguments:

```bash
SRUN_ARGS="--ntasks=1 --cpus-per-task=16" \
  bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
```

Do **not** run `chain.sbatch` directly in the allocation shell on such a site.

**Or a fresh 24 h allocation (if a GPU is free):**

```bash
mkdir -p experiments/12_degraded_ir_distill/logs/{slurm,chain}
sbatch --nodelist=<COMPUTE_NODE> experiments/12_degraded_ir_distill/slurm/chain.sbatch
```

Start it **once**; never `scancel` the allocation. To stop cleanly:
`touch experiments/12_degraded_ir_distill/logs/chain/PAUSE`.

## 6. Monitor

```bash
squeue -u $USER
tail -f experiments/12_degraded_ir_distill/logs/slurm/nqb_*.out
python experiments/12_degraded_ir_distill/scripts/queue_runner.py \
  --queue experiments/12_degraded_ir_distill/slurm/queue_n2.yaml \
  --status experiments/12_degraded_ir_distill/STATUS.md --dry-run
sed -n '/QUEUE:START/,/QUEUE:END/p' experiments/12_degraded_ir_distill/STATUS.md
```

## 7. Gates

After the relevant evals exist, assemble a gate (node 1's `hier_bootstrap.py`
owns the CIs; this writes the JSON schema + committed Markdown):

```bash
python experiments/12_degraded_ir_distill/scripts/assemble_gate.py \
  --gate B1 \
  --arm a:0=experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s0_e60_val_sev135.json \
  --arm b:0=experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s0_e60_val_sev135.json \
  --contrast b-a --decision INCONCLUSIVE \
  --rule "b-a >= +1.0 pp mPC_heldout with clean AP no worse than 0.3 pp" \
  --provisional
```

## What can be blocked (and why)

* `cp` items wait for node 1's capacity-matched dual-IR teacher at
  `$HANDOFF/node1/dual_ir_e14/weights/best.pt`. Everything else (a, b, c, e,
  f1/f2, d, g, A2, YOLO26s) proceeds.
* If E14 is missing, Pilot A and c/e/d/A2 are blocked; b/gt/a still run.
* `p12_infranet` is optional (not implemented) and does not block the rest.

## Rules that are easy to break

* Never resume these runs on a different node/path (the chain checks PIN_NODE).
* Never `git clean`, `reset --hard`, `rebase`, `commit --amend`, force-push.
* Never delete/modify `data/`, `*.pt`, `runs/`, `logs/`, `results/`.
* Heavy work only inside SLURM; the smoke is the only login-level training
  (CPU, 24 frames, 1 epoch) and is intentional.
