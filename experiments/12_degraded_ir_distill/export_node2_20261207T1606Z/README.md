# Experiment 12 — degraded-view privileged-teacher distillation (node 2)

*When the deployed thermal camera is degraded, which privileged teacher helps a
real-time IR-only detector, and why?*

This tree owns the **3-view data pipeline, teachers, losses, out-of-fold probe,
method (arm `e`) and every student arm**. Node 1 owns `tcorrupt`, evaluation,
statistics, controls (dual-IR teacher, YOLO12m, YOLO26s, E00 seeds) and
TensorRT. Nothing under `experiments/01`–`11` is edited; those `src` dirs are
imported read-only.

## Layout

```
README.md  STATUS.md  prereg/PREREG_method_v1.md
src/dirkd/
  tcorrupt_shim.py  shared ThermalChain contract (+ local stub, day-0 only)
  sampler.py        EpochIndexSampler: encoded epoch*n+i indices
  views.py          CorruptibleYOLODataset + TriViewDataset (3/6/9 channels)
  teachers.py       frozen clean-IR / fused / dual-IR / degraded teachers
  losses.py         scale-corrected feature/score/box KD, DecomposedKDScaled
  probe.py          LevelProbe, ProbeBank, mu_hat, rho_D, fold routing
  trainer.py        DegradedKDTrainer (all arms)
  arms.py           the pre-registered arm registry
  label_streams.py  Pilot E1 (IR vs RGB labels)
  pilot_a.py        Pilot A (how much of E14's gain is the RGB residual)
scripts/
  train_student.py  --arm/--seed/--epochs -> runs/<arm>_<student>_s<k>_e<N>
  fit_probe.py      fit mu_hat / rho_D out-of-fold (arm e)
  mc_variance.py    V_hat over the 15x5 grid (Proposition 1 test 2)
  queue_runner.py   priority queue executor (exit 0/3/4 contract)
  day0_timing.py    tests + E00 2-epoch timing -> r
  make_queue.py     regenerates slurm/queue_n2.yaml
  decide_a2.py      pick the better of A2b/A2c after seed-0 evals
slurm/chain.sbatch  chained-resume 24 h template (verbatim from the plan)
slurm/queue_n2.yaml generated queue (do not hand-edit)
tests/               views, losses/trainer, probe, queue
```

`logs/`, `runs/`, `results/`, `configs/`, `refs/` are gitignored local state.

## Day-0

```bash
source experiments/12_degraded_ir_distill/logs/node.env   # local, gitignored
python experiments/12_degraded_ir_distill/scripts/day0_timing.py   # in SLURM
```

`day0_timing.py` runs the 09/10 pytest suites and a 2-epoch E00 through the
unchanged 09 launcher, then writes `logs/timing.json` with `r = t_node / 2.4 min`.

## Running one arm

```bash
python scripts/train_student.py --arm b --seed 0 --epochs 100
```

Resumes from its own `weights/last.pt` and `kd_state.pt`; exits 0 if `DONE`
exists or the checkpoint is complete; exits 4 if the teacher/probe is missing
(blocked, needs a human). `ref_meta.json` records the resolved configuration,
git SHA, teacher sha256, `params_sha`, GPU and `r`.

## Chained queue

```bash
mkdir -p experiments/12_degraded_ir_distill/logs/{slurm,chain}
sbatch --nodelist=$PIN_NODE experiments/12_degraded_ir_distill/slurm/chain.sbatch
```

Start it **once**. Stop with `logs/chain/PAUSE`; never `scancel` an allocation.
The runner exits 3 on a time guard (the chain resubmits), 0 when the queue is
finished, 4 when it is blocked on an external artifact.

## Non-negotiable checks

* KD scale: `total = det.sum() + bs * ramp * (lf*Lf + ls*Ls + lb*Lb)`;
  `kd_over_det` is logged every 50 iterations to `kd_log.csv`.
* Corrupted views are deterministic in `(seed, epoch, index, tile, slot)`, use
  no global RNG, copy the image buffer, and never write corrupted pixels.
* Every arm shares init, data order, corruption draws, epochs, `patience=epochs`,
  `close_mosaic=10`, MuSGD and batch 16 (common random numbers).
* Albumentations is off (`augmentations=[]`) for every arm.
* Ultralytics val AP only drives `best.pt`; tables use pycocotools via
  `experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py`.
* The locked test is never scored before a LOCK exists.
