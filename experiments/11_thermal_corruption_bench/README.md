# Experiment 11 — ThermalChain (node 1)

Node 1 of the ThermalChain paper: **C1 benchmark**, all **evaluation and
statistics**, the **controls**, and **C4 deployment**. Node 2 owns the views,
teachers, losses, probe and student arms under `experiments/12_degraded_ir_distill/`.

This tree is self-contained. Experiments 01–10 and 12 are imported **read-only**
(their `src/` is added to `sys.path`); no file outside this tree is edited.

## Benchmark identity

| Item | Value |
|---|---|
| API version | `1.0` |
| Families | 15, in `tcorrupt.FAMILIES` order |
| Stages | scene, atmosphere, geometry, optics, detector, processing, transport |
| Seen (training) | S1, O1, O3, D1, D2, P1, T1 |
| Held out (eval only) | S2, A1, G1, O2, D3, D4, P2, T2 |
| Box-aware | `S2_crossover` only |
| Severities | 1–5 (L1–L3 in-envelope, L4–L5 stress) |
| `PARAMS_SHA` | sha256 of `params/dvtc_v1.yaml` |
| `SPLIT_SHA` | sha256 of canonical `(FAMILIES, SEEN, HELDOUT)` |

`PARAMS_SHA` and `SPLIT_SHA` are printed by `import tcorrupt` and written into
every result, gate and LOCK. The params are **not locked yet**; the lock happens
at the end of week 2 after the real-data calibration (see
`prereg/PREREG_benchmark_v1.md`).

## Layout

```
params/dvtc_v1.yaml            operator parameters (single source of truth)
prereg/PREREG_benchmark_v1.md  pre-registered rules and predictions
src/tcorrupt/                  shared corruption API (node 2 imports this only)
src/tbench/                    evaluation, metrics, bootstrap, locks, similarity
src/controls/                  dual-IR / RGB-dropout views + training wrapper
scripts/                       queue runner, dataset characterisation, TRT, splits
slurm/                         chain.sbatch + queue_n1.yaml
tests/                         contract tests (run inside SLURM)
reports/                       committed gate reports
results/                       JSON, LOCKs, preds (gitignored)
runs/                          node-1 training runs (gitignored)
logs/                          node.env, chain state, SLURM logs (gitignored)
```

## Day-0 environment (verified 2026-12-04)

- Python `/home2/home/preetham_g/.conda/envs/gateir/bin/python` 3.11.16
- `torch 2.14.0+cu126`, `torchvision 0.29.0+cu126`, `ultralytics 8.4.138`
- `pycocotools` present; `av 18.1.1` added for in-memory H.264 (T2)
- GPU in the allocation: RTX 6000 Ada, 49,140 MiB, compute capability 8.9 —
  cu126 has sm_89 kernels, so no cu128 fallback env is needed.
- DroneVehicle v2 tree: 17,962 / 1,469 / 8,980 pairs (train/val/test), labels
  complete; configs and COCO GT already exist in 09.
- `e14_v2_100ep/weights/best.pt` **exists** with `ref_meta.json`
  (test AP 0.5986 per the internal audit), so P1c is not needed.

Node-local settings live in `logs/node.env` (gitignored). Hand-off root:
`/home2/home/preetham_g/thermalchain_handoff/{node1,node2}`.

## Running

All heavy work runs inside SLURM. The chain is started **once** (see
`slurm/chain.sbatch`); stop it only with `logs/chain/PAUSE`.

Tests:

```bash
$PY -m pytest experiments/11_thermal_corruption_bench/tests -q
```

Clean reproduction gate (must pass before any corrupted number):

```bash
$PY experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py \
  --weights experiments/09_graph_fusion/runs/e00_ir/weights/best.pt \
  --split val --protocol clean \
  --dataset-root experiments/09_graph_fusion/data/dronevehicle_v2/yolo \
  --gt experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json \
  --out experiments/11_thermal_corruption_bench/results/eval/e00_ir_val_clean.json
# target 0.58757 (±0.0005); test target 0.57828 (±0.0002), test needs --lock
```

Corruption sweep (val):

```bash
$PY .../eval_corrupt.py --weights <best.pt> --split val --protocol full \
  --dataset-root <DV_ROOT> --gt <dv_v2_ir_val.json> --out <out.json>
```

Paired regret grid:

```bash
$PY .../eval_paired_corrupt.py --out <out.json> \
  --ir-conditions clean,fam:D1_netd:sev:3 --rgb-modes clean,missing,blur3 \
  --models e14=<e14.pt>:6 e00=<e00.pt>:3
```

Training through the unchanged 09 launcher, with forced recipe and time guard:

```bash
$PY src/controls/train_control.py --name <run> --mode ir --seed 0 --epochs 100 \
  --patience 100 --close-mosaic 10 --optimizer MuSGD \
  --data <09>/configs/dronevehicle_v2_ir.yaml --project <abs>/runs
# dual-IR: --mode pair --fuse E14 --dual-mode irir --rgb-yaml <09>/configs/dronevehicle_v2_ir.yaml
```

## Hard rules encoded here

- `corrupt` is pure, deterministic, never mutates its input, and never touches
  `random`, NumPy-global or torch RNGs.
- Corrupted frames are never written as JPEG; transport codecs run in memory.
- Only pycocotools (`eval/coco_eval.evaluate`, conf 0.001, maxDet 100) scores.
- Test is refused without a LOCK whose weights/params/split SHAs match.
- Selection is val only; corruption-trained arms use `mixed_seen_val`.
- S2 is reported as a **stress row**; it enters the primary held-out metric only
  after the leakage test passes (A5).
- Every robustness number is IR-corrupted, and the IR-only baseline is always
  printed beside it.

## Status and caveats

See `STATUS.md` for the live queue, gates and blockers. Known design notes:

- **Severity descriptor.** Laplacian variance is not monotone for JPEG/H.264 at
  low quality because the 8×8 block grid adds high-frequency energy; the
  contract test therefore accepts SSIM monotonicity for transport (documented
  in `tests/test_tcorrupt.py`).
- **A1** uses `tau_a` directly as the transmission at R = 140 m; the visibility
  column in the params is the nominal physical label, not a Koschmieder
  inversion (the two columns are not numerically consistent, and `tau_a` is the
  quantity the operator applies).
- **S2** moves the body mean to `b + alpha*(mb-b)` and retains internal texture
  with `eta = max(alpha, 0.3)`; negative alpha inverts the body. It never makes
  a flat patch, and it requires GT boxes.
- **D3** uses one fixed pattern per (shape, severity), not per image.
- **T2** needs PyAV with libx264 (verified in `gateir`).
- **GT id 0.** The 09 DroneVehicle GT numbers annotations from 0, and
  pycocotools' accumulator treats a match to id 0 as unmatched
  (`dtMatches > 0`). Exactly one annotation is therefore a permanent false
  negative in every arm; the effect is ~1e-5 AP, identical across arms, and the
  locked 09 references were produced with this GT, so it is held fixed rather
  than rewritten.
- Calibration against SCaN-TIR/IRBFD/UNIRI-TID and the params lock are still
  pending (P2). DroneVehicle-C is not present (P10 records BLOCKED).
