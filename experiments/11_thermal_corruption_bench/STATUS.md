# STATUS — node 1 (ThermalChain)

Last updated: 2026-12-04 (day-0 setup, code complete, **not launched**)

## 1. Node and environment

| Field | Value |
|---|---|
| GPU (in allocation) | NVIDIA RTX 6000 Ada Generation, 48,508 MiB, cc 8.9 |
| Driver | 580.178.04 |
| `r = t_node / 2.4` | **0.646** (PROVISIONAL: smoke timing run at 1.551 min/epoch; clean re-measure queued) |
| `t_cond_val` (clean predict+score 1,469 val) | **0.79 min** (47.4 s); add ~0.1 min for corruption |
| Env | `/home2/home/preetham_g/.conda/envs/gateir/bin/python` |
| Python / torch | 3.11.16 / `2.14.0+cu126` (torchvision `0.29.0+cu126`) |
| Ultralytics / pycocotools | `8.4.138` / present |
| PyAV | `18.1.1` (added for in-memory H.264, T2) |
| cu128 fallback env | not needed (cc 8.9 has sm_89 kernels in cu126) |
| `PARAMS_SHA` (current) | `1886c5881471…` (params not locked yet) |
| `SPLIT_SHA` (current) | `d888392d8941…` |
| Weight hashes | `yolo12s e915c2c4…`, `yolo12m 4c6d1797…`, `yolo26s 646f8bc3…`, `yolo12n/yolo26n` present |
| E00 / E14 / E30 / E10 best.pt | `a5645f73…` / `7e8c3337…` / `ef9fd736…` / present; all have args/results/ref_meta/DONE |
| Labels found | IR train 17,962 images / 33 backgrounds; IR val 1,469 / 2; RGB train 512, val 27 |
| GT max boxes per image | val **135**, test **194** → maxDet 300 is now reported beside the locked maxDet 100 |

GPU fields must be re-confirmed **inside** the first allocation
(`nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version`).

## 2. Chain

| Field | Value |
|---|---|
| Chain job id | **NONE — not submitted** |
| Link | — |
| State | `queue_n1.yaml` and `chain.sbatch` ready; launch deliberately paused |

Do not start a second chain while `squeue -u $USER -h -n nqa` is non-empty.
Stop only with `logs/chain/PAUSE`; never `scancel` an allocation.

## 3. Queue

Estimates are A100-hours from the plan; node-hours = A100-h × `r` once `r` is
measured. The runner rewrites this table after every item.

<!-- QUEUE:START -->
| id | prio | status | est A100-h | est node-h | actual h | run dir |
|---|---:|---|---:|---:|---:|---|
| P0a_pytest | 0 | ready | 0.1 | — | — | — |
| P0a_timing | 0 | ready | 0.5 | — | — | runs/timing_e00 |
| P1a_e00fix_s0..2 | 2 | ready | 12 | — | — | runs/e00fix_s* |
| P1b_dualir_e14_s0 | 3 | ready | 8 | — | — | runs/dualir_e14_s0 |
| P5_yolo12m_ir_s0 | 4 | ready | 12 | — | — | runs/yolo12m_ir_s0 |
| P6_e14_rgbdrop_s0 | 5 | ready | 9 | — | — | runs/e14_rgbdrop_s0 |
| P7_yolo26s_ir_s0 | 6 | ready | 5 | — | — | runs/yolo26s_ir_s0 |
| P3/P4 evaluations | 1/7 | ready | 0.2–1.5 each | — | — | results/eval |
| P9_similarity / P9_spectral | 9 | ready | 4 / 6 | — | — | results |
| P8/P10/P11/P14 | 20+ | blocked | — | — | — | — |
<!-- QUEUE:END -->

### Smoke job 10729 (2026-12-04, `qsm`, 2 h, finished in ~20 min)

- **P3 harness reproduction: PASS.** val **0.587382** (target ±0.0005), test
  **0.578286** (target ±0.0002), paired square path **0.588333** (expected
  ≈0.5883).
- All 42 exp-11 tests pass in the allocation, including the E00 reference test.
- Preflight PASS: data/labels/GT/checkpoints/weights present; GPU cc 8.9;
  `pycocotools` and `av 18.1.1` present; `tensorrt` absent (C4 blocked).
- Training wrapper: 1-epoch smoke 0.047 h; 2-epoch timing 0.058 h (93.1 s
  epoch 2) → `r = 0.646`, outside the plan's Ada band (1.1–1.4); re-measured
  cleanly in the chain before any timing claim.
- Scripts smoke: characterise, severity tables, UNIRI split, DVC BLOCKED, TRT
  BLOCKED (exit 3), spectral OK; similarity fixed (DetectionModel forward) and
  re-tested on CPU.
- **Path bug found:** the smoke used a relative `$EXP`, so the launcher wrote
  `09_graph_fusion/experiments/11_.../runs/{smoke_tiny,timing_e00}` (88 MB,
  untracked). The queue uses absolute paths and is correct. The stray directory
  is left in place (never delete training artifacts without approval) and is
  flagged in §6.
- Legacy 09/10 pytest initially failed collection (`No module named eval`); the
  queue now sets `PYTHONPATH` to both `src/` trees.

## 4. Gates

| Gate | Decision | Notes |
|---|---|---|
| `P3_harness_repro` | **PASS** | val 0.587382, test 0.578286, paired 0.588333 (smoke 10729) |
| `G0_benchmark_sanity` | PENDING | needs P4 |
| `calibration_realism` | PENDING | needs P2 datasets/lock |
| `pilot_C`, `pilot_D`, `pilot_E2` | PENDING | — |
| `G3_eval`, `final_test` | PENDING | — |

No gate is marked PASS. Nothing here is a result.

## 5. Headline numbers

None yet. Reference facts only:

- E00 clean, locked test: **0.57828** (val 0.58757); the square-letterbox
  paired path gives ≈0.5883 on val (internal audit, to be re-measured).
- E14 `e14_v2_100ep` exists (ref_meta 2026-11-28); test **0.5986** per the
  internal audit, **not re-scored here**.
- E30 `e30_v2_100ep` exists; test 0.59881 (09 locked campaign).
- E10 `e10_v2_100ep` exists.

All are **PROVISIONAL** until re-scored through the ThermalChain harness.

## 6. Blockers and questions for the user

1. **Launch approval.** The queue is ready but not submitted (per instruction).
   Waiting for the user to approve `sbatch` + tmux.
2. **GPU identity.** Confirm the allocation really lands on the RTX 6000 Ada
   (`PIN_NODE=ub`). If a Blackwell node is ever added, a cu128 env is required.
3. **External data.** DroneVehicle-C is absent; P10 will record BLOCKED unless a
   licensed URL is supplied. SCaN-TIR / IRBFD access still to be confirmed.
4. **INT8 corrupted calibration.** Clean calibration is implemented; the
   corrupted-set ablation needs a custom TensorRT calibrator and is not silently
   substituted. Ask before adding it.
5. **Stray smoke artifacts.** `experiments/09_graph_fusion/experiments/11_...`
   (88 MB) was created by the relative-path smoke bug. It is untracked and not
   used. Ask before deleting.
6. **Jetson latency** is not available; C4 numbers will be RTX 6000 Ada unless
   the user provides access.

## 7. Hand-off log (`$HANDOFF/node1/`)

| File | sha256 | Purpose |
|---|---|---|
| — | — | nothing handed off yet |

E14 `best.pt` already exists in the shared tree at
`experiments/09_graph_fusion/runs/e14_v2_100ep/weights/best.pt`
(sha256 `7e8c3337…`), so node 2 does not need a copy unless it wants one.

## 8. What node 2 needs from node 1 next

1. `tcorrupt` API freeze (version 1.0 is implemented; freeze file is written
   **after** the contract tests pass in the allocation).
2. `PARAMS_SHA` / `SPLIT_SHA` (current values in `params/dvtc_v1.yaml`; not
   locked until the week-2 calibration).
3. The dual-IR teacher checkpoint (`dualir_e14_s0`) once P1b runs.
4. The E00-fixed seeds once P1a runs.

## 9. Requests to node 2

None yet. Node 2 should place `experiments/12_degraded_ir_distill/src/dirkd/VIEWS_FROZEN`
when its view API is frozen; P8/P11 are blocked on it.
