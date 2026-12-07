# STATUS — node 1 (ThermalChain)

Last updated: 2026-12-04 (day-0 setup, code complete, **not launched**)

## 1. Node and environment

| Field | Value |
|---|---|
| GPU (in allocation) | NVIDIA RTX 6000 Ada Generation, 48,508 MiB, cc 8.9 |
| Driver | 580.178.04 |
| `r = t_node / 2.4` | **0.693** (chain timing run: 1.663 min/epoch; PROVISIONAL until P1a wall time) |
| `t_cond_val` (clean predict+score 1,469 val) | **0.79 min** (47.4 s, measured twice); add ~0.1 min for corruption |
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
| Previous chain | **10731** COMPLETED 2026-12-05T06:12Z after **8:30:05** (not the 24 h limit) |
| Cause | `P1b_dualir_e14_s0` crashed instantly: `ModuleNotFoundError: No module named 'gfdata'`; three identical crashes stopped the chain |
| Finished before the crash | `e00fix_s0/s1/s2` all 100 epochs + DONE (wall 2.768 / 2.743 / 2.774 h), timing, characterisation, API freeze, all P3 gates |
| Fix | `controls/dual_ir_dataset.py` now resolves `09/src` itself; `train_control.py` also adds it; a one-time 1-epoch dual-IR smoke PASSED |
| Relaunch | tmux `nqa` → `salloc` 24 h → each queue item via `srun`; monitor `tmux attach -t nqa` |
| Current job | **10968** — one **24 h `salloc`** (`TimeLimit=1-00:00:00`, `gres/gpu=1`, 16 CPU, 64 GB), resumed `P4_dualir_full` at 21:46Z |
| Current step | `10968.0` (`python`, the paired eval) — an `srun` step **inside** 10968, not a new allocation |
| Queue-time note | `squeue` `TIME` is **elapsed**, not remaining; 10968 had ~23 h 45 m left at 22:01Z. The elapsed clock reset from 10963 only because 10963 ended in the quota crash |
| Quota | **212G / 220G** (8G free); caches freed, old logs gzipped, atomic writes + per-cell resume added |

Do not start a second chain while `squeue -u $USER -h -n nqa` is non-empty.
Stop only with `logs/chain/PAUSE`; never `scancel` an allocation.

## 3. Queue

Estimates are A100-hours from the plan; node-hours = A100-h × `r` once `r` is
measured. The runner rewrites this table after every item.

<!-- QUEUE:START -->
| id | prio | status | est A100-h | est node-h | actual h | run dir |
|---|---:|---|---:|---:|---:|---|
| P0a_preflight | 0 | done | 0.2 |  |  |  |
| P0a_pytest | 0 | done | 0.1 |  |  |  |
| P0a_timing | 0 | done | 0.5 |  |  | {exp}/runs/timing_e00 |
| P0a_timing_report | 1 | done | 0.1 |  |  |  |
| P2_characterise | 1 | done | 0.5 |  |  |  |
| P3_harness_gate | 1 | done | 0.1 |  |  |  |
| P3_lock_e00 | 1 | done | 0.1 |  |  |  |
| P3_repro_paired | 1 | done | 0.2 |  |  |  |
| P3_repro_test | 1 | done | 0.3 |  |  |  |
| P3_repro_val | 1 | done | 0.2 |  |  |  |
| P0b_freeze | 2 | done | 0.1 |  |  |  |
| P1a_e00fix_s0 | 2 | done | 4 |  |  | {exp}/runs/e00fix_s0 |
| P1a_e00fix_s1 | 2 | done | 4 |  |  | {exp}/runs/e00fix_s1 |
| P1a_e00fix_s2 | 2 | done | 4 |  |  | {exp}/runs/e00fix_s2 |
| P2_severity_tables | 2 | done | 0.5 |  |  |  |
| P1a_eval_clean_s0 | 3 | done | 0.2 |  |  |  |
| P1a_eval_clean_s1 | 3 | done | 0.2 |  |  |  |
| P1a_eval_clean_s2 | 3 | done | 0.2 |  |  |  |
| P1a_handoff_s0 | 3 | done | 0.1 |  |  |  |
| P1a_handoff_s1 | 3 | done | 0.1 |  |  |  |
| P1a_handoff_s2 | 3 | done | 0.1 |  |  |  |
| P1a_seed_spread | 3 | done | 0.1 |  |  |  |
| P1b_dualir_e14_s0 | 3 | done | 8 |  |  | {exp}/runs/dualir_e14_s0 |
| P1b_handoff_dualir | 3 | done | 0.1 |  |  |  |
| P2_lock_params | 3 | blocked | 0.1 |  |  |  |
| P5_yolo12m_ir_s0 | 4 | done | 12 |  |  | {exp}/runs/yolo12m_ir_s0 |
| P6_e14_rgbdrop_s0 | 5 | done | 9 |  |  | {exp}/runs/e14_rgbdrop_s0 |
| P7_yolo26s_ir_s0 | 6 | done | 5 |  |  | {exp}/runs/yolo26s_ir_s0 |
| P7_yolo26s_ir_s1 | 6 | done | 5 |  |  | {exp}/runs/yolo26s_ir_s1 |
| P7_yolo26s_ir_s2 | 6 | done | 5 |  |  | {exp}/runs/yolo26s_ir_s2 |
| P4_e00_val_full | 7 | done | 1.5 |  |  |  |
| P4_g0_gate | 7 | done | 0.1 |  |  |  |
| P4_dualir_full | 8 | ready | 3 |  | 1.21 |  |
| P4_e00fix_s0_val_full | 8 | ready | 1.5 |  |  |  |
| P4_e00fix_s1_val_full | 8 | ready | 1.5 |  |  |  |
| P4_e00fix_s2_val_full | 8 | ready | 1.5 |  |  |  |
| P4_paired_core | 8 | ready | 3 |  |  |  |
| P4_paired_full | 8 | ready | 6 |  |  |  |
| P5_yolo12m_val_full | 8 | ready | 1.5 |  |  |  |
| P7_yolo26s_s0_val_full | 8 | ready | 1.5 |  |  |  |
| P7_yolo26s_s1_val_full | 8 | ready | 1.5 |  |  |  |
| P7_yolo26s_s2_val_full | 8 | ready | 1.5 |  |  |  |
| P2_s2_leakage | 9 | ready | 1 |  |  |  |
| P4_paired_summary | 9 | blocked | 0.1 |  |  |  |
| P6_regret_rgbdrop | 9 | ready | 2 |  |  |  |
| P9_similarity | 9 | ready | 4 |  |  |  |
| P9_spectral | 9 | ready | 6 |  |  |  |
| A6_headroom | 12 | blocked | 14 |  |  |  |
| P8_uniri_split | 20 | done | 0.1 |  |  |  |
| P8_uniri_student | 21 | blocked | 5 |  |  |  |
| P10_dvc | 22 | done | 0.1 |  |  |  |
| P11_loso | 23 | blocked | 32 |  |  |  |
| A2_placebo | 25 | blocked | 8 |  |  |  |
| A4_baselines | 25 | blocked | 12 |  |  |  |
| P15_trt_fp16 | 25 | blocked | 1 |  |  |  |
| P12_augset | 26 | blocked | 27 |  |  |  |
| P13_baselines | 26 | blocked | 8 |  |  |  |
| P16_sim2real | 26 | blocked | 25 |  |  |  |
| P17_flir3 | 27 | blocked | 14 |  |  |  |
| P18_model_zoo | 27 | blocked | 40 |  |  |  |
| P14_locked_test | 30 | ready | 80 |  |  |  |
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
| `G0_benchmark_sanity` | **PASS (provisional)** | clean E00 0.587382; mPC 0.480861; L3 drop 8.27 pp; 13 families >5 pp at L5; worst P2_hotsource 0.1558 |
| API freeze | **DONE** | `src/tcorrupt/API_FROZEN`, version 1.0, commit 2fafd7c |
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

### Training arms completed (2026-12-05/06)

All 100-epoch arms reached `DONE`: P1b dual-IR E14, P5 YOLO12m IR, P6
E14+RGB-dropout, P7 YOLO26s IR seeds 0–2. Their pycocotools corruption
evaluations are still pending; no Ultralytics-validator number is reported.

### P1a seed spread (2026-12-05, **PROVISIONAL**, pycocotools clean val)

| seed | val AP | wall |
|---|---:|---:|
| s0 | 0.582928 | 2.768 h |
| s1 | 0.591290 | 2.743 h |
| s2 | 0.590227 | 2.774 h |

- mean **0.588148**, sd **0.455 pp**, range **0.836 pp**.
- `sd > 0.4 pp` → every pp threshold is scaled by **×1.138**.
- single-seed decisive threshold **0.910 pp**; MDE at 5 seeds **0.570 pp**.
- Report: `reports/P1a_seed_spread.md`. No training run was repeated; the
  three checkpoints were only evaluated.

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
5. **Quota incident 2026-12-06 (21:41Z).** The home quota hit 220G/220G;
   `P4_dualir_full` died on `write_text` with `OSError: [Errno 122]`. Freed
   npm/conda-pkg/torch/HF/mamba/VS Code caches (8G headroom), gzipped the old
   chain log, added atomic prediction writes and per-cell resume. Job 10968
   resumed the completed paired cells. A `QUOTA_LOW` guard stops the loop below
   5G free instead of crashing.
6. **Incident 2026-12-06 (08:58Z).** The evaluation loop hit `MAX_LINKS=60` because
   `P4_e10/e14/e30_val_full` fed 3-channel IR to the 6-channel `GFYOLO` models
   (error: input 0 channels), and `salloc_chain.sh` reset the crash counter on
   every allocation. Fixed by routing fused models through
   `eval_paired_corrupt` (`--ir-protocol full`) and removing the unconditional
   counter reset. G0 was computed independently and PASSED.
7. **Incident 2026-12-05.** The old chain stopped because `gfdata` was not on
   `sys.path` before the dual-IR import. Fixed in `dual_ir_dataset.py` and
   `train_control.py`; a 1-epoch dual-IR smoke passed. The already-finished
   s0/s1/s2 runs, their evals, the seed spread and the s0 handoff are marked
   done, so the queue will not repeat them.
8. **Legacy test cwd.** `test_close_mosaic_is_noop` failed only because pytest
   ran from the repo root while the test uses relative `configs/...` paths. It
   is not a model regression; the queue now runs the 09 and 10 suites from their
   own directories with `PYTHONPATH=src`.
9. **Stray smoke artifacts.** `experiments/09_graph_fusion/experiments/11_...`
   (88 MB) was created by the relative-path smoke bug. It is untracked and not
   used. Ask before deleting.
10. **Jetson latency** is not available; C4 numbers will be RTX 6000 Ada unless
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
