# STATUS — node 1 (ThermalChain)

Last updated: 2026-12-04 (day-0 setup, code complete, **not launched**)

## 1. Node and environment

| Field | Value |
|---|---|
| GPU (login-node probe) | NVIDIA RTX 6000 Ada Generation, 49,140 MiB, cc 8.9 |
| Driver | 580.178.04 |
| `r = t_node / 2.4` | **PENDING** (timing run not started) |
| `t_cond_val` (corrupt+predict+score 1,469 val) | **PENDING** |
| Env | `/home2/home/preetham_g/.conda/envs/gateir/bin/python` |
| Python / torch | 3.11.16 / `2.14.0+cu126` (torchvision `0.29.0+cu126`) |
| Ultralytics / pycocotools | `8.4.138` / present |
| PyAV | `18.1.1` (added for in-memory H.264, T2) |
| cu128 fallback env | not needed (cc 8.9 has sm_89 kernels in cu126) |
| `PARAMS_SHA` (current) | `1886c5881471…` (params not locked yet) |
| `SPLIT_SHA` (current) | `d888392d8941…` |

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

### Local validation (no cluster job)

The fast CPU contract suites pass locally on 2026-12-04:
`tests/test_tcorrupt.py` 26 passed; `tests/test_tbench.py` + `tests/test_chain.py`
15 passed (the E00 reference-scoring test is deferred to the allocation because
it is a full val+test pycocotools evaluation). Three defects were found and
fixed: a queue-runner typo, a Holm expectation, and a toy-GT id-0 artefact in
pycocotools (documented in README).

## 4. Gates

| Gate | Decision | Notes |
|---|---|---|
| `P3_harness_repro` | **PENDING** | must hit val 0.58757 ±0.0005 and test 0.57828 ±0.0002 before any corrupted number |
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
