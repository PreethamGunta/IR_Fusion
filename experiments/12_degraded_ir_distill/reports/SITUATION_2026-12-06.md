# GATE-IR / ThermalChain — node-2 situation report

Snapshot: **2026-12-06T21:16:42Z** · repo `gate_ir_release` · HEAD `73272f0`

## 0. One-paragraph summary

The 3-view degraded-IR distillation pipeline is implemented and verified. Before the host GPU broke, the run node completed 60-epoch screens for arms `a` (augmentation only) and `b` (clean-IR teacher), plus the born-again control, their evals, the out-of-fold probe and MC-variance grid. The paired `b − a` signal is **positive**: held-out mPC **1.056 pp** (primary, S2 excluded) mean over 2 seeds, with clean AP also positive. This is **PROVISIONAL** (2 seeds, 60 epochs, `sev135`), not a result. The RGB-privilege arms (`c`, `cp`, `d`, `A2b/c`, Pilot A) are blocked on the missing E14 checkpoint; the method arm `e` and the full 100-epoch budgets have not run yet. A NVML userspace/kernel mismatch (580.196 vs 580.178) broke `nvidia-smi`, but CUDA works through libcuda/torch (6 devices, a real matmul succeeds), so GPU jobs can run; the chain guard was too strict and now tests CUDA directly. The queue is intact on disk and resumes.

## 1. Mission and pre-registered logic

**Question:** when the deployed thermal camera is degraded, which privileged teacher helps a real-time IR-only detector, and why?

**Theory (a test, not a discovery).** For a fixed degraded student input `Z`, a more privileged teacher is never a lower-variance target: `Var(T_P'|Z) ≥ Var(T_P|Z)` (Yang et al. 2022 already proved a related variance result). Pre-registered predictions: (i) fused ≤ capacity-matched dual-IR for a degraded student; (ii) dual-IR vs clean-IR is a capacity effect with no predicted sign; (iii) clean-IR vs degraded-view teacher is an estimation-vs-variance trade-off (sign open); (iv) teacher gain follows an inverted U in severity. Primary contrasts (Holm): `b−a`, `b−f-self`, `c−cp`, `e−b`. Title is not chosen until `b−f-self` is known.

**Novelty guard.** Clean-teacher KD under corruption is published (Pham 2025, JFD3, Tian). The contribution is the decomposition, the theory, its tests, and the Bayes-projected `ρ_D`-routed method.

## 2. Node-1 status (from its bundle)

* `tcorrupt` v1.0 **frozen**; `params_sha 1886c5881471…`, split `d888392d8941…`; 15 operators / 7 stages / 5 severities.
* P3 harness reproduction **PASS**: E00 val **0.587382** (target 0.58757 ±0.0005), test **0.578286** (target 0.57828 ±0.0002), paired square **0.588333**.
* Node-1 timing: 1.663 min/epoch → **r = 0.693**; clean val eval 0.79 min; pycocotools + av 18.1.1 present; TensorRT missing.
* 53-item node-1 queue: benchmark calibration, LOSO, controls (dual-IR, YOLO12m, YOLO26s), statistics and TensorRT. See `thermalchain_node1/STATUS.md` and `BUNDLE_REPORT.md`.
* The host `nvidia-smi`/NVML mismatch affects node-1 tooling too, but CUDA jobs can run; node-1 live state is not independently verified.

## 3. Node-2 status

* Code tree: `src/dirkd`, `scripts`, `slurm`, `tests`, docs. **40 unit tests pass**; CPU end-to-end smoke (`gt`, KD `b`, 9-ch `c`) is **READY**; E14-missing smoke is READY with one skip.
* Portable queue: **155 items / 527.8 A100-h**; every path repo-relative; dry-run OK. Full runs are gated behind 2-epoch smokes; evals behind a dependency check.
* Measured on the run node: `t_node = 91.13 s` (epoch1 129.945 s, epoch2 221.075 s) → **r = 0.633**. `t_kd` was not measured because the 9-ch smoke is blocked on E14 (`p0c/p0d`).

## 4. Results so far

Only small artifacts are in this bundle; checkpoints and per-image predictions stay on the run node.


| run | arm | seed | ep | wall_h | best val (Ultralytics) | kd/det | clean AP | mPC | held-out | held-out noS2 | L45 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a_yolo12s_s0_e60 | a | 0 | 60 | 1.768 | 0.62465 | None | 0.5918172557452405 | 0.5360062200211121 | 0.5001338056417671 | 0.5017351737053877 | 0.483584791408256 |
| a_yolo12s_s1_e60 | a | 1 | 60 | 1.807 | 0.62166 | None | 0.5815702455590874 | 0.5292651193287182 | 0.49537851464554444 | 0.49684619142210656 | 0.4792823303982157 |
| b_yolo12s_s0_e60 | b | 0 | 60 | 2.619 | 0.63213 | 0.0894811122435694 | 0.5984690157896171 | 0.5458312623131155 | 0.5120615763879184 | 0.513144296263107 | 0.4969515859269878 |
| b_yolo12s_s1_e60 | b | 1 | 60 | 2.992 | 0.62921 | 0.08976444058159888 | 0.588615480650441 | 0.5385270229137581 | 0.5052133372579984 | 0.506552727797885 | 0.49233242331799604 |
| born_again_yolo12s_s0_e60 | born_again | 0 | 60 | 2.611 | 0.62677 | 0.08068062489369651 | 0.5888967529770972 | 0.5360019929800047 | 0.5005644190712109 | 0.5022514085750711 | 0.4829405450797052 |
| gt_ident_yolo12s_s0_e10 | gt | 0 | 10 | 0.3 | 0.521 | None | None | None | None | None | None |

**Paired contrasts (percentage points; positive = b better).**

`gt_ident_yolo12s_s0_e10` is **INVALID** (mosaic closed at epoch 0); re-run as `gt_ident2` with `--close-mosaic 0`.

| contrast | metric | per-seed | mean | n |
|---|---|---|---:|---:|
| b−a | mPC_heldout | [1.193, 0.983] | 1.088 | 2 |
| b−a | mPC_heldout_primary_excl_S2 | [1.141, 0.971] | 1.056 | 2 |
| b−a | mPC | [0.983, 0.926] | 0.955 | 2 |
| b−a | mPC_L45 | [1.337, 1.305] | 1.321 | 2 |
| b−a | clean_AP | [0.665, 0.705] | 0.685 | 2 |
| born_again−a | mPC_heldout | [0.043] | 0.043 | 1 |
| born_again−a | mPC_heldout_primary_excl_S2 | [0.052] | 0.052 | 1 |
| born_again−a | mPC | [-0.0] | 0.0 | 1 |
| born_again−a | mPC_L45 | [-0.064] | -0.064 | 1 |
| born_again−a | clean_AP | [-0.292] | -0.292 | 1 |

**Interpretation.** On the primary held-out metric (S2 excluded), `b−a` is **1.056 pp** mean (per seed [1.141, 0.971]) and clean AP is **0.685 pp** (no clean penalty). `born_again` is indistinguishable from `a`. The B1 rule wants ≥ +1.0 pp primary held-out with no clean penalty: seed 0 passes, seed 1 is borderline, and clean AP is higher for b in both seeds. This is a promising but **PROVISIONAL** signal; the 100-epoch, 5-seed arms decide it. The `a` seed spread is about 1 pp clean, so do not treat 2-seed differences as settled. The table's `held-out` column includes S2; `held-out noS2` is the primary.

**Probe / MC / label streams.** Probe R²: P3 0.72/0.72, P4 0.69/0.69, P5 0.39/0.40; mosaic-leak flag **False**. MC `V_hat` over 70 cells ranges 0.17–1.45 (S2 excluded per A5). Pilot E1: matched-box watch-class disagreement **0.88%** → **drop_topic**; label-noise topic is not a confound.

## 5. What has *not* run (important)

* **No `c` / `cp` / `d` / `A2b` / `A2c` / Pilot A**: E14 is absent. The RGB-privilege test and the clean fair-KD re-test cannot be evaluated.
* **No method arm `e`**: it is independent of E14 but the chain stopped before it ran (successor storm / nvidia-smi false negative). Its probe is fitted and healthy.
* **No full-budget 100-ep arms** and no f1/f2/g/YOLO26 yet; only the a/b/born-again 60-ep screens completed.
* **No gates** have been assembled; no LOCK; params are not locked. The locked test has not been scored.

## 6. Queue, time and current blocker

* Queue: **155 items, 527.8 A100-h**; status now: done 15, pending 37, blocked 103. Most blocked items are the E14/dual-IR external waits plus not-yet-produced smoke/probe prerequisites.
* At r = 0.633: full **13.9 days**, runnable without E14/dual-IR **11.2 days**, E14 remainder **1.9 days**, `cp` **0.8 days** (24 h links, no queue wait).
* **GPU access is fine through CUDA.** `nvidia-smi` fails (NVML 580.196 vs kernel 580.178), but `torch.cuda.is_available()` is True with 6 devices, the device name resolves, and a real 64x64 matmul succeeds; other users run jobs. The chain now tests a CUDA matmul and proceeds when `nvidia-smi` fails; it exits 4 only if CUDA itself is unusable. The earlier 'outage' was a false negative from gating on nvidia-smi.
* Secondary blockers: E14 checkpoint missing; node-1 dual-IR teacher not readable by `yash_gupta`; params/LOCK not locked.

## 7. Engineering incidents fixed (so they are not repeated)

1. exp10 KD scale bug → `total = det.sum() + bs·ramp·KD`; unit test `∂total/∂K = bs`.
2. patched `model.criterion`, not `model.loss` (double-forward / lost preds).
3. TriView RNG replay bug (every item reused the same draws).
4. `fg_masks` float index crash; trainer `cfg=None` crash; class-body `rgb_yaml` shadowing.
5. queue portability (absolute paths → repo-relative); node.env propagation; missing refs treated as external waits.
6. PyAV missing for `T2_h264` → `check_env.py`, `p0e_deps` gate, bootstrap `--install-deps`, smoke `eval_deps`.
7. successor storm (expired `JOB_END_EPOCH` inherited via `--export=ALL`) → unset on resubmit, fresh 24 h window, stale-end guard, NVML guard.
8. `gt_ident` closed mosaic at epoch 0 (`close_mosaic=10` on 10 epochs) → `--close-mosaic 0`, new `gt_ident2`.
9. legacy 09 tests needed `PYTHONPATH=src:.`; `p0f` refreshes evidence.

## 8. Questions for a reviewer / superior LLM

1. **Is the provisional `b−a` signal strong enough to continue the full 5-seed, 100-ep budget immediately when the GPU returns, or should we first run arm `e` screens to test the method?** Current evidence: +1.09 pp mean held-out (2 seeds), +0.69 pp clean, no clean penalty; seed spread ~1 pp clean.
2. **E14 is the critical path for the paper's RGB-privilege claim.** Should node 1 retrain it before anything else, and what is the fallback if it is unavailable for more than a week (e.g., drop `c/cp` and publish a clean-teacher + method paper)?
3. **Power.** With 2 seeds the paired contrasts look consistent, but the A3 rule asks for seed SD/MDE from the first three `a` seeds. We have two. Should the next GPU block prioritize `a` seed 2 (and b seed 2) before the 100-ep arms?
4. **GPU access.** CUDA works via libcuda/torch while `nvidia-smi` is broken. Is a real matmul the right restart check, and should node 1 switch its smokes to the same check?
5. **`gt_ident`** was invalid because mosaic closed at epoch 0; the new `gt_ident2` uses `--close-mosaic 0`. Is the E00-prefix check still worth the 0.3 h, and should it use E00's rect val path rather than the square-letterbox path?
6. **Bundle scope.** We track metrics/metadata/logs in git but not checkpoints or per-image predictions. Is that sufficient for review, or do you want a separate LFS/handoff channel for selected `best.pt`?

## 9. Exact next commands (run node, when the torch CUDA test passes)

```bash
cd ~/btp_ir
git pull --no-rebase
python experiments/12_degraded_ir_distill/scripts/bootstrap_node.py \
    --pin-node ub --download --install-deps
python experiments/12_degraded_ir_distill/scripts/smoke_pipeline.py
# then, in the salloc pane:
bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
```

## 10. File index

* `docs/` — STATUS, HANDOVER, README, RUN_ON_NEW_NODE, PREREG, queue.
* `artifacts/results/` — eval/gate/pilot/MC/probe JSONs.
* `artifacts/runs/<run>/` — DONE, args.yaml, ref_meta.json, results.csv, kd_log.csv (no weights).
* `artifacts/logs/` — timing, tests, views tests, bootstrap, queue state.
* `code/` — src/dirkd, scripts, slurm, tests (exact code that produced the numbers).
* `env/` — git, python/pip, GPU/driver, node.env.
* `metrics_summary.json`, `runs.csv`, `contrasts.json` — machine-readable.

## 11. Data dictionary (key fields)

* `mPC` / `mPC_heldout` / `mPC_L45`: pycocotools mean AP over the 15×5 grid / held-out families / severities 4–5 (`sev135` file).
* `clean.AP`: clean val AP on the same harness.
* `kd_over_det`: `(λ·L_KD)/det` logged every 50 iterations; expected 0.05–2.0.
* `r`: `t_node / 2.4 min` from the 2-epoch E00 timing.
* `PROVISIONAL`: <3 seeds or within the noise floor; never a settled ranking.

