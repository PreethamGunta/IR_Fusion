# Current state — both GPU nodes

Snapshot: **2026-12-06 ~21:35Z** · host `ub` · 6× RTX 6000 Ada · CUDA works
through `libcuda`/torch; `nvidia-smi`/NVML is broken (kernel 580.178.04 vs
userspace 580.196.07) and must **not** be used as a readiness gate.

## Live jobs

| node | job | state | chain / item |
|---|---|---|---|
| node 1 (`preetham_g`) | **10963 `nqa`** | RUNNING (~46 min) | node-1 queue; 32 items done; P4 evals ready/running |
| node 2 (`yash_gupta`) | **10965 `interactive`** | RUNNING (~16 min) | chain started 21:08; `p0e`/`p0f` done; `p2_gt_ident` stopped by the duplicate guard (fix `73272f0`); rerun pending |

## Node 1 — current results

* **P3 reproduction PASS**: E00 val **0.587382**, test **0.578286**, paired
  square **0.588333**; `params_sha 1886c588…`, split `d888392d…`.
* **P1a E00-fixed seed spread** (clean val, pycocotools):
  s0 **0.582928**, s1 **0.591290**, s2 **0.590227**; mean **0.588148**,
  **sd 0.455 pp** → threshold scale **×1.14**, single-seed decisive
  **0.910 pp**, **MDE(5 seeds) 0.57 pp**.
* **G0 PASS** (provisional): L3 mean drop **8.27 pp** (rule 8–25);
  **13 families >5 pp at L5** (rule ≥6). Not-a-problem families:
  `G1_altitude, O1_defocus, O2_inertia, O3_biasfield, D2_stripes,
  D3_pixelfpn, T1_jpeg, T2_h264`.
* **P1b dual-IR teacher DONE**: `runs/dualir_e14_s0/weights/best.pt`
  (294 MB, 2026-12-05 13:13). **It is not in the handoff**; the handoff
  currently has only `e00fix_s0/s1/s2`.
* Controls done: `P5_yolo12m_ir_s0`, `P6_e14_rgbdrop_s0`,
  `P7_yolo26s_ir_s0/s1/s2`; `P4_e00_val_full` done; other P4 evals
  ready/running.
* E14 exists in node-1 runs (`e14_v2_100ep`) but was not handed to node 2.

## Node 2 — current results (pulled artifacts)

* `r = 0.633` (t_node 91.1 s/epoch); queue **155 items / 527.8 A100-h**.
* 17 items done before the successor storm: `p0a/p0b/p4/p3/p2_gt_ident`,
  `a`/`b` screens s0+s1 (60 ep), born-again s0, evals, probe, MC, Pilot E1.
* **B1 screen (PROVISIONAL, 2 seeds, sev135, primary S2-excluded):**
  `b−a` held-out **+1.14 / +0.97 pp** (mean **+1.06**), clean **+0.69 pp**
  (no clean penalty), L45 **+1.32 pp**; born-again ≈ `a` (+0.05 pp).
  `kd_over_det` ≈ 0.089.
* Probe R² P3 **0.72**, P4 **0.69**, P5 **0.40**; in≈out, **no mosaic leak**.
* Pilot E1: watch-class denial **0.88%** → **drop label-noise topic**.
* Today: `p0e_deps` PASS; `p0f_legacy_tests` ran (09: **1 failed, 44 passed,
  1 skipped**; 10: **12 passed**; p0f is evidence-only and exits 0).
  `p2_gt_ident` stopped because the duplicate guard keyed only on
  `(arm, student, seed, epochs)`; **fixed in `73272f0`** by fingerprinting
  `close_mosaic`, `lambda_scale`, `val_protocol`, families and teacher.
  The chain must be restarted; `gt_ident2` will then run with
  `--close-mosaic 0`.
* Blocked: `c/cp/d/A2b/A2c/Pilot A` (E14), `cp` also needs the dual-IR
  handoff, and the full 100-ep arms / method `e` have not started.

## What this means

1. **The `b−a` signal is above the node-1 noise floor and the 5-seed MDE.**
   Per-seed +1.14/+0.97 pp vs the scaled decisive threshold **0.91 pp** and
   MDE **0.57 pp**; clean AP is *higher* for `b`. It is still only 2 seeds and
   60 epochs: PROVISIONAL, but strong enough to continue the full budget.
2. **The critical path is a handoff, not compute.** Node 1 has both the
   **E14 fused teacher** and the **dual-IR teacher**, but neither is in
   `thermalchain_handoff/node1/`. Put them there (readable by `yash_gupta`) and
   node 2 can run `c/cp/d/A2/Pilot A` immediately.
   * E14 → `thermalchain_handoff/node1/e14_v2_100ep/weights/best.pt`
   * dual-IR → `thermalchain_handoff/node1/dual_ir_e14/weights/best.pt`
3. **Node 2 should restart the chain now**: CUDA is fine; the only stop was
   the duplicate guard. After pulling `73272f0`, `p2_gt_ident` (`gt_ident2`,
   close_mosaic 0) and the λ sweep are allowed.
4. **The 09 legacy suite has one failure** in the run-node env; it is
   evidence-only and does not block training. The failing test name is not in
   this snapshot; re-run `day0_timing --tests-only` and inspect
   `logs/tests.txt` if you want it clean.

## Immediate commands

**Node 1 (preetham_g login):**

```bash
cd /home2/home/preetham_g/gate_ir_release
mkdir -p ../thermalchain_handoff/node1/e14_v2_100ep/weights \
         ../thermalchain_handoff/node1/dual_ir_e14/weights
cp experiments/09_graph_fusion/runs/e14_v2_100ep/weights/best.pt \
   ../thermalchain_handoff/node1/e14_v2_100ep/weights/best.pt
cp experiments/11_thermal_corruption_bench/runs/dualir_e14_s0/weights/best.pt \
   ../thermalchain_handoff/node1/dual_ir_e14/weights/best.pt
chmod -R a+rX ../thermalchain_handoff/node1
```

**Node 2 (`yash_gupta`):**

```bash
cd ~/btp_ir
git pull --no-rebase          # 73272f0 or newer
bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
# (in the allocation pane; the chain tests CUDA, not nvidia-smi)
```

**After the handoff:** copy the two checkpoints into
`experiments/12_degraded_ir_distill/refs/` (or rerun bootstrap) and restart the
chain; `p0c`, `c`, `d`, `A2b/c`, Pilot A and `cp` unlock.
