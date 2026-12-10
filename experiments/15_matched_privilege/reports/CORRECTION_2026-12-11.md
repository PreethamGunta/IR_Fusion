# CORRECTION_2026-12-11 — premature decide flags

**What was wrong.** `decide.py --stage auto` wrote flags from partial inputs:
- `R2_dead`: written when no fused arm had ≥2 seeds (pass() correctly failed
  on 1 seed, but a dead verdict should not have been emitted yet).
- `R1_dead`: written with 2 seeds (fplhalf s0/s1) but under unresolved
  REBASELINE anchors (b anchors vs pending reruns) — provisional by definition.

**Numbers.**
- R2 inputs at write time: fusedLM s0 only (H=51.15); fusedLCp/fusedLclean: none.
- R1 inputs: fplhalf H 50.47/50.30 vs b anchors 51.31/50.66 → mean diff −0.60pp.
- R0_fail stands (separate rule): brerun 50.05 vs b-mean 50.98.

**Fix (10 Dec, tag exp15-freeze-v6).** decide.py now records PENDING (no flag
file) for any rule whose arms have <2 paired seeds; REBASELINE resolution reads
`b_rerun` series per `prereg/REBASELINE_RULE.md`. Tests: `test_decide`
pending/rerun cases pass. Flags never flip in auto; `--stage final` recomputes.

**Superseded flags.** `R2_dead.flag` remains in results/decide/ until the person
approves moving it to `results/decide/superseded/` (not moved in this change).
R1_dead remains provisional until rerun b lands.

## Addendum 2026-12-10 (brerun validity check)
Hypothesis raised (node-2 curve check): brerun ep10/final matched arm a and no
kd_log.csv in the salvaged dir, suggesting a no-KD run. Verified on node 2:
misplaced dir `runs/detect/.../brerun_yolo12s_s2_e60/` contains kd_log.csv
(1,348 rows; kd_over_det 0.39@iter50), kd_state.pt, and log lines
`[dirkd] ACTIVE arm=brerun views=cc corrupt=True teacher=clean_ir
λ=(1.0,0.5,0.5)` with projectors built. args.yaml == b_s0 recipe except
seed=2. **brerun is a valid b run**; R0_fail stands as computed; no INVALID
marking, no seed-2 requeue. (kd_log was simply not copied during salvage.)
- kd_over_det median (1347 rows, computed on node 2): 0.0899 — matches b-family (~0.09).
