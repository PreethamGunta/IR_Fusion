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
