# Decision rules (exp 15/16) — pre-registered

Copied from P1 §7. Written before any exp-15/16 outcome; sha256 → `prereg/HASHES.md`.

## Metric
`H(run) = 100 × mPC_heldout_primary_excl_S2` from `<exp>/results/eval/<run>_val_sev135.json`
(rect harness, sev135). Also record `100 × mPC_heldout` and clean AP (reported, not decisive).
Teachers (T0) use the same key from the paired summaries.

## Anchors (node 2, 60 ep; fallback constants)
`a` s0 50.1735, s1 49.6846; `b` s0 51.3144, s1 50.6553.

## Pairing / pass
`pairs(X,Y)` = per-seed `X_s − Y_s` for shared seeds; `pass(X,Y,θ)` ⇔ ≥2 paired seeds AND
mean ≥ θ AND every per-seed difference > 0. `sd0` = sd(b−a); if `sd0 > 0.3`, θ := max(θ, sd0).

## Rules
- R0: `|H(brerun_s2) − mean(H(b_s0),H(b_s1))| ≤ 0.3` → pass; else `R0_fail` + `REBASELINE`.
- T0: `T(e30deg_s0) ≥ 52.0` AND `T(e30deg_s0) − mean(T(a_s0),T(a_s1)) ≥ 1.5` → pass; else E10-deg.
- R2: some F∈{fusedLclean,fusedLM,fusedLCp} with `pass(F,b,0.3)` and mean(F,b_e75) ≥ 0.2.
- R-M: `pass(fusedLM,fusedLCp,0.3)` and mean(fusedLM,fusedLclean) ≥ 0.2 → alive;
  mean(fusedLM,fusedLCp) ≤ 0 → dead; else ambiguous.
- R1: `pass(fplhalf,b,0.3)` and mean(fplhalf,b_e75) ≥ 0.2 → alive; mean(fplhalf,b) ≤ −0.2 → dead.
- R3: `d=mean(b26−a26)`; ≥0.4 primary, <0.2 warning, else weak.

## Branch
A = RM_alive ∧ R2(fusedLM) ∧ R1_alive; B = A sans R1; C = R2_alive; D = R2_dead ∧ R1_alive; E = else.

## Implementation choices
- flags are written once in `--stage auto` and never flipped; `--stage final` recomputes with all seeds.
- paired and rect numbers are never mixed in one comparison.
- `decide.py` is the single source of truth; nobody judges by eye.
