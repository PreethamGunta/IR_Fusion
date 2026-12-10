# REBASELINE resolution rule (pre-registered 2026-12-10, before rerun outcomes)

Context: R0 failed in `--stage auto` — brerun s2 H=50.05 vs exp12 b anchor mean
(51.31+50.66)/2 = 50.98, |diff| = 0.94pp > 0.3. Per P1 §7, R0_fail writes
REBASELINE and queues b s0/s1 reruns with current code (done 10 Dec, prio 1002).

## Resolution (fixed now, before rerun evals exist)
Let B0, B1 = H(b_rerun s0), H(b_rerun s1) when both land.
- **Anchors stand**: if |mean(B0,B1) − 50.98485| ≤ 0.3pp, the exp12 anchors
  (51.3144 / 50.6553) stand for all rules, and brerun s2 = 50.05 is recorded as
  seed variance (single-seed noise sd0≈0.11 for paired diffs, seed sd ≈0.46).
- **Drift confirmed**: otherwise all rules (R2, R-M, R1, R3 contrasts and branch)
  use the rerun b series {0: B0, 1: B1} in place of the anchors, and every
  verdict stays PROVISIONAL until the reruns land.

`decide.py` implements exactly this: it reads `b_rerun_*` evals (via
results/eval or results/remote_n2) when present and applies the rule above;
the auto-stage `R0_fail` flag itself never flips (final stage recomputes).

## Premature-flag correction (see reports/CORRECTION_2026-12-11.md)
R2_DEAD was written from <2 seeds of any fused arm (pass() correctly failed,
but no dead verdict should have been emitted yet). From 10 Dec, decide.py
records PENDING (no flag file) for any rule whose arms have <2 paired seeds.
R1_DEAD had 2 seeds (fplhalf s0/s1) but was computed under unresolved
REBASELINE anchors; it stands as provisional until rerun b lands, then final.
No flag files are moved/deleted without the person's written OK.
