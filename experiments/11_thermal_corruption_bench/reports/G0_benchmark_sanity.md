# Gate G0_benchmark_sanity

- **Decision:** PASS (PROVISIONAL, single seed)
- **Date:** 2026-12-06 · git `fd0810ce4eed`
- **Params:** `1886c5881471ce19` · **Split:** `d888392d89419eff`
- **Artifact:** `/home2/home/preetham_g/gate_ir_release/experiments/11_thermal_corruption_bench/results/eval/e00_ir_val_full.json`

## Pre-registered rule

L3 mean AP drop **8–25 pp**; at least **6** families lose **> 5 pp at L5**;
families losing **< 3 pp at L3** are flagged "not a problem" and are kept.

## Observed

| key | value |
|---|---|
| `clean_AP` | 0.5873823777005647 |
| `L3_mean_drop_pp` | 8.268170696490573 |
| `L3_rule_pp` | [8.0, 25.0] |
| `L5_families_over_5pp` | 13 |
| `L5_rule_count` | 6 |
| `L5_big_families` | S1_lowcontrast,S2_crossover,A1_fog,O1_defocus,O2_inertia,D1_netd,D2_stripes,D3_pixelfpn,D4_defects,P1_agc,P2_hotsource,T1_jpeg,T2_h264 |
| `not_a_problem_families` | G1_altitude,O1_defocus,O2_inertia,O3_biasfield,D2_stripes,D3_pixelfpn,T1_jpeg,T2_h264 |
| `L3_drop_by_family_pp` | {"S1_lowcontrast": 6.29, "S2_crossover": 15.8, "A1_fog": 14.09, "G1_altitude": 2.43, "O1_defocus": 2.62, "O2_inertia": 2.66, "O3_biasfield": -0.01, "D1_netd": 7.54, "D2_stripes": 2.84, "D3_pixelfpn": 2.95, "D4_defects": 7.27, "P1_agc": 3.6, "P2_hotsource": 50.66, "T1_jpeg": 2.51, "T2_h264": 2.76} |
| `L5_drop_by_family_pp` | {"S1_lowcontrast": 36.8, "S2_crossover": 20.69, "A1_fog": 57.66, "G1_altitude": 4.1, "O1_defocus": 5.82, "O2_inertia": 11.92, "O3_biasfield": 0.06, "D1_netd": 42.89, "D2_stripes": 25.78, "D3_pixelfpn": 28.69, "D4_defects": 30.03, "P1_agc": 7.23, "P2_hotsource": 57.7, "T1_jpeg": 22.32, "T2_h264": 14.03} |

## Caveats

This is the G0 sanity check on E00, not a claim about any student. If the rule
fails, parameters are **not** changed; the result is reported to the user.
