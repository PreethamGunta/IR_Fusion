# Gate P3_harness_repro

- **Decision:** PASS
- **Date:** 2026-12-04 · git `1f6657ce91aa`
- **Params:** `1886c5881471ce19` · **Split:** `d888392d89419eff`

## Pre-registered rule

Clean E00 must give **val 0.58757 ± 0.0005** and **test 0.57828 ± 0.0002**
through `eval_corrupt.py`. The paired square-letterbox path is recorded against
the internal-audit figure 0.5883 (no hard gate).

## Observed

| key | value |
|---|---|
| `val_AP` | 0.5873823777005647 |
| `val_expected` | 0.58757 |
| `val_abs_diff` | 0.0001876222994353638 |
| `val_ok` | True |
| `test_AP` | 0.5782860650654108 |
| `test_expected` | 0.57828 |
| `test_abs_diff` | 6.06506541078744e-06 |
| `test_ok` | True |
| `paired_val_AP` | 0.5883330440719666 |
| `paired_expected` | 0.5883 |
| `paired_abs_diff` | 3.3044071966581434e-05 |

## Caveats

The test score is only valid under `results/LOCK_e00_ir.json`; the gate fails
closed if the harness, GT or split changed.
