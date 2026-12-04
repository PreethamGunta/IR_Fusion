# Params changelog

## v1 (2026-12-04) — initial parameterisation

- 15 families, 5 severities, photon-path order, `final_reencode: false`.
- S1/A1/S2 auto-include D1@L1 and one AGC re-stretch.
- D3 uses one fixed pattern per (frame shape, severity), not per image.
- T1/T2 run in memory (JPEG via OpenCV, H.264 via PyAV/libx264).
- Provisional: **O3, D3, T1**. Change them only from real-data image statistics
  (`scripts/characterise_dv.py`, SCaN-TIR / IRBFD / UNIRI-TID) and never from AP.
  Every change must be recorded here with the statistic that motivated it.

### Known numerical notes (not changes)

- `A1` applies `tau_a` directly at R = 140 m. The nominal visibility column is
  the physical label; the two columns are not a Koschmieder inversion of each
  other.
- `S2` needs GT boxes and is a held-out stress operator.
- `P2` clips the top of the per-frame range (1–99 pct) and posterises to the
  listed grey levels.
- `T2` requires a PyAV build with `libx264`; `gateir` has `av 18.1.1`.
