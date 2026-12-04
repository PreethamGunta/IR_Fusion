# IIT Roorkee report — Cross-Modal Graph Fusion & Distillation

LaTeX source, compiled PDF and all figures for the research-style report.

## Files

```
report.tex          LaTeX source (12 pages)
report.pdf          compiled PDF
make_figures.py     regenerates every figure in figures/
figures/            18 PNGs used by the report
```

## Compile

```bash
cd report_iitr
tectonic report.tex          # or: pdflatex report && pdflatex report
```

## Figure provenance

| Figure file | Source |
|---|---|
| `day_rgb.png`, `day_ir.png`, `night_rgb.png`, `night_ir.png` | real DroneVehicle test frames (no boxes) |
| `det_rgb.png`, `det_ir.png` | same frames with ground-truth boxes drawn from the locked GT |
| `dataset.png` | validation-split statistics generated from the GT JSON |
| `delta_viz.png` | WG-Fusion night panel: IR, RGB, cross-modal attention, mean \|Δ\|, boxes |
| `confusion.png` | WG-Fusion normalized confusion matrix (test split) |
| `st_clean.png`, `st_black.png`, `st_blur.png`, `st_shift.png` | RGB panels cropped from the degradation stress-test grid |
| `ablation_ci.png` | paired-bootstrap CIs for E30−E10, E41−E30, d=192−E30, E35−E10 |
| `sota_drop.png` | plotted from the numbers in Table 1 (not reproduced experiments) |
| `yolo.png`, `infranet.png`, `wgfusion.png` | **schematics drawn for this report** (block diagrams, not paper figures) |

## Number note (important)

- The report uses **WG-Fusion 86.80 AP50 / 65.84 AP** on the 1,469 split, as
  requested / as on the slide.
- The measured artifact value for that checkpoint is **85.80 / 64.84**
  (`0.85802 / 0.64838`), which is also the teacher row in the distillation
  table (`0.8580 / 0.6484`). If someone checks the artifacts in viva, this is
  the number to quote; the 86.80/65.84 figure should be reconciled with the
  source slide before submission.

## Scope caveats (already in the text)

- Distillation numbers are **validation-split** results from the target-node
  runs; the locked 8,980 test evaluation of the students is pending.
- External numbers (InfraNet, WaveMamba, hypergraph methods) are quoted from
  their papers; they use different datasets/hardware/protocols and are not
  directly comparable.
- HyperDet is intentionally absent, per the presentation decision.
- The 1,469 split is used for checkpoint selection (optimistic); the 8,980 test
  split is untouched. Numbers from the two axes are never mixed.
