"""Experiment 14 — evidence-gated labels (H3).

Adds the experiment-12 (dirkd) and experiment-13 (ebudget) source trees to
``sys.path`` and defines the constants shared by the gate, dataset, loss and
trainer.
"""
from __future__ import annotations

import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
EXP13 = REPO / "experiments" / "13_evidence_budget"
EXP11 = REPO / "experiments" / "11_thermal_corruption_bench"
EXP09 = REPO / "experiments" / "09_graph_fusion"

for _p in (EXP12 / "src", EXP13 / "src", EXP11 / "src", EXP09 / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: number of DroneVehicle classes (car, truck, bus, van, freight).
NC = 5

#: object-size bins (2612.03070): boxes binned by sqrt(w*h) in pixels.
SIZE_BINS = (16.0, 32.0, 64.0)

__all__ = ["EXP", "REPO", "EXP12", "EXP13", "EXP11", "EXP09", "NC", "SIZE_BINS"]
