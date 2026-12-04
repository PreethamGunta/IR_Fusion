"""dirkd -- degraded-IR privileged-teacher distillation (experiment 12, node 2).

Modules
-------
``tcorrupt_shim``  single import point for node 1's ThermalChain contract
``sampler``        deterministic per-epoch encoded-index sampler
``views``          corrupt / clean-IR / RGB three-view dataset
``teachers``       frozen teacher access (clean-IR, fused, dual-IR, degraded)
``losses``         scale-corrected feature/score/box KD losses
``probe``          out-of-fold Bayes projection (mu_hat, rho_D)
``trainer``        Ultralytics DetectionTrainer subclass for every arm
``arms``           the pre-registered arm registry
``label_streams``  IR vs RGB label-stream disagreement (Pilot E1)
``pilot_a``        Pilot A: how much of E14's gain is the RGB residual?
"""
from __future__ import annotations

from pathlib import Path

EXP = Path(__file__).resolve().parents[2]   # .../experiments/12_degraded_ir_distill
REPO = EXP.parents[1]                       # repository root
EXP09 = REPO / "experiments" / "09_graph_fusion"
EXP10 = REPO / "experiments" / "10_ir_distillation"
EXP11 = REPO / "experiments" / "11_thermal_corruption_bench"

#: Reference numbers the paper is anchored to (see AGENTS.md / prompt A9).
E00_VAL_RECT = 0.58757
E00_TEST_LOCKED = 0.57828
E00_VAL_SQUARE_PAIRED = 0.5883

__all__ = ["EXP", "REPO", "EXP09", "EXP10", "EXP11",
           "E00_VAL_RECT", "E00_TEST_LOCKED", "E00_VAL_SQUARE_PAIRED"]
