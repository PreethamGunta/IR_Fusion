"""privkd — Corruption-Matched Privilege (exp 15) and the exp-16 ladder arms.

Adds the exp-09/10/11/12 source trees to ``sys.path`` (read-only reuse) and
defines the shared paths/constants.
"""
from __future__ import annotations

import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
EXP10 = REPO / "experiments" / "10_ir_distillation"
EXP11 = REPO / "experiments" / "11_thermal_corruption_bench"
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
EXP16 = REPO / "experiments" / "16_privilege_ladder"

for _p in (EXP12 / "src", EXP10 / "src", EXP09 / "src", EXP09, EXP11 / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

NC = 5

__all__ = ["EXP", "REPO", "EXP09", "EXP10", "EXP11", "EXP12", "EXP16", "NC"]
