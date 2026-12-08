import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
for p in (EXP / "src", REPO / "experiments" / "12_degraded_ir_distill" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
