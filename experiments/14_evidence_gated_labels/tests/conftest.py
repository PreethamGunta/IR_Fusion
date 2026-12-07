import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
if str(EXP / "src") not in sys.path:
    sys.path.insert(0, str(EXP / "src"))
