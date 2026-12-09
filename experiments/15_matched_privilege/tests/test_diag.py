import json
import subprocess
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.diag


def test_diag_synthetic(tmp_path):
    out = tmp_path / "diag.json"
    r = subprocess.run([sys.executable, str(EXP / "scripts/diag_d1_d4.py"),
                        "--out", str(out), "--synthetic", "8", "--limit", "8"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(out.read_text())["id"] == "diag_d1_d4"


def test_gate_synthetic(tmp_path):
    out = tmp_path / "gate.json"
    r = subprocess.run([sys.executable, str(EXP / "scripts/gate_b_lite.py"),
                        "--out", str(out), "--synthetic", "16"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
