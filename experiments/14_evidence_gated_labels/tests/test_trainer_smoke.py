"""Trainer smoke test (skips without a node-2 data yaml + a tiny checkpoint)."""
import os
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
DATA = REPO / "experiments" / "12_degraded_ir_distill" / "configs" / "dv_ir.yaml"
CKPT = REPO / "models" / "pretrained" / "yolo12n.pt"

pytestmark = pytest.mark.skipif(
    not (DATA.exists() and CKPT.exists() and os.environ.get("H3_SMOKE") == "1"),
    reason="needs node-2 data yaml + yolo12n checkpoint + H3_SMOKE=1")


def test_train_h3_smoke_cpu():
    import subprocess
    sys.path.insert(0, str(EXP / "src"))
    r = subprocess.run(
        [sys.executable, str(EXP / "scripts" / "train_h3.py"),
         "--policy", "gated", "--seed", "0", "--epochs", "1",
         "--d-star", "2.5", "--name", "smoke_cpu", "--device", "cpu",
         "--fraction", "1.0", "--imgsz", "128", "--data", str(DATA),
         "--project", str(EXP / "runs")],
        capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    run = EXP / "runs" / "smoke_cpu"
    assert (run / "DONE").exists()
    assert (run / "ref_meta.json").exists()
    assert list((run / "gate_stats").glob("w*.csv"))
