import json
import subprocess
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
pytestmark = pytest.mark.a
E30REF = REPO / "experiments/12_degraded_ir_distill/refs/e30_v2_100ep/weights/best.pt"
ARMS = ["a26", "bnoP5", "fusedLM", "fusedLCp", "fusedLclean", "fusedLM0",
        "fplhalf", "fplquarter", "b26"]


def _smoke(tmp_path, arm, epochs=1, name=None, extra=()):
    exp = tmp_path / "exp"
    cmd = [sys.executable, str(EXP / "scripts/train_arm.py"), "--arm", arm,
           "--seed", "0", "--epochs", str(epochs), "--student", "yolo12n",
           "--imgsz", "128", "--fraction", "0.0005", "--workers", "0",
           "--device", "cpu", "--exp-dir", str(exp),
           "--name", name or f"smoke_{arm}", *extra]
    if arm.startswith("fusedLM") or arm.startswith("fusedLCp"):
        cmd += ["--fused-ckpt", str(E30REF)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200,
                       cwd=str(REPO))
    return r, exp


@pytest.mark.parametrize("arm", ARMS)
def test_stock_after_smoke(tmp_path, arm):
    if not E30REF.exists():
        pytest.skip("no e30 ref")
    r, exp = _smoke(tmp_path, arm)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    run = exp / "runs" / f"smoke_{arm}"
    assert (run / "DONE").exists()
    dc = json.loads((run / "deploy_check.json").read_text())
    assert dc["stock"] is True and dc["first_conv_in_channels"] == 3


def test_resume(tmp_path):
    r1, exp = _smoke(tmp_path, "bnoP5", epochs=1, name="smoke_resume")
    assert r1.returncode == 0, (r1.stdout + r1.stderr)[-2000:]
    run = exp / "runs" / "smoke_resume"
    (run / "DONE").unlink()
    r2, _ = _smoke(tmp_path, "bnoP5", epochs=2, name="smoke_resume")
    assert r2.returncode == 0, (r2.stdout + r2.stderr)[-2000:]
    assert (run / "DONE").exists()
    assert "inconsistent resume" not in (r2.stdout + r2.stderr)


def test_kd_medians_guard(tmp_path):
    import sys as _sys
    _sys.path.insert(0, str(EXP / "scripts"))
    import train_arm
    assert train_arm._kd_medians(tmp_path) == {}
    (tmp_path / "kd_log.csv").write_text("kd_over_det,kd_feat\n")
    assert train_arm._kd_medians(tmp_path) == {}
    (tmp_path / "kd_log.csv").write_text("kd_over_det,kd_feat\n0.1,0.2\n0.3,0.4\n")
    m = train_arm._kd_medians(tmp_path)
    assert abs(m["kd_over_det"] - 0.2) < 1e-9 and abs(m["kd_feat"] - 0.3) < 1e-9
