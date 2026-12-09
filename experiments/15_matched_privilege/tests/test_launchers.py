import os
import subprocess
import time
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
pytestmark = pytest.mark.p0


def _shim(tmp_path, body):
    d = tmp_path / "bin"; d.mkdir(exist_ok=True)
    p = d / "squeue"; p.write_text(f"#!/usr/bin/env bash\n{body}\n"); p.chmod(0o755)
    return d


def test_queued_alloc_refuses_when_other_running(tmp_path):
    d = _shim(tmp_path, "echo 4242")
    env = {**os.environ, "PATH": f"{d}:{os.environ['PATH']}", "SLURM_JOB_ID": "99999"}
    r = subprocess.run(["bash", str(EXP / "slurm/queued_alloc_n1_15.sh")],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    assert "another nqa running" in r.stdout


def test_queued_alloc_refuses_when_lock_held(tmp_path):
    d = _shim(tmp_path, "exit 0")
    lock = EXP / "logs/chain/queue.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(["bash", "-c", f'flock -n "{lock}" -c "sleep 30"'])
    try:
        time.sleep(0.5)
        env = {**os.environ, "PATH": f"{d}:{os.environ['PATH']}", "SLURM_JOB_ID": "99999"}
        r = subprocess.run(["bash", str(EXP / "slurm/queued_alloc_n1_15.sh")],
                           cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0
        assert "lock held" in r.stdout
    finally:
        holder.terminate(); holder.wait()
