"""CPU tests for the pre-queued allocation launcher (refusal paths)."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
SCRIPT = EXP / "scripts" / "queued_alloc_n1.sh"


def _env(**over) -> dict:
    env = os.environ.copy()
    env["SLURM_JOB_ID"] = "99999"
    env["SHARE"] = "/tmp/kx7_qa_share"
    env["USE_SRUN"] = "0"
    env.update(over)
    return env


def _shim(tmp_path: Path, name: str, body: str) -> Path:
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    p = d / name
    p.write_text(f"#!/usr/bin/env bash\n{body}\n")
    p.chmod(0o755)
    return d


def test_bash_n():
    r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_refuse_when_another_nqa_running(tmp_path):
    d = _shim(tmp_path, "squeue", 'echo 12345')
    env = _env(PATH=f"{d}:{os.environ['PATH']}")
    r = subprocess.run(["bash", str(SCRIPT)], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "another nqa job is running" in r.stdout


def test_refuse_when_lock_held(tmp_path):
    d = _shim(tmp_path, "squeue", "exit 0")
    _shim(tmp_path, "pgrep", "exit 1")
    lock = tmp_path / "queue.lock"
    holder = subprocess.Popen(
        ["bash", "-c", f'flock -n "{lock}" -c "sleep 30"'])
    try:
        time.sleep(0.5)
        env = _env(PATH=f"{d}:{os.environ['PATH']}", QA_CHAIN_DIR=str(tmp_path))
        r = subprocess.run(["bash", str(SCRIPT)], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "queue.lock is held by another runner" in r.stdout
    finally:
        holder.terminate()
        holder.wait()


def test_no_self_resubmit_and_marker_cleanup():
    text = SCRIPT.read_text()
    assert "export MAX_LINKS=1" in text
    assert 'rm -f "$CHAIN_DIR/PAUSE"' in text
    assert "exec bash experiments/13_evidence_budget/scripts/run_chain_in_alloc_n1.sh" in text
