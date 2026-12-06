"""Tests for the chained queue and the SLURM template."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from dirkd import EXP, REPO

RUNNER = EXP / "scripts" / "queue_runner.py"


def _run(tmp_path, items, *, end=None):
    q = tmp_path / "q.yaml"
    q.write_text(yaml.safe_dump({"items": items}))
    status = tmp_path / "STATUS.md"
    env = os.environ.copy()
    env["CHAIN_DIR"] = str(tmp_path / "chain")
    env["JOB_END_EPOCH"] = str(end if end is not None else int(time.time()) + 3600)
    p = subprocess.run([sys.executable, str(RUNNER), "--queue", str(q),
                        "--status", str(status)], env=env, cwd=str(REPO),
                       capture_output=True, text=True)
    return p, status


def item(id, prio, done, requires=(), cmd="", kind="cpu", est=0.0):
    return {"id": id, "prio": prio, "kind": kind, "est_a100_h": est,
            "requires": list(requires), "done": str(done), "cmd": cmd}


def test_queue_runs_in_dependency_order(tmp_path):
    d1, d2 = tmp_path / "one.done", tmp_path / "two.done"
    items = [
        item("two", 1, d2, requires=[str(d1)], cmd=f"touch {d2}"),
        item("one", 2, d1, cmd=f"touch {d1}"),
    ]
    p, status = _run(tmp_path, items)
    assert p.returncode == 0, p.stdout + p.stderr
    assert d1.exists() and d2.exists()
    text = status.read_text()
    assert "<!-- QUEUE:START -->" in text and "| one |" in text and "| two |" in text
    assert text.count("| done |") >= 2


def test_blocked_item_returns_4(tmp_path):
    d1 = tmp_path / "never.done"
    items = [item("blocked", 1, d1, requires=[str(tmp_path / "missing.teacher")],
                  cmd=f"touch {d1}")]
    p, _ = _run(tmp_path, items)
    assert p.returncode == 4
    assert not d1.exists()


def test_missing_external_ref_is_not_a_broken_queue(tmp_path):
    d1 = tmp_path / "later.done"
    ext = EXP / "refs" / "does_not_exist" / "weights" / "best.pt"
    items = [item("waits_for_checkpoint", 1, d1, requires=[str(ext)],
                  cmd=f"touch {d1}")]
    q = tmp_path / "q.yaml"
    q.write_text(yaml.safe_dump({"items": items}))
    env = os.environ.copy()
    env["CHAIN_DIR"] = str(tmp_path / "chain")
    env["JOB_END_EPOCH"] = str(int(time.time()) + 3600)
    p = subprocess.run([sys.executable, str(RUNNER), "--queue", str(q),
                        "--status", str(tmp_path / "STATUS.md"), "--dry-run"],
                       env=env, cwd=str(REPO), capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "external" in p.stdout


def test_time_guard_returns_3_without_running(tmp_path):
    d1 = tmp_path / "long.done"
    items = [item("long", 1, d1, cmd=f"touch {d1}", kind="train", est=10.0)]
    p, _ = _run(tmp_path, items, end=int(time.time()) + 100)
    assert p.returncode == 3
    assert not d1.exists()


def test_short_cpu_item_runs_inside_guard(tmp_path):
    d1 = tmp_path / "cpu.done"
    items = [item("cpu", 1, d1, cmd=f"touch {d1}", kind="cpu", est=0.01)]
    p, _ = _run(tmp_path, items, end=int(time.time()) + 1200)
    assert p.returncode == 0 and d1.exists()


def test_chain_sbatch_directives_are_valid():
    text = (EXP / "slurm" / "chain.sbatch").read_text().splitlines()
    assert text[0].startswith("#!")
    for i, line in enumerate(text[1:], start=1):
        if line.startswith("#SBATCH"):
            for prev in text[1:i]:
                assert prev.startswith("#") or not prev.strip(), (
                    f"#SBATCH at line {i} follows code: {prev!r}")
    joined = "\n".join(text)
    assert "--requeue" in joined and "--signal=B:USR1@600" in joined
    assert "flock -n 9" in joined


def test_trainer_never_sets_stop_and_time_guard_exits_3():
    src = (EXP / "src" / "dirkd" / "trainer.py").read_text()
    assert "self.stop = True" not in src
    assert "os._exit(3)" in src


def test_committed_queue_is_consistent():
    q = yaml.safe_load((EXP / "slurm" / "queue_n2.yaml").read_text())
    ids = [it["id"] for it in q["items"]]
    assert len(ids) == len(set(ids))
    for it in q["items"]:
        for key in ("id", "prio", "kind", "est_a100_h", "requires", "done", "cmd"):
            assert key in it
    assert sum(1 for it in q["items"] if it["kind"] == "train") > 50
    p12 = [it for it in q["items"] if it["id"] == "p12_infranet"]
    assert p12 and not Path(REPO / p12[0]["requires"][0]).exists()


def test_chain_has_stale_epoch_and_nvml_guards():
    """The 2025-12-05 successor storm must be impossible."""
    text = (EXP / "slurm" / "chain.sbatch").read_text()
    assert "DIRKD_JOB_END_FROM_ALLOC" in text
    assert "unset JOB_END_EPOCH" in text
    assert "not >5 min in the future" in text
    assert "testing CUDA through torch" in text
    assert "CUDA is unusable" in text
    wrapper = (EXP / "scripts" / "run_chain_in_alloc.sh").read_text()
    assert "DIRKD_JOB_END_FROM_ALLOC=1" in wrapper
