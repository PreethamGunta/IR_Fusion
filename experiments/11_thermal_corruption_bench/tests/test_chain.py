"""Tests for the SLURM chain, queue runner and training controls."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
for p in (str(EXP / "src"), str(EXP / "scripts"),
          str(REPO / "experiments" / "09_graph_fusion" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_sbatch_directives_are_contiguous():
    lines = (EXP / "slurm" / "chain.sbatch").read_text().splitlines()
    assert lines[0].startswith("#!")
    seen_code = False
    for line in lines[1:]:
        s = line.strip()
        if s.startswith("#SBATCH"):
            assert not seen_code, "#SBATCH after code (E05 bug)"
        elif s and not s.startswith("#"):
            seen_code = True


def test_queue_yaml_shape():
    q = yaml.safe_load((EXP / "slurm" / "queue_n1.yaml").read_text())["items"]
    ids = [it["id"] for it in q]
    assert len(ids) == len(set(ids)), "duplicate queue ids"
    for it in q:
        assert isinstance(it["cmd"], list) and it["cmd"]
        assert "done" in it and "prio" in it
        assert it.get("kind") in ("train", "eval", "cpu")


def test_queue_runner_skips_blocked(tmp_path):
    status = tmp_path / "STATUS.md"
    status.write_text("# status\n")
    done = tmp_path / "done"
    q = {"items": [
        {"id": "blocked", "prio": 0, "kind": "cpu",
         "requires": [str(tmp_path / "never")],
         "done": str(tmp_path / "blocked_done"),
         "cmd": ["bash", "-c", "exit 1"]},
        {"id": "runnable", "prio": 1, "kind": "cpu",
         "done": str(done),
         "cmd": ["bash", "-c", f"touch {done}"]},
    ]}
    qp = tmp_path / "q.yaml"
    qp.write_text(yaml.safe_dump(q))
    import queue_runner
    argv = ["queue_runner.py", "--queue", str(qp), "--status", str(status), "--once"]
    old = sys.argv
    sys.argv = argv
    try:
        rc = queue_runner.main()
    finally:
        sys.argv = old
    assert rc == 0
    assert done.exists()


def test_train_control_arg_forcing():
    from controls import train_control as tc
    argv = ["--name", "x", "--epochs", "10", "--patience", "3",
            "--close-mosaic", "0", "--optimizer", "auto"]
    assert tc._get(argv, "--epochs") == "10"
    argv = tc._set(argv, "--patience", 10)
    argv = tc._set(argv, "--close-mosaic", 10)
    argv = tc._set(argv, "--optimizer", "MuSGD")
    assert tc._get(argv, "--patience") == "10"
    assert tc._get(argv, "--close-mosaic") == "10"
    assert tc._get(argv, "--optimizer") == "MuSGD"


def test_dual_view_keeps_boxes_and_global_rng(monkeypatch):
    torch = pytest.importorskip("torch")
    from gfdata.unified_v2 import UnifiedV2Dataset
    from controls.dual_ir_dataset import DualIRDataset

    img = torch.randint(0, 255, (6, 32, 32), dtype=torch.uint8)
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    payload = {"img": img, "bboxes": boxes, "cls": torch.tensor([0])}

    monkeypatch.setattr(UnifiedV2Dataset, "__getitem__",
                        lambda self, i: {k: (v.clone() if torch.is_tensor(v) else v)
                                         for k, v in payload.items()})
    ds = object.__new__(DualIRDataset)
    object.__setattr__(ds, "_ir", type("X", (), {"epoch": 0})())
    ds.seed = 7
    ds.mode = "irir"
    ds.p_drop = 0.3

    py_state, np_state = random.getstate(), np.random.get_state()
    out = ds[3]
    assert torch.equal(out["bboxes"], boxes)
    assert torch.equal(out["img"][:3], img[:3])
    assert random.getstate() == py_state
    cur = np.random.get_state()
    assert cur[0] == np_state[0] and np.array_equal(cur[1], np_state[1])
    assert not torch.equal(out["img"][3:6], img[:3]), "IRIR jitter did nothing"

    # Same key -> same jitter (resume determinism).
    out2 = ds[3]
    assert torch.equal(out["img"], out2["img"])


def test_dual_install_is_idempotent():
    from controls.dual_ir_dataset import install_dual_ir
    import gfdata.unified_v2 as uv2
    install_dual_ir("irir")
    first = uv2.make_dataset_v2
    install_dual_ir("irir")
    assert uv2.make_dataset_v2 is first
