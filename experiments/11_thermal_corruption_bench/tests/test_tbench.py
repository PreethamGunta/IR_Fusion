"""Contract tests for the evaluation harness (node 1 owns this file)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
for p in (str(EXP / "src"), str(EXP09 / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.coco_eval import evaluate  # noqa: E402
from tbench.hier_bootstrap import _holm  # noqa: E402
from tbench.metrics import (aggregate, best_f1_threshold, conditions_for,  # noqa: E402
                            match_once)
from tbench.eval_corrupt import check_lock, resume_ready  # noqa: E402


def _toy_gt():
    return {
        "images": [{"id": 0, "file_name": "a.jpg", "width": 100, "height": 100},
                   {"id": 1, "file_name": "b.jpg", "width": 100, "height": 100}],
        "annotations": [
            # pycocotools treats a match to GT id 0 as unmatched (`> 0` in
            # accumulate), so toy GT ids start at 1.  The 09 DV GT has one
            # id-0 annotation; that is held fixed across all arms.
            {"id": 1, "image_id": 0, "category_id": 1, "bbox": [10, 10, 20, 20],
             "area": 400, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [30, 30, 10, 10],
             "area": 100, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "car"}],
    }


@pytest.mark.skipif(not (EXP09 / "results/gt/dv_v2_ir_test.json").exists(),
                    reason="DroneVehicle assets absent")
def test_clean_e00_references():
    gt = json.loads((EXP09 / "results/gt/dv_v2_ir_test.json").read_text())
    preds = json.loads((EXP09 / "results/preds/e00_ir_test.json").read_text())
    assert abs(evaluate(gt, preds)["AP"] - 0.57828) < 2e-4

    gt = json.loads((EXP09 / "results/gt/dv_v2_ir_val.json").read_text())
    preds = json.loads((EXP09 / "results/preds/e00_ir_val.json").read_text())
    assert abs(evaluate(gt, preds)["AP"] - 0.58757) < 5e-4


def test_gt_as_predictions_is_ap_one():
    gt = _toy_gt()
    preds = [{"image_id": a["image_id"], "category_id": a["category_id"],
              "bbox": a["bbox"], "score": 1.0} for a in gt["annotations"]]
    assert abs(evaluate(gt, preds)["AP"] - 1.0) < 1e-9


def test_resume_requires_both_files(tmp_path):
    pf, sf = tmp_path / "a.json", tmp_path / "a.score.json"
    assert not resume_ready(pf, sf)
    pf.write_text("[]")
    assert not resume_ready(pf, sf)
    sf.write_text("{}")
    assert resume_ready(pf, sf)


def test_lock_is_refused_without_match(tmp_path):
    with pytest.raises(SystemExit):
        check_lock(None, "abc")
    lock = tmp_path / "LOCK.json"
    lock.write_text(json.dumps({"weights_sha256": "x", "params_sha": "y",
                                "split_sha": "z"}))
    with pytest.raises(SystemExit):
        check_lock(lock, "abc")


def test_bootstrap_self_check_on_toy():
    from tbench.hier_bootstrap import PB
    gt = _toy_gt()
    preds = [{"image_id": a["image_id"], "category_id": a["category_id"],
              "bbox": a["bbox"], "score": 0.9} for a in gt["annotations"]]
    coco, path = PB.load_coco(gt)
    try:
        cache = PB.cache_model(coco, preds)
        ref = evaluate(gt, preds)["AP"]
        assert abs(cache["full_ap"] - ref) < 1e-6
    finally:
        Path(path).unlink(missing_ok=True)


def test_holm_toy():
    p = [0.01, 0.04, 0.03, 0.005]
    adj = _holm(p)
    # sorted: .005 (x4), .01 (x3), .03 (x2), .04 (x1), with monotone max
    assert adj[3] == pytest.approx(0.02)
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)


def test_conditions_counts():
    assert len(conditions_for("full")) == 75
    assert len(conditions_for("sev135")) == 45
    assert conditions_for("clean") == ["clean"]
    assert len(conditions_for("chain_all")) == 5 * 6


def test_aggregate_decomposition():
    pc = {}
    for f in conditions_for("full"):
        fam, sev = f.split(":")[1], int(f.split(":")[3])
        pc.setdefault(fam, {})[str(sev)] = {"AP": 0.5 if sev <= 3 else 0.1}
    agg = aggregate(pc, 0.6)
    assert agg["mPC_L13"] == pytest.approx(0.5)
    assert agg["mPC_L45"] == pytest.approx(0.1)
    assert agg["mPC"] == pytest.approx(0.34)


def test_best_f1_threshold():
    match = {"scores": np.array([0.9, 0.8, 0.2, 0.1]),
             "tp": np.array([True, False, True, False]), "n_gt": 2}
    thr, f1 = best_f1_threshold(match)
    assert 0.2 - 1e-6 <= thr <= 0.9
    assert f1 > 0.6


def test_match_once_iou():
    gt = _toy_gt()
    preds = [{"image_id": 0, "category_id": 1, "bbox": [10, 10, 20, 20],
              "score": 0.9}]
    m = match_once(gt, preds)
    assert m["n_gt"] == 2
    assert int(m["tp"].sum()) == 1
