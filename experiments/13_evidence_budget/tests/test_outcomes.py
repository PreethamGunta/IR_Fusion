import numpy as np

from ebudget import outcomes


def _gt():
    return {
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100}
                   for i in range(3)],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 1, "bbox": [10, 10, 10, 10]},
            {"id": 1, "image_id": 0, "category_id": 2, "bbox": [50, 50, 10, 10]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10]},
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [30, 30, 10, 10]},
        ],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    }


def test_matching_monotone_and_hits():
    gt = _gt()
    preds = [
        {"image_id": 0, "category_id": 1, "bbox": [10, 10, 10, 10], "score": 0.9},
        {"image_id": 0, "category_id": 2, "bbox": [50, 50, 10, 10], "score": 0.4},
        {"image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10], "score": 0.2},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 5, 5], "score": 0.8},
        {"image_id": 2, "category_id": 1, "bbox": [30, 30, 10, 10], "score": 0.1},
    ]
    rows = outcomes.hits_table(gt, preds, fppi=(0.1, 0.3, 1.0))
    by = {r["gt_id"]: r for r in rows}
    assert by[0]["hit01"] == 1 and by[0]["hit03"] == 1
    assert by[1]["hit01"] == 0 and by[1]["hit10"] == 1
    assert by[2]["hit01"] == 0 and by[2]["hit10"] == 1
    assert by[3]["hit10"] == 1


def test_threshold_monotonic():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    tp = np.array([True, False, False, True])
    t1 = outcomes.fppi_threshold(scores, tp, 1, 0.5)
    t2 = outcomes.fppi_threshold(scores, tp, 1, 1.0)
    assert t2 <= t1


def test_greedy_is_class_agnostic():
    gt = np.array([[0, 0, 10, 10]])
    dets = np.array([[0, 0, 10, 10, 0.5]])
    tp, best = outcomes.match_greedy(gt, dets)
    assert tp[0] and best[0] == 0
