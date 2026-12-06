import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ebudget import imageio_dv, paths
from tbench.eval_corrupt import _init_worker, _seed_for_cond, _work


def _make_case(tmp: Path):
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(110, 25, (512, 640)), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (200, 180), (260, 260), 180, -1)
    p = tmp / "images" / "val"
    p.mkdir(parents=True)
    ip = p / "00001.jpg"
    cv2.imwrite(str(ip), img)
    boxes = [[180.0, 160.0, 280.0, 280.0], [400.0, 300.0, 450.0, 360.0]]
    bj = tmp / "boxes.json"
    bj.write_text(json.dumps({"0": boxes}))
    return ip, tmp / "labels" / "val", str(bj), boxes


def test_parity_with_eval_corrupt():
    if not (paths.dv_root() / "ir" / "images" / "val").is_dir():
        import pytest
        pytest.skip("DV_ROOT missing")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ip, label_dir, bj, boxes = _make_case(tmp)
        label_dir.mkdir(parents=True)
        _init_worker(str(label_dir), bj, (640, 512))
        for cond in ("clean", "fam:D1_netd:sev:3", "fam:T1_jpeg:sev:5",
                     "fam:P1_agc:sev:2", "fam:S2_crossover:sev:3"):
            seed = _seed_for_cond(cond, ip.stem)
            _, a = _work((0, str(ip), cond, seed))
            b = imageio_dv.corrupt_like_eval(ip, 0, cond, boxes_xyxy=boxes)
            assert np.array_equal(a, b), cond
