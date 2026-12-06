import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ebudget import h1law, stats


def _fit_eval(train, held):
    params = h1law.fit_all(train)
    preds = h1law.predict_all(held, params)
    y = held["hit01"]
    return {k: stats.auc(y, v) for k, v in preds.items()}, preds


def test_m2_beats_b2_when_d_has_extra_information():
    train = h1law.synthetic_table(20000, seed=1, heldout=False, effect=3.0)
    held = h1law.synthetic_table(20000, seed=2, heldout=True, effect=3.0)
    aucs, _ = _fit_eval(train, held)
    assert aucs["M2"] - aucs["B2"] >= 0.02


def test_m2_does_not_beat_b2_when_hits_are_z_size_only():
    train = h1law.synthetic_table(20000, seed=1)
    held = h1law.synthetic_table(20000, seed=2, heldout=True)
    rng = np.random.default_rng(99)
    for tbl in (train, held):
        logit = 2.0 * tbl["z_obs"] + 0.8 * (np.log10(tbl["size"]) - 1.0)
        tbl["hit01"] = (rng.random(len(logit)) < 1 / (1 + np.exp(-logit))).astype(float)
    aucs, _ = _fit_eval(train, held)
    assert aucs["M2"] - aucs["B2"] <= 0.02


def test_assert_fit_only():
    tbl = h1law.synthetic_table(100, seed=3, heldout=True)
    with pytest.raises(ValueError):
        h1law.assert_fit_only(tbl)


def test_heldout_refuses_modified_law():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import h1_heldout

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "law.json"
        p.write_text(json.dumps({"models": {}}))
        import hashlib
        p.with_suffix(".json.sha256").write_text(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  law.json\n")
        p.write_text(json.dumps({"models": {"x": {}}}))
        with pytest.raises(SystemExit):
            h1_heldout.verify_law(p)
