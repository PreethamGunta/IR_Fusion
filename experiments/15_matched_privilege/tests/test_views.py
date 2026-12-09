import sys
import types

import numpy as np
import torch

from privkd import views


class FakeDS:
    def __init__(self, val):
        self.val = val
        self.labels = ["x"]
        self.mosaic = True
        self.epoch = 0

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return {"img": torch.full((3, 8, 8), float(self.val)),
                "bboxes": torch.zeros(0, 4), "cls": torch.zeros(0, 1),
                "ratio_pad": (1.0, 1.0)}

    def close_mosaic(self, hyp=None):
        pass


def test_named_view_stacks_and_slices():
    ds = views.NamedViewDataset({"deg": FakeDS(1), "clean": FakeDS(2)}, order=["deg", "clean"])
    out = ds[0]
    assert tuple(out["img"].shape) == (6, 8, 8)
    assert ds.slices["deg"] == slice(0, 3)
    assert ds.slices["clean"] == slice(3, 6)


def test_named_view_sync_rejects_box_mismatch():
    class Bad(FakeDS):
        def __getitem__(self, i):
            o = super().__getitem__(i)
            o["bboxes"] = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
            return o

    ds = views.NamedViewDataset({"deg": FakeDS(1), "clean": Bad(2)}, order=["deg", "clean"])
    from dirkd.views import PairSyncError
    try:
        ds[0]
    except PairSyncError:
        return
    raise AssertionError("expected PairSyncError")


def test_coherent_rng_restores(monkeypatch):
    def _rng(seed, fam, sev):
        return np.random.default_rng(0)
    fake = types.SimpleNamespace(_rng=_rng, seed_for=lambda *a: 0)
    monkeypatch.setitem(sys.modules, "tcorrupt", fake)
    with views.coherent_rng({"D1_netd": 4}):
        assert fake._rng is not _rng  # patched inside
    assert fake._rng is _rng  # restored
