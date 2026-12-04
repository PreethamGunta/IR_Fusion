"""Determinism tests for the corrupted three-view pipeline.

Mosaic-on caveat: with stock Ultralytics mosaic, *tile selection* uses Python
``random`` seeded per worker by ``seed_worker`` (base seed + worker id).  The
corruption of every tile is item-keyed and therefore worker-independent, and all
arms in this project run with the same worker count so paired comparability
holds; but pixel-identical output across *different worker counts* is only
guaranteed once mosaic is closed.  Both facts are tested here.

Run inside a SLURM allocation (it builds real datasets and 8 workers).
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import torch

from dirkd import EXP, tcorrupt_shim as tc
from dirkd.gfdata_shim import rng_restore, rng_state
from dirkd.sampler import EpochIndexSampler
from dirkd.views import build_tri_view


def _seed_all(k: int = 123) -> None:
    random.seed(k)
    np.random.seed(k)
    torch.manual_seed(k)


def build(tiny_data, cfg_factory, mode="ccr", *, corrupt=True, seed=0,
          p_clean=0.5, batch=4):
    from ultralytics.data.utils import check_det_dataset
    cfg = cfg_factory(320)
    data = check_det_dataset(tiny_data["ir"])
    rgb = check_det_dataset(tiny_data["rgb"])
    return build_tri_view(cfg, data["train"], batch, data, mode=mode,
                          rgb_data=rgb, rgb_img_path=rgb["train"], stride=32,
                          seed=seed, p_clean=p_clean, corrupt=corrupt)


def test_corrupt_channels_identical_between_c_and_ccr(tiny_data, cfg_factory):
    c = build(tiny_data, cfg_factory, "c")
    ccr = build(tiny_data, cfg_factory, "ccr")
    n = len(c)
    for code in (0, 5, 11):
        _seed_all(7)
        a = c[code]
        _seed_all(7)
        b = ccr[code]
        assert tuple(a["img"].shape) == (3, 320, 320)
        assert tuple(b["img"].shape) == (9, 320, 320)
        assert torch.equal(a["img"], b["img"][:3]), f"student view differs at {code}"


def test_no_extra_global_rng_draws(tiny_data, cfg_factory):
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    cfg = cfg_factory(320)
    data = check_det_dataset(tiny_data["ir"])
    stock = build_yolo_dataset(cfg=cfg, img_path=data["train"], batch=4,
                               data=data, mode="train", rect=False, stride=32)
    mine = build(tiny_data, cfg_factory, "c")
    n = len(mine)
    for i in range(10):  # identical buffer state
        _seed_all(11 + i)
        stock[i]
        _seed_all(11 + i)
        mine[0 * n + i]

    _seed_all(99)
    stock[10]
    s_stock = rng_state()
    _seed_all(99)
    mine[0 * n + 10]
    s_mine = rng_state()
    assert s_stock[0] == s_mine[0], "python random state diverged"
    assert np.array_equal(s_stock[1][1], s_mine[1][1]), "numpy random state diverged"


def test_mosaic_buffer_not_mutated(tiny_data, cfg_factory):
    ds = build(tiny_data, cfg_factory, "ccr")
    child = ds._children[0]
    n = len(ds)
    for i in range(10):
        _seed_all(3 + i)
        ds[0 * n + i]
    before = {j: im.copy() for j, im in enumerate(child.ims) if im is not None}
    assert before, "no mosaic buffer entries were cached"
    for k in range(100):
        _seed_all(1000 + k)
        ds[0 * n + (k % n)]
    after = {j: im for j, im in enumerate(child.ims) if im is not None}
    common = set(before) & set(after)
    assert common
    for j in common:
        assert np.array_equal(before[j], after[j]), f"buffer ims[{j}] mutated"


def _batches(ds, codes, workers, seed=0):
    from torch.utils.data import DataLoader
    from ultralytics.data.build import seed_worker

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = DataLoader(ds, batch_size=4, sampler=list(codes),
                        num_workers=workers, collate_fn=ds.collate_fn,
                        worker_init_fn=seed_worker, generator=gen)
    return [batch["img"] for batch in loader]


class _RawCorrupt:
    """Worker-safe view of the corruption only (no stock augmentations)."""

    def __init__(self, ds):
        self.ds = ds
        self.collate_fn = ds.collate_fn

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, code):
        epoch, i = divmod(int(code), len(self.ds))
        self.ds._ctx = [epoch, i, 0]
        img = self.ds.get_image_and_label(i)["img"]
        return {"img": torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1)}


def test_corruption_identical_across_workers_and_processes(tiny_data, cfg_factory):
    codes = [0, 3, 7, 12, 1, 9]
    out = {}
    for w in (0, 4, 8):
        ds = build(tiny_data, cfg_factory, "ccr")
        out[w] = _batches(_RawCorrupt(ds._children[0]), codes, w)
    for w in (4, 8):
        for a, b in zip(out[0], out[w]):
            assert torch.equal(a, b), f"corrupted pixels differ at workers={w}"


def test_augmented_pipeline_reproducible(tiny_data, cfg_factory):
    """Trainer-equivalent seeding: same worker count and generator seed."""
    codes = [0, 3, 7, 12, 1, 9]
    runs = []
    for _ in range(2):
        ds = build(tiny_data, cfg_factory, "ccr")
        runs.append(_batches(ds, codes, 4, seed=1234))
    for a, b in zip(*runs):
        assert torch.equal(a, b), "same seeding is not reproducible"


def test_resume_epoch_permutation():
    n = 97
    s = EpochIndexSampler(n, seed=4)
    epochs = [list(s) for _ in range(4)]
    fresh = EpochIndexSampler(n, seed=4)
    fresh.set_epoch(3)
    assert list(fresh) == epochs[3]
    perm = np.random.default_rng(tc.seed_for(4, "order", 3)).permutation(n)
    assert epochs[3] == [3 * n + int(i) for i in perm]


def test_boxes_equal_across_views(tiny_data, cfg_factory):
    ds = build(tiny_data, cfg_factory, "ccr")
    n = len(ds)
    _seed_all(5)
    item = ds[0 * n + 4]
    _seed_all(5)
    state = rng_state()
    kids = []
    for k in ds._children:
        rng_restore(state)
        kids.append(k[0 * n + 4])
    for k in kids[1:]:
        assert torch.equal(k["bboxes"], kids[0]["bboxes"])
        assert torch.equal(k["cls"], kids[0]["cls"])
        assert k["ratio_pad"] == kids[0]["ratio_pad"]
    assert item["bboxes"].shape[0] == kids[0]["bboxes"].shape[0]


def test_clean_and_corrupt_equal_when_spec_empty(tiny_data, cfg_factory):
    ds = build(tiny_data, cfg_factory, "ccr", p_clean=1.0)
    n = len(ds)
    for code in (0 * n + 2, 0 * n + 6):
        _seed_all(21)
        item = ds[code]
        assert torch.equal(item["img"][:3], item["img"][3:6]), (
            "p_clean=1.0 must leave the corrupt and clean views byte-identical")


def test_throughput_recorded(tiny_data, cfg_factory):
    ds = build(tiny_data, cfg_factory, "c")
    n = len(ds)
    t0 = time.time()
    for k in range(20):
        _seed_all(500 + k)
        ds[k % n]
    dt = time.time() - t0
    rec = {"items": 20, "seconds": dt, "items_per_s": 20.0 / max(dt, 1e-9),
           "imgsz": 320, "views": "c"}
    out = EXP / "logs" / "views_throughput.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    assert rec["items_per_s"] > 0
