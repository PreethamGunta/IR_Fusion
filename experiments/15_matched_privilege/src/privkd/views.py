"""privkd.views — FPL replay + named multi-view datasets.

* ``ReplayCorruptibleYOLODataset`` draws the *same* spec/op_seed as
  ``CorruptibleYOLODataset`` then applies it at severity ``s // sev_divisor``
  (FPL ladder).  ``coherent=True`` keeps the noise field keyed on the original
  severity (the real tcorrupt keys ``_rng`` on severity).
* ``NamedViewDataset`` generalises ``TriViewDataset`` to named children
  (``deg`` first, then ``clean``/``rep2``/``rep4``/``rgb``); non-deg children
  carry the deg child's labels.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset

from dirkd import tcorrupt_shim as tc
from dirkd.views import (SYNC_ATOL, CorruptibleYOLODataset, PairSyncError,
                         rng_restore, rng_state)


@contextlib.contextmanager
def coherent_rng(orig_sev: dict[str, int]):
    """Temporarily key tcorrupt's per-operator RNG on ``orig_sev[family]``."""
    mod = sys.modules.get("tcorrupt")
    if mod is None or not hasattr(mod, "_rng"):
        yield
        return
    orig = mod._rng

    def patched(seed, fam, sev):
        return np.random.default_rng(
            tc.seed_for(int(seed), fam, int(orig_sev.get(fam, sev))))

    mod._rng = patched
    try:
        yield
    finally:
        mod._rng = orig


class ReplayCorruptibleYOLODataset(CorruptibleYOLODataset):
    """Corruptible dataset that replays the student's draw at ``s // divisor``."""

    sev_divisor: int = 1
    coherent: bool = True

    def _draw(self, j: int):
        """Mirror the parent's encoded draw; return ``(spec, op_seed)`` or None."""
        ctx = getattr(self, "_ctx", None) or [0, int(j), 0]
        epoch, main_i, slot = int(ctx[0]), int(ctx[1]), int(ctx[2])
        if self.probe_mode:
            stem = Path(self.im_files[j]).stem
            rng = np.random.default_rng(tc.seed_for(999, "probe", stem, epoch))
            spec = tc.sample_train_spec(rng, self.families or tc.SEEN,
                                        p_clean=0.0, max_chain=self.max_chain)
            return spec, tc.seed_for(999, "probe_op", stem, epoch)
        if self.encoded:
            rng = np.random.default_rng(
                tc.seed_for(self.seed, "train", epoch, main_i, int(j), slot))
            ctx[2] = slot + 1
            spec = tc.sample_train_spec(rng, self.families or tc.SEEN,
                                        p_clean=self.p_clean,
                                        max_chain=self.max_chain)
            op_seed = tc.seed_for(self.seed, "op", epoch, main_i, int(j), slot + 1)
            return spec, op_seed
        return None, None

    def get_image_and_label(self, j: int) -> dict:
        if not (self.encoded or self.probe_mode):
            return super().get_image_and_label(j)  # val -> parent
        spec, op_seed = self._draw(int(j))
        label = YOLODataset.get_image_and_label(self, j)
        div = max(1, int(self.sev_divisor))
        spec2 = [(f, int(s) // div) for f, s in (spec or []) if int(s) // div >= 1]
        if spec2:
            img = np.array(label["img"], copy=True)
            if self.coherent:
                with coherent_rng({f: int(s) for f, s in spec}):
                    img = tc.apply_chain(img, spec2, op_seed, boxes_xyxy=None)
            else:
                img = tc.apply_chain(img, spec2, op_seed, boxes_xyxy=None)
            label["img"] = img
        return label


class NamedViewDataset:
    """Stack named children (deg first) into one image; replay RNG per child."""

    collate_fn = staticmethod(YOLODataset.collate_fn)

    def __init__(self, children: dict, order: list[str] | None = None) -> None:
        self._children = dict(children)
        self._names = list(order) if order else list(children.keys())
        if self._names[0] != "deg":
            raise ValueError("NamedViewDataset requires 'deg' first")
        self.slices = {n: slice(3 * k, 3 * k + 3) for k, n in enumerate(self._names)}
        base = self._children[self._names[0]].labels
        for n in self._names[1:]:
            self._children[n].labels = base

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._children[self._names[0]], name)

    def __len__(self) -> int:
        return len(self._children[self._names[0]])

    @property
    def epoch(self):
        return self._children[self._names[0]].epoch

    @epoch.setter
    def epoch(self, v):
        for n in self._names:
            self._children[n].epoch = v

    @property
    def mosaic(self):
        return bool(self._children[self._names[0]].mosaic)

    @mosaic.setter
    def mosaic(self, v):
        for n in self._names:
            self._children[n].mosaic = v

    def close_mosaic(self, hyp=None):
        for n in self._names:
            self._children[n].close_mosaic(hyp)

    def __getitem__(self, code: int) -> dict:
        state = rng_state()
        views = [self._children[self._names[0]][code]]
        after = rng_state()
        for n in self._names[1:]:
            rng_restore(state)
            views.append(self._children[n][code])
        rng_restore(after)
        for k in range(1, len(views)):
            self._assert_sync(views[0], views[k], code)
        out = dict(views[0])
        out["img"] = torch.cat([v["img"] for v in views], dim=0)
        return out

    @staticmethod
    def _assert_sync(a: dict, b: dict, code: int) -> None:
        problems = []
        if tuple(a["img"].shape) != tuple(b["img"].shape):
            problems.append("img shape")
        ba, bb = a["bboxes"], b["bboxes"]
        if tuple(ba.shape) != tuple(bb.shape):
            problems.append("bbox count")
        elif ba.numel() and not torch.allclose(ba.float(), bb.float(), atol=SYNC_ATOL, rtol=0):
            problems.append("bbox divergence")
        if a.get("ratio_pad") != b.get("ratio_pad"):
            problems.append("ratio_pad")
        if problems:
            raise PairSyncError(f"named-view desync at {code}: {', '.join(problems)}")


def build_named_views(cfg, img_path, batch, data, names, *, rgb_data=None,
                      rgb_img_path=None, stride=32, seed=0, families=tc.SEEN,
                      p_clean=0.5, max_chain=1, fraction=None, sev_divisors=None):
    from ultralytics.data.build import build_yolo_dataset

    def _ds(path, d, encoded=True, corrupt=True, div=1):
        ds = build_yolo_dataset(cfg, path, batch, d, mode="train", stride=stride)
        ds = tc_attach(ds, seed, families, p_clean, max_chain, corrupt, encoded)
        if div > 1:
            ds.__class__ = ReplayCorruptibleYOLODataset
            ds.sev_divisor = div
            ds.coherent = True
        return ds

    ds = _ds(img_path, data)
    children = {"deg": ds}
    for n in names:
        if n == "deg":
            continue
        if n == "rgb":
            if rgb_data is None:
                raise ValueError("rgb view needs rgb_data")
            children["rgb"] = _ds(rgb_img_path, rgb_data, corrupt=False)
        elif n == "clean":
            children["clean"] = _ds(img_path, data, corrupt=False)
        elif n in ("rep2", "rep4"):
            div = 2 if n == "rep2" else 4
            children[n] = _ds(img_path, data, div=div)
        else:
            raise ValueError(f"unknown view {n}")
    return NamedViewDataset(children, order=["deg"] + [n for n in names if n != "deg"])


def tc_attach(ds, seed, families, p_clean, max_chain, corrupt, encoded):
    from dirkd.views import attach_corruptible
    return attach_corruptible(ds, seed=seed, families=families, p_clean=p_clean,
                              max_chain=max_chain, corrupt_enabled=corrupt,
                              encoded=encoded)
