"""Deterministic corrupted views: the three-view dataset used by every arm.

Design
------
``CorruptibleYOLODataset(YOLODataset)`` is a module-level subclass (it is
attached by swapping ``ds.__class__`` after ``build_yolo_dataset``; a
``MethodType`` patch would not pickle/attach cleanly).  It overrides
``get_image_and_label`` so that the **main sample and every mosaic tile** are
corrupted at native resolution before mosaic/letterbox, and ``__getitem__`` to
decode ``epoch * n + i`` indices (see :mod:`dirkd.sampler`).

The corruption draw is a pure function of ``(seed, epoch, main_index, tile_index,
slot)``; it never touches the Python or NumPy global RNG, and it copies the image
buffer before corrupting because ``label["img"]`` aliases ``dataset.ims[j]``
(the mosaic cache) -- mutating it in place would poison later views.

``TriViewDataset`` composes 1-3 of those datasets:

* ``"c"``    3 channels, corrupted IR only          (arms gt / a / f*)
* ``"cc"``   6 channels, ``[IR_corrupt | IR_clean]`` (clean-IR teacher)
* ``"ccr"``  9 channels, ``[IR_corrupt | IR_clean | RGB]`` (fused teacher)

All three children replay the same geometric draws, so boxes, classes and
``ratio_pad`` are asserted equal.  Every arm trains with albumentations off and
on the same stock transform chain; the only difference between arms is the
teacher (and whether the student's IR view is corrupted).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset

from . import tcorrupt_shim as tc
from .gfdata_shim import PairSyncError, rng_restore, rng_state

VIEW_CHANNELS = {"c": 3, "cc": 6, "ccr": 9}
SYNC_ATOL = 1e-6


class CorruptibleYOLODataset(YOLODataset):
    """Stock YOLODataset + deterministic ThermalChain corruption.

    Instance attributes (set by :func:`attach_corruptible`):

    ``seed``            run seed (common random numbers across arms)
    ``families``        training families (defaults to ``tc.SEEN``)
    ``p_clean``         probability of leaving the view clean
    ``max_chain``       maximum compound-chain length
    ``corrupt_enabled`` False for the clean-IR view / the ``gt`` arm
    ``encoded``         True for training (decode ``epoch*n+i``)
    ``probe_mode``      corruption drawn from the probe stream (999, stem, rep)
    ``val_protocol``    eval protocol used when ``encoded`` is False
    """

    seed: int = 0
    families: tuple = ()
    p_clean: float = 0.5
    max_chain: int = 1
    corrupt_enabled: bool = True
    encoded: bool = False
    probe_mode: bool = False
    val_protocol: str = "mixed_seen_val"

    # -- index handling ---------------------------------------------------
    def __getitem__(self, code: int) -> dict:
        n = len(self)
        if self.encoded:
            epoch, i = divmod(int(code), n)
        else:
            epoch, i = 0, int(code)
        self._ctx = [int(epoch), int(i), 0]  # mutable: slot advances per tile
        out = self.transforms(self.get_image_and_label(i))
        # Mosaic drops non-standard keys, so tag the *main* sample after the
        # transform: the fold of the image whose label this is.
        stem = Path(self.im_files[i]).stem
        out["stem"] = stem
        out["fold"] = int(tc.seed_for(7, "fold", stem) % 5)
        return out

    # -- corruption -------------------------------------------------------
    def get_image_and_label(self, j: int) -> dict:
        label = super().get_image_and_label(j)
        if not self.corrupt_enabled:
            return label

        img = np.array(label["img"], copy=True)  # never alias self.ims[j]
        ctx = getattr(self, "_ctx", None) or [0, int(j), 0]
        epoch, main_i, slot = int(ctx[0]), int(ctx[1]), int(ctx[2])
        stem = Path(self.im_files[j]).stem

        if self.probe_mode:
            rng = np.random.default_rng(
                tc.seed_for(999, "probe", stem, epoch))
            spec = tc.sample_train_spec(
                rng, self.families or tc.SEEN, p_clean=0.0,
                max_chain=self.max_chain)
            op_seed = tc.seed_for(999, "probe_op", stem, epoch)
        elif self.encoded:
            rng = np.random.default_rng(
                tc.seed_for(self.seed, "train", epoch, main_i, int(j), slot))
            ctx[2] = slot + 1
            spec = tc.sample_train_spec(
                rng, self.families or tc.SEEN, p_clean=self.p_clean,
                max_chain=self.max_chain)
            op_seed = tc.seed_for(self.seed, "op", epoch, main_i, int(j), slot + 1)
        else:
            spec = tc.eval_spec(stem, self.val_protocol)
            op_seed = tc.seed_for(tc.PARAMS_BASE, "val_op", stem)

        if spec:
            boxes = None
            if any(f in tc.BOX_AWARE for f, _ in spec):
                boxes = tc.pixel_boxes(label)
            img = tc.apply_chain(img, spec, op_seed, boxes_xyxy=boxes)
        label["img"] = img
        return label


def attach_corruptible(ds, *, seed: int, families=tc.SEEN, p_clean: float = 0.5,
                       max_chain: int = 1, corrupt_enabled: bool = True,
                       encoded: bool = False, probe_mode: bool = False,
                       val_protocol: str = "mixed_seen_val"):
    """Swap a freshly built stock dataset onto the corruptible subclass."""
    ds.__class__ = CorruptibleYOLODataset
    ds.seed = int(seed)
    ds.families = tuple(families) if families is not None else tuple(tc.SEEN)
    ds.p_clean = float(p_clean)
    ds.max_chain = int(max_chain)
    ds.corrupt_enabled = bool(corrupt_enabled)
    ds.encoded = bool(encoded)
    ds.probe_mode = bool(probe_mode)
    ds.val_protocol = str(val_protocol)
    ds._ctx = [0, 0, 0]
    return ds


class TriViewDataset:
    """One to three stock YOLODatasets returning a stacked 3/6/9-channel image."""

    collate_fn = staticmethod(YOLODataset.collate_fn)

    def __init__(self, children: list, mode: str = "c") -> None:
        if mode not in VIEW_CHANNELS:
            raise ValueError(f"bad views mode {mode!r}")
        if len(children) != {"c": 1, "cc": 2, "ccr": 3}[mode]:
            raise ValueError(f"mode {mode!r} needs "
                             f"{ {'c': 1, 'cc': 2, 'ccr': 3}[mode] } children, "
                             f"got {len(children)}")
        object.__setattr__(self, "_children", list(children))
        object.__setattr__(self, "_mode", mode)
        object.__setattr__(self, "_strict", True)
        object.__setattr__(self, "_mosaic", True)
        # Supervision is thermal GT for every view (as in UnifiedV2Dataset).
        base_labels = self._children[0].labels
        for ds in self._children[1:]:
            ds.labels = base_labels

    # -- delegation -------------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_children")[0], name)

    def __len__(self) -> int:
        return len(self._children[0])

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def mosaic(self) -> bool:
        return bool(self._mosaic)

    @mosaic.setter
    def mosaic(self, value: bool) -> None:
        object.__setattr__(self, "_mosaic", bool(value))
        for ds in self._children:
            if hasattr(ds, "mosaic"):
                ds.mosaic = value

    @property
    def epoch(self) -> int:
        return int(getattr(self._children[0], "epoch", -1))

    @epoch.setter
    def epoch(self, value: int) -> None:
        for ds in self._children:
            ds.epoch = int(value)

    def close_mosaic(self, hyp=None) -> None:
        if hyp is None:
            raise ValueError("close_mosaic requires the training hyp")
        for ds in self._children:
            ds.close_mosaic(hyp)

    # -- loading ----------------------------------------------------------
    def __getitem__(self, code: int) -> dict:
        state = rng_state()
        views = [self._children[0][code]]
        after = rng_state()  # the corrupt view advances the global RNG normally
        for ds in self._children[1:]:
            rng_restore(state)  # replay, do not re-randomise
            views.append(ds[code])
        rng_restore(after)  # leave the global RNG as one stock item would

        if len(views) > 1:
            for k in range(1, len(views)):
                self._assert_sync(views[0], views[k], code)

        out = dict(views[0])
        out["img"] = torch.cat([v["img"] for v in views], dim=0)
        return out

    @staticmethod
    def _assert_sync(a: dict, b: dict, code: int) -> None:
        problems = []
        if tuple(a["img"].shape) != tuple(b["img"].shape):
            problems.append(f"img {tuple(a['img'].shape)} vs {tuple(b['img'].shape)}")
        ba, bb = a["bboxes"], b["bboxes"]
        if tuple(ba.shape) != tuple(bb.shape):
            problems.append(f"bbox count {tuple(ba.shape)} vs {tuple(bb.shape)}")
        elif ba.numel() and not torch.allclose(ba.float(), bb.float(),
                                               atol=SYNC_ATOL, rtol=0):
            problems.append(f"bbox divergence max|d|="
                            f"{float((ba - bb).abs().max()):.3g}")
        if tuple(a["cls"].shape) != tuple(b["cls"].shape) or (
                a["cls"].numel() and not torch.equal(a["cls"], b["cls"])):
            problems.append("cls divergence")
        if a.get("ratio_pad") != b.get("ratio_pad"):
            problems.append(f"ratio_pad {a.get('ratio_pad')} vs {b.get('ratio_pad')}")
        if problems:
            raise PairSyncError(
                f"view desynchronisation at encoded index {code}: "
                + "; ".join(problems))


def build_tri_view(cfg, img_path: str, batch: int, data: dict, *, mode: str,
                   rgb_data: dict | None, rgb_img_path: str | None,
                   stride: int, seed: int, families=tc.SEEN,
                   p_clean: float = 0.5, max_chain: int = 1,
                   corrupt: bool = True, probe_mode: bool = False,
                   fraction: float | None = None):
    """Build the training view set for one arm (see :class:`TriViewDataset`)."""
    from ultralytics.data.build import build_yolo_dataset

    def _mk(data_dict, path):
        ds = build_yolo_dataset(
            cfg=cfg, img_path=path, batch=batch, data=data_dict, mode="train",
            rect=False, stride=stride, fraction=fraction)
        return attach_corruptible(
            ds, seed=seed, families=families, p_clean=p_clean,
            max_chain=max_chain, corrupt_enabled=corrupt, encoded=True,
            probe_mode=probe_mode)

    children = [_mk(data, img_path)]
    if mode in ("cc", "ccr"):
        children.append(_mk(data, img_path))  # clean IR: same files, no corruption
        children[-1].corrupt_enabled = False
    if mode == "ccr":
        if rgb_data is None or rgb_img_path is None:
            raise ValueError("views='ccr' requires the RGB dataset")
        children.append(_mk(rgb_data, rgb_img_path))
        children[-1].corrupt_enabled = False
    return TriViewDataset(children, mode=mode)


def build_val_view(cfg, img_path: str, batch: int, data: dict, *, stride: int,
                   val_protocol: str = "mixed_seen_val"):
    """Validation dataset: stock clean dataset plus the registered corruption.

    All arms select ``best.pt`` on ``mixed_seen_val``; ``val_protocol="clean"``
    exists only for the internal G1 identity check against E00.
    """
    from ultralytics.data.build import build_yolo_dataset

    ds = build_yolo_dataset(cfg=cfg, img_path=img_path, batch=batch,
                            data=data, mode="val", rect=False, stride=stride)
    clean = bool(val_protocol == "clean")
    return attach_corruptible(ds, seed=0, corrupt_enabled=not clean,
                              encoded=False, val_protocol=val_protocol)
