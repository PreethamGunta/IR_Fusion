"""privkd.teacher_ft — DegIRPairTrainer: fine-tune a fused teacher on degraded IR.

IR half corrupted with SEEN ops (student's training distribution), RGB clean.
Init from the teacher checkpoint with an exact state-dict load.
"""
from __future__ import annotations

import copy
import os
import time
from pathlib import Path

import torch
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import LOGGER

from dirkd import tcorrupt_shim as tc
from dirkd.sampler import EpochIndexSampler
from dirkd.trainer import _EpochLoader
from dirkd.views import attach_corruptible

from .views import NamedViewDataset


def load_exact(model, weights) -> None:
    """Load a teacher checkpoint's state dict exactly (strict)."""
    if weights is None:
        return
    if isinstance(weights, torch.nn.Module):
        sd = weights.float().state_dict()
    else:
        ck = torch.load(str(weights), map_location="cpu", weights_only=False)
        m = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sd = m.float().state_dict() if isinstance(m, torch.nn.Module) else m
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    LOGGER.info(f"[teacher_ft] exact init loaded ({len(sd)} tensors)")


class DegIRPairTrainer:
    """Mixin-style base is avoided; DegIRPairTrainer subclasses GFTrainer below."""


def _make_trainer_class():
    from gfyolo.gf_trainer import GFTrainer

    class _DegIR(GFTrainer):
        run_seed: int = 0
        deg_ir_only: bool = True
        families = tc.SEEN
        p_clean: float = 0.5
        _epoch_sampler = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            from collections import defaultdict
            self.callbacks = defaultdict(
                list, {k: list(v) for k, v in self.callbacks.items()})
            self.add_callback("on_train_start", self._cb_train_start)
            self.add_callback("on_train_epoch_start", self._cb_epoch_start)
            self.add_callback("on_fit_epoch_end", self._cb_fit_epoch_end)
            self._epoch_sampler = None

        # -- model ------------------------------------------------------
        def get_model(self, cfg=None, weights=None, verbose=True):
            from gfyolo.model import GFYOLO
            model = GFYOLO(self.model_cfg, nc=self.data["nc"], ch=6,
                           fuse=self.fuse, fuse_kwargs=self.fuse_kwargs,
                           fuse_warmup_epochs=self.fuse_warmup_epochs,
                           fuse_ramp_epochs=self.fuse_ramp_epochs,
                           verbose=verbose)
            if weights is not None:
                load_exact(model, weights)
            return model

        # -- datasets ---------------------------------------------------
        def _cfg(self):
            cfg = copy.copy(self.args)
            cfg.rect = False
            return cfg

        def build_dataset(self, img_path, mode="train", batch=None):
            from ultralytics.data.build import build_yolo_dataset
            stride = int(max(self.model.stride).item())
            bs = batch or self.args.batch
            cfg = self._cfg()
            pair_data = check_det_dataset(str(self.paired_yaml))
            rgb_data = check_det_dataset(str(self.rgb_yaml))
            if mode == "train":
                ir = build_yolo_dataset(cfg, img_path or pair_data["train"], bs,
                                        pair_data, mode="train", stride=stride)
                attach_corruptible(ir, seed=self.run_seed, families=tc.SEEN,
                                   p_clean=self.p_clean, max_chain=1,
                                   corrupt_enabled=bool(self.deg_ir_only),
                                   encoded=True)
                rgb = build_yolo_dataset(cfg, rgb_data["train"], bs, rgb_data,
                                         mode="train", stride=stride)
                attach_corruptible(rgb, seed=self.run_seed, families=tc.SEEN,
                                   p_clean=self.p_clean, max_chain=1,
                                   corrupt_enabled=False, encoded=True)
                return NamedViewDataset({"deg": ir, "rgb": rgb}, order=["deg", "rgb"])
            # val: IR corrupted by mixed_seen_val, RGB clean
            ir = build_yolo_dataset(cfg, img_path or pair_data["val"], bs,
                                    pair_data, mode="val", stride=stride)
            attach_corruptible(ir, seed=self.run_seed, families=tc.SEEN,
                               p_clean=self.p_clean, max_chain=1,
                               corrupt_enabled=True, encoded=False,
                               val_protocol="mixed_seen_val")
            rgb = build_yolo_dataset(cfg, rgb_data["val"], bs, rgb_data,
                                     mode="val", stride=stride)
            attach_corruptible(rgb, seed=self.run_seed, families=tc.SEEN,
                               p_clean=self.p_clean, max_chain=1,
                               corrupt_enabled=False, encoded=False)
            return NamedViewDataset({"deg": ir, "rgb": rgb}, order=["deg", "rgb"])

        def get_validator(self):
            from ultralytics.data.build import build_dataloader
            from gfyolo.fused_trainer import PairedDetectionValidator

            outer = self

            class _DegVal(PairedDetectionValidator):
                def get_dataloader(self, dataset_path, batch_size):
                    ds = outer.build_dataset(dataset_path, mode="val",
                                             batch=batch_size)
                    return build_dataloader(
                        ds, batch_size, self.args.workers, shuffle=False,
                        rank=-1, drop_last=False, pin_memory=self.training,
                        device=self.device)

            return _DegVal(self.test_loader, save_dir=self.save_dir,
                           args=copy.copy(self.args), _callbacks=self.callbacks,
                           pair_yaml=self.paired_yaml, rgb_yaml=self.rgb_yaml)

        # -- loader / callbacks -----------------------------------------
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            from ultralytics.data.build import seed_worker
            bs = min(int(batch_size), len(dataset))
            sampler = EpochIndexSampler(len(dataset), self.run_seed)
            sampler.set_epoch(self.start_epoch)
            gen = torch.Generator()
            gen.manual_seed(tc.seed_for(self.run_seed, "loader", self.start_epoch))
            loader = _EpochLoader(
                dataset=dataset, batch_size=bs, sampler=sampler,
                num_workers=int(self.args.workers),
                collate_fn=getattr(dataset, "collate_fn", None),
                pin_memory=(self.device.type == "cuda"),
                drop_last=False, worker_init_fn=seed_worker, generator=gen)
            self._epoch_sampler = sampler
            return loader

        def _cb_train_start(self, trainer=None):
            if self._epoch_sampler is not None:
                self._epoch_sampler.set_epoch(self.start_epoch)
                try:
                    self.train_loader.generator.manual_seed(
                        tc.seed_for(self.run_seed, "loader", self.start_epoch))
                except Exception:
                    pass
                self.train_loader.reset()

        def _cb_epoch_start(self, trainer=None):
            if self._epoch_sampler is not None and self.args.close_mosaic \
                    and self.epoch == self.epochs - self.args.close_mosaic:
                self._epoch_sampler.set_epoch(self.epoch)

        def _cb_fit_epoch_end(self, trainer=None):
            stop = Path(os.environ.get("CHAIN_DIR", "")) / \
                f"STOP_{os.environ.get('SLURM_JOB_ID', '')}"
            end = float(os.environ.get("JOB_END_EPOCH", "0") or 0)
            last_t = float(getattr(self, "epoch_time", 0) or 0)
            if stop.exists() or (end and time.time() > end - (1.5 * last_t + 300.0)):
                LOGGER.warning("[teacher_ft] time guard / STOP: exit 3")
                os._exit(3)

    return _DegIR


DegIRPairTrainer = _make_trainer_class()
