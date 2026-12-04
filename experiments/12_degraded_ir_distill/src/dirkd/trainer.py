"""Ultralytics DetectionTrainer subclass for every experiment-12 arm.

One trainer, arm-selected by class attributes set by ``scripts/train_student.py``:

* ``views``            ``"c"`` / ``"cc"`` / ``"ccr"`` (see ``views.py``)
* ``corrupt``          corrupt the student's IR view?
* ``teacher_kind``     ``None`` / ``clean_ir`` / ``fused`` / ``dual_ir`` / ``degraded``
* ``teacher_ckpt``     frozen teacher checkpoint
* ``probe_path``       arm (e): fitted ``ProbeBank``; replaces T by mu_hat and
                       routes the losses by ``rho_D``
* ``placebo``         roll teacher targets across the batch (information control)
* ``decomposed``      arm (d): ``DecomposedKDScaled`` on E14's (T_ir, Delta)

The scale fix lives in ``losses.KDLosses``: the KD term is a per-sample mean and
the trainer adds ``bs * ramp(epoch) * KD`` -- never a scalar broadcast onto the
3-vector.  ``kd_log.csv`` records ``det`` and ``kd_over_det`` every 50 iters.
"""
from __future__ import annotations

import csv
import math
import os
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import LOGGER

from . import tcorrupt_shim as tc
from .gfdata_shim import EXP09  # noqa: F401  (puts 09 src on sys.path)
from .losses import DecomposedKDScaled, combine_losses, fg_masks, split_head
from .losses import build_kd
from .probe import ProbeBank
from .sampler import EpochIndexSampler
from .teachers import build_teacher
from .views import build_tri_view, build_val_view


class _EpochLoader(DataLoader):
    """Finite DataLoader exposing Ultralytics' ``reset()``/``close()`` names."""

    def reset(self) -> None:  # a fresh iteration already re-creates workers
        return None

    def close(self) -> None:
        return None


class _KDCriterion:
    """Replace ``model.criterion`` (not ``model.loss``) so ``preds`` survives.

    ``BaseModel.loss`` runs the forward and then calls ``self.criterion(preds,
    batch)``.  Patching ``model.loss`` instead would re-run the forward and pass
    ``preds=None`` into the KD path; swapping the criterion keeps the stock loss
    contract intact.
    """

    def __init__(self, trainer, stock) -> None:
        self.trainer = trainer
        self.stock = stock

    def __call__(self, preds, batch):
        return self.trainer._kd_loss(batch, preds)

    def __getattr__(self, name):
        # E2ELoss.update()/updates and any other criterion attributes must stay
        # reachable (the E2E schedule is advanced by the trainer).
        return getattr(self.stock, name)



class DegradedKDTrainer(DetectionTrainer):
    # -- arm configuration (set by the launcher on a dynamic subclass) ----
    arm_id: str = "a"
    views: str = "c"
    corrupt: bool = True
    teacher_kind: str | None = None
    teacher_ckpt: str | None = None
    ref_ckpt: str | None = None          # frozen E00 used as the probe reference
    probe_path: str | None = None
    placebo: bool = False
    rho_mode: str = "bayes"
    decomposed: bool = False
    feat_decay: bool = False
    feat_levels: tuple | None = None
    lambda_feat: float = 1.0
    kd_log_every: int = 50
    lambda_score: float = 0.5
    lambda_box: float = 0.5
    lambda_pres: float = 0.25
    lambda_comp: float = 0.50
    lambda_scale: float = 1.0
    kd_ramp_epochs: int = 3
    train_families: tuple | None = None
    p_clean: float = 0.5
    val_protocol: str = "mixed_seen_val"
    rgb_yaml: str | None = None
    run_seed: int = 0
    student_name: str = "yolo12s"
    strict_sync: bool = True

    # -- lifecycle --------------------------------------------------------
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        self.teacher = None
        self.ref_teacher = None
        self.kd_module = None
        self.probe = None
        self._student_anchors = None
        self._student_channels = None
        self._s_hooks = []
        self._s_feats: dict[int, torch.Tensor] = {}
        self._teacher_img: torch.Tensor | None = None
        self._student_img: torch.Tensor | None = None
        self._stock_loss = None
        self._epoch_sampler: EpochIndexSampler | None = None
        self._ckpt_epoch: int | None = None
        self._rgb_data = None
        self._kd_log = []
        self._kd_iter = 0
        self._last_kd_over_det: list[float] = []
        self._nonfinite = 0
        self._bn_warned: set = set()
        super().__init__(cfg, overrides, _callbacks)
        from collections import defaultdict
        # BaseTrainer.callbacks aliases the module-global dict; keep a local copy
        # so a second trainer in the same process (tests) does not inherit hooks.
        self.callbacks = defaultdict(list,
                                      {k: list(v) for k, v in self.callbacks.items()})
        self.add_callback("on_train_start", self._cb_train_start)
        self.add_callback("on_train_epoch_start", self._cb_epoch_start)
        self.add_callback("on_model_save", self._cb_model_save)
        self.add_callback("on_fit_epoch_end", self._cb_fit_epoch_end)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Build/keep a 3-channel stock student (never a 6/9-channel stem)."""
        from ultralytics.nn.tasks import DetectionModel

        if isinstance(self.model, torch.nn.Module):
            return self.model
        model = DetectionModel(cfg or self.args.model, nc=self.data["nc"],
                               ch=3, verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model

    # -- KD module creation must precede optimizer construction (resume!) --
    def _ensure_kd_modules(self, model) -> None:
        if self.teacher_kind is None:
            return
        if self.teacher is None:
            if not self.teacher_ckpt:
                raise ValueError("teacher_ckpt is required when teacher_kind is set")
            self.teacher = build_teacher(self.teacher_kind, self.teacher_ckpt,
                                         device="cpu")
        if self._student_anchors is None:
            from irkd.teacher_hooks import probe_channels, student_anchor_indices
            self._student_anchors = student_anchor_indices(model)
            self._student_channels = probe_channels(model, self._student_anchors)
        if self.kd_module is None:
            if self.decomposed:
                self.kd_module = DecomposedKDScaled(
                    self._student_channels, self.teacher.channels, alpha=1.0)
            else:
                self.kd_module = build_kd(
                    self._student_channels, self.teacher.channels,
                    lambda_feat=self.lambda_feat,
                    lambda_score=self.lambda_score,
                    lambda_box=self.lambda_box,
                    reg_max=int(model.model[-1].reg_max),
                    feat_levels=self.feat_levels,
                    use_feat=self.lambda_feat > 0,
                    use_score=self.lambda_score > 0,
                    use_box=self.lambda_box > 0)
            n = sum(p.numel() for p in self.kd_module.parameters())
            LOGGER.info(f"[dirkd] arm={self.arm_id} student anchors "
                        f"{self._student_anchors} C={self._student_channels}; "
                        f"teacher C={self.teacher.channels}; projectors {n/1e3:.1f}k")

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9,
                        decay=1e-5, iterations=1e5):
        self._ensure_kd_modules(model)
        opt = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        if self.kd_module is not None:
            params = [p for p in self.kd_module.parameters() if p.requires_grad]
            opt.add_param_group({"params": params, "lr": lr,
                                 "momentum": momentum, "weight_decay": decay})
        return opt

    def _setup_train(self):
        super()._setup_train()
        self._activate_kd()

    def _activate_kd(self) -> None:
        if self.teacher is None:
            return
        self.teacher.model.to(self.device)
        self.kd_module.to(self.device)
        self.kd_module.train()
        if self.probe_path:
            self.probe = ProbeBank.load(self.probe_path, map_location=self.device)
            self.probe.to(self.device).eval()
            if self.ref_ckpt is None:
                raise ValueError("arm needs ref_ckpt (frozen E00) for the probe")
            self.ref_teacher = build_teacher("clean_ir", self.ref_ckpt, device=self.device)
            LOGGER.info(f"[dirkd] probe loaded: {self.probe_path} "
                        f"(v_l={self.probe.v_l})")
        side = Path(self.save_dir) / "kd_state.pt"
        if self.args.resume and side.exists():
            sd = torch.load(side, map_location="cpu", weights_only=False)
            saved_epoch = int(sd.get("epoch", -1))
            ckpt_epoch = int(self._ckpt_epoch if self._ckpt_epoch is not None else -1)
            if saved_epoch != ckpt_epoch:
                raise RuntimeError(
                    f"kd_state.pt epoch {saved_epoch} != checkpoint epoch "
                    f"{ckpt_epoch}; refusing an inconsistent resume")
            self.kd_module.load_state_dict(sd["state"])
            LOGGER.info(f"[dirkd] resumed projectors from {side} (epoch {saved_epoch})")
        self._register_student_hooks()
        live = getattr(self.model, "_orig_mod", self.model)
        self._stock_criterion = (getattr(live, "criterion", None)
                                 or live.init_criterion())
        live.criterion = _KDCriterion(self, self._stock_criterion)
        LOGGER.info(
            f"[dirkd] ACTIVE arm={self.arm_id} views={self.views} "
            f"corrupt={self.corrupt} teacher={self.teacher_kind} "
            f"λ=({self.lambda_feat},{self.lambda_score},{self.lambda_box})"
            f"*{self.lambda_scale} probe={bool(self.probe)} "
            f"placebo={self.placebo} decomposed={self.decomposed}")

    def _register_student_hooks(self) -> None:
        self._s_hooks = [
            self.model.model[i].register_forward_hook(self._make_hook(i))
            for i in self._student_anchors
        ]

    def _make_hook(self, idx: int):
        def hook(_module, _inputs, output):
            self._s_feats[idx] = output
        return hook

    def resume_training(self, ckpt):
        self._ckpt_epoch = None if ckpt is None else int(ckpt.get("epoch", -1))
        return super().resume_training(ckpt)

    # -- data -------------------------------------------------------------
    def _rgb(self):
        if self._rgb_data is None:
            if not self.rgb_yaml:
                raise ValueError("views 'cc'/'ccr' require rgb_yaml")
            from ultralytics.data.utils import check_det_dataset
            self._rgb_data = check_det_dataset(str(self.rgb_yaml))
        return self._rgb_data

    def build_dataset(self, img_path, mode="train", batch=None):
        from ultralytics.data.utils import check_det_dataset

        if self.data is None:
            self.data = check_det_dataset(str(self.args.data))
        stride = int(max(self.model.stride).item())
        bs = batch or self.args.batch
        cfg = copy(self.args)
        cfg.rect = False
        if mode != "train":
            return build_val_view(cfg, img_path, bs, self.data, stride=stride,
                                  val_protocol=self.val_protocol)
        rgb_data, rgb_path = None, None
        if self.views in ("cc", "ccr"):
            rgb_data = self._rgb()
            rgb_path = rgb_data["train"]
        return build_tri_view(
            cfg, img_path, bs, self.data, mode=self.views,
            rgb_data=rgb_data, rgb_img_path=rgb_path, stride=stride,
            seed=self.run_seed, families=self.train_families or tc.SEEN,
            p_clean=self.p_clean, corrupt=self.corrupt,
            fraction=self.args.fraction)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        # A *finite* per-epoch loader.  Ultralytics' InfiniteDataLoader prefetches
        # across the epoch boundary, which would consume indices of the next
        # epoch's permutation early; that would make the corruption draws
        # depend on worker prefetch timing.  One sampler pass == one epoch.
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        bs = min(int(batch_size), len(dataset))
        sampler = EpochIndexSampler(len(dataset), self.run_seed)
        sampler.set_epoch(self.start_epoch)
        from ultralytics.data.build import seed_worker

        gen = torch.Generator()
        gen.manual_seed(tc.seed_for(self.run_seed, "loader", self.start_epoch))
        loader = _EpochLoader(
            dataset=dataset, batch_size=bs, sampler=sampler,
            num_workers=int(self.args.workers),
            collate_fn=getattr(dataset, "collate_fn", None),
            pin_memory=(self.device.type == "cuda"),
            drop_last=False, worker_init_fn=seed_worker, generator=gen,
        )
        self._epoch_sampler = sampler
        return loader

    # -- batch routing ----------------------------------------------------
    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        img = batch["img"]
        if img.ndim == 4:
            self._student_img = img[:, :3].contiguous()
            self._teacher_img = None
            if img.shape[1] >= 6:
                clean = img[:, 3:6].contiguous()
                if self.teacher_kind == "degraded":
                    self._teacher_img = self._student_img
                elif self.teacher_kind == "dual_ir":
                    self._teacher_img = torch.cat([clean, clean], dim=1)
                elif self.teacher_kind == "fused":
                    if img.shape[1] < 9:
                        raise RuntimeError("fused teacher needs views='ccr' (9 ch)")
                    self._teacher_img = img[:, 3:9].contiguous()
                elif self.teacher_kind == "clean_ir":
                    self._teacher_img = clean
            if self.teacher_kind == "degraded" and self._teacher_img is None:
                self._teacher_img = self._student_img
            batch["img"] = self._student_img
        if "fold" in batch and not torch.is_tensor(batch["fold"]):
            batch["fold"] = torch.tensor(list(batch["fold"]), dtype=torch.long,
                                         device=self.device)
        elif "fold" in batch:
            batch["fold"] = batch["fold"].to(self.device)
        return batch

    # -- loss -------------------------------------------------------------
    def _student_head(self, preds):
        if isinstance(preds, (tuple, list)):
            preds = preds[1]
        if isinstance(preds, dict) and "one2many" in preds:
            return preds["one2many"]
        return preds

    def _kd_loss(self, batch, preds=None):
        if preds is None:
            raise RuntimeError("[dirkd] criterion was called without preds; "
                               "model.criterion was not swapped correctly")
        det_loss, items = self._stock_criterion(preds, batch)
        bs = int(batch["img"].shape[0])
        det_sum = det_loss.sum()
        if not torch.isfinite(det_sum).all():
            self._nonfinite += 1
            if self._nonfinite >= 20:
                raise FloatingPointError("[dirkd] non-finite det loss x20")
        else:
            self._nonfinite = 0
        if self.kd_module is None:
            return det_sum, items
        kd_total, kd_items = self._compute_kd(batch, preds)
        warm = min(1.0, (float(self.epoch) + 1.0) / max(1, self.kd_ramp_epochs))
        kd_scale = float(bs) * warm * float(self.lambda_scale)
        total = combine_losses(det_sum, kd_total, bs, warm=warm,
                               lambda_scale=self.lambda_scale)
        if not torch.isfinite(total).all():
            raise FloatingPointError("[dirkd] non-finite KD loss; aborting")
        det = float(det_sum.detach()) / max(bs, 1)
        self._log_kd(det, kd_total.detach(), kd_items, warm, kd_scale)
        logged = {k: v.detach() for k, v in kd_items.items()}
        logged["kd_total"] = kd_total.detach()
        logged["kd_w"] = torch.tensor(warm, device=total.device, dtype=total.dtype)
        return total, {**items, **logged}

    def _compute_kd(self, batch, preds):
        feats = [self._s_feats[i] for i in self._student_anchors]
        with torch.autocast(device_type=self.device.type, enabled=False):
            t = self.teacher(self._teacher_img.float())
            t_feats = [f.float() for f in t["feats"]]
            t_head = {k: v.float() for k, v in t["head"].items() if torch.is_tensor(v)}
            if self.placebo and t_head["boxes"].shape[0] > 1:
                t_feats = [f.roll(1, 0) for f in t_feats]
                t_head = {k: v.roll(1, 0) for k, v in t_head.items()}

            rho = None
            if self.probe is not None:
                ref = self.ref_teacher(self._student_img.float())
                folds = batch["fold"]
                mu, rho = self.probe.predict_all(ref["feats"], folds,
                                                 mode=self.rho_mode)
                t_feats = mu

            fg = fg_masks(batch, feats)
            s_head = self._student_head(preds)
            if self.decomposed:
                terms = self.kd_module(feats, t["ir"], t["delta"], fg)
                total = (self.lambda_pres * terms["kd_pres"]
                         + self.lambda_comp * terms["kd_comp"])
                items = {k: v.detach() for k, v in terms.items()}
            else:
                feat_scale = 1.0
                if self.feat_decay:
                    feat_scale = max(0.0, 1.0 - float(self.epoch) / max(1, self.epochs))
                prev = self.kd_module.lambda_feat
                if feat_scale != 1.0:
                    self.kd_module.lambda_feat = prev * feat_scale
                try:
                    total, items = self.kd_module(
                        feats, t_feats, s_head, t_head, fg, rho=rho)
                finally:
                    self.kd_module.lambda_feat = prev
        return total, items

    # -- logging ----------------------------------------------------------
    def _kd_path(self) -> Path:
        return Path(self.save_dir) / "kd_log.csv"

    def _log_kd(self, det, kd_total, items, warm, kd_scale):
        self._kd_iter += 1
        self._last_kd_over_det.append(float(kd_total) / max(det, 1e-9))
        every = int(os.environ.get("DIRKD_KD_LOG_EVERY", self.kd_log_every))
        if every <= 0 or self._kd_iter % every != 0:
            return
        path = self._kd_path()
        row = {"epoch": int(self.epoch), "iter": int(self._kd_iter), "det": det,
               "kd_total": float(kd_total), "kd_scale": kd_scale,
               "warm": warm,
               "kd_over_det": float(kd_total) / max(det, 1e-9)}
        for k, v in items.items():
            row[k] = float(v)
        self._kd_log.append(row)
        write_header = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                w.writeheader()
            w.writerow(row)

    # -- callbacks --------------------------------------------------------
    def _cb_train_start(self, trainer=None):
        if self._epoch_sampler is not None:
            self._epoch_sampler.set_epoch(self.start_epoch)
            try:
                self.train_loader.generator.manual_seed(
                    tc.seed_for(self.run_seed, "loader", self.start_epoch))
            except Exception:
                pass
            self.train_loader.reset()
            LOGGER.info(f"[dirkd] sampler starts at epoch {self.start_epoch}")

    def _cb_epoch_start(self, trainer=None):
        if self._epoch_sampler is None:
            return
        if self.args.close_mosaic and self.epoch == self.epochs - self.args.close_mosaic:
            # _do_train resets the loader right after this callback
            self._epoch_sampler.set_epoch(self.epoch)

    def _cb_model_save(self, trainer=None):
        if self.kd_module is None:
            return
        path = Path(self.save_dir) / "kd_state.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"epoch": int(self.epoch), "state": self.kd_module.state_dict()},
                   tmp)
        os.replace(tmp, path)

    def _cb_fit_epoch_end(self, trainer=None):
        if int(self.epoch) % 5 == 0 or self.epoch == self.epochs - 1:
            self._flag_kd_ratio()
        stop = Path(os.environ.get("CHAIN_DIR", "")) / f"STOP_{os.environ.get('SLURM_JOB_ID', '')}"
        end = float(os.environ.get("JOB_END_EPOCH", "0") or 0)
        last_t = float(getattr(self, "epoch_time", 0) or 0)
        if stop.exists():
            LOGGER.warning(f"[dirkd] STOP flag {stop}: exiting 3 for the next link")
            self._flush()
            os._exit(3)
        if end and time.time() > end - (1.5 * last_t + 300.0):
            LOGGER.warning("[dirkd] time guard: exiting 3 for the next link")
            self._flush()
            os._exit(3)

    def _flush(self):
        for h in self._s_hooks:
            try:
                h.remove()
            except Exception:
                pass

    def _flag_kd_ratio(self):
        if not self._last_kd_over_det:
            return
        med = float(np.median(self._last_kd_over_det))
        if not (0.05 <= med <= 2.0):
            LOGGER.warning(
                f"[dirkd] median kd_over_det={med:.3f} is outside [0.05, 2]; "
                "flag this in STATUS.md before continuing")

    # -- guards -----------------------------------------------------------
    def optimizer_step(self):
        from gfyolo.gf_trainer import sanitize_bn_buffers

        sanitize_bn_buffers(self.model, self._bn_warned)
        loss = getattr(self, "loss", None)
        if loss is not None and not bool(torch.isfinite(torch.as_tensor(loss)).all()):
            self._nonfinite += 1
            if self._nonfinite >= 20:
                raise SystemExit("non-finite loss for 20 consecutive steps")
        else:
            self._nonfinite = 0
        super().optimizer_step()

    def validate(self):
        from gfyolo.gf_trainer import sanitize_bn_buffers

        if self.ema is not None:
            sanitize_bn_buffers(self.ema.ema, self._bn_warned)
        return super().validate()
