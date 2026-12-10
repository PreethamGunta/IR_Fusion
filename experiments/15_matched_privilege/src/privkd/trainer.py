"""privkd.trainer — PrivKDTrainer: E00 KD + corruption-matched fused soft-label KD."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from dirkd import tcorrupt_shim as tc
from dirkd.losses import fg_masks
from dirkd.trainer import DegradedKDTrainer

from . import NC
from .losses import FusedKD
from .teachers import SoftLabelTeacher


class PrivKDTrainer(DegradedKDTrainer):
    """``DegradedKDTrainer`` with named views and a second (fused) teacher."""

    view_names: tuple = ("deg", "clean")
    e00_input: str | None = "clean"
    fused_ckpt: str | None = None
    teacher_ir_input: str | None = None      # "matched" | "clean"
    lambda_fscore: float = 0.5
    lambda_fbox: float = 0.5
    fpl_coherent: bool = True
    proxy_kind: str | None = None
    lambda_proxy: float = 1.0
    probe_path: str | None = None

    # -- datasets ---------------------------------------------------------
    def build_dataset(self, img_path, mode="train", batch=None):
        from ultralytics.data.utils import check_det_dataset

        if self.data is None:
            self.data = check_det_dataset(str(self.args.data))
        stride = int(max(self.model.stride).item())
        bs = batch or self.args.batch
        cfg = copy.copy(self.args)
        cfg.rect = False
        if mode != "train":
            from dirkd.views import build_val_view
            return build_val_view(cfg, img_path, bs, self.data, stride=stride,
                                  val_protocol=self.val_protocol)
        rgb_data, rgb_path = None, None
        if "rgb" in self.view_names:
            rgb_data = self._rgb()
            rgb_path = rgb_data["train"]
        from .views import build_named_views
        ds = build_named_views(
            cfg, img_path, bs, self.data, list(self.view_names),
            rgb_data=rgb_data, rgb_img_path=rgb_path, stride=stride,
            seed=self.run_seed, families=self.train_families or tc.SEEN,
            p_clean=self.p_clean, max_chain=1, fraction=self.args.fraction)
        self._named_slices = ds.slices
        return ds

    def preprocess_batch(self, batch):
        from ultralytics.models.yolo.detect.train import DetectionTrainer
        batch = DetectionTrainer.preprocess_batch(self, batch)
        img = batch["img"]
        sl = getattr(self, "_named_slices", None)
        if sl is None:
            return super().preprocess_batch(batch)
        self._student_img = img[:, sl["deg"]].contiguous()
        self._teacher_img = (img[:, sl[self.e00_input]].contiguous()
                             if self.e00_input else None)
        self._fused_img = None
        if self.fused_ckpt and self.teacher_ir_input:
            ir = (self._student_img if self.teacher_ir_input == "matched"
                  else img[:, sl["clean"]].contiguous())
            self._fused_img = torch.cat([ir, img[:, sl["rgb"]].contiguous()], dim=1)
        batch["img"] = self._student_img
        if "fold" in batch and not torch.is_tensor(batch["fold"]):
            batch["fold"] = torch.tensor(list(batch["fold"]), dtype=torch.long,
                                         device=self.device)
        elif "fold" in batch:
            batch["fold"] = batch["fold"].to(self.device)
        return batch

    # -- KD modules -------------------------------------------------------
    def build_optimizer(self, *args, **kwargs):
        opt = super().build_optimizer(*args, **kwargs)
        pb = getattr(self, "proxy_bank", None)
        if pb is not None:
            opt.add_param_group({"params": list(pb.parameters())})
        return opt

    def _ensure_kd_modules(self, model) -> None:
        super()._ensure_kd_modules(model)
        # YOLO26 student (reg_max=1) vs YOLO12 teacher (DFL reg_max=16): the stock
        # BoxKD crashes on shape mismatch (smoke15_gpu_b26, 10 Dec). Swap in BoxKDX.
        try:
            s_reg = int(model.model[-1].reg_max)
            t_reg = int(self.teacher.model.model[-1].reg_max) if self.teacher is not None else s_reg
            if self.kd_module is not None and s_reg != t_reg:
                from .losses import BoxKDX
                self.kd_module.box = BoxKDX(t_reg, s_reg)
        except Exception:
            pass
        if self.proxy_kind and getattr(self, "proxy_bank", None) is None:
            from .proxy import ProxyBank
            self.proxy_bank = ProxyBank(self._student_channels, self.proxy_kind).to(self.device)
        if self.fused_ckpt and getattr(self, "fused_teacher", None) is None:
            self.fused_teacher = SoftLabelTeacher(self.fused_ckpt, "fused").to(self.device)
            self.fused_teacher.eval()
            self.kd_fused = FusedKD(reg_max=int(model.model[-1].reg_max),
                                    lambda_score=self.lambda_fscore,
                                    lambda_box=self.lambda_fbox).to(self.device)

    def _compute_kd(self, batch, preds):
        total, items = super()._compute_kd(batch, preds)
        if getattr(self, "fused_teacher", None) is None or self._fused_img is None:
            return total, items
        feats = [self._s_feats[i] for i in self._student_anchors]
        with torch.autocast(device_type=self.device.type, enabled=False):
            t = self.fused_teacher(self._fused_img.float())
            t_feats = [f.float() for f in t["feats"]]
            t_head = {k: v.float() for k, v in t["head"].items() if torch.is_tensor(v)}
            fg = fg_masks(batch, feats)
            s_head = self._student_head(preds)
            ftot, fitems = self.kd_fused(s_head, t_head, feats, t_feats, fg)
        total = total + ftot
        items = {**items, **fitems}
        pb = getattr(self, "proxy_bank", None)
        if pb is not None:
            deltas = []
            for m in self.fused_teacher.t.model.modules():
                if m.__class__.__name__ == "FuseGATLocal":
                    d = getattr(m, "last_delta", None)
                    if d is not None:
                        deltas.append(d.detach().float())
            if len(deltas) == len(pb.levels):
                rho = None
                try:
                    import torch as _t
                    from pathlib import Path as _P
                    if self.probe_path and _P(self.probe_path).exists():
                        _bank = _t.load(str(self.probe_path), map_location="cpu", weights_only=False).get("bank", {})
                        rho = []
                        for lv in pb.levels:
                            e = _bank.get(f"P{lv + 3}", {})
                            if "rho_W" in e:
                                xv = feats[lv].float().mean(dim=(0, 2, 3)).detach().cpu().numpy()
                                lv_pred = float(xv @ e["rho_W"] + e["rho_b"])
                                r = float(np.clip(np.exp(-(lv_pred - e.get("rho_median_logvar", lv_pred))), 0.0, 1.0))
                                rho.append(_t.full_like(fg[lv].float(), r))
                            else:
                                rho.append(None)
                        if all(r is not None for r in rho):
                            pass
                        else:
                            rho = None
                except Exception:
                    rho = None
                ploss = pb.loss(feats, deltas, fg, rho=rho) * float(self.lambda_proxy)
                total = total + ploss
                items["kd_proxy"] = ploss.detach()
        return total, items
