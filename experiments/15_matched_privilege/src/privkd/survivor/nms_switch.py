"""Head switch for YOLO26 (Ultralytics 8.4.138): the `end2end` attribute.

Verified 2026-12-09 on the installed version: the `nms` predict kwarg does NOT
select the head (default == nms=True == nms=False), but setting
``Detect.end2end`` before the first predict does.  One-to-one (NMS-free) =
``end2end=True``; one-to-many + NMS = ``end2end=False``.
"""
from __future__ import annotations

import contextlib


def set_head(yolo_model, head: str) -> None:
    """Set the Detect head mode on a loaded ultralytics YOLO object."""
    det = yolo_model.model.model[-1]
    det.end2end = head == "o2o"


@contextlib.contextmanager
def patched_predict(head: str, counter: list | None = None):
    """Patch Model.predict so every call sets the head mode first."""
    from ultralytics.engine.model import Model

    orig = Model.predict

    def wrapper(self, *args, **kwargs):
        set_head(self, head)
        if counter is not None:
            counter.append(head)
        return orig(self, *args, **kwargs)

    Model.predict = wrapper
    try:
        yield counter
    finally:
        Model.predict = orig


def verify_switch(ckpt: str, imgs: list, device: str = "cpu") -> dict:
    """Fresh YOLO per mode; default must equal o2o and differ from nms."""
    from ultralytics import YOLO

    def run(mode):
        m = YOLO(ckpt)
        if mode:
            set_head(m, mode)
        r = m.predict(imgs, imgsz=640, conf=0.25, max_det=100, device=device,
                      verbose=False)
        return [None if x.boxes.data is None else
                x.boxes.data.detach().cpu().numpy().round(4).tolist() for x in r]

    d, o, n = run(None), run("o2o"), run("nms")
    return {"default_eq_o2o": d == o, "default_eq_nms": d == n, "o2o_eq_nms": o == n}
