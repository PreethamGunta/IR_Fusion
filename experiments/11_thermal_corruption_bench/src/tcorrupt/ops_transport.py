"""Transport: JPEG (T1) and intra-only H.264 (T2), both in memory."""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np


def T1_jpeg(gray: np.ndarray, quality: int,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """JPEG round-trip in memory (nothing is written to disk)."""
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", u8,
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed for T1_jpeg")
    dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if dec is None:
        raise RuntimeError("cv2.imdecode failed for T1_jpeg")
    return dec.astype(np.float32)


def _encode_decode_h264(u8: np.ndarray, crf: int, preset: str) -> np.ndarray:
    import av

    h, w = u8.shape
    try:
        enc = av.CodecContext.create("libx264", "w")
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyAV has no libx264 encoder") from exc
    enc.width = w
    enc.height = h
    enc.pix_fmt = "gray"
    enc.time_base = Fraction(1, 25)
    enc.options = {
        "crf": str(int(crf)),
        "preset": str(preset),
        "tune": "zerolatency",
        "g": "1",
        "keyint_min": "1",
        "bf": "0",
        "sc_threshold": "0",
    }
    try:
        enc.thread_count = 1
    except Exception:
        pass
    frame = av.VideoFrame.from_ndarray(u8, format="gray")
    frame.pts = 0
    try:
        enc.open()
        packets = list(enc.encode(frame)) + list(enc.encode(None))
    except Exception:
        # Some builds do not expose gray; retry with yuv420p.
        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height = w, h
        enc.pix_fmt = "yuv420p"
        enc.time_base = Fraction(1, 25)
        enc.options = {"crf": str(int(crf)), "preset": str(preset),
                       "tune": "zerolatency", "g": "1", "keyint_min": "1",
                       "bf": "0", "sc_threshold": "0"}
        try:
            enc.thread_count = 1
        except Exception:
            pass
        enc.open()
        frame = av.VideoFrame.from_ndarray(u8, format="gray")
        frame = frame.reformat(format="yuv420p")
        frame.pts = 0
        packets = list(enc.encode(frame)) + list(enc.encode(None))

    dec = av.CodecContext.create("h264", "r")
    dec.open()
    out = []
    for pkt in packets:
        for fr in dec.decode(pkt):
            out.append(fr.to_ndarray(format="gray"))
    if not out:
        raise RuntimeError("H.264 decode produced no frames")
    return out[0].astype(np.float32)


def T2_h264(gray: np.ndarray, crf: int, preset: str = "medium",
            rng: np.random.Generator | None = None) -> np.ndarray:
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    return _encode_decode_h264(u8, int(crf), str(preset))
