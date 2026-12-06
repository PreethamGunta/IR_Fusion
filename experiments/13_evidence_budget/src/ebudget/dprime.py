"""d-prime estimators on a ring background (DECISIONS §2, MASTER §1.2).

All arrays are float64.  The estimators are spectral ratios, so a per-frame
affine gain/offset (AGC) cancels exactly.  Signals are built with a feathered
object mask over a ring-median background; the noise PSD comes either from
four surrounding patches (``dprime_obs`` / ``dprime_ref``) or from a separable
AR(1) fit to the ring (``dprime_fast``).
"""
from __future__ import annotations

import numpy as np

try:  # cv2 is present on the cluster; keep import errors local
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

L_MIN = 32
L_MAX = 128
FEATHER_SIGMA = 1.0
DILATE_PX = 3
RING_FACTOR = 2.0
EPS_REL = 1e-3
LOG_CLIP = (-2.0, 2.5)


# --------------------------------------------------------------------------
# windows and masks
# --------------------------------------------------------------------------
def window_side(w: float, h: float) -> int:
    x = 2.0 * max(float(w), float(h), 1.0)
    p = 1 << int(np.ceil(np.log2(max(x, 1.0))))
    return int(min(L_MAX, max(L_MIN, p)))


def hann2d(L: int) -> np.ndarray:
    h = np.hanning(int(L))
    return np.outer(h, h)


def _start(c: float, L: int) -> int:
    """Top-left pixel of an L-window centred on continuous coordinate c."""
    return int(np.round(float(c) - int(L) / 2.0))


def _win_box(box, sx, sy, L):
    x1, y1, x2, y2 = (float(v) for v in box)
    return (x1 - sx, y1 - sy, x2 - sx, y2 - sy)


def extract_window(img, cx, cy, L) -> np.ndarray:
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        img = img[..., 0]
    L = int(L)
    sx, sy = _start(cx, L), _start(cy, L)
    h, w = img.shape
    pad = L + 4
    mode = "reflect" if pad < min(h, w) else "edge"
    p = np.pad(img, pad, mode=mode)
    return np.array(p[sy + pad:sy + pad + L, sx + pad:sx + pad + L],
                    dtype=np.float64, copy=True)


def object_mask(L: int, box_win, feather: float = FEATHER_SIGMA) -> np.ndarray:
    m = np.zeros((L, L), dtype=np.float64)
    x1, y1, x2, y2 = box_win
    ix1 = int(max(0, np.floor(x1)))
    iy1 = int(max(0, np.floor(y1)))
    ix2 = int(min(L, np.ceil(x2)))
    iy2 = int(min(L, np.ceil(y2)))
    if ix2 > ix1 and iy2 > iy1:
        m[iy1:iy2, ix1:ix2] = 1.0
    if feather and feather > 0 and cv2 is not None:
        m = cv2.GaussianBlur(m, (0, 0), float(feather))
    return m


def _dilate(mask_bool: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask_bool.astype(bool)
    if cv2 is not None:
        k = np.ones((2 * int(px) + 1, 2 * int(px) + 1), np.uint8)
        return cv2.dilate(mask_bool.astype(np.uint8), k).astype(bool)
    out = mask_bool.copy()
    for _ in range(int(px)):
        m = out.copy()
        out[1:] |= m[:-1]
        out[:-1] |= m[1:]
        out[:, 1:] |= m[:, :-1]
        out[:, :-1] |= m[:, 1:]
    return out


def _fill_box(L, x1, y1, x2, y2):
    m = np.zeros((L, L), dtype=bool)
    ix1 = int(max(0, np.floor(x1)))
    iy1 = int(max(0, np.floor(y1)))
    ix2 = int(min(L, np.ceil(x2)))
    iy2 = int(min(L, np.ceil(y2)))
    if ix2 > ix1 and iy2 > iy1:
        m[iy1:iy2, ix1:ix2] = True
    return m


def ring_mask(L: int, box_win, others_win, factor: float = RING_FACTOR,
              gap: int = DILATE_PX) -> np.ndarray:
    x1, y1, x2, y2 = box_win
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw = (x2 - x1) * float(factor) / 2.0
    hh = (y2 - y1) * float(factor) / 2.0
    outer = _fill_box(L, cx - hw, cy - hh, cx + hw, cy + hh)
    inner = _dilate(_fill_box(L, x1, y1, x2, y2), gap)
    ring = outer & ~inner
    for b in (others_win or []):
        ring &= ~_dilate(_fill_box(L, *b), gap)
    return ring


def ring_background(win: np.ndarray, ring: np.ndarray) -> tuple[float, float]:
    vals = win[ring]
    if vals.size == 0:
        vals = win.ravel()
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sig = 1.4826 * mad
    if not np.isfinite(sig) or sig <= 0:
        sig = float(np.std(vals)) or 1.0
    return med, sig


# --------------------------------------------------------------------------
# spectra
# --------------------------------------------------------------------------
def periodogram(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    F = np.fft.fft2(np.asarray(x, dtype=np.float64) * np.asarray(h, dtype=np.float64))
    P = (F.real ** 2 + F.imag ** 2) / float(np.sum(h * h))
    P[0, 0] = 0.0
    return P


def _overlap_frac(rect, boxes) -> float:
    x1, y1, x2, y2 = rect
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0:
        return 1.0
    inter = 0.0
    for b in boxes:
        ix1 = max(x1, b[0])
        iy1 = max(y1, b[1])
        ix2 = min(x2, b[2])
        iy2 = min(y2, b[3])
        if ix2 > ix1 and iy2 > iy1:
            inter += (ix2 - ix1) * (iy2 - iy1)
    return inter / area


def _remove_plane(p: np.ndarray) -> np.ndarray:
    L0, L1 = p.shape
    yy, xx = np.mgrid[0:L0, 0:L1].astype(np.float64)
    A = np.stack([np.ones(L0 * L1), xx.ravel(), yy.ravel()], axis=1)
    coef, *_ = np.linalg.lstsq(A, p.ravel(), rcond=None)
    return (p.ravel() - A @ coef).reshape(p.shape)


def _psd_from_patches(img, box, others, L):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    h2 = hann2d(L)
    all_boxes = [box] + list(others or [])
    psds = []
    for dx, dy in ((L, 0), (-L, 0), (0, L), (0, -L)):
        pcx, pcy = cx + dx, cy + dy
        sx, sy = _start(pcx, L), _start(pcy, L)
        rect = (sx, sy, sx + L, sy + L)
        h_img, w_img = np.asarray(img).shape[:2]
        if rect[0] < 0 or rect[1] < 0 or rect[2] > w_img or rect[3] > h_img:
            continue
        if _overlap_frac(rect, all_boxes) > 0.10:
            continue
        pc = extract_window(img, pcx, pcy, L)
        pc = _remove_plane(pc)
        psds.append(periodogram(pc, h2))
    if not psds:
        # white fallback from the ring sigma of the object's own window
        win = extract_window(img, cx, cy, L)
        sx, sy = _start(cx, L), _start(cy, L)
        bw = _win_box(box, sx, sy, L)
        ow = [_win_box(b, sx, sy, L) for b in (others or [])]
        ring = ring_mask(L, bw, ow)
        _, sig = ring_background(win, ring)
        N = np.full((L, L), float(sig) ** 2)
        N[0, 0] = 0.0
        return N, 0
    N = np.mean(np.stack(psds, axis=0), axis=0)
    pos = N[N > 0]
    floor = EPS_REL * (float(np.median(pos)) if pos.size else 1.0)
    N = np.maximum(N, max(floor, 1e-12))
    N[0, 0] = 0.0
    return N, len(psds)


def noise_psd_patches(img, box, others, L) -> tuple[np.ndarray, int]:
    return _psd_from_patches(img, box, others, L)


def _lag1(r: np.ndarray, mask: np.ndarray, axis: int) -> float:
    a = r
    b = r
    if axis == 1:
        m0, m1 = mask[:, :-1], mask[:, 1:]
        a0, b0 = a[:, :-1], b[:, 1:]
    else:
        m0, m1 = mask[:-1, :], mask[1:, :]
        a0, b0 = a[:-1, :], b[1:, :]
    ok = m0 & m1
    if ok.sum() < 4:
        return 0.0
    x, y = a0[ok], b0[ok]
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / den) if den > 0 else 0.0


def noise_psd_ar1(ring_values_2d, ring_mask, L) -> np.ndarray:
    win = np.asarray(ring_values_2d, dtype=np.float64)
    mask = np.asarray(ring_mask, dtype=bool)
    med = float(np.median(win[mask])) if mask.any() else float(np.median(win))
    r = win - med
    rx = float(np.clip(_lag1(r, mask, 1), -0.98, 0.98))
    ry = float(np.clip(_lag1(r, mask, 0), -0.98, 0.98))
    s2 = float(np.mean(r[mask] ** 2)) if mask.any() else float(np.var(r))
    s2 = max(s2, 1e-12)
    fx = np.fft.fftfreq(int(L))
    fy = np.fft.fftfreq(int(L))
    lx = (1 - rx ** 2) / (1 - 2 * rx * np.cos(2 * np.pi * fx) + rx ** 2)
    ly = (1 - ry ** 2) / (1 - 2 * ry * np.cos(2 * np.pi * fy) + ry ** 2)
    N = s2 * np.outer(ly, lx)
    N[0, 0] = 0.0
    return N


def dprime_from_spectra(S2: np.ndarray, N: np.ndarray) -> tuple[float, float]:
    S2 = np.asarray(S2, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    mask = np.ones(S2.shape, dtype=bool)
    mask[0, 0] = False
    s = np.maximum(S2[mask], 0.0)
    n = np.maximum(N[mask], 1e-12)
    d_pw = float(np.sqrt(np.sum(s / n)))
    den = float(np.sum(s * n))
    d_npw = float(np.sqrt((float(np.sum(s)) ** 2) / den)) if den > 0 else 0.0
    return d_pw, d_npw


# --------------------------------------------------------------------------
# signal / masks
# --------------------------------------------------------------------------
def _geometry(img, box, others):
    x1, y1, x2, y2 = (float(v) for v in box)
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    L = window_side(w, h)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    sx, sy = _start(cx, L), _start(cy, L)
    win = extract_window(img, cx, cy, L)
    bw = _win_box(box, sx, sy, L)
    ow = [_win_box(b, sx, sy, L) for b in (others or [])]
    return dict(L=L, cx=cx, cy=cy, sx=sx, sy=sy, win=win, bw=bw, ow=ow,
                w=w, h=h, box=box)


def _signal(img, box, others):
    g = _geometry(img, box, others)
    L = g["L"]
    m = object_mask(L, g["bw"], FEATHER_SIGMA)
    ring = ring_mask(L, g["bw"], g["ow"])
    b, sigma = ring_background(g["win"], ring)
    s = (g["win"] - b) * m
    raw = float(np.sum(s * s))
    E_s = raw - float(np.sum(m * m)) * float(sigma) ** 2
    E_s = max(E_s, 1e-6 * raw)
    S2 = periodogram(s, hann2d(L))
    tot = float(np.sum(S2))
    if tot > 0:
        S2 = S2 * (E_s / tot)
    # interior mean
    x1, y1, x2, y2 = g["bw"]
    hard = _fill_box(L, x1, y1, x2, y2)
    if hard.any():
        mu_in = float(np.mean(g["win"][hard]))
    else:
        mu_in = float(np.mean(g["win"][m > 0.5])) if (m > 0.5).any() else b
    return dict(g=g, S2=S2, b=b, sigma=sigma, m=m, ring=ring, mu_in=mu_in,
                E_s=E_s, s=s)


def _bands(N: np.ndarray):
    L = N.shape[0]
    fx = np.fft.fftfreq(L)
    fy = np.fft.fftfreq(L)
    fxg, fyg = np.meshgrid(fx, fy)
    rad = np.sqrt(fxg ** 2 + fyg ** 2)
    edges = [0.0, 0.1, 0.2, 0.3, 0.5, 10.0]
    out = []
    for i in range(4):
        m = (rad >= edges[i]) & (rad < edges[i + 1])
        if i == 0:
            m &= ~((fxg == 0) & (fyg == 0))
        out.append(float(np.log10(max(np.mean(N[m]), 1e-12))) if m.any() else -12.0)
    return out


def dprime_obs(img, box, others) -> dict:
    sig = _signal(img, box, others)
    g = sig["g"]
    L = g["L"]
    N, npat = noise_psd_patches(img, box, others, L)
    d_pw, d_npw = dprime_from_spectra(sig["S2"], N)
    z = (sig["mu_in"] - sig["b"]) / (sig["sigma"] + 1.0)
    bands = _bands(N)
    return {
        "d_pw": d_pw, "d_npw": d_npw,
        "log10_pw": float(np.clip(np.log10(max(d_pw, 1e-12)), *LOG_CLIP)),
        "log10_npw": float(np.clip(np.log10(max(d_npw, 1e-12)), *LOG_CLIP)),
        "signed_contrast": float(sig["mu_in"] - sig["b"]),
        "mu_in": float(sig["mu_in"]), "mu_ring": float(sig["b"]),
        "sigma_ring": float(sig["sigma"]), "z_obs": float(z),
        "size": float(np.sqrt(g["w"] * g["h"])), "L": int(L),
        "n_patches": int(npat),
        "band0": bands[0], "band1": bands[1], "band2": bands[2], "band3": bands[3],
    }


def dprime_fast(img, box, others) -> tuple[float, float]:
    sig = _signal(img, box, others)
    g = sig["g"]
    L = g["L"]
    N = noise_psd_ar1(g["win"], sig["ring"], L)
    _, d_npw = dprime_from_spectra(sig["S2"], N)
    return float(d_npw), float(sig["mu_in"] - sig["b"])


# --------------------------------------------------------------------------
# reference estimator (common random numbers)
# --------------------------------------------------------------------------
def _bg_image(img_clean, box, others):
    if cv2 is None:
        raise RuntimeError("cv2 required for dprime_ref")
    mask = np.zeros(np.asarray(img_clean).shape[:2], np.uint8)
    for b in [box] + list(others or []):
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 255
    k = np.ones((2 * DILATE_PX + 1, 2 * DILATE_PX + 1), np.uint8)
    mask = cv2.dilate(mask, k)
    return cv2.inpaint(np.asarray(img_clean, dtype=np.uint8), mask, 3,
                       cv2.INPAINT_TELEA)


def dprime_ref(img_clean, family, sev, cond_seed, box, others, R=4) -> dict:
    import tcorrupt as tc

    img = np.asarray(img_clean, dtype=np.uint8)
    bg = _bg_image(img, box, others)
    g = _geometry(img, box, others)
    L = g["L"]
    m = object_mask(L, g["bw"], FEATHER_SIGMA)
    h2 = hann2d(L)
    identity = str(family) == "identity"

    present, bgcorr = [], []
    for r in range(int(R)):
        if identity:
            p = img.astype(np.float64)
            q = bg.astype(np.float64)
        else:
            seed = int(cond_seed) + r
            p = tc.corrupt(img, family, int(sev), seed).astype(np.float64)
            q = tc.corrupt(bg, family, int(sev), seed).astype(np.float64)
        present.append(p)
        bgcorr.append(q)
    P = np.mean(np.stack(present, 0), axis=0)
    Q = np.mean(np.stack(bgcorr, 0), axis=0)
    # window both
    cx, cy = g["cx"], g["cy"]
    winP = extract_window(P, cx, cy, L)
    winQ = extract_window(Q, cx, cy, L)
    s = (winP - winQ) * m
    S2 = periodogram(s, h2)

    # temporal (a) term
    if identity:
        Na = np.zeros((L, L))
    else:
        acc = np.zeros((L, L))
        Qs = np.stack(bgcorr, 0)
        meanQ = Qs.mean(0)
        for r in range(int(R)):
            resid = extract_window(Qs[r] - meanQ, cx, cy, L)
            acc += periodogram(resid, h2)
        Na = acc / max(1, int(R))
    # spatial (b) term
    Nb = np.zeros((L, L))
    for r in range(int(R)):
        n, _ = noise_psd_patches(bgcorr[r], box, others, L)
        Nb += n
    Nb /= max(1, int(R))
    N = 0.5 * Na + 0.5 * Nb
    N[0, 0] = 0.0
    d_pw, d_npw = dprime_from_spectra(S2, N)
    return {
        "d_pw": d_pw, "d_npw": d_npw,
        "log10_pw": float(np.clip(np.log10(max(d_pw, 1e-12)), *LOG_CLIP)),
        "log10_npw": float(np.clip(np.log10(max(d_npw, 1e-12)), *LOG_CLIP)),
    }


# --------------------------------------------------------------------------
# prediction under an added observer-noise field (X06)
# --------------------------------------------------------------------------
def predict_under_noise(img_clean, box, others, family, sigma) -> tuple[float, float]:
    from . import observer_noise

    sig = _signal(img_clean, box, others)
    L = sig["g"]["L"]
    Nclut, _ = noise_psd_patches(img_clean, box, others, L)
    N = Nclut + observer_noise.noise_psd(family, L, float(sigma))
    N[0, 0] = 0.0
    return dprime_from_spectra(sig["S2"], N)
