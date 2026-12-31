"""
Vision & Orb Detection module for 造梦无双 烟花大合成 (Suika-style firework game).
Self-calibrates play box, danger line, Next orb box, and 1-10 Legend color signatures
directly from the live game screen, then detects all settled orbs + current/next orb.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    """Unicode/Chinese-path-safe cv2.imwrite for Windows."""
    try:
        ext = os.path.splitext(path)[1] or ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        buf.tofile(path)
        return True
    except Exception:
        return False


def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Unicode/Chinese-path-safe cv2.imread for Windows."""
    try:
        if not path or not os.path.exists(path):
            return None
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None

try:
    from numba import njit as _njit
    HAS_NUMBA_VISION = True
except Exception:
    _njit = None
    HAS_NUMBA_VISION = False

_FFT_KERNEL_CACHE: Dict[Tuple[int, int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]] = {}
_ANGLES36 = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float64)
_COS36 = np.cos(_ANGLES36)
_SIN36 = np.sin(_ANGLES36)
_HUE_ANG = np.arange(256, dtype=np.float64) * (2.0 * math.pi / 180.0)
_HUE_SIN = np.sin(_HUE_ANG)
_HUE_COS = np.cos(_HUE_ANG)

if HAS_NUMBA_VISION:
    @_njit(cache=True, nogil=True)
    def _extract_sig_nb(
        img_hsv: np.ndarray,
        img_lab: np.ndarray,
        cx: float,
        cy: float,
        r: float,
        hue_sin: np.ndarray,
        hue_cos: np.ndarray,
    ):
        H = img_hsv.shape[0]
        W = img_hsv.shape[1]
        x0 = int(cx - r - 2.0)
        if x0 < 0:
            x0 = 0
        y0 = int(cy - r - 2.0)
        if y0 < 0:
            y0 = 0
        x1 = int(cx + r + 3.0)
        if x1 > W:
            x1 = W
        y1 = int(cy + r + 3.0)
        if y1 > H:
            y1 = H

        r_in_sq = (0.18 * r) * (0.18 * r)
        r_out_sq = (0.86 * r) * (0.86 * r)
        rim_in_sq = (0.68 * r) * (0.68 * r)
        rim_out_sq = (0.90 * r) * (0.90 * r)

        body_cnt = 0
        rim_cnt = 0
        for y in range(y0, y1):
            dy = float(y) - cy
            dy2 = dy * dy
            for x in range(x0, x1):
                dx = float(x) - cx
                d2 = dx * dx + dy2
                if r_in_sq <= d2 <= r_out_sq:
                    body_cnt += 1
                if rim_in_sq <= d2 <= rim_out_sq:
                    rim_cnt += 1

        use_body_fallback = body_cnt < 15
        fb_r = 0.85 * r
        if fb_r < 2.0:
            fb_r = 2.0
        fb_sq = fb_r * fb_r
        use_rim_fallback = rim_cnt < 10

        hue_hist = np.zeros(30, dtype=np.float32)
        low_hist = np.zeros(4, dtype=np.float32)
        bl0 = 0.0
        bl1 = 0.0
        bl2 = 0.0
        rl0 = 0.0
        rl1 = 0.0
        rl2 = 0.0
        s_sum = 0.0
        v_sum = 0.0
        w_sum = 0.0
        sin_sum = 0.0
        cos_sum = 0.0
        b_n = 0
        r_n = 0

        for y in range(y0, y1):
            dy = float(y) - cy
            dy2 = dy * dy
            for x in range(x0, x1):
                dx = float(x) - cx
                d2 = dx * dx + dy2
                in_body = (d2 <= fb_sq) if use_body_fallback else (r_in_sq <= d2 <= r_out_sq)
                if in_body:
                    h = int(img_hsv[y, x, 0])
                    s = float(img_hsv[y, x, 1])
                    v = float(img_hsv[y, x, 2])
                    bl0 += float(img_lab[y, x, 0])
                    bl1 += float(img_lab[y, x, 1])
                    bl2 += float(img_lab[y, x, 2])
                    s_sum += s
                    v_sum += v
                    b_n += 1
                    if v >= 45.0:
                        if s >= 50.0:
                            hb = (h * 30) // 180
                            if hb < 0:
                                hb = 0
                            elif hb > 29:
                                hb = 29
                            hue_hist[hb] += 1.0
                        else:
                            lb = int((v - 45.0) * 4.0 / 211.0)
                            if lb < 0:
                                lb = 0
                            elif lb > 3:
                                lb = 3
                            low_hist[lb] += 1.0
                    w = s - 20.0
                    if w > 0.0:
                        w_sum += w
                        sin_sum += hue_sin[h] * w
                        cos_sum += hue_cos[h] * w
                in_rim = in_body if use_rim_fallback else (rim_in_sq <= d2 <= rim_out_sq)
                if in_rim:
                    rl0 += float(img_lab[y, x, 0])
                    rl1 += float(img_lab[y, x, 1])
                    rl2 += float(img_lab[y, x, 2])
                    r_n += 1

        hist = np.zeros(34, dtype=np.float32)
        for k in range(30):
            km = 29 if k == 0 else k - 1
            kp = 0 if k == 29 else k + 1
            hist[k] = 0.2 * hue_hist[kp] + 0.6 * hue_hist[k] + 0.2 * hue_hist[km]
        for k in range(4):
            hist[30 + k] = low_hist[k] * 1.35

        norm_sq = 0.0
        for k in range(34):
            norm_sq += float(hist[k]) * float(hist[k])
        norm = math.sqrt(norm_sq)
        if norm > 1e-6:
            inv_n = np.float32(1.0 / norm)
            for k in range(34):
                hist[k] *= inv_n

        if w_sum > 1e-3:
            sin_m = sin_sum / w_sum
            cos_m = cos_sum / w_sum
            r_len = math.hypot(sin_m, cos_m)
            if r_len < 1e-6:
                r_len = 1e-6
            elif r_len > 0.999999:
                r_len = 0.999999
            ang_m = math.atan2(sin_m, cos_m)
            two_pi = 2.0 * math.pi
            if ang_m < 0.0:
                ang_m += two_pi
            hue_mean = ang_m * 180.0 / two_pi
            hue_disp = math.sqrt(-2.0 * math.log(r_len))
        else:
            hue_mean = 0.0
            hue_disp = 2.0

        inv_b = 1.0 / float(b_n) if b_n > 0 else 0.0
        inv_r = 1.0 / float(r_n) if r_n > 0 else 0.0
        lab_mean = np.empty(3, dtype=np.float32)
        lab_mean[0] = bl0 * inv_b
        lab_mean[1] = bl1 * inv_b
        lab_mean[2] = bl2 * inv_b
        rim_lab = np.empty(3, dtype=np.float32)
        rim_lab[0] = rl0 * inv_r
        rim_lab[1] = rl1 * inv_r
        rim_lab[2] = rl2 * inv_r
        return hist, lab_mean, rim_lab, s_sum * inv_b, v_sum * inv_b, hue_mean, hue_disp

    @_njit(cache=True, nogil=True)
    def _fg_diff_ref_nb(box_bgr: np.ndarray, ref_bgr: np.ndarray, thresh_sq: float) -> np.ndarray:
        bh, bw = box_bgr.shape[0], box_bgr.shape[1]
        out = np.zeros((bh, bw), dtype=np.uint8)
        for y in range(bh):
            for x in range(bw):
                db = float(box_bgr[y, x, 0]) - float(ref_bgr[y, x, 0])
                dg = float(box_bgr[y, x, 1]) - float(ref_bgr[y, x, 1])
                dr = float(box_bgr[y, x, 2]) - float(ref_bgr[y, x, 2])
                if db * db + dg * dg + dr * dr > thresh_sq:
                    out[y, x] = 255
        return out

    @_njit(cache=True, nogil=True)
    def _fg_diff_bg_nb(box_bgr: np.ndarray, b0: float, g0: float, r0: float, thresh_sq: float) -> np.ndarray:
        bh, bw = box_bgr.shape[0], box_bgr.shape[1]
        out = np.zeros((bh, bw), dtype=np.uint8)
        for y in range(bh):
            for x in range(bw):
                db = float(box_bgr[y, x, 0]) - b0
                dg = float(box_bgr[y, x, 1]) - g0
                dr = float(box_bgr[y, x, 2]) - r0
                if db * db + dg * dg + dr * dr > thresh_sq:
                    out[y, x] = 255
        return out

    @_njit(cache=True, nogil=True)
    def _eval_circle_nb(
        box_lab: np.ndarray,
        fg_full: np.ndarray,
        tx: float,
        ty: float,
        tr: float,
        cos_a: np.ndarray,
        sin_a: np.ndarray,
    ) -> Tuple[float, float, float]:
        bh = box_lab.shape[0]
        bw = box_lab.shape[1]
        if tx - tr < -10.0 or tx + tr > bw + 10.0 or ty + tr > bh + 10.0 or ty - tr < -10.0:
            return -1e6, 0.0, 0.0

        n_ang = cos_a.shape[0]
        good_cnt = 0
        sum_c = 0.0
        for k in range(n_ang):
            ca = cos_a[k]
            sa = sin_a[k]
            ix = int(round(tx + 0.92 * tr * ca))
            iy = int(round(ty + 0.92 * tr * sa))
            if ix < 0:
                ix = 0
            elif ix >= bw:
                ix = bw - 1
            if iy < 0:
                iy = 0
            elif iy >= bh:
                iy = bh - 1

            in_ok = fg_full[iy, ix] > 0
            if not in_ok:
                eff = -40.0
            else:
                ox_f = tx + 1.05 * tr * ca
                oy_f = ty + 1.05 * tr * sa
                if ox_f < 0.0 or ox_f >= bw or oy_f < 0.0 or oy_f >= bh:
                    eff = 65.0
                else:
                    ox = int(round(ox_f))
                    oy = int(round(oy_f))
                    if ox < 0:
                        ox = 0
                    elif ox >= bw:
                        ox = bw - 1
                    if oy < 0:
                        oy = 0
                    elif oy >= bh:
                        oy = bh - 1
                    dl = float(box_lab[iy, ix, 0]) - float(box_lab[oy, ox, 0])
                    da = float(box_lab[iy, ix, 1]) - float(box_lab[oy, ox, 1])
                    db = float(box_lab[iy, ix, 2]) - float(box_lab[oy, ox, 2])
                    ld = math.sqrt(dl * dl + da * da + db * db)
                    if fg_full[oy, ox] == 0:
                        eff = ld if ld > 55.0 else 55.0
                    else:
                        eff = ld
                if eff > 22.0:
                    good_cnt += 1

            if eff < -40.0:
                eff = -40.0
            elif eff > 90.0:
                eff = 90.0
            sum_c += eff

        out_diff_frac = good_cnt / float(n_ang)
        mean_c = sum_c / float(n_ang)
        obj = mean_c * (0.4 + 0.6 * out_diff_frac)
        return obj, mean_c, out_diff_frac

    @_njit(cache=True, nogil=True)
    def _verify_and_refine_box_orb_nb(
        box_lab: np.ndarray,
        fg_full: np.ndarray,
        cx: float,
        cy: float,
        r: float,
        cos_a: np.ndarray,
        sin_a: np.ndarray,
    ) -> Tuple[float, float, float, float, float]:
        best_obj, best_c, best_frac = _eval_circle_nb(box_lab, fg_full, cx, cy, r, cos_a, sin_a)
        best_x = cx
        best_y = cy
        best_r = r

        steps = (6.0, 3.0, 1.2)
        for s_idx in range(3):
            step = steps[s_idx]
            improved = True
            iters = 0
            while improved and iters < 4:
                improved = False
                iters += 1
                for dir_idx in range(6):
                    dx = 0.0
                    dy = 0.0
                    dr = 0.0
                    if dir_idx == 0:
                        dx = step
                    elif dir_idx == 1:
                        dx = -step
                    elif dir_idx == 2:
                        dy = step
                    elif dir_idx == 3:
                        dy = -step
                    elif dir_idx == 4:
                        dr = step
                    else:
                        dr = -step
                    nr = best_r + dr
                    if nr < 18.0:
                        nr = 18.0
                    obj, mc, frac = _eval_circle_nb(box_lab, fg_full, best_x + dx, best_y + dy, nr, cos_a, sin_a)
                    if obj > best_obj + 0.3:
                        best_obj = obj
                        best_c = mc
                        best_frac = frac
                        best_x = best_x + dx
                        best_y = best_y + dy
                        best_r = nr
                        improved = True

        return best_x, best_y, best_r, best_c, best_frac


def warmup_vision_jit() -> bool:
    """Pre-load cached Numba JIT vision kernels so first live move has zero compile lag."""
    if not HAS_NUMBA_VISION:
        return False
    dummy_bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    dummy_fg = _fg_diff_ref_nb(dummy_bgr, dummy_bgr, 784.0)
    # Also warm up non-contiguous strided slice signatures used by box_bgr & danger strip!
    _fg_diff_ref_nb(dummy_bgr[4:20, 4:30], dummy_bgr[4:20, 4:30], 1156.0)
    _fg_diff_bg_nb(dummy_bgr, 30.0, 20.0, 20.0, 900.0)
    _fg_diff_bg_nb(dummy_bgr[4:20, 4:30], 30.0, 20.0, 20.0, 1156.0)
    _verify_and_refine_box_orb_nb(dummy_bgr, dummy_fg, 16.0, 16.0, 10.0, _COS36, _SIN36)
    _extract_sig_nb(dummy_bgr, dummy_bgr, 20.0, 20.0, 12.0, _HUE_SIN, _HUE_COS)
    return True


# Exact live-calibrated radius ratios (radius / box_width at W=941):
# Measured live: Lv1=41.7, Lv2=56.8, Lv3=73.2, Lv4=90.5, Lv5=102.7, Lv6=120.0, Lv7=136.0, Lv8=148.0
DEFAULT_RADIUS_RATIOS: Dict[int, float] = {
    1: 0.0443,  # 41.7 px exact measured!
    2: 0.0604,  # 56.8 px exact measured!
    3: 0.0778,  # 73.2 px exact measured!
    4: 0.0962,  # 90.5 px exact measured!
    5: 0.1091,  # 102.7 px exact measured!
    6: 0.1275,  # 120.0 px exact measured!
    7: 0.1445,  # 136.0 px exact measured!
    8: 0.1573,  # 148.0 px exact measured!
    9: 0.1743,  # ~164 px
    10: 0.1934, # ~182 px
}


@dataclass
class Orb:
    x: float       # center X in full-image coordinates (or box-local in AI)
    y: float       # center Y
    r: float       # radius in pixels
    level: int     # 1..10
    score: float = 1.0


@dataclass
class ColorSignature:
    level: int
    hist: np.ndarray        # normalized HSV/low-sat rotation-invariant histogram
    lab_mean: np.ndarray    # (L, a, b) mean in 0.2..0.85r
    rim_lab: np.ndarray     # (L, a, b) mean in 0.7..0.92r
    mean_s: float
    mean_v: float
    hue_mean: float         # degrees in OpenCV [0..180)
    hue_disp: float         # circular dispersion (large for rainbow Lv9 / silver Lv8)


@dataclass
class GameLayout:
    # Inner play box walls in image coords
    x1: int
    y1: int
    x2: int
    y2: int
    danger_y: int
    spawn_y: float          # center Y of top waiting orb
    bg_bgr: np.ndarray      # dark navy background BGR
    next_box: Tuple[int, int, int, int]    # (x1, y1, x2, y2)
    legend_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    legend_centers: Dict[int, Tuple[float, float, float]]  # lv -> (cx, cy, r)
    signatures: Dict[int, ColorSignature]
    radii: Dict[int, float] = field(default_factory=dict)
    known_exact_levels: set = field(default_factory=set)
    empty_box_ref: Optional[np.ndarray] = None  # clean empty play box (without aim line)
    digit_templates: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def box_w(self) -> int:
        return self.x2 - self.x1

    @property
    def box_h(self) -> int:
        return self.y2 - self.y1


def extract_orb_signature(
    img_bgr: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    level: int = 0,
    img_hsv: Optional[np.ndarray] = None,
    img_lab: Optional[np.ndarray] = None,
) -> ColorSignature:
    """Extract a 100% rotation-invariant color signature from a circular orb region."""
    if HAS_NUMBA_VISION and img_hsv is not None and img_lab is not None:
        hist, lab_mean, rim_lab, mean_s, mean_v, hue_mean, hue_disp = _extract_sig_nb(
            img_hsv, img_lab, float(cx), float(cy), float(r), _HUE_SIN, _HUE_COS
        )
        return ColorSignature(
            level=level,
            hist=hist,
            lab_mean=lab_mean,
            rim_lab=rim_lab,
            mean_s=float(mean_s),
            mean_v=float(mean_v),
            hue_mean=float(hue_mean),
            hue_disp=float(hue_disp),
        )

    H, W = img_bgr.shape[:2]
    x0 = max(0, int(cx - r - 2))
    y0 = max(0, int(cy - r - 2))
    x1 = min(W, int(cx + r + 3))
    y1 = min(H, int(cy + r + 3))
    ph = y1 - y0
    pw = x1 - x0

    yy, xx = np.ogrid[:ph, :pw]
    dist = np.hypot(xx + x0 - cx, yy + y0 - cy)

    # Body annulus (0.18r .. 0.86r): avoids white firework core and outer background bleed
    body_mask = (dist >= 0.18 * r) & (dist <= 0.86 * r)
    rim_mask = (dist >= 0.68 * r) & (dist <= 0.90 * r)
    if body_mask.sum() < 15:
        body_mask = dist <= max(2.0, 0.85 * r)
    if rim_mask.sum() < 10:
        rim_mask = body_mask

    if img_hsv is not None:
        hsv_patch = img_hsv[y0:y1, x0:x1]
    else:
        hsv_patch = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    if img_lab is not None:
        lab_patch = img_lab[y0:y1, x0:x1]
    else:
        lab_patch = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)

    body_hsv = hsv_patch[body_mask]
    body_lab = body_lab_raw if (body_lab_raw := lab_patch[body_mask]).dtype == np.float32 else body_lab_raw.astype(np.float32)
    rim_lab = rim_lab_raw if (rim_lab_raw := lab_patch[rim_mask]).dtype == np.float32 else rim_lab_raw.astype(np.float32)

    h_vals = body_hsv[:, 0].astype(np.float32)
    s_vals = body_hsv[:, 1].astype(np.float32)
    v_vals = body_hsv[:, 2].astype(np.float32)

    # 30-bin hue histogram (for saturated pixels S >= 50, V >= 45) + 4 low-saturation brightness bins
    sat_mask = (s_vals >= 50) & (v_vals >= 45)
    low_sat_mask = (s_vals < 50) & (v_vals >= 45)

    hue_hist, _ = np.histogram(h_vals[sat_mask], bins=30, range=(0, 180))
    # Smooth circularly by 1 bin to tolerate tiny hue shifts
    hue_hist = hue_hist.astype(np.float32)
    hue_hist = 0.2 * np.roll(hue_hist, -1) + 0.6 * hue_hist + 0.2 * np.roll(hue_hist, 1)

    low_hist, _ = np.histogram(v_vals[low_sat_mask], bins=4, range=(45, 256))
    low_hist = low_hist.astype(np.float32) * 1.35  # emphasize silver/white Lv8

    hist = np.concatenate([hue_hist, low_hist])
    norm = float(np.linalg.norm(hist))
    if norm > 1e-6:
        hist = hist / norm

    # Circular mean & dispersion of hue (weighted by saturation)
    ang = h_vals * (2.0 * math.pi / 180.0)
    w = np.maximum(s_vals - 20.0, 0.0)
    w_sum = float(w.sum())
    if w_sum > 1e-3:
        sin_m = float(np.sum(np.sin(ang) * w) / w_sum)
        cos_m = float(np.sum(np.cos(ang) * w) / w_sum)
        r_len = min(0.999999, max(1e-6, math.hypot(sin_m, cos_m)))
        hue_mean = (math.atan2(sin_m, cos_m) % (2.0 * math.pi)) * 180.0 / (2.0 * math.pi)
        hue_disp = math.sqrt(-2.0 * math.log(r_len))
    else:
        hue_mean = 0.0
        hue_disp = 2.0

    return ColorSignature(
        level=level,
        hist=hist,
        lab_mean=body_lab.mean(axis=0),
        rim_lab=rim_lab.mean(axis=0),
        mean_s=float(s_vals.mean()),
        mean_v=float(v_vals.mean()),
        hue_mean=hue_mean,
        hue_disp=hue_disp,
    )


def score_signature_match(
    sig: ColorSignature,
    ref: ColorSignature,
    obs_r: Optional[float] = None,
    expected_r: Optional[float] = None,
    r_exact: bool = False,
) -> float:
    """Return similarity score in roughly [-1, 1.5], higher = better match."""
    # Cosine similarity of HSV+low-sat histogram (0..1)
    hist_sim = float(np.dot(sig.hist, ref.hist))

    # Lab distance (body + rim)
    lab_dist = float(np.linalg.norm(sig.lab_mean - ref.lab_mean))
    rim_dist = float(np.linalg.norm(sig.rim_lab - ref.rim_lab))
    lab_sim = math.exp(-lab_dist / 38.0) * 0.65 + math.exp(-rim_dist / 42.0) * 0.35

    # Saturation & hue-dispersion consistency (critical for Lv8 silver & Lv9 rainbow!)
    sat_pen = abs(sig.mean_s - ref.mean_s) / 140.0
    disp_pen = min(1.5, abs(sig.hue_disp - ref.hue_disp)) * 0.25

    # Special strong discrimination for Lv8 (silver: very low S) and Lv9 (rainbow: high S + high disp)
    bonus = 0.0
    if ref.level == 8:
        if sig.mean_s < 42:
            bonus += 0.25
        elif sig.mean_s > 75:
            bonus -= 0.55
    else:
        if sig.mean_s < 42:
            bonus -= 0.45

    if ref.level == 9:
        if sig.hue_disp > 0.65 and sig.mean_s > 70:
            bonus += 0.25
        elif sig.hue_disp < 0.45:
            bonus -= 0.45
    elif ref.level != 8:
        if sig.hue_disp > 0.75 and sig.mean_s > 75:
            bonus -= 0.30

    # Lv5 vs Lv10 brightness/rim distinction
    if ref.level in (5, 10):
        # Lv10 has noticeably darker rim/body than Lv5
        v_diff = abs(sig.mean_v - ref.mean_v) / 60.0
        bonus -= 0.12 * v_diff

    score = 0.55 * hist_sim + 0.45 * lab_sim - 0.18 * sat_pen - disp_pen + bonus

    # Radius prior (if provided)
    if obs_r is not None and expected_r is not None and expected_r > 1:
        rel_err = abs(obs_r - expected_r) / expected_r
        if r_exact:
            # Exact measured radius: penalize >12% mismatch heavily
            if rel_err > 0.22:
                score -= 0.85 * (rel_err - 0.10)
            else:
                score += 0.18 * math.exp(-((rel_err / 0.08) ** 2))
        else:
            # Approximate prior: gentle bias, strong penalty only on huge mismatch (>45%, e.g. Lv5 vs Lv10)
            if rel_err > 0.40:
                score -= 0.90 * (rel_err - 0.30)
            else:
                score += 0.08 * math.exp(-((rel_err / 0.20) ** 2))

    return score


def classify_orb_level(
    sig: ColorSignature,
    layout: GameLayout,
    allowed_levels: Optional[List[int]] = None,
    obs_r: Optional[float] = None,
) -> Tuple[int, float]:
    """Classify an orb's level given its color signature and optional observed radius."""
    levels = allowed_levels if allowed_levels is not None else list(range(1, 11))
    best_lv = levels[0]
    best_sc = -1e9
    for lv in levels:
        ref = layout.signatures[lv]
        exp_r = layout.radii.get(lv)
        r_exact = lv in layout.known_exact_levels
        sc = score_signature_match(sig, ref, obs_r=obs_r, expected_r=exp_r, r_exact=r_exact)
        if sc > best_sc:
            best_sc = sc
            best_lv = lv
    return best_lv, best_sc


def _clean_aim_line(box_img: np.ndarray, bg_bgr: np.ndarray) -> np.ndarray:
    """Remove the thin 1-2px vertical dashed aim line from an empty play box image."""
    clean = box_img.copy()
    # A vertical 1-3px cream dashed line has high horizontal second derivative / thin width.
    # Median filter horizontally (1x7) erases any vertical line <=3px wide while keeping horizontal danger line intact!
    med_h = cv2.medianBlur(box_img, 5)
    diff_bg = np.linalg.norm(box_img.astype(np.float32) - bg_bgr, axis=2)
    diff_med = np.linalg.norm(med_h.astype(np.float32) - bg_bgr, axis=2)
    # Pixels that differ from bg in original, but match bg after 5x5 median -> thin line/sparkle!
    thin = (diff_bg > 25) & (diff_med < 20)
    clean[thin] = bg_bgr.astype(np.uint8)
    return clean


def calibrate_layout(
    img_bgr: np.ndarray,
    radii_cache_path: Optional[str] = None,
    empty_ref_path: Optional[str] = None,
) -> GameLayout:
    """
    Auto-detect play box, danger line, Next panel, and all 10 Legend orb signatures
    from a full-screen or Edge-window BGR screenshot.
    """
    H, W = img_bgr.shape[:2]

    # 1. Sample dark navy play-box color by finding the dominant dark-blue color in center region
    mid = img_bgr[int(H * 0.35):int(H * 0.80), int(W * 0.35):int(W * 0.65)]
    # Dark navy pixels: B > R, B in [25..75], G in [5..40], R in [5..45]
    navy_mask = (
        (mid[:, :, 0] > 25) & (mid[:, :, 0] < 80) &
        (mid[:, :, 1] < 45) & (mid[:, :, 2] < 50) &
        (mid[:, :, 0] > mid[:, :, 1] + 10)
    )
    if navy_mask.sum() < 1000:
        raise RuntimeError("Could not find dark navy play box in center of screen. Is the game visible?")
    bg_bgr = np.median(mid[navy_mask], axis=0).astype(np.float32)

    # 2. Segment play box
    diff = np.linalg.norm(img_bgr.astype(np.float32) - bg_bgr, axis=2)
    mask = (diff < 22).astype(np.uint8) * 255
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (29, 29)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if num <= 1:
        raise RuntimeError("No play box component found.")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, barea = stats[best]
    if bw < 200 or bh < 250:
        raise RuntimeError(f"Detected play box too small: {bw}x{bh}")

    # Refine exact inner walls
    # Use rows/cols in middle band to avoid top orb & bottom corner flowers
    row_frac = (diff[by:by + bh, bx + int(bw * 0.1):bx + int(bw * 0.9)] < 22).mean(axis=1)
    col_frac = (diff[by + int(bh * 0.25):by + int(bh * 0.92), bx:bx + bw] < 22).mean(axis=0)
    top_off = int(np.argmax(row_frac > 0.45))
    bot_off = int(bh - 1 - np.argmax(row_frac[::-1] > 0.45))
    left_off = int(np.argmax(col_frac > 0.45))
    right_off = int(bw - 1 - np.argmax(col_frac[::-1] > 0.45))

    x1, y1, x2, y2 = bx + left_off, by + top_off, bx + right_off, by + bot_off
    box_w = x2 - x1
    box_h = y2 - y1

    # 3. Danger line Y (thin red horizontal dashes around 0.1486 * box_h; restrict band to 0.11..0.20*box_h
    #    so a red Lv5 orb hovering at the top spawn slot can NEVER bias danger_y!)
    d_y0 = y1 + int(box_h * 0.11)
    d_y1 = y1 + int(box_h * 0.20)
    top_roi = img_bgr[d_y0:d_y1, x1:x2]
    red_mask = (top_roi[:, :, 2] > 145) & (top_roi[:, :, 1] < 95) & (top_roi[:, :, 0] < 95)
    # Also exclude bright orb interiors by preferring rows with red dashes spanning both left and right halves
    left_red = red_mask[:, :int(box_w * 0.35)].sum(axis=1) > 12
    right_red = red_mask[:, int(box_w * 0.65):].sum(axis=1) > 12
    red_rows = np.where(left_red & right_red)[0]
    if len(red_rows) > 0:
        danger_y = d_y0 + int(np.median(red_rows))
    else:
        danger_y = y1 + int(round(0.1486 * box_h))

    spawn_y = y1 + 0.0471 * box_h  # measured: (288.1 - 232) / 1191 = 0.0471

    # 4. Find Next box and Legend box on right side (x > x2)
    rx_start = min(W - 10, x2 + int(box_w * 0.04))
    ry_start = max(0, y1 - int(box_h * 0.08))
    ry_end = min(H, y2 + int(box_h * 0.08))
    right_roi = img_bgr[ry_start:ry_end, rx_start:W - 10]
    right_gray = cv2.cvtColor(right_roi, cv2.COLOR_BGR2GRAY)
    dark_r = (right_gray < 82).astype(np.uint8) * 255
    k_r_close = max(21, int(box_w * 0.036)) | 1
    k_r_open = max(27, int(box_w * 0.046)) | 1
    dark_r = cv2.morphologyEx(dark_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_r_close, k_r_close)))
    # Fill interior holes (e.g. when a giant bright Lv5 firework fills the middle of the '下一个' panel!)
    _cnts_r, _ = cv2.findContours(dark_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if _cnts_r:
        cv2.drawContours(dark_r, _cnts_r, -1, 255, thickness=cv2.FILLED)
    dark_r = cv2.morphologyEx(dark_r, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_r_open, k_r_open)))
    nr, _, sr, _ = cv2.connectedComponentsWithStats(dark_r)
    rboxes = []
    min_panel_area = (box_w * 0.28) * (box_h * 0.14)
    for i in range(1, nr):
        area = sr[i, cv2.CC_STAT_AREA]
        pw, ph = sr[i, 2], sr[i, 3]
        fill_ratio = area / max(1, pw * ph)
        if area > min_panel_area and fill_ratio > 0.62 and pw > box_w * 0.35 and ph > box_h * 0.16:
            px, py = sr[i, 0] + rx_start, sr[i, 1] + ry_start
            rboxes.append((py, px, px + pw, py + ph))
    rboxes.sort(key=lambda b: b[0])
    if len(rboxes) == 1 and (rboxes[0][3] - rboxes[0][0]) > box_h * 0.42:
        # Fallback if '下一个' panel rim was occluded: derive exact panel above Legend box
        ly1_f, lx1_f, lx2_f, _ = rboxes[0]
        nw_pad = int((lx2_f - lx1_f) * 0.08)
        nb_y1 = max(0, y1 + int(round(0.068 * box_h)))
        nb_y2 = max(nb_y1 + int(box_h * 0.18), min(ly1_f - int(box_h * 0.06), y1 + int(round(0.305 * box_h))))
        rboxes.insert(0, (nb_y1, lx1_f + nw_pad, lx2_f - nw_pad, nb_y2))
    if len(rboxes) < 2:
        raise RuntimeError(f"Expected Next & Legend panels on right side, found {len(rboxes)}")

    next_box = (rboxes[0][1], rboxes[0][0], rboxes[0][2], rboxes[0][3])
    legend_box = (rboxes[1][1], rboxes[1][0], rboxes[1][2], rboxes[1][3])

    # 5. Extract all 10 legend orbs & signatures
    lx1, ly1, lx2, ly2 = legend_box
    pad_x = max(10, int((lx2 - lx1) * 0.04))
    pad_y = max(10, int((ly2 - ly1) * 0.03))
    lroi = img_bgr[ly1 + pad_y:ly2 - pad_y, lx1 + pad_x:lx2 - pad_x]
    lbg = np.median(lroi.reshape(-1, 3), axis=0).astype(np.float32)
    ldiff = (np.linalg.norm(lroi.astype(np.float32) - lbg, axis=2) > 42).astype(np.uint8) * 255
    k_open = max(5, int(box_w * 0.011)) | 1
    ldiff = cv2.morphologyEx(ldiff, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    ln, _, ls, lc = cv2.connectedComponentsWithStats(ldiff)
    leg_orbs = []
    min_leg_area = (box_w * 0.045) ** 2
    for i in range(1, ln):
        wo, ho, ao = ls[i, 2], ls[i, 3], ls[i, 4]
        if ao > min_leg_area and 0.78 <= wo / max(ho, 1) <= 1.28:
            leg_orbs.append((lx1 + pad_x + lc[i][0], ly1 + pad_y + lc[i][1], (wo + ho) / 4.0))

    if len(leg_orbs) != 10:
        raise RuntimeError(f"Expected 10 legend orbs in 烟花图鉴, found {len(leg_orbs)}")

    # Sort into 5 rows x 2 cols: row index then x
    row_step = max(20.0, (ly2 - ly1) / 7.0)
    leg_orbs.sort(key=lambda o: (round(o[1] / row_step), o[0]))

    legend_centers: Dict[int, Tuple[float, float, float]] = {}
    signatures: Dict[int, ColorSignature] = {}
    for lv, (ox, oy, orad) in enumerate(leg_orbs, start=1):
        legend_centers[lv] = (ox, oy, orad)
        signatures[lv] = extract_orb_signature(img_bgr, ox, oy, orad, level=lv)

    # 6. Load or initialize radii
    radii = {lv: ratio * box_w for lv, ratio in DEFAULT_RADIUS_RATIOS.items()}
    known_exact = {3}  # Lv3 already measured accurately (0.0767 * box_w)
    if radii_cache_path and os.path.exists(radii_cache_path):
        try:
            with open(radii_cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "ratios" in data:
                for k, v in data["ratios"].items():
                    radii[int(k)] = float(v) * box_w
            if "exact_levels" in data:
                known_exact = set(int(k) for k in data["exact_levels"])
        except Exception:
            pass

    # 7. Clean empty-box reference (if box looks mostly empty now, save it; else load cached)
    empty_box_ref = None
    box_img = img_bgr[y1:y2, x1:x2]
    fg_frac = float((np.linalg.norm(box_img[int(box_h * 0.25):].astype(np.float32) - bg_bgr, axis=2) > 30).mean())
    if fg_frac < 0.03:
        # Box is empty! Clean thin aim line & clear top orb slice above danger_y - 25
        clean_ref = _clean_aim_line(box_img, bg_bgr)
        # Replace top strip (above danger_y - 28) with pure bg_bgr so top orb isn't baked into empty ref!
        safe_top = max(0, (danger_y - y1) - 32)
        clean_ref[:safe_top, :] = bg_bgr.astype(np.uint8)
        empty_box_ref = clean_ref
        if empty_ref_path:
            imwrite_unicode(empty_ref_path, clean_ref)
    elif empty_ref_path and os.path.exists(empty_ref_path):
        loaded = imread_unicode(empty_ref_path)
        if loaded is not None:
            empty_box_ref = cv2.resize(loaded, (box_w, box_h), interpolation=cv2.INTER_LINEAR)

    layout = GameLayout(
        x1=x1, y1=y1, x2=x2, y2=y2,
        danger_y=danger_y,
        spawn_y=spawn_y,
        bg_bgr=bg_bgr,
        next_box=next_box,
        legend_box=legend_box,
        legend_centers=legend_centers,
        signatures=signatures,
        radii=radii,
        known_exact_levels=known_exact,
        empty_box_ref=empty_box_ref,
    )
    layout.digit_templates = build_digit_templates(img_bgr, layout)
    return layout


def _norm_digit_glyph(bw_patch: np.ndarray, out_w: int = 32, out_h: int = 36) -> np.ndarray:
    """Aspect-preserving height-normalized binary digit canvas for exact template matching."""
    gh, gw = bw_patch.shape[:2]
    scale = out_h / max(1, gh)
    nw = max(1, min(out_w, int(round(gw * scale))))
    resized = cv2.resize(bw_patch, (nw, out_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    x_off = (out_w - nw) // 2
    canvas[:, x_off:x_off + nw] = resized
    return (canvas - canvas.mean()) / (canvas.std() + 1e-5)


def build_digit_templates(img_bgr: np.ndarray, layout: GameLayout) -> Dict[str, np.ndarray]:
    """Self-calibrate digit templates 0..9 directly from the 烟花图鉴 labels 1..10 (1080p & 1600p safe)."""
    H, W = img_bgr.shape[:2]
    s_r = layout.box_w / 944.0
    min_dh = max(7, int(round(12.0 * s_r)))
    min_da = max(12, int(round(25.0 * s_r * s_r)))
    pad_gap = max(4, int(round(8.0 * s_r)))
    templates: Dict[str, np.ndarray] = {}
    for lv, (lx, ly, lr) in layout.legend_centers.items():
        x0 = max(0, int(lx + lr + pad_gap))
        x1 = min(W, int(lx + lr + lr * 2.8))
        y0 = max(0, int(ly - lr * 0.85))
        y1 = min(H, int(ly + lr * 0.85))
        if x1 <= x0 or y1 <= y0:
            continue
        roi = img_bgr[y0:y1, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bw = (gray > 155).astype(np.uint8) * 255
        num, _, stats, _ = cv2.connectedComponentsWithStats(bw)
        glyphs = [
            (stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3])
            for i in range(1, num)
            if stats[i, 3] >= min_dh and stats[i, 4] >= min_da
        ]
        glyphs.sort(key=lambda g: g[0])
        if lv <= 9 and len(glyphs) >= 1:
            gx, gy, gw, gh = glyphs[0]
            templates[str(lv)] = _norm_digit_glyph(bw[gy:gy + gh, gx:gx + gw])
        elif lv == 10 and len(glyphs) >= 2:
            gx, gy, gw, gh = glyphs[1]
            templates["0"] = _norm_digit_glyph(bw[gy:gy + gh, gx:gx + gw])
    return templates


def read_live_score(img_bgr: np.ndarray, layout: GameLayout) -> Optional[int]:
    """Read the exact integer score from the left '积分' panel using self-calibrated digit templates."""
    if len(layout.digit_templates) < 10:
        return None
    W, H = layout.box_w, layout.box_h
    min_ga = max(16, int(round(55.0 * (W / 944.0) ** 2)))
    x0 = max(0, int(layout.x1 - 0.42 * W))
    x1 = max(0, int(layout.x1 - 0.16 * W))
    y0 = max(0, int(layout.y1 + 0.175 * H))
    y1 = max(0, int(layout.y1 + 0.255 * H))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = img_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bw = (gray > 155).astype(np.uint8) * 255
    num, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    glyphs = []
    for i in range(1, num):
        gx, gy, gw, gh, ga = stats[i]
        if int(H * 0.026) <= gh <= int(H * 0.068) and gw <= int(gh * 1.15) and ga >= min_ga:
            glyphs.append((gx, gy, gw, gh))
    glyphs.sort(key=lambda g: g[0])
    if not glyphs:
        return None
    digits = []
    for gx, gy, gw, gh in glyphs:
        ng = _norm_digit_glyph(bw[gy:gy + gh, gx:gx + gw])
        best_d, best_c = None, -1e9
        for d, tmpl in layout.digit_templates.items():
            c = float((ng * tmpl).mean())
            if c > best_c:
                best_c, best_d = c, d
        if best_d is None or best_c < 0.25:
            return None
        digits.append(best_d)
    try:
        return int("".join(digits))
    except ValueError:
        return None


def read_popup_score(img_bgr: np.ndarray, layout: GameLayout) -> Optional[int]:
    """Read the exact dark-brown '本场积分' score from the settlement popup overlay."""
    if len(layout.digit_templates) < 10:
        return None
    H, W = img_bgr.shape[:2]
    # Shift left edge past the red '新纪录' stamp (~0.46..0.53*W) so digits are clean!
    x0, x1 = int(W * 0.555), int(W * 0.71)
    y0, y1 = int(H * 0.395), int(H * 0.465)
    roi = img_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bw = (gray < 145).astype(np.uint8) * 255
    num, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    glyphs = []
    min_ga = max(20, int(round(70.0 * (W / 2560.0) * (H / 1600.0))))
    for i in range(1, num):
        gx, gy, gw, gh, ga = stats[i]
        if int(H * 0.018) <= gh <= int(H * 0.058) and gw <= int(gh * 1.15) and ga >= min_ga:
            glyphs.append((gx, gy, gw, gh))
    glyphs.sort(key=lambda g: g[0])
    if not glyphs:
        return None
    digits = []
    for gx, gy, gw, gh in glyphs:
        ng = _norm_digit_glyph(bw[gy:gy + gh, gx:gx + gw])
        best_d, best_c = None, -1e9
        for d, tmpl in layout.digit_templates.items():
            c = float((ng * tmpl).mean())
            if c > best_c:
                best_c, best_d = c, d
        if best_d is None or best_c < 0.25:
            return None
        digits.append(best_d)
    try:
        return int("".join(digits))
    except ValueError:
        return None


def save_radii_cache(layout: GameLayout, path: str) -> None:
    data = {
        "ratios": {str(lv): round(r / layout.box_w, 6) for lv, r in sorted(layout.radii.items())},
        "exact_levels": sorted(int(lv) for lv in layout.known_exact_levels),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def detect_next_orb(img_bgr: np.ndarray, layout: GameLayout) -> Optional[Tuple[int, float, float]]:
    """Detect the Next orb inside the '下一个' panel. Returns (level, score, radius) or None."""
    nx1, ny1, nx2, ny2 = layout.next_box
    pw, ph = nx2 - nx1, ny2 - ny1
    # Crop inner central area to avoid border/snowflake decorations at edges
    ix1 = nx1 + int(pw * 0.14)
    iy1 = ny1 + int(ph * 0.18)
    ix2 = nx2 - int(pw * 0.14)
    iy2 = ny2 - int(ph * 0.12)
    roi = img_bgr[iy1:iy2, ix1:ix2]
    # Background color from the 4 corners of inner roi
    c = 14
    corners = np.vstack([
        roi[:c, :c].reshape(-1, 3),
        roi[:c, -c:].reshape(-1, 3),
        roi[-c:, :c].reshape(-1, 3),
        roi[-c:, -c:].reshape(-1, 3),
    ])
    nbg = np.median(corners, axis=0).astype(np.float32)
    diff = (np.linalg.norm(roi.astype(np.float32) - nbg, axis=2) > 40).astype(np.uint8) * 255
    diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    min_next_area = max(140.0, 400.0 * (layout.box_w / 944.0) ** 2)
    if cv2.contourArea(cnt) < min_next_area:
        return None
    (cx, cy), r = cv2.minEnclosingCircle(cnt)
    sig = extract_orb_signature(img_bgr, ix1 + cx, iy1 + cy, r)
    # Only levels 1..5 ever drop!
    lv, sc = classify_orb_level(sig, layout, allowed_levels=[1, 2, 3, 4, 5], obs_r=None)
    return lv, sc, float(r)


def detect_top_orb(img_bgr: np.ndarray, layout: GameLayout, update_radius: bool = True) -> Optional[Orb]:
    """
    Detect the current waiting orb hovering at the top spawn slot (centered around y = spawn_y).
    Since the top orb can slightly protrude above y1 (into the scenic background), we detect its
    clean lower half inside the dark play box (y1+4 .. danger_y-22) AND then fit the full circle!
    """
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = layout.x1, layout.y1, layout.x2, layout.y2
    box_w = layout.box_w

    # Exclude left/right top scroll curls (first/last 3.2% of box width)
    s_r = box_w / 944.0
    mx = max(16, int(box_w * 0.032))
    # Inside-box slice between y1+3 and danger_y-margin (above danger label!)
    sy1 = y1 + 3
    sy2 = max(sy1 + 24, layout.danger_y - max(16, int(round(26.0 * s_r))))
    roi = img_bgr[sy1:sy2, x1 + mx:x2 - mx]

    diff = (np.linalg.norm(roi.astype(np.float32) - layout.bg_bgr, axis=2) > 38).astype(np.uint8) * 255
    # Erase the thin 2px vertical dashed aim line
    k_top = max(5, int(round(9.0 * s_r))) | 1
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_top, k_top)))
    diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_top, k_top)))

    cnts, _ = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    # Pick the largest component that actually spans the top spawn rail (`spawn_y`)!
    spawn_row = int(round(layout.spawn_y - sy1))
    min_top_area = max(150.0, 450.0 * s_r * s_r)
    min_top_bw = max(20, int(round(35.0 * s_r)))
    min_top_bh = max(12, int(round(20.0 * s_r)))
    best_cnt = None
    best_area = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_top_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        # Must be a roughly horizontal orb slice (not a thin tall artifact)
        if bw < min_top_bw or bh < min_top_bh:
            continue
        if by > spawn_row + max(8, int(round(12.0 * s_r))) or (by + bh) < spawn_row - max(7, int(round(10.0 * s_r))):
            continue
        if area > best_area:
            best_area = area
            best_cnt = c

    if best_cnt is None:
        return None

    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    # Guard against a falling or danger-zone orb touching the hovering top spawn orb from below
    # (e.g. narrow Lv1 sitting right above a wider falling Lv3 forms a pear-shaped merged contour!).
    # Measure horizontal span right at `spawn_y` (the true top-orb center line); if the contour
    # extends well below `spawn_y + 0.5*w_spawn + 16`, slice off the lower attached orb!
    spawn_row = int(round(layout.spawn_y - sy1))
    if 0 <= spawn_row < diff.shape[0]:
        cnt_mask = np.zeros_like(diff)
        cv2.drawContours(cnt_mask, [best_cnt], -1, 255, -1)
        r0 = max(0, spawn_row - 4)
        r1 = min(diff.shape[0], spawn_row + 5)
        xs_spawn = np.where(cnt_mask[r0:r1, :].max(axis=0) > 0)[0]
        if xs_spawn.size >= 30:
            w_spawn = float(xs_spawn[-1] - xs_spawn[0] + 1)
            bottom_y_raw = sy1 + by + bh
            if bottom_y_raw > layout.spawn_y + 0.5 * w_spawn + 16.0:
                y_cut = int(round(layout.spawn_y - sy1 + 0.52 * w_spawn))
                if y_cut > by + 20:
                    cnt_mask[y_cut:, :] = 0
                    cap_cnts, _ = cv2.findContours(cnt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cap_cnts:
                        best_cnt = max(cap_cnts, key=cv2.contourArea)
                        bx, by, bw, bh = cv2.boundingRect(best_cnt)
    # Approximate horizontal center & bottom edge inside box
    cx_est = x1 + mx + bx + bw / 2.0
    bottom_y = sy1 + by + bh

    # Check if full orb fits inside sy1..sy2 (true for smaller Lv1..2 or lower spawn) or clipped at top
    if by > 4:
        # Fully inside the dark box! Exact circle directly from contour!
        (fcx, fcy), fr = cv2.minEnclosingCircle(best_cnt)
        cx = x1 + mx + fcx
        cy = sy1 + fcy
        r = float(fr)
    else:
        # Clipped at sy1! Wait: bottom_y = cy + r, and width of horizontal chord at y = cy (if cy >= sy1) is 2*r!
        # Since spawn_y (~y1 + 56) is BELOW sy1 (y1 + 3), the widest row of the orb IS inside the box!
        r_from_w = bw / 2.0
        r_from_h = bottom_y - layout.spawn_y
        # Average/validate width vs bottom-to-spawn_y
        if 0.78 <= r_from_h / max(r_from_w, 1.0) <= 1.25:
            r = 0.65 * r_from_w + 0.35 * r_from_h
            cy = bottom_y - r
        else:
            r = r_from_w
            cy = bottom_y - r
        cx = cx_est

    # Refine exact (cx, cy, r) using local radial edge maximization in full image (handles top protrusion cleanly!)
    cx, cy, r = _refine_single_circle(img_bgr, cx, cy, r)

    # Classify level (1..5 only!)
    sig = extract_orb_signature(img_bgr, cx, cy, r)
    lv, sc = classify_orb_level(sig, layout, allowed_levels=[1, 2, 3, 4, 5], obs_r=None)

    # Guard: if a protruding danger-zone orb touches the top spawn orb from below, contour fitting can
    # bloat `r` (e.g. Lv3 r=73 -> 90) and swallow the protruding orb in `fg_full`! Clamp to exact radius!
    if lv in layout.known_exact_levels and r > layout.radii[lv] * 1.12:
        r = float(layout.radii[lv])
        cy = float(layout.spawn_y)

    # Auto-learn exact radius for Lv 1..5 directly from clean top spawn orb
    # (only when not pressed into the top-left/top-right scroll curls!)
    clean_pad = max(20.0, 35.0 * (layout.box_w / 944.0))
    clean_x = (layout.x1 + r + clean_pad) < cx < (layout.x2 - r - clean_pad)
    if update_radius and clean_x and sc > 0.35 and max(14.0, layout.box_w * 0.024) <= r <= layout.box_w * 0.22:
        if lv not in layout.known_exact_levels:
            layout.radii[lv] = float(r)
            layout.known_exact_levels.add(lv)
        else:
            layout.radii[lv] = 0.75 * layout.radii[lv] + 0.25 * float(r)
        layout.spawn_y = 0.8 * layout.spawn_y + 0.2 * float(cy)

    return Orb(x=float(cx), y=float(cy), r=float(r), level=lv, score=float(sc))


def _refine_single_circle(
    img_bgr: np.ndarray, cx: float, cy: float, r: float
) -> Tuple[float, float, float]:
    """Sub-pixel refine a single circle (cx, cy, r) by maximizing outward luminance drop on 48 angles."""
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    best = (cx, cy, r)
    best_val = -1e9
    for dr in (-3.0, -1.5, 0.0, 1.5, 3.0):
        rr = max(12.0, r + dr)
        for dx in (-2.0, 0.0, 2.0):
            for dy in (-2.0, 0.0, 2.0):
                tx, ty = cx + dx, cy + dy
                # Inner ring 0.93*rr vs outer ring 1.05*rr (matches solid orb rim)
                ix = np.clip(np.round(tx + 0.93 * rr * cos_a).astype(int), 0, W - 1)
                iy = np.clip(np.round(ty + 0.93 * rr * sin_a).astype(int), 0, H - 1)
                ox = np.clip(np.round(tx + 1.05 * rr * cos_a).astype(int), 0, W - 1)
                oy = np.clip(np.round(ty + 1.05 * rr * sin_a).astype(int), 0, H - 1)
                # Prefer strong positive inner-minus-outer contrast (weighted more on lower half which is guaranteed dark bg)
                contrast = gray[iy, ix] - gray[oy, ox]
                weights = np.where(sin_a > 0, 1.3, 0.8)
                val = float(np.sum(np.clip(contrast, -30, 160) * weights))
                if val > best_val:
                    best_val = val
                    best = (tx, ty, rr)
    return best


def compute_foreground_mask(
    box_bgr: np.ndarray, layout: GameLayout, top_orb_local: Optional[Orb] = None
) -> np.ndarray:
    """
    Compute clean binary foreground mask (uint8 0/255) of all orbs inside the play box,
    excluding the dark navy background, the static 警戒线 badge/red dashes, the thin aim line,
    corner frame decorations, and the hovering top waiting orb.
    """
    bh, bw = box_bgr.shape[:2]

    if layout.empty_box_ref is not None and layout.empty_box_ref.shape[:2] == (bh, bw):
        if HAS_NUMBA_VISION:
            fg = _fg_diff_ref_nb(box_bgr, layout.empty_box_ref, 28.0 * 28.0)
        else:
            diff = np.linalg.norm(
                box_bgr.astype(np.float32) - layout.empty_box_ref.astype(np.float32), axis=2
            )
            fg = (diff > 28).astype(np.uint8) * 255
    else:
        if HAS_NUMBA_VISION:
            fg = _fg_diff_bg_nb(
                box_bgr, float(layout.bg_bgr[0]), float(layout.bg_bgr[1]), float(layout.bg_bgr[2]), 30.0 * 30.0
            )
        else:
            diff = np.linalg.norm(box_bgr.astype(np.float32) - layout.bg_bgr, axis=2)
            fg = (diff > 30).astype(np.uint8) * 255
        # Mask out static red danger dashes & brown badge pixels if no empty ref
        dy = layout.danger_y - layout.y1
        b, g, r = box_bgr[:, :, 0], box_bgr[:, :, 1], box_bgr[:, :, 2]
        # Red dashes
        red_dash = (r > 130) & (g < 95) & (b < 95)
        band = np.zeros((bh, bw), dtype=bool)
        band[max(0, dy - 6):min(bh, dy + 6), :] = True
        fg[band & red_dash] = 0
        # Brown badge near center
        badge_band = np.zeros((bh, bw), dtype=bool)
        badge_band[max(0, dy - 26):min(bh, dy + 26), int(bw * 0.37):int(bw * 0.63)] = True
        brown_badge = (r > 55) & (r < 120) & (g < 75) & (b < 75)
        fg[badge_band & brown_badge] = 0

    # Erase thin 1-3px vertical aim line & stray sparkles
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Mask tiny decorative scroll curls in top-left / top-right corners (first 32x40px)
    c_w = int(bw * 0.036)
    c_h = int(bh * 0.036)
    fg[:c_h, :c_w] = 0
    fg[:c_h, bw - c_w:] = 0

    # Mask hovering top waiting orb so it isn't mistaken for a settled orb
    if top_orb_local is not None:
        cv2.circle(
            fg,
            (int(round(top_orb_local.x)), int(round(top_orb_local.y))),
            int(math.ceil(top_orb_local.r + 6)),
            0,
            -1,
        )

    return fg


def check_danger_countdown_active(
    img_bgr: np.ndarray,
    layout: GameLayout,
) -> bool:
    """
    Exact (<0.1ms) game-engine 2.0-second countdown detector!
    Reads the center brown '警戒线' pill at danger_y:
      - Safe state ('警戒线'): neutral-white text span ~96-98px, new_white vs empty_box_ref = 0.
      - Active 2.0s countdown ('警戒 1.8秒' .. '0.1秒'): span ~146-150px, new_white = 550-800!
      - Settlement popup: brown_frac = 0.00 -> returns False.
    Zero false positives when orbs sit safely +2..+12px below danger_y!
    """
    x1, y1, bw, bh = layout.x1, layout.y1, layout.box_w, layout.box_h
    dy = layout.danger_y - y1
    by0 = max(0, dy - 16)
    by1 = min(bh, dy + 16)
    bx0 = int(bw * 0.39)
    bx1 = int(bw * 0.61)
    if by1 <= by0 + 8 or bx1 <= bx0 + 40:
        return False

    badge = img_bgr[y1 + by0:y1 + by1, x1 + bx0:x1 + bx1]
    b = badge[:, :, 0]
    g = badge[:, :, 1]
    r = badge[:, :, 2]

    # Verify the brown badge pill itself is visible (not hidden by settlement popup)
    brown_frac = float(((r > 60) & (r < 135) & (g < 85) & (b < 85)).mean())
    if brown_frac < 0.24:
        return False

    # Bright neutral-white text pixels inside the pill (immune to red/magenta lines)
    white = (b > 170) & (g > 170) & (r > 170)
    cols = np.where(white.any(axis=0))[0]
    if len(cols) < 10:
        return False
    white_span = int(cols[-1] - cols[0])

    # Check both expanded text span ('警戒 X.X秒' is ~147px vs static '警戒线' ~98px)
    # and newly-lit white pixels outside the static empty_box_ref '警戒线' glyph mask.
    span_thresh = int(round(0.128 * bw))  # ~120px at W=941 (cleanly splits 98px vs 147px!)
    if white_span >= span_thresh:
        return True

    if layout.empty_box_ref is not None and layout.empty_box_ref.shape[:2] == (bh, bw):
        ref_badge = layout.empty_box_ref[by0:by1, bx0:bx1]
        ref_white = (ref_badge[:, :, 0] > 170) & (ref_badge[:, :, 1] > 170) & (ref_badge[:, :, 2] > 170)
        new_white = int((white & (~ref_white)).sum())
        if new_white >= max(80, int(round(220.0 * (bw / 944.0) ** 2))):
            return True

    return False


def check_danger_line_occupied(
    img_bgr: np.ndarray,
    layout: GameLayout,
    top_orb: Optional[Orb] = None,
) -> bool:
    """
    Ultra-fast (<1.5ms) danger-line occupancy detector for 2.0s emergency rescue!
    Checks a tight horizontal strip [danger_y - 8 .. danger_y + 8] inside the play box
    (excluding the hovering top orb, the thin vertical aim line, and static danger dashes/badge).
    Returns True ONLY when a real board orb is actively touching or crossing danger_y!
    """
    x1, y1, x2, y2 = layout.x1, layout.y1, layout.x2, layout.y2
    bh = y2 - y1
    bw = x2 - x1
    dy = layout.danger_y - y1
    sy0 = max(0, dy - 8)
    sy1 = min(bh, dy + 8)
    sx0 = max(0, int(bw * 0.015))
    sx1 = min(bw, bw - int(bw * 0.015))
    if sy1 <= sy0 + 3 or sx1 <= sx0 + 20:
        return False

    strip_bgr = img_bgr[y1 + sy0:y1 + sy1, x1 + sx0:x1 + sx1]
    if layout.empty_box_ref is not None and layout.empty_box_ref.shape[:2] == (bh, bw):
        ref_strip = layout.empty_box_ref[sy0:sy1, sx0:sx1]
        if HAS_NUMBA_VISION:
            fg = _fg_diff_ref_nb(strip_bgr, ref_strip, 34.0 * 34.0)
        else:
            diff = np.linalg.norm(strip_bgr.astype(np.float32) - ref_strip.astype(np.float32), axis=2)
            fg = (diff > 34).astype(np.uint8) * 255
    else:
        if HAS_NUMBA_VISION:
            fg = _fg_diff_bg_nb(
                strip_bgr, float(layout.bg_bgr[0]), float(layout.bg_bgr[1]), float(layout.bg_bgr[2]), 34.0 * 34.0
            )
        else:
            diff = np.linalg.norm(strip_bgr.astype(np.float32) - layout.bg_bgr, axis=2)
            fg = (diff > 34).astype(np.uint8) * 255
        b, g, r = strip_bgr[:, :, 0], strip_bgr[:, :, 1], strip_bgr[:, :, 2]
        red_dash = (r > 130) & (g < 95) & (b < 95)
        fg[red_dash] = 0
        sw_s = sx1 - sx0
        c0 = max(0, int(bw * 0.36) - sx0)
        c1 = min(sw_s, int(bw * 0.64) - sx0)
        if c1 > c0:
            brown_badge = (r[:, c0:c1] > 55) & (r[:, c0:c1] < 125) & (g[:, c0:c1] < 80) & (b[:, c0:c1] < 80)
            fg[:, c0:c1][brown_badge] = 0

    # Mask out hovering top orb with generous +10px margin so it can NEVER false-trigger!
    if top_orb is not None:
        cx_s = int(round(top_orb.x - (x1 + sx0)))
        cy_s = int(round(top_orb.y - (y1 + sy0)))
        cv2.circle(fg, (cx_s, cy_s), int(math.ceil(top_orb.r + 10.0)), 0, -1)

    # Erase thin 1-3px vertical dashed aim line & isolated sparkles while preserving real orb caps!
    s_r = bw / 944.0
    k_w = max(7, int(round(11.0 * s_r))) | 1
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 3)))
    min_occ_area = max(45, int(round(110.0 * s_r * s_r)))
    min_occ_w = max(14, int(round(22.0 * s_r)))
    if int(cv2.countNonZero(fg)) < min_occ_area:
        return False

    num, _, stats, _ = cv2.connectedComponentsWithStats(fg)
    for i in range(1, num):
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        ca = stats[i, cv2.CC_STAT_AREA]
        if cw >= min_occ_w and ch >= 3 and ca >= min_occ_area:
            return True
    return False


def _fft_correlate_same(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Fast 2D cross-correlation via real FFT, returning array of same shape as img."""
    H, W = img.shape
    kh, kw = kernel.shape
    # Pad to next power-friendly size
    fH = cv2.getOptimalDFTSize(H + kh - 1)
    fW = cv2.getOptimalDFTSize(W + kw - 1)
    F_img = np.fft.rfft2(img, s=(fH, fW))
    # Cross-correlation = convolution with flipped kernel
    F_ker = np.fft.rfft2(kernel[::-1, ::-1], s=(fH, fW))
    conv = np.fft.irfft2(F_img * F_ker, s=(fH, fW))
    y0 = kh // 2
    x0 = kw // 2
    return conv[y0:y0 + H, x0:x0 + W]


def detect_board_orbs(
    img_bgr: np.ndarray,
    layout: GameLayout,
    top_orb: Optional[Orb] = None,
    update_radii: bool = False,
) -> List[Orb]:
    """
    Detect all settled orbs inside the play box using multi-radius FFT Ring-Edge +
    Foreground-Fill + Boundary-Contrast + Rotation-Invariant Color Classification.
    Works accurately even when 25+ orbs of all 10 levels are tightly packed and touching!
    """
    x1, y1, x2, y2 = layout.x1, layout.y1, layout.x2, layout.y2
    box_bgr = img_bgr[y1:y2, x1:x2]
    bh, bw = box_bgr.shape[:2]

    top_local = None
    if top_orb is not None:
        top_local = Orb(top_orb.x - x1, top_orb.y - y1, top_orb.r, top_orb.level, top_orb.score)

    fg_full = compute_foreground_mask(box_bgr, layout, top_orb_local=top_local)
    if int((fg_full > 0).sum()) < max(300, int(round(800.0 * (bw / 944.0) ** 2))):
        return []

    # Downsample 4x for super-fast FFT multi-radius proposals (~120ms total!),
    # then verify & refine every candidate at full resolution!
    scale = 0.25
    sw = max(1, int(round(bw * scale)))
    sh = max(1, int(round(bh * scale)))
    small_bgr = cv2.resize(box_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_fg = (cv2.resize(fg_full, (sw, sh), interpolation=cv2.INTER_AREA) > 100).astype(np.float32)

    # Compute Lab color-gradient edge map (captures BOTH orb-vs-bg edges AND orb-vs-different-orb seams!)
    small_blur = cv2.GaussianBlur(small_bgr, (3, 3), 0.6)
    small_lab = cv2.cvtColor(small_blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    gx_l = cv2.Sobel(small_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(small_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    gx_a = cv2.Sobel(small_lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(small_lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(small_lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(small_lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3)

    # Combined Lab gradient magnitude (color jumps weighted strongly to separate touching orbs!)
    grad_mag = np.sqrt(
        gx_l ** 2 + gy_l ** 2 + 2.2 * (gx_a ** 2 + gy_a ** 2 + gx_b ** 2 + gy_b ** 2)
    )
    edge_map = np.clip(grad_mag / 110.0, 0.0, 1.0).astype(np.float32)

    # Build candidate radius set (in quarter-scale pixels):
    # Full 9% geometric grid + all exact calibrated radii, capped tightly just above calibrated Lv10!
    # Floor at 5px quarter-scale (=20px full-res) so Lv1 orbs on 1920x1080 @ 125%/150% DPI are never missed!
    r_min_px = max(5, int(round(layout.box_w * 0.032 * scale)))
    r_max_px = int(round(layout.box_w * 0.28 * scale))
    if 10 in layout.known_exact_levels and 10 in layout.radii:
        r_max_px = min(r_max_px, int(round(layout.radii[10] * scale)) + 3)

    cand_radii_set = set()
    r_cur = float(r_min_px)
    while r_cur <= r_max_px:
        cand_radii_set.add(int(round(r_cur)))
        r_cur = max(r_cur + 1.0, r_cur * 1.09)
    for lv, r_full in layout.radii.items():
        rs = int(round(r_full * scale))
        if r_min_px <= rs <= r_max_px:
            cand_radii_set.add(rs)
    cand_radii = sorted(cand_radii_set)

    # Pre-FFT edge_map, small_fg, and fg gradients once (float32 via multi-threaded scipy.fft!)
    from scipy.fft import rfft2 as s_rfft2, irfft2 as s_irfft2, next_fast_len
    max_k = 2 * (max(cand_radii) + 3) + 1
    fH = next_fast_len(sh + max_k - 1)
    fW = next_fast_len(sw + max_k - 1)
    fg_gx = cv2.Sobel(small_fg, cv2.CV_32F, 1, 0, ksize=3)
    fg_gy = cv2.Sobel(small_fg, cv2.CV_32F, 0, 1, ksize=3)
    F_stack = s_rfft2(np.stack((small_fg, edge_map, fg_gx, fg_gy), axis=0), s=(fH, fW), axes=(-2, -1), workers=-1)
    F_fg, F_edge, F_fgx, F_fgy = F_stack[0], F_stack[1], F_stack[2], F_stack[3]

    raw_candidates: List[Tuple[float, float, float, float]] = []

    fg_ys = np.where(small_fg.sum(axis=1) > 2)[0]
    if len(fg_ys) == 0:
        return []
    y_search_min = max(0, int(fg_ys[0]) - 3)

    cache_key = (fH, fW, tuple(cand_radii))
    cached_batch = _FFT_KERNEL_CACHE.get(cache_key)
    if cached_batch is None:
        r_cnt = len(cand_radii)
        fW_r = fW // 2 + 1
        F_disks = np.empty((r_cnt, fH, fW_r), dtype=np.complex64)
        F_rings = np.empty((r_cnt, fH, fW_r), dtype=np.complex64)
        F_kxs = np.empty((r_cnt, fH, fW_r), dtype=np.complex64)
        F_kys = np.empty((r_cnt, fH, fW_r), dtype=np.complex64)
        offsets: List[int] = []
        for idx_r, rs in enumerate(cand_radii):
            pad = rs + 2
            ksize = 2 * pad + 1
            yy, xx = np.ogrid[-pad:pad + 1, -pad:pad + 1]
            rr = np.hypot(xx, yy)

            disk = (rr <= 0.86 * rs).astype(np.float32)
            disk /= max(1.0, float(disk.sum()))

            ring = ((rr >= rs - 1.15) & (rr <= rs + 1.15)).astype(np.float32)
            ring /= max(1.0, float(ring.sum()))

            safe_rr = np.where(rr > 1e-3, rr, 1.0)
            inv_r = np.where(rr > 1e-3, 1.0 / safe_rr, 0.0)
            kx = (-xx * inv_r * ring).astype(np.float32)
            ky = (-yy * inv_r * ring).astype(np.float32)

            F_disks[idx_r] = s_rfft2(disk[::-1, ::-1], s=(fH, fW))
            F_rings[idx_r] = s_rfft2(ring[::-1, ::-1], s=(fH, fW))
            F_kxs[idx_r] = s_rfft2(kx[::-1, ::-1], s=(fH, fW))
            F_kys[idx_r] = s_rfft2(ky[::-1, ::-1], s=(fH, fW))
            offsets.append(ksize // 2)
        cached_batch = (F_disks, F_rings, F_kxs, F_kys, offsets)
        _FFT_KERNEL_CACHE[cache_key] = cached_batch
    else:
        F_disks, F_rings, F_kxs, F_kys, offsets = cached_batch

    # Execute all radii in 3 multi-threaded batched inverse FFTs (6x faster than serial Python loop!)
    fill_batch = s_irfft2(F_fg[None, :, :] * F_disks, s=(fH, fW), axes=(-2, -1), workers=-1)
    edge_batch = s_irfft2(F_edge[None, :, :] * F_rings, s=(fH, fW), axes=(-2, -1), workers=-1)
    dir_batch = s_irfft2(
        F_fgx[None, :, :] * F_kxs + F_fgy[None, :, :] * F_kys, s=(fH, fW), axes=(-2, -1), workers=-1
    )

    for idx_r, rs in enumerate(cand_radii):
        off = offsets[idx_r]
        fill_map = fill_batch[idx_r, off:off + sh, off:off + sw]
        edge_resp = edge_batch[idx_r, off:off + sh, off:off + sw]
        dir_resp = dir_batch[idx_r, off:off + sh, off:off + sw]
        dir_norm = np.clip(dir_resp / 1.6, 0.0, 1.0)

        margin = max(2, int(rs * 0.82))
        valid = np.zeros((sh, sw), dtype=bool)
        if sh - margin > max(y_search_min, margin) and sw - margin > margin:
            valid[max(y_search_min, margin):sh - margin, margin:sw - margin] = True
        valid &= (fill_map >= 0.85)

        resp = np.where(valid, (edge_resp * 0.75 + dir_norm * 0.25) * (fill_map ** 2), 0.0).astype(np.float32)

        nms_k = max(5, int(rs * 0.45)) | 1
        dil = cv2.dilate(resp, np.ones((nms_k, nms_k), np.uint8))
        peaks = (resp == dil) & (resp > 0.20)
        py_idx, px_idx = np.where(peaks)
        for py, px in zip(py_idx, px_idx):
            raw_candidates.append((float(resp[py, px]), float(px / scale), float(py / scale), float(rs / scale)))

    if not raw_candidates:
        return []

    # Sort raw candidates and prune redundant nearby detections at similar radii before full-res verification
    raw_candidates.sort(key=lambda t: t[0], reverse=True)
    pruned: List[Tuple[float, float, float, float]] = []
    for sc, cx, cy, r in raw_candidates:
        dup = False
        for _, pcx, pcy, pr in pruned:
            if math.hypot(cx - pcx, cy - pcy) < 0.35 * min(r, pr) and abs(r - pr) < 0.22 * max(r, pr):
                dup = True
                break
        if not dup:
            pruned.append((sc, cx, cy, r))
        if len(pruned) >= 85:
            break

    # Full-resolution verification: boundary contrast + interior homogeneity + color match + wall consistency!
    box_lab_u8 = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2LAB)
    box_lab = box_lab_u8 if HAS_NUMBA_VISION else box_lab_u8.astype(np.float32)
    box_hsv = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2HSV)
    cos36 = _COS36
    sin36 = _SIN36

    verified: List[Tuple[float, Orb]] = []
    for hough_sc, cx, cy, r in pruned:
        # Refine center & radius slightly using full-res Lab boundary contrast
        if HAS_NUMBA_VISION:
            best_cx, best_cy, best_r, b_contrast, out_diff_frac = _verify_and_refine_box_orb_nb(
                box_lab, fg_full, cx, cy, r, cos36, sin36
            )
        else:
            best_cx, best_cy, best_r, b_contrast, out_diff_frac = _verify_and_refine_box_orb(
                box_lab, fg_full, cx, cy, r, cos36, sin36
            )
        # Must have real boundary contrast (eliminates fake smaller circles inside big orbs!)
        if out_diff_frac < 0.62 or b_contrast < 16.0:
            continue

        # Check foreground fill at full resolution
        r_check = best_r * 0.85
        ix = np.clip(np.round(best_cx + r_check * cos36).astype(int), 0, bw - 1)
        iy = np.clip(np.round(best_cy + r_check * sin36).astype(int), 0, bh - 1)
        # Also sample inner ring 0.45r
        ix2 = np.clip(np.round(best_cx + 0.45 * best_r * cos36).astype(int), 0, bw - 1)
        iy2 = np.clip(np.round(best_cy + 0.45 * best_r * sin36).astype(int), 0, bh - 1)
        fg_fill = 0.5 * float((fg_full[iy, ix] > 0).mean()) + 0.5 * float((fg_full[iy2, ix2] > 0).mean())
        if fg_fill < 0.86:
            continue

        # Classify color signature (in box_bgr coordinates, reusing precomputed HSV & Lab!)
        sig = extract_orb_signature(box_bgr, best_cx, best_cy, best_r, img_hsv=box_hsv, img_lab=box_lab)
        lv, col_sc = classify_orb_level(sig, layout, allowed_levels=list(range(1, 11)), obs_r=best_r)
        if col_sc < 0.22:
            continue

        # Compute interior color consistency (penalizes fake huge circles enclosing multiple different-colored orbs!)
        # For Lv9 (rainbow), color variance is naturally higher, so relax variance penalty for Lv9.
        rad_pen = 0.0
        exp_r = layout.radii.get(lv, best_r)
        rel_r_err = abs(best_r - exp_r) / max(exp_r, 1.0)
        if lv in layout.known_exact_levels:
            if rel_r_err > 0.20:
                continue  # reject impossible radius for known-exact level
            rad_pen = 0.45 * rel_r_err
        else:
            if rel_r_err > 0.42:
                rad_pen = 0.50 * rel_r_err

        # Combined verification score
        total_sc = (
            0.35 * min(1.0, hough_sc)
            + 0.30 * out_diff_frac
            + 0.20 * min(1.0, b_contrast / 55.0)
            + 0.45 * col_sc
            + 0.15 * fg_fill
            - rad_pen
        )
        # Mild tie-breaker favoring accurate fit over fragments
        verified.append((total_sc, Orb(x=best_cx + x1, y=best_cy + y1, r=best_r, level=lv, score=total_sc)))

    # Non-overlapping greedy selection (best score first!)
    verified.sort(key=lambda t: t[0], reverse=True)
    accepted: List[Orb] = []
    for sc, orb in verified:
        conflict = False
        for a in accepted:
            d = math.hypot(orb.x - a.x, orb.y - a.y)
            # Two physical orbs cannot overlap significantly (allow 16% tolerance for slight perspective/bloom)
            if d < 0.82 * (orb.r + a.r):
                conflict = True
                break
        if not conflict:
            accepted.append(orb)

    # Zero-blindspot recovery for orbs near danger_y partially occluded by the brown '警戒 X.X秒' badge
    # or hovering top orb (exits in <0.3ms when no unexplained upper foreground blob exists!).
    _recover_occluded_danger_orbs(box_bgr, box_hsv, box_lab, fg_full, layout, top_local, accepted)

    # Optional radius refinement for newly seen higher levels (6..10) when cleanly detected
    if update_radii:
        for orb in accepted:
            if orb.level >= 6 and orb.score > 0.92:
                if orb.level not in layout.known_exact_levels:
                    layout.radii[orb.level] = float(orb.r)
                    layout.known_exact_levels.add(orb.level)
                elif abs(float(orb.r) - layout.radii[orb.level]) / max(layout.radii[orb.level], 1.0) < 0.04:
                    layout.radii[orb.level] = 0.95 * layout.radii[orb.level] + 0.05 * float(orb.r)

    return accepted


def _extract_unoccluded_signature(
    box_hsv: np.ndarray,
    box_lab: np.ndarray,
    valid_mask: np.ndarray,
    cx: float,
    cy: float,
    r: float,
) -> Optional[ColorSignature]:
    """Extract a rotation-invariant color signature using ONLY visible unoccluded foreground pixels."""
    bh, bw = box_hsv.shape[:2]
    x0 = max(0, int(cx - r - 2))
    y0 = max(0, int(cy - r - 2))
    x1 = min(bw, int(cx + r + 3))
    y1 = min(bh, int(cy + r + 3))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    ph, pw = y1 - y0, x1 - x0
    yy, xx = np.ogrid[:ph, :pw]
    dist = np.hypot(xx + x0 - cx, yy + y0 - cy)
    vpatch = valid_mask[y0:y1, x0:x1] > 0
    body_mask = (dist >= 0.16 * r) & (dist <= 0.88 * r) & vpatch
    rim_mask = (dist >= 0.62 * r) & (dist <= 0.90 * r) & vpatch
    if int(body_mask.sum()) < 40:
        body_mask = (dist <= 0.88 * r) & vpatch
    if int(body_mask.sum()) < 30:
        return None
    if int(rim_mask.sum()) < 15:
        rim_mask = body_mask

    hsv_patch = box_hsv[y0:y1, x0:x1]
    lab_patch = box_lab[y0:y1, x0:x1]
    body_hsv = hsv_patch[body_mask]
    body_lab = lab_patch[body_mask].astype(np.float32)
    rim_lab = lab_patch[rim_mask].astype(np.float32)

    h_vals = body_hsv[:, 0].astype(np.float32)
    s_vals = body_hsv[:, 1].astype(np.float32)
    v_vals = body_hsv[:, 2].astype(np.float32)

    sat_mask = (s_vals >= 50) & (v_vals >= 45)
    low_sat_mask = (s_vals < 50) & (v_vals >= 45)

    hue_hist, _ = np.histogram(h_vals[sat_mask], bins=30, range=(0, 180))
    hue_hist = hue_hist.astype(np.float32)
    hue_hist = 0.2 * np.roll(hue_hist, -1) + 0.6 * hue_hist + 0.2 * np.roll(hue_hist, 1)
    low_hist, _ = np.histogram(v_vals[low_sat_mask], bins=4, range=(45, 256))
    low_hist = low_hist.astype(np.float32) * 1.35

    hist = np.concatenate([hue_hist, low_hist])
    norm = float(np.linalg.norm(hist))
    if norm > 1e-6:
        hist = hist / norm

    ang = h_vals * (2.0 * math.pi / 180.0)
    w = np.maximum(s_vals - 20.0, 0.0)
    w_sum = float(w.sum())
    if w_sum > 1e-3:
        sin_m = float(np.sum(np.sin(ang) * w) / w_sum)
        cos_m = float(np.sum(np.cos(ang) * w) / w_sum)
        r_len = min(0.999999, max(1e-6, math.hypot(sin_m, cos_m)))
        hue_mean = (math.atan2(sin_m, cos_m) % (2.0 * math.pi)) * 180.0 / (2.0 * math.pi)
        hue_disp = math.sqrt(-2.0 * math.log(r_len))
    else:
        hue_mean = 0.0
        hue_disp = 2.0

    return ColorSignature(
        level=0,
        hist=hist,
        lab_mean=body_lab.mean(axis=0),
        rim_lab=rim_lab.mean(axis=0),
        mean_s=float(s_vals.mean()),
        mean_v=float(v_vals.mean()),
        hue_mean=hue_mean,
        hue_disp=hue_disp,
    )


def _recover_occluded_danger_orbs(
    box_bgr: np.ndarray,
    box_hsv: np.ndarray,
    box_lab: np.ndarray,
    fg_full: np.ndarray,
    layout: GameLayout,
    top_local: Optional[Orb],
    accepted: List[Orb],
) -> None:
    """
    Recover settled/rising orbs near danger_y that were partially occluded by the
    brown '警戒线 / 警戒 X.X秒' badge or hovering top orb (and therefore missed by full-ring FFT).
    Exits in <0.3ms when no unexplained upper-zone foreground blob exists.
    """
    bh, bw = fg_full.shape[:2]
    x1, y1 = layout.x1, layout.y1
    dy = layout.danger_y - y1
    y_lim = min(bh, dy + 230)
    if y_lim <= 40:
        return

    res = fg_full[:y_lim, :].copy()
    for o in accepted:
        ox = o.x - x1
        oy = o.y - y1
        if oy - o.r < y_lim + 20:
            cv2.circle(res, (int(round(ox)), int(round(oy))), int(math.ceil(o.r + 4.0)), 0, -1)

    if int(cv2.countNonZero(res)) < 550:
        return

    res = cv2.morphologyEx(res, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if int(cv2.countNonZero(res)) < 550:
        return

    # Build explicit occluder mask: brown 警戒线/倒计时 pill + hovering top orb
    occl = np.zeros((y_lim, bw), dtype=np.uint8)
    by0 = max(0, dy - 28)
    by1 = min(y_lim, dy + 28)
    bx0 = int(bw * 0.35)
    bx1 = int(bw * 0.65)
    occl[by0:by1, bx0:bx1] = 255
    # Erase the brown pill interior from `res` BEFORE finding components so changing '警戒 1.0秒'
    # text pixels NEVER spawn a ghost Lv1 orb on top of the badge!
    res[by0:by1, bx0:bx1] = 0
    if int(cv2.countNonZero(res)) < 550:
        return
    if top_local is not None:
        cv2.circle(
            occl,
            (int(round(top_local.x)), int(round(top_local.y))),
            int(math.ceil(top_local.r + 4.0)),
            255,
            -1,
        )
    occl_near = cv2.dilate(occl, np.ones((25, 25), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(res)
    if num <= 1:
        return

    valid_fg = np.where((fg_full[:y_lim, :] > 0) & (occl == 0), np.uint8(255), np.uint8(0))
    # Full-height valid mask so color extraction works if orb extends slightly below y_lim
    valid_full = fg_full.copy()
    valid_full[:y_lim, :][occl > 0] = 0

    cos_a = _COS36
    sin_a = _SIN36

    # Process largest unoccluded residual blobs FIRST so when the '警戒 X.X秒' pill slices a
    # large Lv5/Lv6 orb into a tiny top sliver + huge bottom semicircle, the true full-width
    # Lv5/Lv6 is recovered first instead of a false smaller Lv3 fitting the top sliver!
    comp_order = sorted(range(1, num), key=lambda idx: -int(stats[idx, cv2.CC_STAT_AREA]))
    for ci in comp_order:
        cx0, cy0, cw, ch, carea = stats[ci]
        if carea < 550 or cw < 22 or ch < 14:
            continue
        comp_mask = (labels == ci)
        # Only recover blobs that actually touch an occluder (badge / top orb) OR cross near danger_y!
        touches_occl = bool(np.any(comp_mask & (occl_near > 0)))
        near_danger = cy0 <= dy + 28
        if not (touches_occl or near_danger):
            continue
        if (not touches_occl) and carea < 850:
            continue

        # Sample points inside this residual blob to score coverage quickly
        ys_c, xs_c = np.where(comp_mask)
        if len(xs_c) > 300:
            step_s = max(1, len(xs_c) // 300)
            xs_s = xs_c[::step_s].astype(np.float64)
            ys_s = ys_c[::step_s].astype(np.float64)
        else:
            xs_s = xs_c.astype(np.float64)
            ys_s = ys_c.astype(np.float64)

        best_cand = None
        best_total = -1e9

        for lv in range(1, 9):
            r = float(layout.radii.get(lv, 0.0))
            if r < 20.0:
                continue
            orb_area = math.pi * r * r
            if cw > 2.30 * r or ch > 2.30 * r:
                continue
            min_area_frac = 0.08 if touches_occl else 0.14
            if carea < min_area_frac * orb_area or carea > 1.25 * orb_area:
                continue

            # Anchor candidates covering top-occluded, bottom-occluded, center-sliced, and side-occluded crescents
            anchors = [
                (cx0 + 0.5 * cw, cy0 + ch - r),   # bottom arc visible (under badge or under TOP!)
                (cx0 + 0.5 * cw, cy0 + r),        # top arc visible
                (cx0 + 0.5 * cw, cy0 + 0.5 * ch), # center / middle sliced
                (cx0 + r, cy0 + 0.5 * ch),        # left arc visible
                (cx0 + cw - r, cy0 + 0.5 * ch),   # right arc visible
            ]
            best_geo = -1e9
            best_pos = None
            for ax0, ay0 in anchors:
                for dx in (-14.0, 0.0, 14.0):
                    for dy_o in (-14.0, 0.0, 14.0):
                        tx = ax0 + dx
                        ty = ay0 + dy_o
                        if tx - r < -10.0 or tx + r > bw + 10.0 or ty + r > bh + 10.0 or ty - r < -r * 0.55:
                            continue
                        # Never mis-recover the hovering top spawn orb itself, while STILL allowing recovery of a
                        # settled danger-zone orb sitting directly underneath a large TOP Lv5! (Batch #34 G3 M158)
                        if top_local is not None:
                            if math.hypot(tx - top_local.x, ty - top_local.y) < 0.42 * (r + top_local.r):
                                continue
                            if ty < (layout.spawn_y - y1) + 42.0:
                                continue
                        # Must not overlap already accepted orbs
                        overlap_bad = False
                        for ao in accepted:
                            if math.hypot(tx - (ao.x - x1), ty - (ao.y - y1)) < 0.78 * (r + ao.r):
                                overlap_bad = True
                                break
                        if overlap_bad:
                            continue

                        # Coverage of residual blob points
                        d2 = (xs_s - tx) ** 2 + (ys_s - ty) ** 2
                        cover = float((d2 <= (1.06 * r) ** 2).mean())
                        if cover < 0.68:
                            continue

                        # Check unoccluded perimeter & inner ring fill
                        vis_n = 0
                        fg_ok = 0
                        edge_ok = 0
                        for k in range(36):
                            ix = int(round(tx + 0.86 * r * cos_a[k]))
                            iy = int(round(ty + 0.86 * r * sin_a[k]))
                            if ix < 0 or ix >= bw or iy < 0 or iy >= bh:
                                continue
                            if iy < y_lim and occl[iy, ix] > 0:
                                continue
                            vis_n += 1
                            if fg_full[iy, ix] > 0:
                                fg_ok += 1
                                ox = int(round(tx + 1.07 * r * cos_a[k]))
                                oy = int(round(ty + 1.07 * r * sin_a[k]))
                                if ox < 0 or ox >= bw or oy < 0 or oy >= bh:
                                    edge_ok += 1
                                elif oy < y_lim and occl[oy, ox] > 0:
                                    edge_ok += 1
                                elif fg_full[oy, ox] == 0:
                                    edge_ok += 1
                                else:
                                    dl = float(box_lab[iy, ix, 0]) - float(box_lab[oy, ox, 0])
                                    da = float(box_lab[iy, ix, 1]) - float(box_lab[oy, ox, 1])
                                    db = float(box_lab[iy, ix, 2]) - float(box_lab[oy, ox, 2])
                                    if dl * dl + da * da + db * db > 22.0 * 22.0:
                                        edge_ok += 1
                        if vis_n < 8:
                            continue
                        vis_fill = fg_ok / float(vis_n)
                        vis_edge = edge_ok / float(vis_n)
                        if vis_fill < 0.76 or vis_edge < 0.50:
                            continue
                        geo_sc = 0.45 * cover + 0.35 * vis_fill + 0.20 * vis_edge
                        if geo_sc > best_geo:
                            best_geo = geo_sc
                            best_pos = (tx, ty, vis_fill, vis_edge, cover)

            if best_pos is None:
                continue
            tx, ty, vis_fill, vis_edge, cover = best_pos
            sig = _extract_unoccluded_signature(box_hsv, box_lab, valid_full, tx, ty, r)
            if sig is None:
                continue
            col_sc = score_signature_match(
                sig, layout.signatures[lv], obs_r=r, expected_r=r, r_exact=True
            )
            if col_sc < 0.25:
                continue
            # Also check it's not a dramatically wrong color match vs best unconstrained level
            best_any_lv, best_any_sc = classify_orb_level(sig, layout, allowed_levels=list(range(1, 9)), obs_r=None)
            color_pen = 0.0 if best_any_lv == lv else max(0.0, best_any_sc - col_sc) * 1.10
            tot = 0.55 * col_sc + 0.35 * best_geo + 0.15 * cover - color_pen
            if tot > best_total:
                best_total = tot
                best_cand = Orb(x=tx + x1, y=ty + y1, r=r, level=lv, score=float(tot))

        if best_cand is not None and best_total >= 0.42:
            accepted.append(best_cand)


def _verify_and_refine_box_orb(
    box_lab: np.ndarray,
    fg_full: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    cos_a: np.ndarray,
    sin_a: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    """
    Locally refine (cx, cy, r) to maximize perimeter contrast in Lab space:
    every point on the outer ring (1.09r) should EITHER be outside the play box wall,
    background (fg==0), OR differ strongly in Lab color from the inner ring (0.85r)!
    Returns (best_cx, best_cy, best_r, mean_contrast, out_diff_fraction).
    """
    bh, bw = box_lab.shape[:2]

    def eval_circle(tx: float, ty: float, tr: float) -> Tuple[float, float, float]:
        # Check walls: circle shouldn't go far past walls
        if tx - tr < -10 or tx + tr > bw + 10 or ty + tr > bh + 10 or ty - tr < -10:
            return -1e6, 0.0, 0.0

        ix = np.clip(np.round(tx + 0.92 * tr * cos_a).astype(int), 0, bw - 1)
        iy = np.clip(np.round(ty + 0.92 * tr * sin_a).astype(int), 0, bh - 1)

        ox_f = tx + 1.05 * tr * cos_a
        oy_f = ty + 1.05 * tr * sin_a
        out_of_wall = (ox_f < 0) | (ox_f >= bw) | (oy_f < 0) | (oy_f >= bh)
        ox = np.clip(np.round(ox_f).astype(int), 0, bw - 1)
        oy = np.clip(np.round(oy_f).astype(int), 0, bh - 1)

        in_lab = box_lab[iy, ix]
        out_lab = box_lab[oy, ox]
        lab_diff = np.linalg.norm(in_lab - out_lab, axis=1)

        # Points outside wall count as strong wall boundary (contrast=65)
        is_bg_out = (fg_full[oy, ox] == 0)
        eff_diff = np.where(out_of_wall, 65.0, np.where(is_bg_out, np.maximum(lab_diff, 55.0), lab_diff))

        # Penalize if inner ring itself is on background!
        in_fg_ok = (fg_full[iy, ix] > 0)
        eff_diff = np.where(in_fg_ok, eff_diff, -40.0)

        out_diff_frac = float(((eff_diff > 22.0) & in_fg_ok).mean())
        mean_c = float(np.clip(eff_diff, -40.0, 90.0).mean())
        # Objective favors both high fraction of distinct perimeter AND sharp contrast
        obj = mean_c * (0.4 + 0.6 * out_diff_frac)
        return obj, mean_c, out_diff_frac

    best_obj, best_c, best_frac = eval_circle(cx, cy, r)
    best_x, best_y, best_r = cx, cy, r

    # Coarse-to-fine coordinate search (handles up to 15px full-res refinement cleanly)
    for step in (6.0, 3.0, 1.2):
        improved = True
        iters = 0
        while improved and iters < 4:
            improved = False
            iters += 1
            for dx, dy, dr in (
                (step, 0, 0), (-step, 0, 0),
                (0, step, 0), (0, -step, 0),
                (0, 0, step), (0, 0, -step),
            ):
                nr = max(18.0, best_r + dr)
                obj, mc, frac = eval_circle(best_x + dx, best_y + dy, nr)
                if obj > best_obj + 0.3:
                    best_obj, best_c, best_frac = obj, mc, frac
                    best_x, best_y, best_r = best_x + dx, best_y + dy, nr
                    improved = True

    return best_x, best_y, best_r, best_c, best_frac


def draw_debug_overlay(
    img_bgr: np.ndarray,
    layout: GameLayout,
    orbs: List[Orb],
    top_orb: Optional[Orb],
    next_info: Optional[Tuple[int, float, float]],
    recommended_x: Optional[float] = None,
) -> np.ndarray:
    """Draw a crystal-clear annotated visualization of detected layout, orbs, and drop target."""
    vis = img_bgr.copy()

    # Play box & danger line
    cv2.rectangle(vis, (layout.x1, layout.y1), (layout.x2, layout.y2), (0, 255, 255), 3)
    cv2.line(vis, (layout.x1, layout.danger_y), (layout.x2, layout.danger_y), (0, 0, 255), 2)

    # Next & Legend boxes
    cv2.rectangle(vis, layout.next_box[:2], layout.next_box[2:], (255, 200, 0), 2)
    cv2.rectangle(vis, layout.legend_box[:2], layout.legend_box[2:], (255, 200, 0), 2)

    # Legend centers
    for lv, (lx, ly, lr) in layout.legend_centers.items():
        cv2.circle(vis, (int(lx), int(ly)), int(lr), (0, 255, 0), 2)
        cv2.putText(vis, f"L{lv}", (int(lx - 14), int(ly + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Next orb label
    if next_info is not None:
        nlv, nsc, nr = next_info
        cv2.putText(
            vis,
            f"NEXT: Lv{nlv} ({nsc:.2f})",
            (layout.next_box[0] + 15, layout.next_box[1] + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
        )

    # Top waiting orb
    if top_orb is not None:
        cv2.circle(vis, (int(top_orb.x), int(top_orb.y)), int(top_orb.r), (0, 255, 255), 3)
        cv2.putText(
            vis,
            f"TOP Lv{top_orb.level} r={top_orb.r:.0f}",
            (int(top_orb.x - 65), max(30, int(top_orb.y - top_orb.r - 10))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

    # Board orbs
    for orb in orbs:
        cv2.circle(vis, (int(round(orb.x)), int(round(orb.y))), int(round(orb.r)), (0, 255, 0), 3)
        cv2.circle(vis, (int(round(orb.x)), int(round(orb.y))), 4, (0, 0, 255), -1)
        label = f"Lv{orb.level}"
        cv2.putText(
            vis,
            label,
            (int(orb.x - 24), int(orb.y + 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 0),
            5,
        )
        cv2.putText(
            vis,
            label,
            (int(orb.x - 24), int(orb.y + 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 120),
            2,
        )

    # Recommended drop line
    if recommended_x is not None:
        rx = int(round(recommended_x))
        cv2.line(vis, (rx, layout.y1), (rx, layout.y2), (255, 0, 255), 3)
        cv2.putText(
            vis,
            f"DROP x={rx}",
            (max(layout.x1 + 5, rx - 60), layout.y1 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 255),
            2,
        )

    return vis
