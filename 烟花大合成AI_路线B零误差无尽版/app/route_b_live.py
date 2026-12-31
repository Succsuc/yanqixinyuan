"""
route_b_live.py
Route-B Live Microsoft Edge Full-Auto Controller for 4399 造梦无双 · 焰启新元 (烟花大合成).
Architecture (100% independently built on bit-exact Official v6 physics):
  1. Move 0 Hover Calibration: non-destructive 4-point hover probe measures exact Cocos stage
     `(center_x, stage_scale, cursor_bias_px)` to ~0.1 px before dropping a single ball!
  2. Moves 0..14 (Blind Prefix): Official-v6 dual-ValueNet blind search plays 15 integer-pixel
     moves while observing & cross-verifying the first 16-17 ball levels.
  3. Move 15 Seed Lock & Sub-Pixel Digital-Twin Calibration (~0.15s):
     - 24-core Numba LCG cracker recovers exact 32-bit seed (~50ms, 1-mismatch tolerant + ball-16 verified).
     - Micro-grid replays the exact 15 clicked pixels on OfficialSimV6(seed) against live Move-15 Vision
       to lock `(center_x, stage_scale)` to sub-pixel accuracy.
  4. Full-Game Integer-Pixel-Quantized Official-v6 Beam Planning (~45-75s for 15,000-20,000 pts):
     - Every drop snaps to valid integer physical screen pixels with gentle anti-apex guard (`apex_safe_u=2.5`)
       and automatic checkpoint backtracking (`B=32 -> 48 -> 72 -> 96`).
  5. Closed-Loop Live Execution + Auto Drift Recovery + 2.0s Rescue Failsafe:
     - Verifies `top.level`, live score, and board alignment after every move.
     - Aligned -> 0 ms think time, instant integer-pixel click!
     - Genuine drift -> re-syncs OfficialSimV6 from live Vision and runs Vanish-Checkpointed Mode-B1
       recovery (~6-15s) automatically!
     - Emergency 2.0s countdown -> immediate battle-tested live `ai.choose_rescue_move` takeover!
"""
from __future__ import annotations

import argparse
from collections import deque
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from numba import njit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import ai
import bot
import controller
import hud
import vision
import official_sim_nb as off
import official_v6_fast as ov6
import official_v6_heur as ovh
import official_gm_search as ogs
import lcg_cracker_nb as lcg
import off_v6_beam_planner as bp

NMAX = 64
SMAX = 16
W_V = ov6.W_VIEW
H_V = ov6.H_VIEW
RADII_V = ov6.RADII_VIEW
LOGS_DIR = os.path.join(BASE_DIR, "logs")
RADII_CACHE = os.path.join(BASE_DIR, "calibrated_radii.json")
EMPTY_REF = os.path.join(BASE_DIR, "empty_box_ref.png")


@njit(cache=True, nogil=True)
def _deoverlap_vision_board_nb(bx, by, br, blv, binvm, bn):
    """Resting-state de-overlap in canonical W=941 Y-down coordinates."""
    for _it in range(10):
        moved = False
        for i in range(bn):
            for j in range(i + 1, bn):
                dx = bx[j] - bx[i]
                dy = by[j] - by[i]
                d2 = dx * dx + dy * dy
                target_d = (br[i] + br[j] + 0.55) if blv[i] == blv[j] else (br[i] + br[j] + 0.20)
                if d2 < target_d * target_d and d2 > 1e-6:
                    d = math.sqrt(d2)
                    ov = target_d - d
                    nx = dx / d; ny = dy / d
                    wi = binvm[i]; wj = binvm[j]
                    if by[i] + br[i] >= H_V - 10.0 and blv[i] >= 7:
                        wi *= 0.15
                    if by[j] + br[j] >= H_V - 10.0 and blv[j] >= 7:
                        wj *= 0.15
                    wsum = wi + wj
                    if wsum > 1e-12:
                        fi = ov * (wi / wsum)
                        fj = ov * (wj / wsum)
                        bx[i] -= nx * fi; by[i] -= ny * fi
                        bx[j] += nx * fj; by[j] += ny * fj
                        moved = True
        for i in range(bn):
            wr = ov6.WALL_RADII_VIEW[blv[i]]
            if bx[i] < wr:
                bx[i] = wr
            elif bx[i] > W_V - wr:
                bx[i] = W_V - wr
            if by[i] > H_V - wr:
                by[i] = H_V - wr
        if not moved:
            break


class EdgeStageTransform:
    """Exact linear mapping between Win32 physical screen pixels and official YanQiXinYuanRound coords."""

    def __init__(self, layout: vision.GameLayout, hwnd: Optional[int] = None):
        # Official geometry: width=526 (x in [-263, +263]), bottom=-315, warningY=+250 (height=565)
        scale_y = float(layout.y2 - layout.danger_y) / 565.0
        scale_x = float(layout.box_w) / 526.0
        self.scale = scale_y if abs(scale_y - scale_x) / max(1e-6, scale_x) < 0.025 else scale_x
        self.center_x = 0.5 * float(layout.x1 + layout.x2)
        self.floor_y = float(layout.y2)
        self.cursor_bias_px = 0.0
        self.x1_safe = layout.x1 + 8
        self.x2_safe = layout.x2 - 8

        # Detect Windows DPI scaling! At 150% DPI (144 DPI, DPR=1.5), Chromium truncates clientX
        # to integer CSS pixels (sawtooth 0/-1/-0.5px error unless physical px is a multiple of 3!).
        # Snapping clicks to exact integer-CSS physical stride eliminates 100% of DPR sawtooth jitter!
        import ctypes
        try:
            dpi = ctypes.windll.user32.GetDpiForWindow(hwnd) if hwnd else ctypes.windll.user32.GetDpiForSystem()
        except Exception:
            dpi = 96
        self.dpr = float(dpi) / 96.0
        if abs(self.dpr - 1.5) < 0.02:
            self.px_step = 3  # 3 physical px == 2 exact integer CSS px!
        elif abs(self.dpr - 1.25) < 0.02:
            self.px_step = 5  # 5 physical px == 4 exact integer CSS px!
        elif abs(self.dpr - 1.75) < 0.02:
            self.px_step = 7  # 7 physical px == 4 exact integer CSS px!
        else:
            self.px_step = 1
        self.px_phase = 0  # phase mod px_step where CSS pixel aligns with physical pixel
        self.lattice_scales: List[float] = []
        self.hover_center_x: Optional[float] = None
        self.hover_lim_x: Optional[float] = None
        self.hover_L: Optional[float] = None
        self.hover_R: Optional[float] = None
        self.hover_lattice_locked: bool = False

    def build_cocos_scale_lattice(self, ref_scale: float, canvas_h_phys: Optional[int] = None) -> List[float]:
        """
        Cocos Creator scales YanQiXinYuanView by exact integer CSS canvas height:
            scale_phys = (H_css * DPR) / 750.0   (or W_css * DPR / 1334.0 on narrow viewports).
        Because 1px wall-clamp discretization shifts naive `(R-L)/(2*lim_x)` by +-0.001 (enough to
        cause chaotic divergence by Move 15-50!), snapping to the exact CSS-pixel lattice eliminates
        100% of scale discretization error (verified 345/345 + 671/671 + 789/789 consecutive zero-drift live moves!).
        """
        dpr = max(0.5, float(self.dpr))
        cands: List[float] = []
        # Primary lattice: exact integer CSS canvas heights around measured visible height / ref_scale
        h_css_seeds = [int(round(ref_scale * 750.0 / dpr))]
        if canvas_h_phys is not None and canvas_h_phys > 300:
            # Windows taskbar can overlap bottom 1px of maximized canvas -> include ceil & round
            h_css_seeds.append(int(math.ceil(float(canvas_h_phys) / dpr)))
            h_css_seeds.append(int(round(float(canvas_h_phys) / dpr)))
        seen_h = set()
        for h0 in h_css_seeds:
            for dh in (0, 1, -1, 2, -2, 3, -3):
                hc = h0 + dh
                if hc > 200 and hc not in seen_h:
                    seen_h.add(hc)
                    cands.append((float(hc) * dpr) / 750.0)
        # Only add width-constrained CSS lattice when canvas height wasn't cleanly measured
        # (prevents spurious W/1334 values like 1.80585 from ever hijacking height-locked 1.80400!)
        if canvas_h_phys is None:
            w0 = int(round(ref_scale * 1334.0 / dpr))
            for dw in (0, 1, -1, 2, -2):
                wc = w0 + dw
                if wc > 300:
                    sc_w = (float(wc) * dpr) / 1334.0
                    if all(abs(sc_w - c) > 1e-6 for c in cands):
                        cands.append(sc_w)
        # Sort by distance to ref_scale (with tie-break favoring exact visible canvas height)
        if canvas_h_phys is not None and canvas_h_phys > 300:
            h_est = float(canvas_h_phys) / dpr
            cands.sort(key=lambda s: (abs(s - ref_scale) + 0.00025 * abs((s * 750.0 / dpr) - (h_est + 0.5))))
        else:
            cands.sort(key=lambda s: abs(s - ref_scale))
        self.lattice_scales = cands
        return cands

    def snap_click_px(self, px_f: float) -> int:
        st = self.px_step
        if st > 1:
            px = int(round((px_f - self.px_phase) / float(st))) * st + self.px_phase
        else:
            px = int(round(px_f))
        if px < self.x1_safe:
            px = ((self.x1_safe - self.px_phase + st - 1) // st) * st + self.px_phase
        if px > self.x2_safe:
            px = ((self.x2_safe - self.px_phase) // st) * st + self.px_phase
        return px

    def official_to_click_px(self, x_off: float) -> int:
        return self.snap_click_px(self.center_x + x_off * self.scale - self.cursor_bias_px)

    def click_px_to_official(self, px: int) -> float:
        x_off = ((float(px) + self.cursor_bias_px) - self.center_x) / self.scale
        return max(-263.0, min(263.0, x_off))

    def snap_official(self, x_off: float) -> Tuple[int, float]:
        px = self.official_to_click_px(x_off)
        return px, self.click_px_to_official(px)

    def screen_to_official_xy(self, sx: float, sy: float) -> Tuple[float, float]:
        xo = (sx - self.center_x) / self.scale
        yo = (self.floor_y - sy) / self.scale - 315.0
        return xo, yo

    def official_to_screen_xy(self, xo: float, yo: float) -> Tuple[float, float]:
        sx = self.center_x + xo * self.scale
        sy = self.floor_y - (yo + 315.0) * self.scale
        return sx, sy


def _detect_aim_line_x(frm: np.ndarray, layout: vision.GameLayout) -> Optional[float]:
    """
    Measure exact X of the vertical dashed gold aim line inside the empty dark-navy play box!
    Zero border clipping (unlike detect_top_orb's mx=30 crop) and zero orb halo error -> +-0.5px!
    Works identically on both 2560x1600 and 1920x1080.
    """
    y0 = min(layout.y2 - max(60, int(layout.box_h * 0.10)), layout.danger_y + max(45, int(layout.box_h * 0.075)))
    y1 = layout.y2 - max(35, int(layout.box_h * 0.05))
    x0 = layout.x1 + max(8, int(layout.box_w * 0.012))
    x1 = layout.x2 - max(8, int(layout.box_w * 0.012))
    if y1 <= y0 + 50 or x1 <= x0 + 140:
        return None
    strip = frm[y0:y1, x0:x1].astype(np.float32)
    diff = np.linalg.norm(strip - layout.bg_bgr.astype(np.float32), axis=2)
    # Dashed line is bright on ~50% of rows at a single column (width 1-3px)
    col_hits = np.mean(diff > 35.0, axis=0)
    best_i = int(np.argmax(col_hits))
    if col_hits[best_i] < 0.20:
        return None
    # Sub-pixel centroid across +/-3 px around peak
    lo = max(0, best_i - 3)
    hi = min(len(col_hits), best_i + 4)
    w = np.maximum(0.0, col_hits[lo:hi] - 0.08)
    wsum = float(np.sum(w))
    if wsum <= 1e-6:
        return float(x0 + best_i)
    xs = np.arange(lo, hi, dtype=np.float64) + float(x0)
    return float(np.sum(xs * w) / wsum)


def _measure_canvas_height_phys(frm: np.ndarray, layout: vision.GameLayout) -> Optional[int]:
    """
    Measure visible game canvas physical height (below browser/page white bar to above taskbar).
    Uses watermark-free columns just outside the play box and requires >=6 consecutive uniform
    header/taskbar rows so in-game text/snow never causes false triggers on 2560x1600 or 1920x1080!
    """
    H, W = frm.shape[:2]
    # Sample 3 watermark-free columns right outside the play box (avoids HUD on far-left & version text on far-right!)
    cand_xs = [
        layout.x2 + max(25, int(layout.box_w * 0.06)),
        layout.x2 + max(60, int(layout.box_w * 0.16)),
        max(10, layout.x1 - max(25, int(layout.box_w * 0.06))),
    ]
    cand_xs = [cx for cx in cand_xs if 5 <= cx < W - 5]
    if not cand_xs:
        return None

    top_ys: List[int] = []
    bot_ys: List[int] = []
    for col_x in cand_xs:
        col = frm[:, col_x, :].astype(np.int16)
        # Walk UP from layout.y1 to find >=5 consecutive uniform white/gray header or dark chrome rows
        for y in range(max(6, layout.y1 - 8), 10, -1):
            b, g, r = int(col[y, 0]), int(col[y, 1]), int(col[y, 2])
            is_white_hdr = (b > 220 and g > 220 and r > 220 and abs(b - r) < 12)
            is_dark_hdr = (max(b, g, r) < 62 and abs(b - r) < 12 and abs(b - g) < 12)
            if is_white_hdr or is_dark_hdr:
                seg = col[max(0, y - 5):y + 1]
                if int(np.max(np.abs(seg - col[y]))) <= 16:
                    top_ys.append(y + 1)
                    break
        # Walk DOWN from layout.y2 to find >=8 consecutive uniform taskbar rows (Dark OR Light Windows theme!)
        for y in range(min(H - 10, layout.y2 + max(10, int(layout.box_h * 0.015))), H - 8):
            b, g, r = int(col[y, 0]), int(col[y, 1]), int(col[y, 2])
            is_dark_tb = (max(b, g, r) < 110 and abs(b - r) < 22 and abs(b - g) < 22)
            is_light_tb = (min(b, g, r) > 218 and abs(b - g) < 10 and abs(g - r) < 10 and abs(b - r) < 10)
            if is_dark_tb or is_light_tb:
                seg = col[y:min(H, y + 8)]
                # Real taskbar is a flat/smooth bar, not snowy artwork or version text
                if int(np.max(np.abs(seg - col[y]))) <= 20:
                    bot_ys.append(y)
                    break

    top_y = int(round(float(np.median(top_ys)))) if top_ys else None
    bot_y = int(round(float(np.median(bot_ys)))) if bot_ys else None

    # Cross-check with exact Win32 SPI_GETWORKAREA when frame matches live primary monitor
    sw, sh = controller.get_screen_size()
    if H == sh and W == sw:
        wa_bot = controller.get_work_area_bottom()
        if bot_y is None and wa_bot > layout.y2 + 10:
            bot_y = wa_bot
        elif bot_y is not None and abs(bot_y - wa_bot) <= 4:
            bot_y = wa_bot
    if top_y is not None and bot_y is not None and bot_y > top_y + 350:
        return int(bot_y - top_y)
    return None


def calibrate_stage_by_hover(
    tf: EdgeStageTransform,
    layout: vision.GameLayout,
    top_lv: int,
    click_y: int,
    hwnd: int,
) -> None:
    """
    Non-destructive 4-point hover calibration at Move 0 (ZERO clicks!).
    Uses the crisp vertical dashed aim line inside the empty dark play box to measure exact
    left/right wall clamps `(scale, center_x)` AND `cursor_bias_px`, then snaps `scale` to
    the exact Cocos Creator CSS-pixel lattice `(H_css * DPR) / 750.0`!
    """
    rad_off = 15.0 + 9.0 * float(top_lv)
    lim_x = 263.0 - rad_off
    scale_init = tf.scale
    last_frm: Optional[np.ndarray] = None

    def _probe(px: int) -> Optional[float]:
        nonlocal last_frm
        controller.move_mouse_smooth(px, click_y, hwnd, duration=0.08, steps=5)
        bot.sleep_checked(0.14, hwnd=hwnd)
        frm = controller.capture_screen_bgr()
        last_frm = frm
        lx = _detect_aim_line_x(frm, layout)
        if lx is not None:
            return lx
        t = vision.detect_top_orb(frm, layout, update_radius=False)
        return float(t.x) if t is not None else None

    xl = _probe(layout.x1 + 10)
    xr = _probe(layout.x2 - 10)
    canvas_h_phys = _measure_canvas_height_phys(last_frm, layout) if last_frm is not None else None
    if xl is not None and xr is not None and xr > xl + 200.0:
        scale_meas = (xr - xl) / (2.0 * lim_x)
        cx_meas = 0.5 * (xl + xr)
        # Accept within +-8% of rough layout ratio (gold border trim makes layout.box_w ~1.5-2% larger than true Cocos scale!)
        if abs(scale_meas - scale_init) / scale_init < 0.08:
            tf.center_x = cx_meas
            tf.hover_center_x = cx_meas
            tf.hover_lim_x = lim_x
            tf.hover_L = xl
            tf.hover_R = xr
            # Build exact Cocos CSS-height lattice & pick the lattice candidate that matches L/R clamps!
            lat = tf.build_cocos_scale_lattice(scale_meas, canvas_h_phys=canvas_h_phys)
            consistent = [
                s for s in lat
                if abs((cx_meas - lim_x * s) - xl) <= 0.60 and abs((cx_meas + lim_x * s) - xr) <= 0.60
            ]
            if consistent:
                # Among wall-clamp-consistent lattice scales, prefer exact ceil(canvas_h_phys/DPR) if measured
                if canvas_h_phys is not None:
                    h_ceil = float(int(math.ceil(float(canvas_h_phys) / tf.dpr)))
                    consistent.sort(key=lambda s: abs((s * 750.0 / tf.dpr) - h_ceil))
                    tf.hover_lattice_locked = True
                tf.scale = consistent[0]
            else:
                tf.scale = scale_meas
            print(
                f"[HOVER-CALIB] Dashed-line wall clamps: L={xl:.2f} R={xr:.2f} (lim_x={lim_x:.0f}, canvas_h={canvas_h_phys}) -> "
                f"center_x={tf.center_x:.2f}, scale_raw={scale_meas:.5f} -> lattice_scale={tf.scale:.5f} (init={scale_init:.5f})",
                flush=True,
            )
        else:
            tf.build_cocos_scale_lattice(scale_init, canvas_h_phys=canvas_h_phys)
            print(
                f"[HOVER-CALIB] Wall scale {scale_meas:.5f} deviated >8% from {scale_init:.5f}; keeping init.",
                flush=True,
            )
    else:
        tf.build_cocos_scale_lattice(scale_init, canvas_h_phys=canvas_h_phys)

    # Probe cursor-to-heldOrb bias at px_step-aligned interior points (exact integer CSS pixels!)
    p1 = tf.snap_click_px(tf.center_x - min(144.0, 0.45 * lim_x * tf.scale))
    p2 = tf.snap_click_px(tf.center_x + min(144.0, 0.45 * lim_x * tf.scale))
    t1 = _probe(p1)
    t2 = _probe(p2)
    biases = []
    if t1 is not None and abs(t1 - p1) < 25.0:
        biases.append(t1 - float(p1))
    if t2 is not None and abs(t2 - p2) < 25.0:
        biases.append(t2 - float(p2))
    if biases:
        tf.cursor_bias_px = float(np.mean(biases))
        print(
            f"[HOVER-CALIB] DPR={tf.dpr:.2f} (stride={tf.px_step}px) Interior probes: "
            f"p1={p1}->line={t1}, p2={p2}->line={t2} -> cursor_bias={tf.cursor_bias_px:+.2f}px",
            flush=True,
        )


def _match_orbs_error_px(
    orbs: List[vision.Orb],
    sim: off.OfficialSimV6,
    tf: EdgeStageTransform,
) -> Tuple[bool, float, str]:
    """Compare live Vision orbs against OfficialSimV6 in screen pixels."""
    if len(orbs) != int(sim.n):
        return False, 999.0, f"n_diff({len(orbs)}!={int(sim.n)})"
    obs_lvs = sorted(o.level for o in orbs)
    sim_lvs = sorted(int(sim.lv[i]) for i in range(sim.n))
    if obs_lvs != sim_lvs:
        return False, 999.0, "lv_diff"
    used = [False] * len(orbs)
    max_err = 0.0
    for i in range(sim.n):
        slv = int(sim.lv[i])
        px, py = tf.official_to_screen_xy(float(sim.x[i]), float(sim.y[i]))
        best_j = -1
        best_d2 = 1e18
        for j, ob in enumerate(orbs):
            if used[j] or ob.level != slv:
                continue
            dx = ob.x - px
            dy = ob.y - py
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        if best_j < 0:
            return False, 999.0, "match_fail"
        used[best_j] = True
        d = math.sqrt(best_d2)
        if d > max_err:
            max_err = d
    return True, max_err, "ok"


def fine_tune_stage_and_build_twin(
    seed: int,
    clicked_pxs: List[int],
    live_orbs: List[vision.Orb],
    live_score: int,
    tf: EdgeStageTransform,
    hist_sn: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[Optional[off.OfficialSimV6], float]:
    """
    2-stage coarse-to-fine sub-pixel calibration of `(center_x, scale, floor_y)` against ALL 15
    historical `(score_m, n_m)` snapshots PLUS Move-15 live orb coordinates!
    """
    base_cx = tf.center_x
    base_sc = tf.scale
    best_sim = None
    best_hist_hits = -1
    best_err = 1e9
    best_params = (base_cx, base_sc, tf.floor_y)

    def _eval_grid(cx_vals, sc_vals):
        nonlocal best_sim, best_hist_hits, best_err, best_params
        for sc_try in sc_vals:
            for cx_try in cx_vals:
                sim = off.OfficialSimV6(seed)
                ok_all = True
                h_hits = 0
                for m_i, px in enumerate(clicked_pxs):
                    xo = max(-263.0, min(263.0, ((float(px) + tf.cursor_bias_px) - cx_try) / sc_try))
                    ok, _ = sim.drop_and_settle(xo, 1800)
                    if not ok or sim.ended != 0:
                        ok_all = False
                        break
                    if hist_sn is not None and m_i < len(hist_sn):
                        if int(sim.score) == hist_sn[m_i][0] and int(sim.n) == hist_sn[m_i][1]:
                            h_hits += 1
                if not ok_all:
                    continue
                if live_score > 0 and abs(int(sim.score) - live_score) > 25:
                    continue
                if len(live_orbs) != int(sim.n):
                    continue
                tf_tmp = EdgeStageTransform.__new__(EdgeStageTransform)
                tf_tmp.center_x = cx_try; tf_tmp.scale = sc_try
                tf_tmp.floor_y = tf.floor_y; tf_tmp.cursor_bias_px = tf.cursor_bias_px
                matched, _, _ = _match_orbs_error_px(live_orbs, sim, tf_tmp)
                if not matched:
                    continue
                fy_ests = []
                used = [False] * len(live_orbs)
                for i in range(sim.n):
                    slv = int(sim.lv[i])
                    px_i = cx_try + float(sim.x[i]) * sc_try
                    best_j = -1; best_dx = 1e18
                    for j, ob in enumerate(live_orbs):
                        if used[j] or ob.level != slv:
                            continue
                        dx = abs(ob.x - px_i)
                        if dx < best_dx:
                            best_dx = dx; best_j = j
                    if best_j >= 0:
                        used[best_j] = True
                        fy_ests.append(live_orbs[best_j].y + (float(sim.y[i]) + 315.0) * sc_try)
                fy_try = float(np.median(fy_ests)) if fy_ests else tf.floor_y
                if abs(fy_try - tf.floor_y) > 12.0:
                    fy_try = tf.floor_y
                tf_tmp.floor_y = fy_try
                matched2, merr, _ = _match_orbs_error_px(live_orbs, sim, tf_tmp)
                if matched2 and (h_hits > best_hist_hits or (h_hits == best_hist_hits and merr < best_err)):
                    best_hist_hits = h_hits
                    best_err = merr
                    best_sim = sim
                    best_params = (cx_try, sc_try, fy_try)

    n_hist = len(hist_sn) if hist_sn else 0
    # Pass 0: Exact hover-calibrated Cocos lattice scale at exact hover center_x!
    _eval_grid([base_cx], [base_sc])
    if best_sim is not None and best_err < 12.0:
        tf.center_x, tf.scale, tf.floor_y = best_params
        print(
            f"[TWIN-LOCK] EXACT Hover-Lattice Digital Twin LOCKED (Pass 0)! hist={best_hist_hits}/{n_hist} "
            f"max_err={best_err:.2f}px | sim_score={best_sim.score} vs live={live_score} | "
            f"center_x={tf.center_x:.2f} scale={tf.scale:.5f} floor_y={tf.floor_y:.2f}",
            flush=True,
        )
        return best_sim, best_err

    # If Move-0 Hover-Calib ALREADY locked exact height-lattice scale from BOTH canvas_h_phys AND wall clamps,
    # NEVER corrupt `tf.scale` with Pass 1/Pass 2 just because a blind move clicked mid-roll!
    # Keep exact `tf.scale` & `tf.center_x` untouched and cleanly sync Move-15 orbs from Vision instead!
    if getattr(tf, "hover_lattice_locked", False):
        print(
            f"[TWIN-LOCK] Preserving verified Hover-Lattice scale={base_sc:.5f} cx={base_cx:.2f} "
            f"(Pass 0 didn't exact-match Move 15, err={best_err:.1f}px); syncing Move-15 board from Vision.",
            flush=True,
        )
        return None, best_err

    # Pass 1: Search ALL discrete exact Cocos CSS-height/width lattice scales (e.g. H_css * DPR / 750.0)
    # at hover center_x first, then +-0.25/+-0.50px! Never skips exact integer-CSS scale like 1.80400!
    lat_scales = tf.lattice_scales if tf.lattice_scales else tf.build_cocos_scale_lattice(base_sc)
    _eval_grid([base_cx], lat_scales)
    if best_sim is None or best_err > 10.0:
        _eval_grid([base_cx + d for d in (-0.5, -0.25, 0.25, 0.5, -1.0, 1.0)], lat_scales[:7])
    if best_sim is not None and best_err < 12.0:
        tf.center_x, tf.scale, tf.floor_y = best_params
        print(
            f"[TWIN-LOCK] EXACT Cocos-Lattice Digital Twin LOCKED (Pass 1)! hist={best_hist_hits}/{n_hist} "
            f"max_err={best_err:.2f}px | sim_score={best_sim.score} vs live={live_score} | "
            f"center_x={tf.center_x:.2f} scale={tf.scale:.5f} floor_y={tf.floor_y:.2f}",
            flush=True,
        )
        return best_sim, best_err

    # Pass 2: Fallback continuous micro-grid only if discrete CSS lattice didn't lock
    if best_err > 12.0:
        _eval_grid(
            [base_cx + d for d in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)],
            [base_sc + d for d in (-0.004, -0.002, -0.001, -0.0005, 0.0005, 0.001, 0.002, 0.004)],
        )
    if best_err > 12.0:
        _eval_grid(
            [base_cx + d for d in (-4.0, -2.0, 0.0, 2.0, 4.0)],
            [base_sc + d for d in (-0.028, -0.020, -0.012, 0.012, 0.020)],
        )
    if best_sim is not None and best_err > 4.0:
        cx0, sc0, _ = best_params
        _eval_grid(
            [cx0 + d for d in (-0.75, -0.25, 0.0, 0.25, 0.75)],
            [sc0 + d for d in (-0.001, -0.0005, 0.0, 0.0005, 0.001)],
        )

    if best_sim is not None and best_err < 14.0:
        tf.center_x, tf.scale, tf.floor_y = best_params
        print(
            f"[TWIN-LOCK] EXACT Digital Twin LOCKED! hist={best_hist_hits}/{n_hist} max_err={best_err:.2f}px | "
            f"sim_score={best_sim.score} vs live={live_score} | "
            f"center_x={tf.center_x:.2f} scale={tf.scale:.5f} floor_y={tf.floor_y:.2f}",
            flush=True,
        )
        return best_sim, best_err

    print(
        f"[TWIN-LOCK] Replay didn't exact-match Move-15 Vision (best_err={best_err:.1f}px); "
        f"falling back to Vision-synced OfficialSimV6.",
        flush=True,
    )
    return None, best_err


def sync_sim_from_live_vision(
    seed: int,
    drops_done: int,
    live_orbs: List[vision.Orb],
    tf: EdgeStageTransform,
    cur_score: int,
    cur_vanishes: int,
) -> off.OfficialSimV6:
    """Build a calm, de-overlapped OfficialSimV6 from live Vision orbs synchronized to `drops_done`."""
    bn = min(len(live_orbs), NMAX - 2)
    bx = np.zeros(NMAX, dtype=np.float64)
    by = np.zeros(NMAX, dtype=np.float64)
    br = np.zeros(NMAX, dtype=np.float64)
    blv = np.zeros(NMAX, dtype=np.int32)
    binvm = np.zeros(NMAX, dtype=np.float64)

    for i in range(bn):
        ob = live_orbs[i]
        xo, yo = tf.screen_to_official_xy(ob.x, ob.y)
        li = int(ob.level)
        rv = RADII_V[li]
        bx[i] = (xo + 263.0) * ov6.S_OFF
        by[i] = H_V - (yo + 315.0) * ov6.S_OFF
        br[i] = rv
        blv[i] = li
        binvm[i] = 1.0 / (rv * rv)
    if bn >= 2:
        _deoverlap_vision_board_nb(bx, by, br, blv, binvm, bn)

    sim = off.OfficialSimV6(seed)
    rng = sim.rng; cur = sim.cur; nxt = sim.nxt
    for _ in range(drops_done):
        cur = nxt
        rng, nxt = off._lcg_next(rng)
    sim.rng = rng; sim.cur = int(cur); sim.nxt = int(nxt)
    sim.drops = int(drops_done)
    sim.score = int(cur_score)
    sim.vanishes = int(cur_vanishes)
    sim.n = bn; sim.serial = bn
    sim.tick = 0; sim.cooldown = 0; sim.warn_steps = 0; sim.ended = 0

    inv_s = 1.0 / ov6.S_OFF
    for i in range(bn):
        li = int(blv[i])
        r = 15.0 + 9.0 * float(li)
        cr = 0.97 * r
        xi = max(-(263.0 - r), min(263.0 - r, bx[i] * inv_s - 263.0))
        yi = max(-315.0 + r, (H_V - by[i]) * inv_s - 315.0)
        sim.bid[i] = i + 1; sim.lv[i] = li; sim.rad[i] = r; sim.crad[i] = cr
        sim.x[i] = xi; sim.y[i] = yi; sim.vx[i] = 0.0; sim.vy[i] = 0.0
        sim.ox[i] = xi; sim.oy[i] = yi; sim.sx[i] = xi; sim.sy[i] = yi
        sim.rx[i] = xi; sim.ry[i] = yi; sim.lim[i] = 2.0
        sim.ent[i] = 1; sim.tch[i] = 1; sim.md[i] = 0; sim.slp[i] = 0; sim.st[i] = 0; sim.sup_cnt[i] = 0

    # Put ALL resting Vision orbs calmly to sleep (eliminates phantom 6.0s micro-jitter!)
    for i in range(bn):
        sc = 0
        xi = sim.x[i]; yi = sim.y[i]; ci = sim.crad[i]
        # Snap nearly-grounded orbs cleanly to floor so they stay statically locked
        if yi <= -315.0 + sim.rad[i] + 2.5:
            yi = -315.0 + sim.rad[i]
            sim.y[i] = yi; sim.oy[i] = yi; sim.sy[i] = yi; sim.ry[i] = yi
        for j in range(bn):
            if j == i or sim.y[j] > yi:
                continue
            thr = ci + sim.crad[j] + 2.2
            ddx = xi - sim.x[j]; ddy = yi - sim.y[j]
            if ddx * ddx + ddy * ddy <= thr * thr:
                if sc < SMAX:
                    sim.sup_id[i, sc] = sim.bid[j]
                    sim.sup_x[i, sc] = sim.x[j]
                    sim.sup_y[i, sc] = sim.y[j]
                    sc += 1
        sim.sup_cnt[i] = sc
        sim.slp[i] = 1
        sim.st[i] = 60
    sim.sleeping = 1
    return sim


def _is_diff_apex(req_x, cur_lv, n, lv, x, y, crad, apex_safe_u):
    if apex_safe_u <= 0.0 or n == 0:
        return False
    r_new = 15.0 + 9.0 * float(cur_lv)
    c_new = 0.97 * r_new
    lim_x = 263.0 - r_new
    aim = max(-lim_x, min(lim_x, req_x))
    if abs(abs(aim) - lim_x) < 1.5:
        return False
    best_y_hit = -1e9
    hit_i = -1
    for i in range(n):
        dx = aim - float(x[i])
        thr = c_new + float(crad[i]) + 0.35
        if abs(dx) < thr:
            yh = float(y[i]) + math.sqrt(thr * thr - dx * dx)
            if yh > best_y_hit:
                best_y_hit = yh
                hit_i = i
    if hit_i < 0 or int(lv[hit_i]) == int(cur_lv):
        return False
    return abs(aim - float(x[hit_i])) < apex_safe_u


def _pack_pred_board(x_off, y_off, lv, n, score, vanishes, settle_ticks, tf: EdgeStageTransform):
    items = []
    for i in range(n):
        sx, sy = tf.official_to_screen_xy(float(x_off[i]), float(y_off[i]))
        items.append((int(lv[i]), sx, sy))
    return {
        "items": items,
        "score": int(score),
        "vanishes": int(vanishes),
        "settle_ticks": int(max(60, settle_ticks)),
    }


def check_live_drift(
    live_orbs: List[vision.Orb],
    live_score: int,
    pred_board: dict,
    tol_px: float = 28.0,
    score_fresh: bool = True,
) -> Tuple[bool, float, str]:
    pred_items = pred_board["items"]
    pred_sc = pred_board["score"]
    if score_fresh and live_score > 0 and abs(live_score - pred_sc) > 35:
        return True, 999.0, f"score_diff({live_score}!={pred_sc})"

    exact_score = bool(score_fresh and live_score > 0 and live_score == pred_sc)

    if len(live_orbs) != len(pred_items):
        # Vision-occlusion guard: when live score matches Twin prediction to the EXACT point,
        # and Vision simply missed 1-2 small orbs (Lv1-Lv3 wedged on wall or in merge glow),
        # verify every detected live orb tightly matches a distinct Twin orb -> NOT a physics drift!
        missing = len(pred_items) - len(live_orbs)
        if exact_score and 1 <= missing <= 2 and len(live_orbs) >= 2:
            used_p = [False] * len(pred_items)
            m_err = 0.0
            all_ok = True
            tight_tol = min(28.0, tol_px)
            for ob in live_orbs:
                best_p = -1; best_d2 = 1e18
                for p_i, (plv, px, py) in enumerate(pred_items):
                    if used_p[p_i] or plv != ob.level:
                        continue
                    d2 = (ob.x - px) ** 2 + (ob.y - py) ** 2
                    if d2 < best_d2:
                        best_d2 = d2; best_p = p_i
                if best_p < 0 or best_d2 > tight_tol * tight_tol:
                    all_ok = False
                    break
                used_p[best_p] = True
                m_err = max(m_err, math.sqrt(best_d2))
            if all_ok:
                unmatched_lvs = [pred_items[i][0] for i in range(len(pred_items)) if not used_p[i]]
                if all(lv <= 3 for lv in unmatched_lvs):
                    return False, m_err, f"ok_vis_occluded({unmatched_lvs})"
        return True, 999.0, f"n_diff({len(live_orbs)}!={len(pred_items)})"

    obs_lvs = sorted(o.level for o in live_orbs)
    pred_lvs = sorted(t[0] for t in pred_items)
    if obs_lvs != pred_lvs:
        # Vision color-flash guard: exact score + same orb count + all orbs match exact (x,y) within 18px
        # with at most 1 level misread during merge glow -> NOT a physics drift!
        if exact_score and len(live_orbs) >= 2:
            used_p = [False] * len(pred_items)
            m_err = 0.0
            lv_mis = 0
            all_xy_ok = True
            for ob in live_orbs:
                best_p = -1; best_d2 = 1e18
                for p_i, (plv, px, py) in enumerate(pred_items):
                    if used_p[p_i]:
                        continue
                    d2 = (ob.x - px) ** 2 + (ob.y - py) ** 2
                    if d2 < best_d2:
                        best_d2 = d2; best_p = p_i
                if best_p < 0 or best_d2 > 18.0 * 18.0:
                    all_xy_ok = False
                    break
                used_p[best_p] = True
                if pred_items[best_p][0] != ob.level:
                    lv_mis += 1
                m_err = max(m_err, math.sqrt(best_d2))
            if all_xy_ok and lv_mis <= 1:
                return False, m_err, "ok_vis_flash"
        return True, 999.0, "lv_diff"
    used = [False] * len(live_orbs)
    max_err = 0.0
    for plv, px, py in pred_items:
        best_j = -1
        best_d2 = 1e18
        for j, ob in enumerate(live_orbs):
            if used[j] or ob.level != plv:
                continue
            dx = ob.x - px
            dy = ob.y - py
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        if best_j < 0:
            return True, 999.0, "match_fail"
        used[best_j] = True
        d = math.sqrt(best_d2)
        if d > max_err:
            max_err = d
            if max_err > tol_px:
                return True, max_err, f"pos_err({max_err:.1f}px)"
    return False, max_err, "ok"


def _unpack_exp_slot_to_sim(exp: tuple, idx: int, seed: int, drops_done: int) -> off.OfficialSimV6:
    """Extract a 100% BIT-EXACT OfficialSimV6 snapshot from expand_beam_exact_nb slot `idx`."""
    sim = off.OfficialSimV6(seed)
    sim.drops = int(drops_done)
    sim.cur = int(exp[1][idx])
    sim.nxt = int(exp[2][idx])
    sim.rng = np.uint64(exp[3][idx])
    n = int(exp[4][idx])
    sim.n = n
    sim.serial = int(exp[5][idx])
    sim.score = int(exp[6][idx])
    sim.merges = int(exp[7][idx])
    sim.vanishes = int(exp[8][idx])
    sim.tick = int(exp[9][idx])
    sim.cooldown = int(exp[10][idx])
    sim.warn_steps = int(exp[11][idx])
    sim.sleeping = int(exp[12][idx])
    sim.ended = int(exp[13][idx])
    sim.bid[:] = exp[16][idx]
    sim.lv[:] = exp[17][idx]
    sim.rad[:] = exp[18][idx]
    sim.crad[:] = exp[19][idx]
    sim.x[:] = exp[20][idx]
    sim.y[:] = exp[21][idx]
    sim.vx[:] = exp[22][idx]
    sim.vy[:] = exp[23][idx]
    sim.ox[:] = exp[24][idx]
    sim.oy[:] = exp[25][idx]
    sim.sx[:] = exp[26][idx]
    sim.sy[:] = exp[27][idx]
    sim.rx[:] = exp[28][idx]
    sim.ry[:] = exp[29][idx]
    sim.lim[:] = exp[30][idx]
    sim.ent[:] = exp[31][idx]
    sim.tch[:] = exp[32][idx]
    sim.md[:] = exp[33][idx]
    sim.slp[:] = exp[34][idx]
    sim.st[:] = exp[35][idx]
    sim.sup_cnt[:] = exp[36][idx]
    sim.sup_id[:] = exp[37][idx]
    sim.sup_x[:] = exp[38][idx]
    sim.sup_y[:] = exp[39][idx]
    return sim


def plan_live_pixel_trajectory(
    planner: bp.OfficialV6BeamPlanner,
    start_sim: off.OfficialSimV6,
    tf: EdgeStageTransform,
    target_score: int = 20000,
    max_steps: int = 1650,
    stop_after_vanish_gain: int = 0,
    beam_w: int = 32,
    n_grid: int = 12,
    max_cands: int = 16,
    max_backtracks: int = 4,
    apex_safe_u: float = 2.5,
    jitter_guard_u: float = 0.0,
    status_hud: Optional[hud.StatusHUD] = None,
    plan_label: str = "全盘零误差规划",
) -> Tuple[List[Tuple[int, float, dict]], int, int, float, Optional[off.OfficialSimV6]]:
    """
    Plans a sequence of `(click_px, req_x_off, pred_board_dict)` snapped to exact Edge integer CSS pixels,
    and also returns the BIT-EXACT `end_sim: OfficialSimV6` for seamless zero-drift endless chaining!
    """
    t0 = time.perf_counter()
    beam = bp._pack_single_sim(start_sim)
    trajs: List[List[Tuple[int, float, dict]]] = [[]]
    slot_root_pen = np.zeros(1, dtype=np.float64)

    start_seed = int(start_sim.seed)
    start_drops = int(start_sim.drops)
    start_van = int(start_sim.vanishes)
    best_score = int(start_sim.score)
    best_van = start_van
    best_traj: List[Tuple[int, float, dict]] = []
    best_end_sim: Optional[off.OfficialSimV6] = None

    ckpts = []
    backtracks = 0
    last_rewind_step = 10**9
    cur_bw = beam_w
    cur_ng = n_grid
    cur_mc = max_cands
    cur_apex = apex_safe_u
    step = 0

    while step < max_steps:
        hard = controller.check_hard_stop()
        if hard:
            raise InterruptedError(hard)
        controller.poll_pause_hotkey()
        if status_hud is not None and status_hud.is_paused:
            status_hud.update(
                phase_kind="pause",
                phase=f"⏸ 规划已暂停（+{step} 步进度已保留）",
                strategy="点击右上角【▶ 继续】或按 F9 继续规划并自动续打",
                footer="恢复：点【▶ 继续】/ 按 F9  |  彻底结束：点【⏹ 停止】/ 按 F8",
            )
            while status_hud.is_paused:
                hard2 = controller.check_hard_stop()
                if hard2:
                    raise InterruptedError(hard2)
                controller.poll_pause_hotkey()
                time.sleep(0.05)
            status_hud.update(
                phase_kind="think",
                phase=f"🧠 已恢复！继续 {plan_label}（+{step} 步）...",
            )

        if step % 25 == 0 and (len(ckpts) == 0 or ckpts[-1][0] < step):
            ckpts.append((step, beam, trajs, slot_root_pen.copy()))
            if len(ckpts) > 8:
                ckpts.pop(0)

        B = beam["B"]
        t_par = []
        t_x = []
        t_px = []
        for bi in range(B):
            n = int(beam["n"][bi])
            cur_lv = int(beam["cur"][bi])
            if n == 0:
                for x0 in (-263.0 + 15.0 + 9.0 * cur_lv + 1.0, -120.0, 0.0):
                    px0, xo0 = tf.snap_official(x0)
                    t_par.append(bi); t_x.append(xo0); t_px.append(px0)
                continue
            bx = np.empty(n, dtype=np.float64)
            br = np.empty(n, dtype=np.float64)
            blv = np.empty(n, dtype=np.int32)
            for i in range(n):
                li = int(beam["lv"][bi, i])
                bx[i] = (float(beam["x"][bi, i]) + 263.0) * ov6.S_OFF
                br[i] = RADII_V[li]
                blv[i] = li
            xs_v, nx = ovh.gen_off_xs_nb(bx, br, blv, n, cur_lv, cur_ng + 2, 14.0 if cur_mc <= 18 else 11.0)
            lv_row = beam["lv"][bi]; x_row = beam["x"][bi]; y_row = beam["y"][bi]; cr_row = beam["crad"][bi]
            safe_pairs = []
            raw_pairs = []
            seen_px = set()
            for j in range(nx):
                xo_raw = float(xs_v[j]) / ov6.S_OFF - 263.0
                px_j, xo_j = tf.snap_official(xo_raw)
                if px_j in seen_px:
                    continue
                seen_px.add(px_j)
                raw_pairs.append((px_j, xo_j))
                if cur_apex <= 0.0 or not _is_diff_apex(xo_j, cur_lv, n, lv_row, x_row, y_row, cr_row, cur_apex):
                    safe_pairs.append((px_j, xo_j))
            use_pairs = safe_pairs if len(safe_pairs) >= 5 else raw_pairs
            if len(use_pairs) > cur_mc:
                keep = np.linspace(0, len(use_pairs) - 1, cur_mc).astype(np.int32)
                use_pairs = [use_pairs[k] for k in keep]
            for px_j, xo_j in use_pairs:
                t_par.append(bi); t_x.append(xo_j); t_px.append(px_j)

        tp = np.array(t_par, dtype=np.int32)
        tx = np.array(t_x, dtype=np.float64)
        if step == 0 and jitter_guard_u > 0.0 and len(tx) > 0:
            # 2-ms Exact Step-0 Click-Jitter Safety Filter (prevents needle-thread suicides after Vision resync!)
            K0 = len(tx)
            tp3 = np.zeros(3 * K0, dtype=np.int32)
            tx3 = np.empty(3 * K0, dtype=np.float64)
            for k in range(K0):
                tx3[3 * k] = tx[k]
                tx3[3 * k + 1] = max(-263.0, tx[k] - jitter_guard_u)
                tx3[3 * k + 2] = min(263.0, tx[k] + jitter_guard_u)
            exp3 = bp.expand_beam_exact_nb(
                beam["B"], beam["cur"], beam["nxt"], beam["rng"], beam["n"], beam["ser"], beam["sc"], beam["mg"], beam["van"],
                beam["tk"], beam["cd"], beam["ws"], beam["slp_all"], beam["end"],
                beam["bid"], beam["lv"], beam["rad"], beam["crad"], beam["x"], beam["y"], beam["vx"], beam["vy"],
                beam["ox"], beam["oy"], beam["sx"], beam["sy"], beam["rx"], beam["ry"], beam["lim"],
                beam["ent"], beam["tch"], beam["md"], beam["slp"], beam["st"],
                beam["sup_cnt"], beam["sup_id"], beam["sup_x"], beam["sup_y"],
                tp3, tx3, 3 * K0, planner.weights,
                planner.f_mean, planner.f_inv_std, planner.W1, planner.b1, planner.W2, planner.b2, planner.W3, planner.b3, planner.y_scale,
                planner.f_mean_b, planner.f_inv_std_b, planner.W1_b, planner.b1_b, planner.W2_b, planner.b2_b, planner.W3_b, planner.b3_b, planner.y_scale_b)
            c_idx = np.arange(0, 3 * K0, 3, dtype=np.int32)
            exp = tuple(arr[c_idx] for arr in exp3)
            ok3 = exp3[0]; comp3 = exp3[40]; n3 = exp3[4]
            root_pens = np.zeros(K0, dtype=np.float64)
            for k in range(K0):
                i0, il, ir = 3 * k, 3 * k + 1, 3 * k + 2
                if ok3[i0] == 0:
                    root_pens[k] = 1e9
                elif ok3[il] == 0 or ok3[ir] == 0 or comp3[il] < -1e11 or comp3[ir] < -1e11:
                    root_pens[k] = 4000.0  # NEVER pick a drop that dies on +-2.2u shift!
                else:
                    drop_sc = max(0.0, float(comp3[i0]) - min(float(comp3[il]), float(comp3[ir])))
                    root_pens[k] = 0.50 * drop_sc + (160.0 if (int(n3[il]) != int(n3[i0]) or int(n3[ir]) != int(n3[i0])) else 0.0)
        else:
            exp = bp.expand_beam_exact_nb(
                beam["B"], beam["cur"], beam["nxt"], beam["rng"], beam["n"], beam["ser"], beam["sc"], beam["mg"], beam["van"],
                beam["tk"], beam["cd"], beam["ws"], beam["slp_all"], beam["end"],
                beam["bid"], beam["lv"], beam["rad"], beam["crad"], beam["x"], beam["y"], beam["vx"], beam["vy"],
                beam["ox"], beam["oy"], beam["sx"], beam["sy"], beam["rx"], beam["ry"], beam["lim"],
                beam["ent"], beam["tch"], beam["md"], beam["slp"], beam["st"],
                beam["sup_cnt"], beam["sup_id"], beam["sup_x"], beam["sup_y"],
                tp, tx, len(tp), planner.weights,
                planner.f_mean, planner.f_inv_std, planner.W1, planner.b1, planner.W2, planner.b2, planner.W3, planner.b3, planner.y_scale,
                planner.f_mean_b, planner.f_inv_std_b, planner.W1_b, planner.b1_b, planner.W2_b, planner.b2_b, planner.W3_b, planner.b3_b, planner.y_scale_b)
            root_pens = slot_root_pen[tp]

        c_ok, c_cur, c_nxt, c_rng, c_n, c_ser, c_sc, c_mg, c_van, c_tk = exp[:10]
        c_n256, c_drop_tk = exp[14], exp[15]
        c_lv, c_x, c_y = exp[17], exp[20], exp[21]
        c_comp, c_clean, c_sig = exp[40] - root_pens, exp[41] - 0.5 * root_pens, exp[42]

        alive_i = np.where((c_ok == 1) & (c_comp > -1e11))[0]
        if len(alive_i) > 0:
            top_sc_i = int(alive_i[np.argmax(c_sc[alive_i])])
            if int(c_sc[top_sc_i]) > best_score:
                best_score = int(c_sc[top_sc_i])
                best_van = int(c_van[top_sc_i])
                pi = int(tp[top_sc_i])
                pred = _pack_pred_board(c_x[top_sc_i], c_y[top_sc_i], c_lv[top_sc_i], int(c_n[top_sc_i]),
                                        int(c_sc[top_sc_i]), int(c_van[top_sc_i]),
                                        int(c_tk[top_sc_i]) - int(c_drop_tk[top_sc_i]), tf)
                best_traj = list(trajs[pi]) + [(int(t_px[top_sc_i]), float(tx[top_sc_i]), pred)]
                best_end_sim = _unpack_exp_slot_to_sim(exp, top_sc_i, start_seed, start_drops + len(best_traj))
                if target_score > 0 and best_score >= target_score:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [PLAN HIT!] {plan_label}: +{len(best_traj)} moves -> pred_score={best_score} "
                        f"(V={best_van}, bt={backtracks}) in {dt:.1f}s!",
                        flush=True,
                    )
                    return best_traj, best_score, best_van, dt, best_end_sim

            if stop_after_vanish_gain > 0 and step >= 15:
                van_hits = alive_i[(c_van[alive_i] >= start_van + stop_after_vanish_gain) & (c_n[alive_i] <= 12)]
                if len(van_hits) > 0:
                    vi = int(van_hits[np.argmax(0.5 * c_comp[van_hits] + 0.5 * c_clean[van_hits])])
                    pi = int(tp[vi])
                    pred = _pack_pred_board(c_x[vi], c_y[vi], c_lv[vi], int(c_n[vi]),
                                            int(c_sc[vi]), int(c_van[vi]),
                                            int(c_tk[vi]) - int(c_drop_tk[vi]), tf)
                    tr = list(trajs[pi]) + [(int(t_px[vi]), float(tx[vi]), pred)]
                    end_sim_v = _unpack_exp_slot_to_sim(exp, vi, start_seed, start_drops + len(tr))
                    dt = time.perf_counter() - t0
                    print(
                        f"  [PLAN VANISH-SEG] {plan_label}: +{len(tr)} moves -> pred_score={int(c_sc[vi])} "
                        f"(V={int(c_van[vi])}, n={int(c_n[vi])}) in {dt:.1f}s!",
                        flush=True,
                    )
                    return tr, int(c_sc[vi]), int(c_van[vi]), dt, end_sim_v

        sel = bp._select_diverse_beam(c_ok, c_sc, c_van, c_comp, c_clean, c_sig, c_n, c_lv, c_x, c_y,
                                      tp, c_n256, c_drop_tk, cur_bw)
        if len(sel) == 0:
            if backtracks < max_backtracks and len(ckpts) >= 1:
                backtracks += 1
                # Walk strictly backwards across checkpoints (+50 -> +25 -> +0) instead of looping on +25!
                while len(ckpts) > 1 and ckpts[-1][0] >= min(step, last_rewind_step):
                    ckpts.pop()
                rw_step, beam, trajs, slot_root_pen = ckpts[-1]
                if len(ckpts) > 1:
                    ckpts.pop()
                step = rw_step
                last_rewind_step = rw_step
                cur_bw = min(96, int(cur_bw * 1.5))
                cur_ng = min(20, cur_ng + 4)
                cur_mc = min(24, cur_mc + 4)
                cur_apex = 0.0
                print(f"  [PLAN BACKTRACK #{backtracks}] rewound to +{step}, widen B={cur_bw} K={cur_mc}", flush=True)
                continue
            break

        new_trajs = []
        for idx in sel:
            pi = int(tp[idx])
            pred = _pack_pred_board(c_x[idx], c_y[idx], c_lv[idx], int(c_n[idx]),
                                    int(c_sc[idx]), int(c_van[idx]),
                                    int(c_tk[idx]) - int(c_drop_tk[idx]), tf)
            new_trajs.append(list(trajs[pi]) + [(int(t_px[idx]), float(tx[idx]), pred)])

        if stop_after_vanish_gain > 0 or step == max_steps - 1:
            leaf_key = 1800.0 * (c_van[sel].astype(np.float64) - float(start_van)) + 0.55 * c_comp[sel] + 0.45 * c_clean[sel]
            bi_best = int(np.argmax(leaf_key))
            best_traj = new_trajs[bi_best]
            best_score = int(c_sc[sel[bi_best]])
            best_van = int(c_van[sel[bi_best]])
            best_end_sim = _unpack_exp_slot_to_sim(exp, int(sel[bi_best]), start_seed, start_drops + len(best_traj))

        slot_root_pen = root_pens[sel].copy()
        beam = bp._slice_beam(exp, sel, beam["hist"], tp)
        trajs = new_trajs
        step += 1

        if step % 50 == 0:
            dt = time.perf_counter() - t0
            mx_sc = int(np.max(beam["sc"]))
            mx_v = int(np.max(beam["van"]))
            mn_n = int(np.min(beam["n"]))
            print(f"  [PLAN] +{step:4d} mvs | B={beam['B']:2d} | pred_sc={mx_sc:6d} (V={mx_v}) | min_n={mn_n:2d} | {dt:5.1f}s", flush=True)
            if status_hud:
                tgt_txt = f"{target_score:,} 分" if target_score > 0 else "无尽续冲"
                status_hud.update(
                    phase_kind="think",
                    phase=f"🧠 路线B {plan_label}中（+{step}步 / 预估 {mx_sc:,}分 · {mx_v}次双10消）...",
                    detail=f"24核官方v6精确束搜索 B={beam['B']} · 最低场内 {mn_n} 球 · 已耗时 {dt:.0f}s",
                    strategy=f"目标 {tgt_txt}，规划完成后即刻零延迟全自动精准落子！",
                )

    dt = time.perf_counter() - t0
    return best_traj, best_score, best_van, dt, best_end_sim


def choose_blind_move_off_v6(
    orbs: List[vision.Orb],
    cur_lv: int,
    nxt_lv: int,
    tf: EdgeStageTransform,
    planner: bp.OfficialV6BeamPlanner,
) -> Tuple[int, float]:
    """Play Moves 0..14 using our verified Official-v6 blind dual-ValueNet search snapped to integer Edge px."""
    bn = min(len(orbs), NMAX - 2)
    bx = np.zeros(NMAX, dtype=np.float64)
    by = np.zeros(NMAX, dtype=np.float64)
    br = np.zeros(NMAX, dtype=np.float64)
    blv = np.zeros(NMAX, dtype=np.int32)
    binvm = np.zeros(NMAX, dtype=np.float64)
    for i in range(bn):
        xo, yo = tf.screen_to_official_xy(orbs[i].x, orbs[i].y)
        li = int(orbs[i].level)
        rv = RADII_V[li]
        bx[i] = (xo + 263.0) * ov6.S_OFF
        by[i] = H_V - (yo + 315.0) * ov6.S_OFF
        br[i] = rv; blv[i] = li; binvm[i] = 1.0 / (rv * rv)
    if bn >= 2:
        _deoverlap_vision_board_nb(bx, by, br, blv, binvm, bn)

    xv, _ = ogs.choose_best_move_off_nb(
        bx, by, br, blv, binvm, bn, int(cur_lv), int(nxt_lv), planner.weights,
        planner.f_mean, planner.f_inv_std,
        planner.W1, planner.b1, planner.W2, planner.b2, planner.W3, planner.b3, planner.y_scale,
        planner.f_mean_b, planner.f_inv_std_b,
        planner.W1_b, planner.b1_b, planner.W2_b, planner.b2_b, planner.W3_b, planner.b3_b, planner.y_scale_b,
        0.80, 0.20, 0.36, 0.0, 0.985, 0.20, 450.0, 2, 0.0, 0.0, 0.0, 18, 8, 12, 0)
    xo_raw = float(xv) / ov6.S_OFF - 263.0
    return tf.snap_official(xo_raw)


def _wait_while_paused(
    hwnd: int,
    layout: vision.GameLayout,
    status_hud: Optional[hud.StatusHUD],
    reason: str,
    stats_str: str = "",
) -> None:
    """Block safely while paused; user has 100% free mouse/keyboard until clicking ▶ 继续 or pressing F9."""
    print(f"\n[PAUSED] ⏸ {reason} — 点击悬浮栏【▶ 继续】或按 F9 续打（点【⏹ 停止】或按 F8 结束）", flush=True)
    if status_hud is not None:
        if not status_hud.is_paused:
            status_hud.set_paused(True, reason)
        status_hud.update(
            phase_kind="pause",
            stats=stats_str if stats_str else "已暂停",
            phase=f"⏸ 已暂停：{reason}",
            strategy="可自由操作鼠标/切窗口；点右上角【▶ 继续】或按 F9 自动切回 Edge 续打！",
            footer="继续：点【▶ 继续】或按 F9  |  彻底结束：点【⏹ 停止】或按 F8",
        )
    while status_hud is not None and status_hud.is_paused:
        hard = controller.check_hard_stop()
        if hard:
            raise InterruptedError(hard)
        controller.poll_pause_hotkey()
        time.sleep(0.05)

    hard = controller.check_hard_stop()
    if hard:
        raise InterruptedError(hard)

    print("[RESUMED] ▶ 恢复运行！正在切回 Edge 窗口继续零误差落子...", flush=True)
    if status_hud is not None:
        status_hud.update(
            phase_kind="init",
            phase="▶ 已恢复！正在切回 Edge 窗口零误差续打...",
            strategy="请保持 Edge 在前台；随时可再点【⏸ 暂停】或按 F9 暂停",
        )
    # If cursor was parked in top-left corner to pause, nudge it safely onto Edge before checking guards
    cx, cy = controller.get_cursor_pos()
    controller.bring_to_foreground(hwnd, wait_s=0.35)
    if cx <= 18 and cy <= 18:
        controller._send_mouse_abs(layout.x1 + 120, layout.y1 + 120, controller.MOUSEEVENTF_MOVE)
    t_end = time.perf_counter() + 0.35
    while time.perf_counter() < t_end:
        hard2 = controller.check_hard_stop()
        if hard2:
            raise InterruptedError(hard2)
        controller.poll_pause_hotkey()
        if status_hud is not None and status_hud.is_paused:
            return _wait_while_paused(hwnd, layout, status_hud, status_hud.pause_reason or "手动暂停", stats_str)
        time.sleep(0.04)


def precompile_all_engines(progress_base: int = 0) -> None:
    """Warm up and cache ALL Route-B Numba JIT engines with live progress bar & elapsed timer."""
    import ctypes as _ctypes
    import threading as _threading

    base = max(0, min(90, int(progress_base)))
    span = max(1, 98 - base)
    is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    t_total0 = time.perf_counter()

    def _map_pct(frac: float) -> int:
        return min(99, max(base, int(round(base + span * max(0.0, min(1.0, frac))))))

    def _fmt_bar(pct: int, width: int = 24) -> str:
        filled = int(round(width * max(0, min(100, pct)) / 100.0))
        return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {pct:3d}%"

    def _fmt_mmss(sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _set_title(pct: int, label: str) -> None:
        if not is_tty:
            return
        try:
            _ctypes.windll.kernel32.SetConsoleTitleW(f"烟花大合成 AI 配置中 [{pct}%] - {label}")
        except Exception:
            pass

    def _run_stage(idx: int, total: int, name: str, f0: float, f1: float, est_s: float, fn) -> None:
        t0 = time.perf_counter()
        stop_ev = _threading.Event()
        spin_chars = "|/-\\"

        def _ticker() -> None:
            k = 0
            last_non_tty = 0.0
            while not stop_ev.wait(0.8 if is_tty else 10.0):
                dt = time.perf_counter() - t0
                tot_dt = time.perf_counter() - t_total0
                # Smoothly creep up to 92% of this stage's slice so bar never stalls or overshoots
                sub = 1.0 - math.exp(-dt / max(4.0, est_s * 0.55))
                cur_f = f0 + (f1 - f0) * min(0.92, sub)
                pct = _map_pct(cur_f)
                _set_title(pct, f"编译引擎 {idx}/{total}")
                sp = spin_chars[k % len(spin_chars)]
                k += 1
                msg = (
                    f"  {_fmt_bar(pct)} | ({idx}/{total}) 编译中: {name} {sp} "
                    f"本步 {_fmt_mmss(dt)} / 总计 {_fmt_mmss(tot_dt)}"
                )
                if is_tty:
                    sys.stdout.write("\r" + msg + "   ")
                    sys.stdout.flush()
                elif dt - last_non_tty >= 25.0:
                    last_non_tty = dt
                    print(msg, flush=True)

        p0 = _map_pct(f0)
        _set_title(p0, f"编译引擎 {idx}/{total}")
        if is_tty:
            sys.stdout.write(f"\r  {_fmt_bar(p0)} | ({idx}/{total}) 编译中: {name} ...   ")
            sys.stdout.flush()
        else:
            print(f"  {_fmt_bar(p0)} | ({idx}/{total}) 开始编译: {name} ...", flush=True)

        th = _threading.Thread(target=_ticker, daemon=True)
        th.start()
        try:
            fn()
        finally:
            stop_ev.set()
            th.join(timeout=1.5)

        dt = time.perf_counter() - t0
        p1 = _map_pct(f1)
        _set_title(p1, f"引擎 {idx}/{total} 就绪")
        done_line = f"  {_fmt_bar(p1)} | [OK] ({idx}/{total}) {name} 就绪（耗时 {dt:.1f}s）"
        if is_tty:
            sys.stdout.write("\r" + done_line + " " * 18 + "\n")
            sys.stdout.flush()
        else:
            print(done_line, flush=True)

    print(
        f"[PRECOMPILE] 正在编译缓存 5 组 Numba 极速内核（仅首次需要约 3~6 分钟，完成后以后 1 秒秒开）...",
        flush=True,
    )
    planner_box = []

    def _s1():
        vision.warmup_vision_jit()

    def _s2():
        p = bp.OfficialV6BeamPlanner()
        p.warmup()
        planner_box.append(p)

    def _s3():
        _obs_w = lcg.generate_levels_nb(np.uint64(12345), 16)
        lcg.crack_seed(_obs_w, False)

    def _s4():
        p = planner_box[0]
        _z = np.zeros(NMAX, dtype=np.float64)
        _zi = np.zeros(NMAX, dtype=np.int32)
        ogs.choose_best_move_off_nb(
            _z, _z, _z, _zi, _z, 0, 1, 2, p.weights,
            p.f_mean, p.f_inv_std,
            p.W1, p.b1, p.W2, p.b2, p.W3, p.b3, p.y_scale,
            p.f_mean_b, p.f_inv_std_b,
            p.W1_b, p.b1_b, p.W2_b, p.b2_b, p.W3_b, p.b3_b, p.y_scale_b,
            0.80, 0.20, 0.36, 0.0, 0.985, 0.20, 450.0, 2, 0.0, 0.0, 0.0, 10, 4, 6, 0,
        )

    def _s5():
        if hasattr(ai, "warmup_jit"):
            ai.warmup_jit({lv: r * 944.0 for lv, r in vision.DEFAULT_RADIUS_RATIOS.items()})

    _run_stage(1, 5, "视觉识别加速核", 0.00, 0.08, 6.0, _s1)
    _run_stage(2, 5, "1:1 物理数字孪生 + 24核束搜索", 0.08, 0.34, 45.0, _s2)
    _run_stage(3, 5, "官方随机种子 50ms 反推核", 0.34, 0.44, 15.0, _s3)
    _run_stage(4, 5, "盲打双价值神经网络前瞻引擎", 0.44, 0.74, 90.0, _s4)
    _run_stage(5, 5, "2秒警戒线紧急抢救引擎", 0.74, 1.00, 75.0, _s5)

    tot = time.perf_counter() - t_total0
    print(f"[PRECOMPILE] 全部 Numba 极速引擎编译缓存完成！（总耗时 {_fmt_mmss(tot)}）", flush=True)


def run_route_b_live(
    target_score: int = 0,
    segment_gain: int = 15000,
    dry_run: bool = False,
    use_hud: bool = True,
    auto_restart: bool = True,
    countdown: float = 1.5,
    save_every: int = 50,
    drift_tol_px: float = 55.0,
) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    hwnd = controller.find_edge_game_window()
    if hwnd is None:
        print("[ERROR] 未找到包含 '造梦无双' 或 '4399' 的 Edge 窗口！", flush=True)
        return

    print(f"[ROUTE-B-LIVE] Found Edge window hwnd={hwnd}. Warming up 24-core Official-v6 engines...", flush=True)
    status_hud = None

    vision.warmup_vision_jit()
    planner = bp.OfficialV6BeamPlanner()
    planner.warmup()
    # Warmup LCG cracker & blind search JIT
    _obs_w = lcg.generate_levels_nb(np.uint64(12345), 16)
    lcg.crack_seed(_obs_w, False)
    _z = np.zeros(NMAX, dtype=np.float64); _zi = np.zeros(NMAX, dtype=np.int32)
    ogs.choose_best_move_off_nb(
        _z, _z, _z, _zi, _z, 0, 1, 2, planner.weights,
        planner.f_mean, planner.f_inv_std,
        planner.W1, planner.b1, planner.W2, planner.b2, planner.W3, planner.b3, planner.y_scale,
        planner.f_mean_b, planner.f_inv_std_b,
        planner.W1_b, planner.b1_b, planner.W2_b, planner.b2_b, planner.W3_b, planner.b3_b, planner.y_scale_b,
        0.80, 0.20, 0.36, 0.0, 0.985, 0.20, 450.0, 2, 0.0, 0.0, 0.0, 10, 4, 6, 0)
    print("[ROUTE-B-LIVE] All 24-core Numba JIT engines warmed up!", flush=True)

    if dry_run:
        frame, _ = controller.capture_window_bgr(hwnd)
        layout = vision.calibrate_layout(frame, radii_cache_path=RADII_CACHE, empty_ref_path=EMPTY_REF)
        tf = EdgeStageTransform(layout)
        top = vision.detect_top_orb(frame, layout, update_radius=False)
        nxt = vision.detect_next_orb(frame, layout)
        orbs = vision.detect_board_orbs(frame, layout, top_orb=top, update_radii=False)
        sc = vision.read_live_score(frame, layout)
        print(
            f"[DRY-RUN OK] box=({layout.x1},{layout.y1})..({layout.x2},{layout.y2}) W={layout.box_w} "
            f"danger_y={layout.danger_y} | tf=(cx={tf.center_x:.2f}, scale={tf.scale:.5f}) | "
            f"score={sc} top={top.level if top else None} nxt={nxt[0] if nxt else None} orbs={len(orbs)}",
            flush=True,
        )
        return

    if not controller.bring_to_foreground(hwnd, wait_s=0.4):
        print("[ERROR] 无法将 Edge 窗口置顶！", flush=True)
        if status_hud:
            status_hud.close()
        return

    stop_reason = "正常结束"
    last_live_score = 0
    highest_lv_seen = 0
    game_vanishes = 0
    sim_drops = 0
    drifts_count = 0
    replans_count = 0
    rescue_saves = 0
    rescue_attempts = 0
    recovered_seed: Optional[int] = None
    seq: Optional[np.ndarray] = None
    layout: Optional[vision.GameLayout] = None

    try:
        frame = controller.capture_screen_bgr()
        if auto_restart and bot.find_play_again_button(frame) is not None:
            bot.try_click_play_again(frame, hwnd)
            # Wait cleanly until settlement popup fades away AND dark play box is detectable!
            for _ in range(18):
                bot.sleep_checked(0.35, hwnd=hwnd)
                frame = controller.capture_screen_bgr()
                if bot.find_play_again_button(frame) is None:
                    try:
                        layout = vision.calibrate_layout(frame, radii_cache_path=RADII_CACHE, empty_ref_path=EMPTY_REF)
                        break
                    except RuntimeError:
                        pass
        if layout is None:
            layout = vision.calibrate_layout(frame, radii_cache_path=RADII_CACHE, empty_ref_path=EMPTY_REF)
        if hasattr(ai, "warmup_jit"):
            ai.warmup_jit(layout.radii)

        # Scale drift tolerance cleanly for 1920x1080 (~37px) vs 2560x1600 (55px)
        drift_tol_px = max(32.0, float(drift_tol_px) * (float(layout.box_w) / 944.0))

        if use_hud:
            sw, sh = controller.get_screen_size()
            is_compact = (sh < 1300 or layout.x1 < 680)
            if is_compact:
                # 1920x1080 safe layout: sits cleanly ABOVE left '积分' score OCR panel & LEFT of play box!
                score_top = int(layout.y1 + 0.160 * layout.box_h)
                hud_h = max(136, min(162, score_top - 84))
                hud_y = max(72, min(102, score_top - hud_h - 6))
                hud_x = 14
                hud_w = max(400, min(560, layout.x1 - 24))
            else:
                hud_x = 32
                hud_y = 116
                hud_w = max(580, min(770, layout.x1 - 45))
                hud_h = 228
            status_hud = hud.StatusHUD(
                x=hud_x, y=hud_y, width=hud_w, height=hud_h, interactive=True, compact=is_compact
            )
            controller.configure_pause_mode(True, hud_ref=status_hud)
            time.sleep(0.55)  # let Tk thread finish mapping its window before restoring Edge focus
            controller.bring_to_foreground(hwnd, wait_s=0.35)
            goal_str = f"目标 {target_score:,} 分" if target_score > 0 else "无尽冲分（没结束就一直打）"
            status_hud.update(
                phase_kind="init",
                stats=f"路线B 官方v6 零误差版  |  {goal_str}",
                phase=f"已校准画面，{countdown:.1f} 秒后开始 4 点无损悬停标定...",
                detail=f"玩法区: {layout.box_w}x{layout.box_h}  |  比例: {float(layout.y2 - layout.danger_y)/565.0:.5f}",
                footer="暂停/继续：点右上角按钮或按 F9  |  彻底结束：点【⏹ 停止】或按 F8（防 ESC 误触）",
            )
        else:
            controller.configure_pause_mode(False, hud_ref=None)

        tf = EdgeStageTransform(layout, hwnd=hwnd)
        click_y = int(layout.y1 + layout.box_h * 0.36)
        print(
            f"[INIT] Screen layout: box=({layout.x1},{layout.y1})..({layout.x2},{layout.y2}) "
            f"W={layout.box_w} H={layout.box_h} danger_y={layout.danger_y} | "
            f"init tf=(cx={tf.center_x:.2f}, scale={tf.scale:.5f}, DPR={tf.dpr:.2f}, stride={tf.px_step}px)",
            flush=True,
        )

        # Verify fresh game start (needed for 16-ball LCG seed recovery!)
        top0 = vision.detect_top_orb(frame, layout, update_radius=True)
        nxt0 = vision.detect_next_orb(frame, layout)
        orbs0 = vision.detect_board_orbs(frame, layout, top_orb=top0, update_radii=False) if top0 else []
        if len(orbs0) > 0:
            print(f"[INFO] Board already has {len(orbs0)} orbs; clicking '重新开始' for a clean Route-B start...", flush=True)
            if bot.trigger_left_restart(frame, layout, hwnd):
                frame = controller.capture_screen_bgr()
                top0 = vision.detect_top_orb(frame, layout, update_radius=True)
                nxt0 = vision.detect_next_orb(frame, layout)
                orbs0 = []

        if top0 is None or nxt0 is None:
            raise RuntimeError("未能识别开局顶部烟花或下一个烟花，请确认游戏画面完全可见！")

        if layout.empty_box_ref is None:
            raw_empty = frame[layout.y1:layout.y2, layout.x1:layout.x2].copy()
            layout.empty_box_ref = raw_empty
            vision.imwrite_unicode(EMPTY_REF, raw_empty)

        if countdown > 0:
            while True:
                try:
                    if status_hud:
                        status_hud.update(
                            phase_kind="init",
                            phase=f"倒计时 {countdown:.1f} 秒后开始 4 点无损标定与实机冲分...",
                            footer="暂停/继续：点右上角按钮或按 F9  |  彻底结束：点【⏹ 停止】或按 F8",
                        )
                    bot.sleep_checked(countdown, hwnd=hwnd)
                    break
                except controller.PauseRequested as pe:
                    _wait_while_paused(hwnd, layout, status_hud, str(pe))

        # Step 1: Non-destructive 4-point hover calibration at Move 0!
        while True:
            try:
                if status_hud:
                    status_hud.update(phase_kind="vision", phase="正在进行 4 点无损悬停标定（测量精确像素映射）...")
                calibrate_stage_by_hover(tf, layout, top0.level, click_y, hwnd)
                break
            except controller.PauseRequested as pe:
                _wait_while_paused(hwnd, layout, status_hud, str(pe))

        obs_levels: List[int] = [int(top0.level), int(nxt0[0])]
        clicked_pxs: List[int] = []
        blind_hist_sn: List[Tuple[int, int]] = []
        plan: List[Tuple[int, float, dict]] = []
        plan_end_sim: Optional[off.OfficialSimV6] = None
        plan_ptr = 0
        next_milestone = 4000
        prev_lv10_count = 0
        lv10_present_streak = 0
        prev_move_score = 0
        prev_was_rescue = False
        prev_rescue_turbo_combo = False
        no_top_streak = 0
        last_n_orbs = -1
        last_orb_lvs: List[int] = []
        last_orbs_xy: List[Tuple[int, float, float]] = []
        last_top_lv = -1
        last_nxt_lv = -1
        swallowed_retries = 0
        expected_settle_s = 0.85
        just_resumed = False
        segment_idx = 0
        t_game_start = time.perf_counter()

        while True:
            goal_tag = f"/ 目标{target_score:,}" if target_score > 0 else "· 无尽冲分"
            cur_stats_str = (
                f"路线B·第{sim_drops+1}步 | {last_live_score:,}分 {goal_tag}"
                + (f" | 双10消×{game_vanishes}🎉" if game_vanishes > 0 else "")
            )
            try:
                controller.check_guard(hwnd, "Edge 窗口切至后台（已自动暂停）")

                if sim_drops == 0 and swallowed_retries == 0:
                    frame = controller.capture_screen_bgr()
                    top = vision.detect_top_orb(frame, layout, update_radius=True)
                    emergency_rescue = False
                else:
                    # Exact Twin-guided settle wait!
                    # After resuming from a pause, board already had time to settle so use a short stillness check.
                    if just_resumed:
                        eff_min_wait = 0.25
                        eff_max_wait = 4.5
                        eff_danger_probe = 0.50
                    elif recovered_seed is not None and not prev_was_rescue:
                        eff_min_wait = max(0.65, min(12.5, expected_settle_s + 0.18))
                        eff_max_wait = max(5.5, eff_min_wait + 2.5)
                        eff_danger_probe = max(1.05, min(2.0, expected_settle_s * 0.65))
                    else:
                        eff_min_wait = (1.85 if sim_drops < 9 else 2.40) if recovered_seed is None else 0.55
                        eff_max_wait = 7.0 if recovered_seed is None else 4.5
                        eff_danger_probe = 0.34
                    frame, top, emergency_rescue = bot.wait_for_settle_and_next_orb(
                        layout, hwnd, status_hud=status_hud,
                        min_wait=eff_min_wait,
                        max_wait=eff_max_wait,
                        danger_probe_start=eff_danger_probe,
                        prev_was_rescue=prev_rescue_turbo_combo,
                    )
                just_resumed = False

                # Read live score
                live_sc = vision.read_live_score(frame, layout)
                score_fresh = False
                if live_sc is not None and (live_sc >= last_live_score or sim_drops <= 2):
                    if sim_drops <= 2 or live_sc - last_live_score <= 1500:
                        last_live_score = live_sc
                        score_fresh = True

                if last_live_score >= next_milestone:
                    print(f"\n[MILESTONE] 🚀 Live score crossed {last_live_score:,} at Move {sim_drops}!", flush=True)
                    vision.imwrite_unicode(os.path.join(LOGS_DIR, f"ROUTEB_MILESTONE_m{sim_drops:04d}_s{last_live_score}.png"), frame)
                    while next_milestone <= last_live_score:
                        next_milestone += 2000 if next_milestone >= 10000 else 1000

                if target_score > 0 and last_live_score >= target_score:
                    stop_reason = f"🎉 实机圆满达标！本局达到 {last_live_score:,} 分（双10消除×{game_vanishes}，共 {sim_drops} 步）！"
                    print(f"\n[VICTORY] {stop_reason}", flush=True)
                    vision.imwrite_unicode(os.path.join(LOGS_DIR, f"ROUTEB_VICTORY_s{last_live_score}_v{game_vanishes}.png"), frame)
                    break

                if top is None:
                    no_top_streak += 1
                    popup_btn = bot.find_play_again_button(frame)
                    if popup_btn is not None or no_top_streak >= 3:
                        pop_sc = vision.read_popup_score(frame, layout)
                        if pop_sc is not None and pop_sc >= last_live_score and pop_sc - last_live_score <= 1500:
                            last_live_score = pop_sc
                        stop_reason = f"本局结束：实测得分 {last_live_score:,} 分（双10消除×{game_vanishes}，最高 Lv{highest_lv_seen}，共 {sim_drops} 步）"
                        print(f"\n[GAME OVER] {stop_reason}", flush=True)
                        vision.imwrite_unicode(os.path.join(LOGS_DIR, f"ROUTEB_END_s{last_live_score}_v{game_vanishes}.png"), frame)
                        break
                    bot.sleep_checked(0.6, hwnd=hwnd)
                    continue
                no_top_streak = 0

                nxt = vision.detect_next_orb(frame, layout)
                next_lv = int(nxt[0]) if nxt is not None else 1
                orbs = vision.detect_board_orbs(frame, layout, top_orb=top, update_radii=True)
                max_lv = max((o.level for o in orbs), default=0)
                highest_lv_seen = max(highest_lv_seen, max_lv, top.level)

                # Detect genuinely swallowed click
                curr_orb_lvs = sorted(o.level for o in orbs)
                board_unchanged = False
                if (
                    sim_drops > 0
                    and len(orbs) == last_n_orbs
                    and curr_orb_lvs == last_orb_lvs
                    and last_live_score == prev_move_score
                    and top.level == last_top_lv
                    and next_lv == last_nxt_lv
                    and swallowed_retries < 2
                ):
                    used_sw = [False] * len(orbs)
                    all_frozen = True
                    for plv, px_o, py_o in last_orbs_xy:
                        bj = -1; bd2 = 1e18
                        for j, ob in enumerate(orbs):
                            if used_sw[j] or ob.level != plv:
                                continue
                            d2 = (ob.x - px_o) ** 2 + (ob.y - py_o) ** 2
                            if d2 < bd2:
                                bd2 = d2; bj = j
                        if bj < 0 or bd2 > 36.0:
                            all_frozen = False
                            break
                        used_sw[bj] = True
                    if all_frozen and plan_ptr > 0 and plan_ptr <= len(plan):
                        d_post, _, _ = check_live_drift(
                            orbs, last_live_score, plan[plan_ptr - 1][2], tol_px=drift_tol_px, score_fresh=False
                        )
                        if not d_post:
                            all_frozen = False
                    board_unchanged = all_frozen

                if board_unchanged:
                    if seq is not None and int(top.level) == int(seq[sim_drops - 1]):
                        swallowed_retries += 1
                        print(f"[WARN] Move {sim_drops} click genuinely swallowed (board frozen <6px, top still Lv{top.level}); retrying click!", flush=True)
                        if plan_ptr > 0:
                            plan_ptr -= 1
                        sim_drops -= 1
                        if clicked_pxs:
                            clicked_pxs.pop()
                    elif seq is None:
                        bot.sleep_checked(0.25, hwnd=hwnd)
                        frame2 = controller.capture_screen_bgr()
                        top2 = vision.detect_top_orb(frame2, layout, update_radius=False)
                        orbs2 = vision.detect_board_orbs(frame2, layout, top_orb=top2, update_radii=False) if top2 else orbs
                        if top2 and len(orbs2) == last_n_orbs and sorted(o.level for o in orbs2) == last_orb_lvs and top2.level == last_top_lv:
                            swallowed_retries += 1
                            print(f"[WARN] Blind move {sim_drops} click genuinely swallowed; retrying!", flush=True)
                            sim_drops -= 1
                            if clicked_pxs:
                                clicked_pxs.pop()
                else:
                    swallowed_retries = 0

                # Live Double-Lv10 Vanish detection
                curr_lv10_count = sum(1 for o in orbs if o.level == 10)
                score_delta = last_live_score - prev_move_score
                if lv10_present_streak >= 2 and curr_lv10_count < prev_lv10_count and score_delta >= 50:
                    game_vanishes += 1
                    print(
                        f"\n[DOUBLE_LV10_VANISH] 🎉🎉🎉 CONFIRMED DOUBLE Lv10 VANISH #{game_vanishes} "
                        f"at Move {sim_drops} (Score={last_live_score:,}, +{score_delta})!\n",
                        flush=True,
                    )
                    vision.imwrite_unicode(os.path.join(LOGS_DIR, f"ROUTEB_VANISH{game_vanishes}_m{sim_drops:04d}_s{last_live_score}.png"), frame)
                lv10_present_streak = (lv10_present_streak + 1) if curr_lv10_count > 0 else 0
                prev_lv10_count = curr_lv10_count

                # Check 2.0s emergency danger countdown.
                min_orb_top = min((o.y - o.r for o in orbs), default=float(layout.y2))
                danger_margin_px = min_orb_top - float(layout.danger_y)
                countdown_live = vision.check_danger_countdown_active(frame, layout)
                in_rescue = countdown_live if (recovered_seed is not None and plan_ptr < len(plan)) else (countdown_live or (danger_margin_px <= -3.0))
                if prev_was_rescue and not in_rescue:
                    rescue_saves += 1
                    print(f"[RESCUE-SAVED] 🛡️ 2.0s Countdown CLEARED at Move {sim_drops}!", flush=True)
                    plan = []
                    plan_end_sim = None
                    plan_ptr = 0

                # Update blind sequence observation (Moves 0..15+) until seed is locked!
                if recovered_seed is None:
                    if sim_drops > 0:
                        while len(blind_hist_sn) < sim_drops:
                            blind_hist_sn.append((int(last_live_score), int(len(orbs))))
                        blind_hist_sn[sim_drops - 1] = (int(last_live_score), int(len(orbs)))
                        if sim_drops < len(obs_levels):
                            if obs_levels[sim_drops] != int(top.level):
                                print(
                                    f"  [OBS-FIX] Move {sim_drops}: prev next_lv={obs_levels[sim_drops]} != top.level={top.level}; trusting top.level!",
                                    flush=True,
                                )
                                obs_levels[sim_drops] = int(top.level)
                        else:
                            obs_levels.append(int(top.level))
                        if len(obs_levels) <= sim_drops + 1:
                            obs_levels.append(next_lv)
                        else:
                            obs_levels[sim_drops + 1] = next_lv

                    if sim_drops >= 15 and len(obs_levels) >= 17:
                        if status_hud:
                            status_hud.update(
                                phase_kind="think",
                                stats=f"第 {sim_drops} 步 | {last_live_score:,} 分 | 已采集 {len(obs_levels)} 球",
                                phase="🔍 正在 24 核极速反推本局 32 位官方随机种子...",
                            )
                        t_c = time.perf_counter()
                        cands, mis = lcg.crack_seed(obs_levels[:16], allow_1_mismatch=True)
                        dt_c = (time.perf_counter() - t_c) * 1000.0
                        valid = []
                        for sd in cands:
                            s_test = lcg.generate_levels_nb(np.uint64(sd), len(obs_levels) + 4)
                            if all(int(s_test[k]) == int(obs_levels[k]) for k in range(16, len(obs_levels))):
                                valid.append(sd)
                        print(
                            f"[LCG-CRACK] obs={obs_levels} -> cands={len(cands)} (mis={mis}) valid={valid} in {dt_c:.1f}ms",
                            flush=True,
                        )
                        if len(valid) == 1:
                            recovered_seed = int(valid[0])
                            seq = lcg.generate_levels_nb(np.uint64(recovered_seed), 20000)
                            print(f"[SEED LOCKED] 🎯 Recovered exact 32-bit seed = {recovered_seed}!", flush=True)
                            twin_sim, twin_err = fine_tune_stage_and_build_twin(
                                recovered_seed, clicked_pxs, orbs, last_live_score, tf, hist_sn=blind_hist_sn
                            )
                            start_sim = twin_sim if twin_sim is not None else sync_sim_from_live_vision(
                                recovered_seed, sim_drops, orbs, tf, last_live_score, game_vanishes
                            )
                            segment_idx = 1
                            seg_target = target_score if target_score > 0 else (int(start_sim.score) + segment_gain)
                            seg_max_mvs = 1650 if target_score > 0 else 1350
                            plan, p_sc, p_v, p_dt, plan_end_sim = plan_live_pixel_trajectory(
                                planner, start_sim, tf,
                                target_score=seg_target, max_steps=seg_max_mvs, stop_after_vanish_gain=0,
                                beam_w=32, n_grid=12, max_cands=16, max_backtracks=4, apex_safe_u=2.5,
                                status_hud=status_hud, plan_label=f"第 {segment_idx} 段零误差规划(→{seg_target:,}分)",
                            )
                            plan_ptr = 0
                            replans_count += 1
                            print(
                                f"[PLAN READY] Locked Segment #{segment_idx} ({len(plan)} moves) -> pred {p_sc:,} pts (V={p_v}) in {p_dt:.1f}s!",
                                flush=True,
                            )
                            # Re-check Edge focus after 60s planning before clicking!
                            controller.check_guard(hwnd, "规划完成但 Edge 在后台（已自动暂停）")
                        elif sim_drops >= 19:
                            print("[WARN] Could not uniquely lock seed after 20 balls; continuing with Official-v6 blind search.", flush=True)

                # Decide move X!
                stats_str = (
                    f"路线B·第{sim_drops+1}步 | {last_live_score:,}分 {goal_tag}"
                    + (f" | 双10消×{game_vanishes}🎉" if game_vanishes > 0 else "")
                )
                mode_tag = ""
                is_twin_step = False
                if in_rescue:
                    rescue_attempts += 1
                    W_loc = float(layout.box_w); H_loc = float(layout.box_h)
                    sim_orbs = [
                        ai.SimOrb(
                            x=max(o.r, min(W_loc - o.r, o.x - layout.x1)),
                            y=min(H_loc - o.r, o.y - layout.y1),
                            r=o.r, level=o.level,
                        ) for o in orbs
                    ]
                    dec = ai.choose_rescue_move(
                        sim_orbs, curr_level=top.level, next_level=next_lv,
                        W=W_loc, H=H_loc, danger_y_local=float(layout.danger_y - layout.y1),
                        radii=layout.radii, box_x1=float(layout.x1), spawn_y_local=float(top.y - layout.y1),
                    )
                    drop_x_int = max(tf.x1_safe, min(tf.x2_safe, int(round(dec.drop_x_screen))))
                    mode_tag = f"RESCUE-T{dec.rescue_tier}"
                    prev_rescue_turbo_combo = bool((not prev_rescue_turbo_combo) and getattr(dec, "rescue_tier", 1) == 2)
                    plan = []
                    plan_end_sim = None
                    plan_ptr = 0
                elif recovered_seed is None:
                    t_ai = time.perf_counter()
                    drop_x_int, _ = choose_blind_move_off_v6(orbs, top.level, next_lv, tf, planner)
                    ai_ms = (time.perf_counter() - t_ai) * 1000.0
                    mode_tag = f"BLIND({sim_drops+1}/15, {ai_ms:.0f}ms)"
                    prev_rescue_turbo_combo = False
                else:
                    prev_rescue_turbo_combo = False
                    if seq is not None and sim_drops + 500 >= len(seq):
                        seq = lcg.generate_levels_nb(np.uint64(recovered_seed), len(seq) + 20000)

                    if seq is not None and int(top.level) != int(seq[sim_drops]):
                        found_shift = None
                        for delta in (1, -1, 2, -2, 3, -3):
                            idx_t = sim_drops + delta
                            if 0 <= idx_t < len(seq) - 2 and int(seq[idx_t]) == int(top.level) and int(seq[idx_t + 1]) == next_lv:
                                found_shift = idx_t
                                break
                        if found_shift is not None:
                            print(f"[SEQ-RESYNC] Adjusted sim_drops {sim_drops} -> {found_shift} to match (Lv{top.level}, Lv{next_lv})!", flush=True)
                            sim_drops = found_shift
                            plan = []
                            plan_end_sim = None
                            plan_ptr = 0

                    # Verify board alignment against previous planned move (including final move of segment!)
                    still_drifted = False
                    last_rsn = "ok"
                    if plan_ptr > 0 and plan_ptr <= len(plan):
                        drifted, merr, rsn = check_live_drift(
                            orbs, last_live_score, plan[plan_ptr - 1][2], tol_px=drift_tol_px, score_fresh=score_fresh
                        )
                        if drifted:
                            still_drifted = True
                            last_rsn = rsn
                            for _chk in range(4):
                                bot.sleep_checked(0.35, hwnd=hwnd)
                                frm2 = controller.capture_screen_bgr()
                                top2 = vision.detect_top_orb(frm2, layout, update_radius=False)
                                sc2 = vision.read_live_score(frm2, layout)
                                sc2_fresh = False
                                if sc2 is not None and sc2 >= last_live_score and sc2 - last_live_score <= 1500:
                                    last_live_score = sc2
                                    sc2_fresh = True
                                if top2 is None:
                                    break
                                orbs2 = vision.detect_board_orbs(frm2, layout, top_orb=top2, update_radii=False)
                                d2, m2, r2 = check_live_drift(
                                    orbs2, last_live_score, plan[plan_ptr - 1][2], tol_px=drift_tol_px, score_fresh=sc2_fresh
                                )
                                orbs = orbs2
                                last_rsn = r2
                                if not d2:
                                    still_drifted = False
                                    break
                                if not r2.startswith("pos_err") and _chk >= 1:
                                    break
                                if r2.startswith("pos_err") and m2 >= merr - 1.5 and _chk >= 1:
                                    break
                                merr = m2

                    if still_drifted:
                        drifts_count += 1
                        print(
                            f"\n[REPLAN #{replans_count+1}] Move {sim_drops} | LiveScore={last_live_score:,} V={game_vanishes} "
                            f"n={len(orbs)} | reason=drift:{last_rsn} -> re-syncing from Vision...",
                            flush=True,
                        )
                        sim_v = sync_sim_from_live_vision(recovered_seed, sim_drops, orbs, tf, last_live_score, game_vanishes)
                        seg_target = target_score if target_score > 0 else (last_live_score + segment_gain)
                        use_full = (target_score > 0 and max(0, target_score - last_live_score) <= 4500) or (drifts_count <= 1)
                        plan, p_sc, p_v, p_dt, plan_end_sim = plan_live_pixel_trajectory(
                            planner, sim_v, tf,
                            target_score=seg_target,
                            max_steps=1350 if use_full else 260,
                            stop_after_vanish_gain=0 if use_full else 1,
                            beam_w=32, n_grid=12, max_cands=16, max_backtracks=4, apex_safe_u=2.5,
                            jitter_guard_u=2.2,
                            status_hud=status_hud, plan_label=f"漂移恢复规划(#{drifts_count})",
                        )
                        plan_ptr = 0
                        replans_count += 1
                        controller.check_guard(hwnd, "重规划完成但 Edge 在后台（已自动暂停）")
                    elif plan_ptr >= len(plan):
                        # Seamless BIT-EXACT Endless Segment Chaining!
                        segment_idx += 1
                        if plan_end_sim is not None and len(plan) > 0:
                            seg_start_sim = plan_end_sim
                            seg_target = target_score if target_score > 0 else (int(seg_start_sim.score) + segment_gain)
                            print(
                                f"\n[ENDLESS-CHAIN #{segment_idx}] 🎯 Segment complete & 100% aligned "
                                f"(Move {sim_drops}, Score={last_live_score:,}, V={game_vanishes}, drifts={drifts_count})! "
                                f"Planning next +{segment_gain:,}-pt BIT-EXACT segment -> {seg_target:,}...",
                                flush=True,
                            )
                            j_guard = 0.0
                            p_lbl = f"第 {segment_idx} 段无缝续冲(→{seg_target:,}分)"
                        else:
                            seg_start_sim = sync_sim_from_live_vision(recovered_seed, sim_drops, orbs, tf, last_live_score, game_vanishes)
                            seg_target = target_score if target_score > 0 else (last_live_score + segment_gain)
                            print(
                                f"\n[REPLAN #{replans_count+1}] Move {sim_drops} | LiveScore={last_live_score:,} V={game_vanishes} "
                                f"n={len(orbs)} | reason=plan_exhausted -> planning segment #{segment_idx}...",
                                flush=True,
                            )
                            j_guard = 2.2
                            p_lbl = f"续段规划(#{segment_idx})"
                        plan, p_sc, p_v, p_dt, plan_end_sim = plan_live_pixel_trajectory(
                            planner, seg_start_sim, tf,
                            target_score=seg_target,
                            max_steps=1350,
                            stop_after_vanish_gain=0,
                            beam_w=32, n_grid=12, max_cands=16, max_backtracks=4, apex_safe_u=2.5,
                            jitter_guard_u=j_guard,
                            status_hud=status_hud, plan_label=p_lbl,
                        )
                        plan_ptr = 0
                        replans_count += 1
                        print(
                            f"[PLAN READY] Locked Segment #{segment_idx} ({len(plan)} moves) -> pred {p_sc:,} pts (V={p_v}) in {p_dt:.1f}s!",
                            flush=True,
                        )
                        controller.check_guard(hwnd, "续段规划完成但 Edge 在后台（已自动暂停）")

                    if plan_ptr < len(plan):
                        drop_x_int = int(plan[plan_ptr][0])
                        pred_sc_next = plan[plan_ptr][2]["score"]
                        expected_settle_s = float(plan[plan_ptr][2].get("settle_ticks", 110)) / 120.0
                        is_twin_step = True
                        mode_tag = f"TWIN(seg#{segment_idx}, rem={len(plan)-plan_ptr-1}, pred={pred_sc_next}, wait={expected_settle_s:.1f}s, drifts={drifts_count})"
                    else:
                        drop_x_int, _ = choose_blind_move_off_v6(orbs, top.level, next_lv, tf, planner)
                        expected_settle_s = 0.90
                        mode_tag = "FALLBACK-BLIND"

                top_name = hud.LEVEL_NAMES.get(top.level, f"Lv{top.level}")
                nxt_name = hud.LEVEL_NAMES.get(next_lv, f"Lv{next_lv}")
                if status_hud:
                    status_hud.update(
                        phase_kind="rescue" if in_rescue else "click",
                        stats=stats_str,
                        phase=(
                            f"🚨 2秒抢救投放 {top_name} -> X={drop_x_int}"
                            if in_rescue
                            else (f"盲打采样({sim_drops+1}/15) -> X={drop_x_int}" if recovered_seed is None else f"🎯 零误差孪生精准投放 {top_name} -> X={drop_x_int}")
                        ),
                        detail=f"当前: {top_name} → 下一个: {nxt_name}  |  场内 {len(orbs)} 球 · 最高 Lv{highest_lv_seen}",
                        strategy=f"模式: {mode_tag}  |  种子: {recovered_seed if recovered_seed is not None else '采集中...'}",
                        footer=f"漂移 {drifts_count} 次 · 已跑 {(time.perf_counter()-t_game_start)/60:.1f} 分  |  暂停/继续: 按钮或 F9  |  结束: 按钮或 F8",
                    )

                # Send physical mouse drop FIRST; commit move counters ONLY after click succeeds
                # so pausing mid-aim never loses or duplicates a move!
                controller.click_drop(
                    drop_x_int,
                    click_y,
                    hwnd,
                    aim_pause=0.050 if in_rescue else 0.10,
                    turbo=in_rescue,
                )

                print(
                    f"[M{sim_drops+1:04d}] Score={last_live_score:6d} | Top=Lv{top.level} Next=Lv{next_lv} | "
                    f"Orbs={len(orbs):2d}(peak={highest_lv_seen:2d}) | DropX={drop_x_int} | {mode_tag}",
                    flush=True,
                )

                if save_every > 0 and (sim_drops == 0 or sim_drops == 15 or in_rescue or (sim_drops + 1) % save_every == 0):
                    vis = vision.draw_debug_overlay(frame, layout, orbs, top, nxt, recommended_x=drop_x_int)
                    vision.imwrite_unicode(os.path.join(LOGS_DIR, f"ROUTEB_m{sim_drops+1:04d}_s{last_live_score}.png"), vis)

                if is_twin_step:
                    plan_ptr += 1
                last_n_orbs = len(orbs)
                last_orb_lvs = sorted(o.level for o in orbs)
                last_orbs_xy = [(int(o.level), float(o.x), float(o.y)) for o in orbs]
                last_top_lv = int(top.level)
                last_nxt_lv = next_lv
                prev_move_score = last_live_score
                prev_was_rescue = in_rescue
                clicked_pxs.append(drop_x_int)
                sim_drops += 1

            except controller.PauseRequested as pe:
                _wait_while_paused(hwnd, layout, status_hud, str(pe), stats_str=cur_stats_str)
                just_resumed = True
                continue

    except InterruptedError as e:
        stop_reason = str(e)
        print(f"\n[STOPPED] {stop_reason}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "用户按 Ctrl+C 停止"
        print(f"\n[STOPPED] {stop_reason}", flush=True)
    except Exception as e:
        import traceback
        stop_reason = f"异常停止: {e}"
        print(f"\n[ERROR] {stop_reason}", flush=True)
        traceback.print_exc()
    finally:
        controller.configure_pause_mode(False, hud_ref=None)
        if layout is not None:
            vision.save_radii_cache(layout, RADII_CACHE)
        if status_hud:
            status_hud.update(
                phase_kind="done",
                phase=f"已结束：{stop_reason}",
                detail=f"最终得分 {last_live_score:,} 分 | 双10消除×{game_vanishes} | 共 {sim_drops} 步 | 漂移重规划 {drifts_count} 次",
                strategy="状态栏 3 秒后自动关闭",
            )
            time.sleep(3.0)
            status_hud.close()
        print(
            f"\n=== ROUTE-B LIVE SUMMARY ===\n"
            f"  FinalScore={last_live_score:,} | DoubleLv10Vanishes={game_vanishes} | PeakLv=Lv{highest_lv_seen} | "
            f"Moves={sim_drops} | Seed={recovered_seed} | Drifts={drifts_count} | Replans={replans_count} | "
            f"Rescues={rescue_saves}/{rescue_attempts} | Reason={stop_reason}",
            flush=True,
        )
        if "失去焦点" not in stop_reason and "lost focus" not in stop_reason.lower():
            if controller.focus_antigravity_window(wait_s=0.15):
                print("[INFO] Switched foreground focus back to Antigravity window.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Route-B Official-v6 Live Edge Runner (Endless + Pause/Resume)")
    ap.add_argument("--precompile", action="store_true", help="Precompile & cache all Numba JIT engines then exit")
    ap.add_argument("--progress-base", type=int, default=0, help="Starting overall percentage (0-90) when invoked from installer")
    ap.add_argument("--target-score", type=int, default=0, help="Target score to stop at (0 = endless until game over!)")
    ap.add_argument("--segment-gain", type=int, default=15000, help="Score planned ahead per bit-exact endless segment")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--countdown", type=float, default=1.5)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--drift-tol", type=float, default=55.0)
    args = ap.parse_args()
    if args.precompile:
        precompile_all_engines(progress_base=args.progress_base)
    else:
        run_route_b_live(
            target_score=args.target_score,
            segment_gain=args.segment_gain,
            dry_run=args.dry_run,
            use_hud=not args.no_hud,
            countdown=args.countdown,
            save_every=args.save_every,
            drift_tol_px=args.drift_tol,
        )
