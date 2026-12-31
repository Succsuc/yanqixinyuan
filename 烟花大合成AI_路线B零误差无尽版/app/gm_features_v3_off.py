"""
gm_features_v3_off.py
140-Feature Mirror-Invariant Official-4399-v6 X-Ray Board Encoder!
Strict superset of proven 104-feat (`gm_features_v2`) + 36 Official-v6-Native Features (`f[104..139]`):
  - f[104..119]: Adjacent Cascade Cohesion for (10->9), (9->8), (8->7), (7->6):
                 [sealed_gap/W, mono_order_ok, wedge_count/4, open_well_width/W] x 4
  - f[120..125]: Pre-Berlin-Wall & Berlin-Wall detectors:
                 [L10_splits_9_9, L10_splits_9_8, L10_splits_9_7, L9_splits_8_8, L9_splits_8_7, king_center_drift]
  - f[126..131]: Official-v6 High-Friction Floor Burial X-Ray:
                 [pebbles_on_floor/8, pebbles_under_giants/8, pebbles_between_top2/4,
                  buried_mass_log, king_wall_gap/W, king_floor_gap/H]
  - f[132..139]: Global Official-v6 Progress & Mergeability:
                 [phi_bank/2000, area_fill_frac, min_same_gap_hi/W, min_same_gap_lo/W,
                  n_touching_same/5, n_touching_casc/6, top2_y_diff/H, col_roughness]
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

import gm_features_v2

N_FEATS_V3 = 140
MAX_ORBS = 64

_BANK_LV = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 54.0, 148.0, 366.0, 852.0], dtype=np.float64)


@njit(cache=True, nogil=True)
def extract_features_v3_nb(
    ox_in: np.ndarray, oy: np.ndarray, or_: np.ndarray, olv: np.ndarray, n: int,
    W: float, H: float, danger_y: float, gm_heur: float = 0.0,
) -> np.ndarray:
    f = np.zeros(N_FEATS_V3, dtype=np.float64)
    f104 = gm_features_v2.extract_features_v2_nb(ox_in, oy, or_, olv, n, W, H, danger_y, gm_heur)
    for i in range(104):
        f[i] = f104[i]

    if n <= 0:
        f[104] = 1.0; f[108] = 1.0; f[112] = 1.0; f[116] = 1.0
        f[107] = 1.0; f[111] = 1.0; f[115] = 1.0; f[119] = 1.0
        f[134] = 1.0; f[135] = 1.0
        return f

    avail_h = H - danger_y
    if avail_h < 1.0:
        avail_h = 1.0

    # Exact canonical mirror flip (king orb on LEFT -> anchor wall is x=0, open wall is x=W!)
    king_idx = 0; king_lv = olv[0]; king_y = oy[0]
    counts = np.zeros(11, dtype=np.int32)
    phi_bank = 0.0
    tot_area = 0.0
    for k in range(n):
        lk = olv[k]; yk = oy[k]; rk = or_[k]
        counts[lk] += 1
        phi_bank += _BANK_LV[lk]
        tot_area += math.pi * rk * rk
        if lk > king_lv or (lk == king_lv and yk > king_y):
            king_lv = lk; king_y = yk; king_idx = k

    flip = False
    if king_lv >= 5:
        if ox_in[king_idx] > 0.5 * W:
            flip = True
    else:
        wm_x = 0.0; wm_s = 0.0
        for k in range(n):
            w_m = float(1 << (olv[k] - 1))
            wm_x += ox_in[k] * w_m; wm_s += w_m
        if wm_s > 0.0 and (wm_x / wm_s) > 0.5 * W:
            flip = True

    ox = np.empty(n, dtype=np.float64)
    if flip:
        for k in range(n):
            ox[k] = W - ox_in[k]
    else:
        for k in range(n):
            ox[k] = ox_in[k]

    # 1. f[104..119]: Adjacent Cascade Cohesion for (10->9), (9->8), (8->7), (7->6)
    for slot_c in range(4):
        lv_hi = 10 - slot_c
        lv_lo = lv_hi - 1
        base = 104 + slot_c * 4
        if counts[lv_hi] == 0 or counts[lv_lo] == 0:
            f[base] = 1.0
            f[base + 3] = 1.0
            continue
        # Most anchor-hugging (smallest ox) lv_hi
        i_hi = -1; best_x_hi = 1e18
        for k in range(n):
            if olv[k] == lv_hi and ox[k] < best_x_hi:
                best_x_hi = ox[k]; i_hi = k
        # Closest lv_lo to i_hi
        best_g = 1e18; i_lo = -1
        for k in range(n):
            if olv[k] != lv_lo:
                continue
            g = math.hypot(ox[k] - ox[i_hi], oy[k] - oy[i_hi]) - (or_[k] + or_[i_hi])
            if g < 0.0: g = 0.0
            if g < best_g:
                best_g = g; i_lo = k
        f[base] = min(1.0, best_g / W)
        # Mono order ok: lv_lo sits on OPEN side of lv_hi (ox[i_lo] >= ox[i_hi] - 0.15*r_hi)
        f[base + 1] = 1.0 if (ox[i_lo] >= ox[i_hi] - 0.15 * or_[i_hi]) else -1.0
        # Wedge count between i_hi and i_lo
        ax = ox[i_hi]; ay = oy[i_hi]; bx = ox[i_lo]; by = oy[i_lo]; br = or_[i_lo]
        vx = bx - ax; vy = by - ay; lsq = vx * vx + vy * vy
        wcnt = 0.0
        if lsq > 1.0 and best_g > 8.0:
            for k in range(n):
                if k == i_hi or k == i_lo:
                    continue
                t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                if 0.06 <= t <= 0.94:
                    px = ax + t * vx; py = ay + t * vy
                    lim = 0.80 * or_[k] + 0.55 * br
                    if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                        wcnt += 1.0 if olv[k] < 7 else 2.0
        f[base + 2] = min(1.0, wcnt / 4.0)
        # Open well width to the RIGHT of lv_lo
        well_w = (W - (ox[i_lo] + or_[i_lo])) / W
        f[base + 3] = well_w if well_w > 0.0 else 0.0

    # 2. f[120..125]: Berlin-Wall & Pre-Berlin-Wall Detectors!
    # Check if lv_hi sits horizontally BETWEEN primary lv_lo and a 2nd lv_lo / lv_lo-1 / lv_lo-2!
    if counts[10] >= 1 and counts[9] >= 1:
        i10 = -1; bx10 = 1e18
        for k in range(n):
            if olv[k] == 10 and ox[k] < bx10:
                bx10 = ox[k]; i10 = k
        # Primary Lv9 (closest to i10)
        i9 = -1; bg9 = 1e18
        for k in range(n):
            if olv[k] == 9:
                g = math.hypot(ox[k] - ox[i10], oy[k] - oy[i10])
                if g < bg9: bg9 = g; i9 = k
        side9 = ox[i9] - ox[i10]
        if abs(side9) > 20.0:
            for k in range(n):
                if k == i10 or k == i9:
                    continue
                sk = ox[k] - ox[i10]
                if sk * side9 < 0.0 and abs(sk) > 28.0:
                    if olv[k] == 9: f[120] = 1.0
                    elif olv[k] == 8: f[121] = 1.0
                    elif olv[k] == 7: f[122] = 1.0

    if counts[9] >= 1 and counts[8] >= 1:
        i9 = -1; bx9 = 1e18
        for k in range(n):
            if olv[k] == 9 and ox[k] < bx9:
                bx9 = ox[k]; i9 = k
        i8 = -1; bg8 = 1e18
        for k in range(n):
            if olv[k] == 8:
                g = math.hypot(ox[k] - ox[i9], oy[k] - oy[i9])
                if g < bg8: bg8 = g; i8 = k
        side8 = ox[i8] - ox[i9]
        if abs(side8) > 20.0:
            for k in range(n):
                if k == i9 or k == i8:
                    continue
                sk = ox[k] - ox[i9]
                if sk * side8 < 0.0 and abs(sk) > 28.0:
                    if olv[k] == 8: f[123] = 1.0
                    elif olv[k] == 7: f[124] = 1.0

    # King center drift (0 = pinned to wall, 1 = stranded dead center x = 0.5*W!)
    kx = ox[king_idx]; kr = or_[king_idx]
    w_avail = max(1.0, 0.5 * W - kr)
    f[125] = min(1.0, max(0.0, (kx - kr) / w_avail))

    # 3. f[126..131]: Official-v6 High-Friction Floor Burial X-Ray!
    peb_fl = 0.0; peb_under_giant = 0.0; bur_mass = 0.0
    for k in range(n):
        lk = olv[k]; xk = ox[k]; yk = oy[k]; rk = or_[k]
        on_fl = (yk + rk) >= H - 28.0
        if lk <= 4 and on_fl:
            peb_fl += 1.0
        under_g = False
        for p in range(n):
            if p == k or olv[p] <= lk:
                continue
            if oy[p] < yk - 0.10 * rk and abs(ox[p] - xk) < 0.90 * (or_[p] + rk):
                bur_mass += float(1 << (olv[p] - 1)) * 0.01 * float(olv[p] - lk)
                if lk <= 4 and olv[p] >= 7:
                    under_g = True
        if under_g:
            peb_under_giant += 1.0

    # Find #2 largest orb for top-2 between-pebbles & y_diff
    sec_idx = -1; sec_lv = -1; sec_y = -1e18
    for k in range(n):
        if k == king_idx:
            continue
        if olv[k] > sec_lv or (olv[k] == sec_lv and oy[k] > sec_y):
            sec_lv = olv[k]; sec_y = oy[k]; sec_idx = k
    peb_top2 = 0.0
    if sec_idx >= 0:
        lo_x = min(ox[king_idx], ox[sec_idx]); hi_x = max(ox[king_idx], ox[sec_idx])
        top_ref = min(oy[king_idx], oy[sec_idx])
        for k in range(n):
            if k == king_idx or k == sec_idx:
                continue
            if olv[k] <= 5 and lo_x < ox[k] < hi_x and oy[k] >= top_ref - 0.5 * kr:
                peb_top2 += 1.0
        f[138] = (oy[king_idx] - oy[sec_idx]) / avail_h

    f[126] = min(1.0, peb_fl / 8.0)
    f[127] = min(1.0, peb_under_giant / 8.0)
    f[128] = min(1.0, peb_top2 / 4.0)
    f[129] = min(1.0, math.log1p(bur_mass) / 6.0)
    f[130] = min(1.0, max(0.0, (kx - kr) / W))
    f[131] = min(1.0, max(0.0, (H - kr - king_y) / avail_h))

    # 4. f[132..139]: Global Official-v6 Progress & Mergeability!
    f[132] = phi_bank / 2000.0
    f[133] = tot_area / (W * avail_h)

    min_same_hi = 1.0; min_same_lo = 1.0
    n_touch_same = 0.0; n_touch_casc = 0.0
    for i in range(n):
        li = olv[i]; xi = ox[i]; yi = oy[i]; ri = or_[i]
        for j in range(i + 1, n):
            lj = olv[j]
            diff = li - lj
            if diff < -1 or diff > 1:
                continue
            g = math.hypot(ox[j] - xi, oy[j] - yi) - (ri + or_[j])
            if g < 0.0: g = 0.0
            gn = g / W
            if diff == 0:
                if li >= 6 and gn < min_same_hi: min_same_hi = gn
                if li <= 5 and gn < min_same_lo: min_same_lo = gn
                if g < 35.0: n_touch_same += 1.0
            else:
                if g < 35.0 and (li >= 5 or lj >= 5): n_touch_casc += 1.0

    f[134] = min(1.0, min_same_hi)
    f[135] = min(1.0, min_same_lo)
    f[136] = min(1.0, n_touch_same / 5.0)
    f[137] = min(1.0, n_touch_casc / 6.0)
    # Column roughness from 8-col skyline f[96..103]
    rough = 0.0
    for c in range(7):
        rough += abs(f[96 + c + 1] - f[96 + c])
    f[139] = min(1.0, rough / 2.5)

    return f


@njit(parallel=True, nogil=True)
def extract_batch_v3_nb(ox_arr, oy_arr, olv_arr, bn_arr, gh_arr, W, H, danger_y, radii_arr):
    N = bn_arr.shape[0]
    X_out = np.empty((N, N_FEATS_V3), dtype=np.float32)
    for idx in prange(N):
        n = int(bn_arr[idx])
        if n > 64:
            n = 64
        bx = np.empty(64, dtype=np.float64)
        by = np.empty(64, dtype=np.float64)
        br = np.empty(64, dtype=np.float64)
        blv = np.empty(64, dtype=np.int32)
        for k in range(n):
            lv = int(olv_arr[idx, k])
            bx[k] = float(ox_arr[idx, k])
            by[k] = float(oy_arr[idx, k])
            blv[k] = lv
            br[k] = radii_arr[lv]
        fv = extract_features_v3_nb(bx, by, br, blv, n, W, H, danger_y, float(gh_arr[idx]))
        for d in range(N_FEATS_V3):
            X_out[idx, d] = np.float32(fv[d])
    return X_out


if __name__ == "__main__":
    # Unit test: 0.000000 mirror invariance!
    import official_v6_fast as ov6
    rng = np.random.default_rng(7)
    max_diff = 0.0
    for _ in range(30):
        n = int(rng.integers(5, 22))
        lvs = rng.integers(1, 11, size=n).astype(np.int32)
        rs = np.array([ov6.RADII_VIEW[l] for l in lvs], dtype=np.float64)
        xs = rng.uniform(80.0, ov6.W_VIEW - 80.0, size=n)
        ys = rng.uniform(220.0, ov6.H_VIEW - 60.0, size=n)
        f1 = extract_features_v3_nb(xs, ys, rs, lvs, n, ov6.W_VIEW, ov6.H_VIEW, ov6.DANGER_Y_VIEW, 5000.0)
        f2 = extract_features_v3_nb(ov6.W_VIEW - xs, ys, rs, lvs, n, ov6.W_VIEW, ov6.H_VIEW, ov6.DANGER_Y_VIEW, 5000.0)
        d = float(np.max(np.abs(f1 - f2)))
        if d > max_diff: max_diff = d
    print(f"gm_features_v3_off (140-feat) mirror-invariance max diff = {max_diff:.3e}")
