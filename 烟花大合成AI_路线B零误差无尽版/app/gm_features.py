"""
Mirror-invariant 68-feature geometric board encoder + pure-Numba Dual-Head MLP Value Network
for Expert Iteration on 造梦无双 · 烟花大合成.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

N_FEATS = 68
MAX_ORBS = 64


@njit(cache=True, nogil=True)
def extract_features_nb(
    ox_in: np.ndarray, oy: np.ndarray, or_: np.ndarray, olv: np.ndarray, n: int,
    W: float, H: float, danger_y: float, gm_heur: float = 0.0,
) -> np.ndarray:
    f = np.zeros(N_FEATS, dtype=np.float64)
    if n <= 0:
        f[15] = 1.0; f[16] = 1.0; f[17] = 1.0; f[18] = 1.0
        for c in range(5):
            f[19 + c] = 1.0
        f[66] = gm_heur * 1e-4
        return f

    avail_h = H - danger_y
    if avail_h < 1.0:
        avail_h = 1.0
    box_area = W * avail_h

    counts = np.zeros(11, dtype=np.int32)
    king_idx = 0
    king_lv = olv[0]
    king_y = oy[0]
    total_area = 0.0
    total_mass = 0.0
    tiny_n = 0
    small_n = 0
    y_sum = 0.0
    top1 = H; top2 = H; top3 = H

    for k in range(n):
        lk = olv[k]; yk = oy[k]; rk = or_[k]
        counts[lk] += 1
        total_area += math.pi * rk * rk
        total_mass += float(1 << (lk - 1))
        if lk <= 2: tiny_n += 1
        if lk <= 3: small_n += 1
        y_sum += yk
        ot = yk - rk
        if ot < top1:
            top3 = top2; top2 = top1; top1 = ot
        elif ot < top2:
            top3 = top2; top2 = ot
        elif ot < top3:
            top3 = ot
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

    for lv in range(1, 11):
        f[lv - 1] = float(counts[lv]) * 0.25

    f[10] = float(n) / 24.0
    f[11] = total_area / box_area
    f[12] = float(tiny_n) / 8.0
    f[13] = float(small_n) / 10.0
    f[14] = math.log(total_mass + 1.0) / 10.0

    f[15] = (top1 - danger_y) / avail_h
    f[16] = (top2 - danger_y) / avail_h
    f[17] = (top3 - danger_y) / avail_h
    f[18] = (y_sum / float(n) - danger_y) / avail_h

    col_top = np.full(5, H, dtype=np.float64)
    col_w = W * 0.20
    for k in range(n):
        xk, yk, rk = ox[k], oy[k], or_[k]
        ot = yk - rk
        c0 = int((xk - 0.75 * rk) / col_w)
        c1 = int((xk + 0.75 * rk) / col_w)
        if c0 < 0: c0 = 0
        if c1 > 4: c1 = 4
        for ci in range(c0, c1 + 1):
            if ot < col_top[ci]:
                col_top[ci] = ot
    for ci in range(5):
        f[19 + ci] = (col_top[ci] - danger_y) / avail_h

    kx, ky, kr = ox[king_idx], oy[king_idx], or_[king_idx]
    wall_gap_k = kx - kr if (kx - kr) > 0.0 else 0.0
    floor_gap_k = (H - kr) - ky if ((H - kr) - ky) > 0.0 else 0.0
    left_sp = kx - kr; right_sp = W - kx - kr
    max_sp = left_sp if left_sp > right_sp else right_sp

    behind_cnt = 0; behind_fl_cnt = 0; behind_max_lv = 0
    for k in range(n):
        if k == king_idx:
            continue
        if ox[k] < kx - 0.10 * kr and oy[k] >= ky - 0.25 * kr:
            behind_cnt += 1
            if oy[k] + or_[k] >= H - 30.0:
                behind_fl_cnt += 1
            if olv[k] > behind_max_lv:
                behind_max_lv = olv[k]

    f[24] = float(king_lv) / 10.0
    f[25] = wall_gap_k / W
    f[26] = floor_gap_k / avail_h
    f[27] = max_sp / W
    f[28] = kx / W
    f[29] = float(behind_cnt) / 5.0
    f[30] = float(behind_fl_cnt) / 3.0
    f[31] = float(behind_max_lv) / 10.0

    vanish_ready = 0.0
    twin10_max_out = 1.0
    twin10_min_fl = 0.0
    twin9_mid_gap = 0.0

    for slot, lv_d in enumerate((10, 9, 8, 7, 6)):
        base = 32 + slot * 3
        cnt_d = counts[lv_d]
        if cnt_d < 2:
            continue
        f[base] = float(cnt_d - 1)
        d_idx = np.empty(8, dtype=np.int32)
        nd = 0
        for k in range(n):
            if olv[k] == lv_d and nd < 8:
                d_idx[nd] = k; nd += 1
        ba, bb = d_idx[0], d_idx[1]
        best_dist = math.hypot(ox[bb] - ox[ba], oy[bb] - oy[ba])
        for ti in range(nd):
            ia = d_idx[ti]
            for tj in range(ti + 1, nd):
                ib = d_idx[tj]
                dd = math.hypot(ox[ib] - ox[ia], oy[ib] - oy[ia])
                if dd < best_dist:
                    best_dist = dd; ba = ia; bb = ib
        if ox[ba] > ox[bb]:
            tmp = ba; ba = bb; bb = tmp
        ax, ay, ar = ox[ba], oy[ba], or_[ba]
        bx_, by_, br_ = ox[bb], oy[bb], or_[bb]
        gap = best_dist - (ar + br_)
        if gap < 0.0: gap = 0.0
        f[base + 1] = gap / W

        vx = bx_ - ax; vy = by_ - ay; lsq = vx * vx + vy * vy
        blk_score = 0.0; n_small_b = 0
        min_ty = ay if ay < by_ else by_
        if lsq > 1.0:
            for k in range(n):
                if k == ba or k == bb:
                    continue
                xk, yk, rk, lk = ox[k], oy[k], or_[k], olv[k]
                t = ((xk - ax) * vx + (yk - ay) * vy) / lsq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx; py = ay + t * vy
                    perp = math.hypot(xk - px, yk - py)
                    if lk > lv_d:
                        if perp < 0.85 * rk + 0.65 * ar:
                            blk_score += 3.0
                    else:
                        if perp < 0.78 * ar + rk:
                            blk_score += 1.0; n_small_b += 1
                elif lv_d == 10 and (ax - 0.15 * ar) < xk < (bx_ + 0.15 * br_) and yk >= min_ty - 0.85 * ar:
                    if lk < 10:
                        blk_score += 1.0; n_small_b += 1
        f[base + 2] = blk_score / 5.0

        if lv_d == 10:
            out_l = ax - ar; out_r = W - bx_ - br_
            twin10_max_out = (out_l if out_l > out_r else out_r) / W
            twin10_min_fl = ((ay + ar) if (ay + ar) < (by_ + br_) else (by_ + br_)) / H
            if gap < 70.0 and n_small_b == 0:
                vanish_ready = 1.0
        elif lv_d == 9 and counts[10] >= 1:
            mx9 = 0.5 * (ax + bx_); my9 = 0.5 * (ay + by_)
            d10 = math.hypot(mx9 - kx, my9 - ky) - 2.0 * kr
            twin9_mid_gap = (d10 if d10 > 0.0 else 0.0) / W
            if gap < 60.0 and blk_score < 0.5 and d10 <= 25.0:
                vanish_ready = 0.8

    f[47] = twin10_max_out
    f[48] = twin10_min_fl
    f[49] = twin9_mid_gap

    if counts[10] >= 1:
        if counts[9] >= 1:
            best_g = 1e18
            for k in range(n):
                if olv[k] == 9:
                    g = math.hypot(ox[k] - kx, oy[k] - ky) - (kr + or_[k])
                    if g < best_g: best_g = g
            f[50] = (best_g if best_g > 0.0 else 0.0) / W
        if counts[8] >= 1:
            best_g = 1e18
            for k in range(n):
                if olv[k] == 8:
                    g = math.hypot(ox[k] - kx, oy[k] - ky) - (kr + or_[k])
                    if g < best_g: best_g = g
            f[51] = (best_g if best_g > 0.0 else 0.0) / W

    big_idx = np.empty(MAX_ORBS, dtype=np.int32)
    nb = 0
    for k in range(n):
        if olv[k] >= 5:
            big_idx[nb] = k; nb += 1

    casc_barriers = 0.0; casc_wedges = 0.0
    if nb >= 2:
        for slot_c, lv in enumerate((9, 8, 7, 6, 5)):
            if counts[lv] == 0 or counts[lv + 1] == 0:
                continue
            best_pair_gap = 1e18; best_ci = -1; best_pi = -1
            for bi in range(nb):
                ci = big_idx[bi]
                if olv[ci] != lv: continue
                for bj in range(nb):
                    pi = big_idx[bj]
                    if olv[pi] != lv + 1: continue
                    g = math.hypot(ox[pi] - ox[ci], oy[pi] - oy[ci]) - (or_[pi] + or_[ci])
                    if g < best_pair_gap:
                        best_pair_gap = g; best_ci = ci; best_pi = pi
            if best_ci != -1:
                gp = best_pair_gap if best_pair_gap > 0.0 else 0.0
                f[52 + slot_c] = gp / W
                cx, cy, cr = ox[best_ci], oy[best_ci], or_[best_ci]
                px1, py1, pr1 = ox[best_pi], oy[best_pi], or_[best_pi]
                vx = px1 - cx; vy = py1 - cy; lsq = vx * vx + vy * vy
                if lsq > 1.0:
                    max_r = pr1 if pr1 > cr else cr
                    for k in range(n):
                        if k == best_ci or k == best_pi: continue
                        lk = olv[k]
                        t = ((ox[k] - cx) * vx + (oy[k] - cy) * vy) / lsq
                        if 0.08 <= t <= 0.92:
                            qx = cx + t * vx; qy = cy + t * vy
                            perp = math.hypot(ox[k] - qx, oy[k] - qy)
                            if lk > lv + 1:
                                if perp < 0.85 * or_[k] + 0.55 * cr:
                                    casc_barriers += float(lv - 3)
                            elif lk < lv - 1 and gp < 210.0:
                                if perp < 0.72 * max_r + or_[k]:
                                    casc_wedges += 1.0
    f[57] = casc_barriers / 12.0
    f[58] = casc_wedges / 8.0

    inversions = 0.0
    buried_flags = np.zeros(MAX_ORBS, dtype=np.int8)
    has_friendly = np.zeros(MAX_ORBS, dtype=np.int8)
    near_t = 0.055 * W; same_t = 0.14 * W

    for i in range(n):
        x1, y1, r1, lv1 = ox[i], oy[i], or_[i], olv[i]
        for j in range(i + 1, n):
            x2, y2, r2, lv2 = ox[j], oy[j], or_[j], olv[j]
            d = math.hypot(x2 - x1, y2 - y1)
            gap = d - (r1 + r2)
            ld = abs(lv1 - lv2)
            if lv1 >= 4 and lv2 >= 4 and lv1 != lv2:
                if lv1 > lv2:
                    bx_, by_, br_, sx_, sy_, sr_, slv_ = x1, y1, r1, x2, y2, r2, lv2
                else:
                    bx_, by_, br_, sx_, sy_, sr_, slv_ = x2, y2, r2, x1, y1, r1, lv1
                if not (sy_ + 0.35 * sr_ < by_ - 0.25 * br_):
                    if bx_ > sx_ + 0.15 * sr_:
                        inversions += float(slv_ - 3)
            if ld == 1 and gap < near_t:
                if gap < 0.03 * W:
                    has_friendly[i] = 1; has_friendly[j] = 1
            elif ld == 0 and gap < same_t:
                has_friendly[i] = 1; has_friendly[j] = 1
            if lv1 != lv2:
                if lv1 > lv2:
                    bx_, by_, br_, blv_, sx_, sy_, sr_, slv_, s_idx = x1, y1, r1, lv1, x2, y2, r2, lv2, j
                else:
                    bx_, by_, br_, blv_, sx_, sy_, sr_, slv_, s_idx = x2, y2, r2, lv2, x1, y1, r1, lv1, i
                if by_ + 0.25 * br_ < sy_:
                    hd = abs(bx_ - sx_); cl = br_ + 0.45 * sr_
                    if hd < cl and (sy_ - sr_) - (by_ + br_) < 0.26 * H:
                        denom = sr_ * 1.1 if sr_ * 1.1 > 1.0 else 1.0
                        if (cl - hd) / denom > 0.42:
                            buried_flags[s_idx] = 1

    sealed_cnt = 0
    for idx in range(n):
        slv = olv[idx]
        if slv >= 8 or slv >= king_lv: continue
        sr = or_[idx]; sx = ox[idx]; sy_lim = oy[idx] - 0.12 * sr
        reach = False
        for oi_off in range(3):
            tx = sx if oi_off == 0 else (sx - 0.60 * sr if oi_off == 1 else sx + 0.60 * sr)
            if tx < sr + 1.0 or tx > W - sr - 1.0: continue
            blk = False
            for j in range(n):
                if j != idx and olv[j] != slv and oy[j] < sy_lim:
                    if abs(ox[j] - tx) < or_[j] + sr * 0.88:
                        blk = True; break
            if not blk:
                reach = True; break
        if not reach:
            buried_flags[idx] = 1; sealed_cnt += 1

    buried_cnt = 0; buried_mass = 0.0; fl_tiny_left = 0; fl_tiny_mid = 0; friendly_cnt = 0
    for idx in range(n):
        lv = olv[idx]
        if buried_flags[idx] != 0:
            buried_cnt += 1; buried_mass += float(lv)
        if has_friendly[idx] != 0: friendly_cnt += 1
        if lv <= 2 and (oy[idx] + or_[idx]) >= H - 26.0:
            if ox[idx] < 0.30 * W: fl_tiny_left += 1
            elif ox[idx] < 0.72 * W: fl_tiny_mid += 1

    f[59] = inversions / 20.0
    f[60] = float(buried_cnt) / 8.0
    f[61] = buried_mass / 30.0
    f[62] = float(sealed_cnt) / 6.0
    f[63] = float(fl_tiny_left) / 3.0
    f[64] = float(fl_tiny_mid) / 3.0
    f[65] = float(friendly_cnt) / float(n)
    f[66] = gm_heur * 1e-4
    f[67] = vanish_ready
    return f


@njit(cache=True, nogil=True)
def mlp_forward_nb(
    feats: np.ndarray, f_mean: np.ndarray, f_inv_std: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: float,
) -> float:
    D = feats.shape[0]
    H1 = W1.shape[0]
    H2 = W2.shape[0]

    x = np.empty(D, dtype=np.float64)
    for d in range(D):
        v = (feats[d] - f_mean[d]) * f_inv_std[d]
        if v > 6.0: v = 6.0
        elif v < -6.0: v = -6.0
        x[d] = v

    h1 = np.empty(H1, dtype=np.float64)
    for i in range(H1):
        s = b1[i]
        for d in range(D):
            s += W1[i, d] * x[d]
        h1[i] = math.tanh(s)

    out = b3
    for j in range(H2):
        s = b2[j]
        for i in range(H1):
            s += W2[j, i] * h1[i]
        out += W3[j] * math.tanh(s)
    return out


@njit(cache=True, nogil=True)
def mlp_ens_lcb_nb(
    feats: np.ndarray, f_mean: np.ndarray, f_inv_std: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: np.ndarray,
    lcb_beta: float,
) -> float:
    """
    Fast K-model stacked MLP inference with optional Pessimistic Lower-Confidence-Bound (LCB):
      V_LCB = mean(v_0..v_{K-1}) - lcb_beta * std(v_0..v_{K-1})
    Crushes Optimizer's Curse / OOD value-network hallucinations inside deep 4-ply Expectimax!
    """
    K = W1.shape[0]
    H1 = W1.shape[1]
    D = W1.shape[2]
    H2 = W2.shape[1]

    x = np.empty(D, dtype=np.float64)
    for d in range(D):
        v = (feats[d] - f_mean[d]) * f_inv_std[d]
        if v > 6.0: v = 6.0
        elif v < -6.0: v = -6.0
        x[d] = v

    h1 = np.empty(H1, dtype=np.float64)
    sum_v = 0.0
    sum_v2 = 0.0
    for m in range(K):
        for i in range(H1):
            s = b1[m, i]
            for d in range(D):
                s += W1[m, i, d] * x[d]
            h1[i] = math.tanh(s)
        out = b3[m]
        for j in range(H2):
            s = b2[m, j]
            for i in range(H1):
                s += W2[m, j, i] * h1[i]
            out += W3[m, j] * math.tanh(s)
        sum_v += out
        sum_v2 += out * out

    inv_k = 1.0 / float(K)
    mean_v = sum_v * inv_k
    if K <= 1 or lcb_beta == 0.0:
        return mean_v
    var_v = sum_v2 * inv_k - mean_v * mean_v
    if var_v <= 1e-12:
        return mean_v
    return mean_v - lcb_beta * math.sqrt(var_v)
