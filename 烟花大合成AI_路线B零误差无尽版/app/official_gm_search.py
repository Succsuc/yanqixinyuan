"""
official_gm_search.py
100% Official 4399 v6 Physics Search Engine (Heuristic 2/3-Ply + Dual-Head Neural Bellman 3/4-Ply).
- Uses `official_v6_fast.sim_drop_v6_ydown_nb` (exact YanQiXinYuanRound v6 physics!) at EVERY ply.
- Supports BOTH 68-feat (`gm_features`) and 104-feat X-Ray (`gm_features_v2`) stacked MLP ensembles.
- Strictly enforces Ply-1/2/3 death-depth ladder, branch gap_lim=55.0, CVaR tail safety, and
  optional mild knife-edge perturbation robustness (`pert_dx`) for 1:1 Vision transfer!
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

import gm_engine
import gm_features
import gm_features_v2
import gm_features_v3_off
import official_v6_fast as ov6

MAX_ORBS = 64
W_V = ov6.W_VIEW
H_V = ov6.H_VIEW
DY_V = ov6.DANGER_Y_VIEW
RADII_V = ov6.RADII_VIEW


@njit(cache=True, nogil=True)
def _is_dead_v6(oy, or_, n, warn_steps, ended):
    if ended != 0 or warn_steps >= 60:
        return True
    for k in range(n):
        if oy[k] - or_[k] <= DY_V:
            return True
    return False


@njit(cache=True, nogil=True)
def _top_y_v6(oy, or_, n):
    if n <= 0:
        return H_V
    ty = oy[0] - or_[0]
    for k in range(1, n):
        t = oy[k] - or_[k]
        if t < ty:
            ty = t
    return ty


@njit(cache=True, nogil=True)
def _eval_off_v6_guard_nb(ox, oy, or_, olv, n):
    """
    Official-v6 High-Floor-Friction Anti-Split Cascade Guard:
    In Official v6, floor Coulomb friction (-360*dt) + sleep lock cements wall-hugging giants.
    Penalizes the exact 4/4 autopsied Official-v6 death traps:
      1. Twin Lv10 separated by gap / Lv9 / Lv8 (opposite-wall checkmate!)
      2. Lv10 + Lv9 separated by gap or wedged Lv7/Lv8 (prevents opposite-wall 2nd Lv10!)
      3. Twin Lv9 separated by Lv10 / Lv8 or far apart on opposite walls!
      4. King orb (Lv9/Lv10) stranded in dead center of board instead of anchored to a wall!
    """
    if n < 2:
        return 0.0
    counts = np.zeros(11, dtype=np.int32)
    i10_a = -1; i10_b = -1
    i9_a = -1; i9_b = -1
    for k in range(n):
        lk = olv[k]
        counts[lk] += 1
        if lk == 10:
            if i10_a < 0: i10_a = k
            elif i10_b < 0: i10_b = k
        elif lk == 9:
            if i9_a < 0: i9_a = k
            elif i9_b < 0: i9_b = k

    pen = 0.0

    # 1. Twin Lv10: strong gap penalty + massive giant-blocker penalty (Lv9=-260, Lv8=-170, Lv7=-90)
    if i10_b >= 0:
        ax, ay, ar = ox[i10_a], oy[i10_a], or_[i10_a]
        bx, by, br = ox[i10_b], oy[i10_b], or_[i10_b]
        vx = bx - ax; vy = by - ay
        d = math.hypot(vx, vy)
        gap = d - (ar + br)
        if gap > 0.0:
            pen -= 0.75 * gap
        lsq = vx * vx + vy * vy
        if lsq > 1.0:
            max_blk = 0.0
            for k in range(n):
                if k == i10_a or k == i10_b:
                    continue
                lk = olv[k]
                if lk < 6:
                    continue
                t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx; py = ay + t * vy
                    lim = 0.85 * or_[k] + 0.65 * ar
                    if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                        wb = 260.0 if lk == 9 else (170.0 if lk == 8 else (95.0 if lk == 7 else 45.0))
                        if wb > max_blk:
                            max_blk = wb
            pen -= max_blk

    # 2. Lv10 + Lv9 cascade cohesion: keep Lv9 glued next to Lv10 (NOT on opposite wall!)
    if i10_a >= 0 and i9_a >= 0:
        ax, ay, ar = ox[i10_a], oy[i10_a], or_[i10_a]
        # Check every Lv9 against nearest Lv10
        for k9 in range(n):
            if olv[k9] != 9:
                continue
            bx, by, br = ox[k9], oy[k9], or_[k9]
            best_i10 = i10_a
            best_d = math.hypot(bx - ax, by - ay)
            if i10_b >= 0:
                d2 = math.hypot(bx - ox[i10_b], by - oy[i10_b])
                if d2 < best_d:
                    best_d = d2; best_i10 = i10_b
            ax0, ay0, ar0 = ox[best_i10], oy[best_i10], or_[best_i10]
            gap = best_d - (ar0 + br)
            if gap > 25.0:
                pen -= 0.42 * (gap - 25.0)
            # Blocker between Lv10 and Lv9 (Lv8/Lv7 wedged in between)
            vx = bx - ax0; vy = by - ay0
            lsq = vx * vx + vy * vy
            if lsq > 1.0 and gap > 20.0:
                for k in range(n):
                    if k == best_i10 or k == k9 or olv[k] < 7:
                        continue
                    t = ((ox[k] - ax0) * vx + (oy[k] - ay0) * vy) / lsq
                    if 0.08 <= t <= 0.92:
                        px = ax0 + t * vx; py = ay0 + t * vy
                        lim = 0.80 * or_[k] + 0.55 * br
                        if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                            pen -= 115.0 if olv[k] >= 8 else 55.0
                            break

    # 3. Twin Lv9: penalize Lv10/Lv8 wedged between them + wide split
    if i9_b >= 0:
        ax, ay, ar = ox[i9_a], oy[i9_a], or_[i9_a]
        bx, by, br = ox[i9_b], oy[i9_b], or_[i9_b]
        vx = bx - ax; vy = by - ay
        d = math.hypot(vx, vy)
        gap = d - (ar + br)
        if gap > 20.0:
            pen -= 0.35 * (gap - 20.0)
        lsq = vx * vx + vy * vy
        if lsq > 1.0:
            for k in range(n):
                if k == i9_a or k == i9_b or olv[k] < 8:
                    continue
                t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx; py = ay + t * vy
                    lim = 0.85 * or_[k] + 0.60 * ar
                    if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                        pen -= 180.0 if olv[k] == 10 else 105.0
                        break

    # 4. Single Lv10 stranded in dead center of board (splitting left & right halves!)
    if i10_a >= 0 and i10_b < 0:
        cx = ox[i10_a]
        wall_dist = min(cx - or_[i10_a], (W_V - cx) - or_[i10_a])
        if wall_dist > 140.0:
            pen -= 0.50 * (wall_dist - 140.0)

    return pen


@njit(cache=True, nogil=True)
def _eval_leaf_off_nb(
    ox, oy, or_, olv, n, warn_steps, ended, weights,
    f_mean, f_inv_std,
    W1, b1, W2, b2, W3, b3, y_scale,
    f_mean_b, f_inv_std_b,
    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
    nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w=0.0,
):
    if n <= 0:
        gh0 = 1200.0
        if nn_w == 0.0 and nn_b_w == 0.0:
            return heur_w * (gh0 * 0.008)
        f140 = gm_features_v3_off.extract_features_v3_nb(ox, oy, or_, olv, 0, W_V, H_V, DY_V, gh0)
        d1 = W1.shape[2]; d2 = W1_b.shape[2]
        v1 = (gm_features.mlp_ens_lcb_nb(f140 if d1 == 140 else (f140[:104] if d1 == 104 else f140[:68]), f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, lcb_beta) * y_scale) if nn_w != 0.0 else 0.0
        v2 = (gm_features.mlp_ens_lcb_nb(f140 if d2 == 140 else (f140[:104] if d2 == 104 else f140[:68]), f_mean_b, f_inv_std_b, W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, lcb_beta) * y_scale_b) if nn_b_w != 0.0 else 0.0
        return nn_w * v1 + nn_b_w * v2 + heur_w * (gh0 * 0.008)

    top_y = _top_y_v6(oy, or_, n)
    if ended != 0 or warn_steps >= 60 or top_y <= DY_V:
        over = DY_V - top_y
        if over < 0.0:
            over = 0.0
        return -1500.0 - 8.0 * over

    gh = gm_engine.evaluate_board_gm_nb(ox, oy, or_, olv, n, W_V, H_V, DY_V, weights)
    if nn_w == 0.0 and nn_b_w == 0.0:
        val = heur_w * (gh * 0.008)
    else:
        d1 = W1.shape[2]; d2 = W1_b.shape[2]
        if d1 == 140 or (nn_b_w != 0.0 and d2 == 140):
            f140 = gm_features_v3_off.extract_features_v3_nb(ox, oy, or_, olv, n, W_V, H_V, DY_V, gh)
            v1 = (gm_features.mlp_ens_lcb_nb(f140 if d1 == 140 else (f140[:104] if d1 == 104 else f140[:68]), f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, lcb_beta) * y_scale) if nn_w != 0.0 else 0.0
            v2 = (gm_features.mlp_ens_lcb_nb(f140 if d2 == 140 else (f140[:104] if d2 == 104 else f140[:68]), f_mean_b, f_inv_std_b, W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, lcb_beta) * y_scale_b) if nn_b_w != 0.0 else 0.0
        elif d1 == 104 or (nn_b_w != 0.0 and d2 == 104):
            f104 = gm_features_v2.extract_features_v2_nb(ox, oy, or_, olv, n, W_V, H_V, DY_V, gh)
            v1 = (gm_features.mlp_ens_lcb_nb(f104 if d1 == 104 else f104[:68], f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, lcb_beta) * y_scale) if nn_w != 0.0 else 0.0
            v2 = (gm_features.mlp_ens_lcb_nb(f104 if d2 == 104 else f104[:68], f_mean_b, f_inv_std_b, W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, lcb_beta) * y_scale_b) if nn_b_w != 0.0 else 0.0
        else:
            f68 = gm_features.extract_features_nb(ox, oy, or_, olv, n, W_V, H_V, DY_V, gh)
            v1 = (gm_features.mlp_ens_lcb_nb(f68, f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, lcb_beta) * y_scale) if nn_w != 0.0 else 0.0
            v2 = (gm_features.mlp_ens_lcb_nb(f68, f_mean_b, f_inv_std_b, W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, lcb_beta) * y_scale_b) if nn_b_w != 0.0 else 0.0
        val = nn_w * v1 + nn_b_w * v2 + heur_w * (gh * 0.008)

    # Mild near-danger buffer (< 24px above line)
    if top_y < DY_V + 24.0:
        fr = (DY_V + 24.0 - top_y) / 24.0
        val -= 140.0 * fr * fr
    if off_guard_w != 0.0:
        val += off_guard_w * _eval_off_v6_guard_nb(ox, oy, or_, olv, n)
    return val


@njit(cache=True, nogil=True)
def _ply4_expect_off_nb(
    b3x, b3y, b3r, b3lv, b3invm, b3n,
    weights, f_mean, f_inv_std,
    W1, b1, W2, b2, W3, b3, y_scale,
    f_mean_b, f_inv_std_b,
    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
    nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w,
    gamma_ply, cvar_a, vanish_bonus,
    s4_n_grid, s4_tmax, p4_mode,
):
    if p4_mode == 3:
        n_lvs = 3
        lvs = np.array([1, 3, 5], dtype=np.int32)
        lws = np.array([0.30, 0.40, 0.30], dtype=np.float64)
    else:
        n_lvs = 5
        lvs = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        lws = np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=np.float64)

    vals = np.empty(5, dtype=np.float64)
    for fi in range(n_lvs):
        f4_lv = lvs[fi]
        f4_xs, n_f4 = gm_engine.generate_gm_xs_nb(b3x, b3r, b3lv, b3n, f4_lv, W_V, RADII_V, s4_n_grid, 26.0, s4_tmax)
        best_f4 = -1e18
        for k4 in range(n_f4):
            ox4, oy4, or4, olv4, _, n4, gp4, nv4, _, _, ws4, en4 = ov6.sim_drop_v6_ydown_nb(
                b3x, b3y, b3r, b3lv, b3invm, b3n, f4_xs[k4], f4_lv,
                260, 10, 6.0, 16)
            ev4 = _eval_leaf_off_nb(
                ox4, oy4, or4, olv4, n4, ws4, en4, weights,
                f_mean, f_inv_std,
                W1, b1, W2, b2, W3, b3, y_scale,
                f_mean_b, f_inv_std_b,
                W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w)
            v4 = gp4 + float(nv4) * vanish_bonus + gamma_ply * ev4
            if v4 > best_f4:
                best_f4 = v4
        vals[fi] = best_f4

    if n_lvs == 3:
        mean_v = lws[0] * vals[0] + lws[1] * vals[1] + lws[2] * vals[2]
        min_v = vals[0]
        if vals[1] < min_v:
            min_v = vals[1]
        if vals[2] < min_v:
            min_v = vals[2]
        return (1.0 - cvar_a) * mean_v + cvar_a * min_v

    mean_v = 0.2 * (vals[0] + vals[1] + vals[2] + vals[3] + vals[4])
    m1 = 1e18; m2 = 1e18
    for fi in range(5):
        v = vals[fi]
        if v < m1:
            m2 = m1; m1 = v
        elif v < m2:
            m2 = v
    return (1.0 - cvar_a) * mean_v + cvar_a * (0.5 * (m1 + m2))


@njit(cache=True, nogil=True)
def _ply3_expect_off_nb(
    b2x, b2y, b2r, b2lv, b2invm, b2n,
    weights, f_mean, f_inv_std,
    W1, b1, W2, b2, W3, b3, y_scale,
    f_mean_b, f_inv_std_b,
    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
    nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w,
    gamma_ply, cvar_a, vanish_bonus,
    s3_n_grid, s3_tmax, do_ply4, k3_beam, k3_gap_lim, s4_n_grid, s4_tmax, p4_mode,
):
    vals = np.empty(5, dtype=np.float64)
    for fi in range(5):
        f3_lv = fi + 1
        f3_xs, n_f3 = gm_engine.generate_gm_xs_nb(b2x, b2r, b2lv, b2n, f3_lv, W_V, RADII_V, s3_n_grid, 22.0, s3_tmax)
        if not do_ply4:
            best_f3 = -1e18
            for k3 in range(n_f3):
                ox3, oy3, or3, olv3, _, n3, gp3, nv3, _, _, ws3, en3 = ov6.sim_drop_v6_ydown_nb(
                    b2x, b2y, b2r, b2lv, b2invm, b2n, f3_xs[k3], f3_lv,
                    300, 10, 5.0, 20)
                dead3 = _is_dead_v6(oy3, or3, n3, ws3, en3)
                ev3 = _eval_leaf_off_nb(
                    ox3, oy3, or3, olv3, n3, ws3, en3, weights,
                    f_mean, f_inv_std,
                    W1, b1, W2, b2, W3, b3, y_scale,
                    f_mean_b, f_inv_std_b,
                    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                    nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w)
                if dead3:
                    ev3 -= 400.0
                v3 = gp3 + float(nv3) * vanish_bonus + gamma_ply * ev3
                if v3 > best_f3:
                    best_f3 = v3
            vals[fi] = best_f3
        else:
            b3_v = np.empty(n_f3, dtype=np.float64)
            b3_gp = np.empty(n_f3, dtype=np.float64)
            b3_nv = np.empty(n_f3, dtype=np.int32)
            b3_dead = np.zeros(n_f3, dtype=np.int8)
            b3_bx = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
            b3_by = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
            b3_br = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
            b3_blv = np.empty((n_f3, MAX_ORBS), dtype=np.int32)
            b3_binvm = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
            b3_bn = np.empty(n_f3, dtype=np.int32)

            for k3 in range(n_f3):
                ox3, oy3, or3, olv3, oim3, n3, gp3, nv3, _, _, ws3, en3 = ov6.sim_drop_v6_ydown_nb(
                    b2x, b2y, b2r, b2lv, b2invm, b2n, f3_xs[k3], f3_lv,
                    300, 10, 5.0, 20)
                dead3 = _is_dead_v6(oy3, or3, n3, ws3, en3)
                ev3 = _eval_leaf_off_nb(
                    ox3, oy3, or3, olv3, n3, ws3, en3, weights,
                    f_mean, f_inv_std,
                    W1, b1, W2, b2, W3, b3, y_scale,
                    f_mean_b, f_inv_std_b,
                    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                    nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w)
                if dead3:
                    ev3 -= 400.0
                    b3_dead[k3] = 1
                b3_v[k3] = gp3 + float(nv3) * vanish_bonus + gamma_ply * ev3
                b3_gp[k3] = gp3
                b3_nv[k3] = nv3
                b3_bn[k3] = n3
                for q in range(n3):
                    b3_bx[k3, q] = ox3[q]; b3_by[k3, q] = oy3[q]
                    b3_br[k3, q] = or3[q]; b3_blv[k3, q] = olv3[q]; b3_binvm[k3, q] = oim3[q]

            ord3 = np.argsort(-b3_v)
            k3_lim = k3_beam if k3_beam < n_f3 else n_f3
            best_f3 = -1e18
            top3_v = b3_v[ord3[0]] if n_f3 > 0 else -1e18
            for r3 in range(k3_lim):
                idx3 = ord3[r3]
                if r3 > 0 and (top3_v - b3_v[idx3]) > k3_gap_lim:
                    break
                if b3_dead[idx3] != 0:
                    v3_4 = b3_v[idx3]
                else:
                    e4 = _ply4_expect_off_nb(
                        b3_bx[idx3], b3_by[idx3], b3_br[idx3], b3_blv[idx3], b3_binvm[idx3], b3_bn[idx3],
                        weights, f_mean, f_inv_std,
                        W1, b1, W2, b2, W3, b3, y_scale,
                        f_mean_b, f_inv_std_b,
                        W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                        nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w,
                        gamma_ply, cvar_a, vanish_bonus,
                        s4_n_grid, s4_tmax, p4_mode)
                    v3_4 = b3_gp[idx3] + float(b3_nv[idx3]) * vanish_bonus + gamma_ply * e4
                if v3_4 > best_f3:
                    best_f3 = v3_4
            vals[fi] = best_f3

    mean_v = 0.2 * (vals[0] + vals[1] + vals[2] + vals[3] + vals[4])
    m1 = 1e18; m2 = 1e18
    for fi in range(5):
        v = vals[fi]
        if v < m1:
            m2 = m1; m1 = v
        elif v < m2:
            m2 = v
    return (1.0 - cvar_a) * mean_v + cvar_a * (0.5 * (m1 + m2))


@njit(cache=True, nogil=True)
def choose_best_move_off_nb(
    bx, by, br, blv, binvm, bn,
    curr_level, next_level, weights,
    f_mean, f_inv_std,
    W1, b1, W2, b2, W3, b3, y_scale,
    f_mean_b, f_inv_std_b,
    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
    nn_w=0.0, nn_b_w=0.0, heur_w=1.0, lcb_beta=0.0,
    gamma_ply=0.985, cvar_a=0.20, vanish_bonus=550.0,
    ply_mode=3,           # 2 = fast 2-ply, 3 = 3-ply expectimax, 4 = adaptive 4-ply sniper
    pert_dx=3.5,          # mild knife-edge perturbation (0.0 disables)
    pert_w=0.14,
    off_guard_w=0.0,
    s1_grid_ov=0, s1_beam_ov=0, s2_grid_ov=0, s3_grid_ov=0,
):
    """
    Choose best drop X (in W=941 view pixels) using 100% Official v6 Physics!
    Returns (best_x_view, best_val).
    """
    if bn == 0:
        r0 = 15.0 + 9.0 * float(curr_level)
        # Drop cleanly near left wall (classic corner-anchor opening!)
        return (r0 + 8.0) * ov6.S_OFF, 0.0

    cnt10 = 0; cnt9 = 0; cnt8 = 0
    top_y_in = H_V
    for k in range(bn):
        lk = blv[k]
        if lk == 10:
            cnt10 += 1
        elif lk == 9:
            cnt9 += 1
        elif lk == 8:
            cnt8 += 1
        ty = by[k] - br[k]
        if ty < top_y_in:
            top_y_in = ty

    is_checkmate = (cnt10 >= 2) or (cnt10 >= 1 and cnt9 >= 2) or (cnt10 >= 1 and cnt9 >= 1 and cnt8 >= 1)
    is_red = is_checkmate or (top_y_in < DY_V + 200.0)
    is_mid = (cnt10 >= 1) or (cnt9 >= 1) or (top_y_in < DY_V + 340.0)

    # Search widths tuned for crisp Official v6 speed (~80-220ms/m!)
    if ply_mode == 2:
        s1_grid = 18; s1_beam = 8; s2_grid = 12; top_p3 = 0
    elif ply_mode == 3:
        s1_grid = 20 if is_red else 16
        s1_beam = 7 if is_red else 6
        s2_grid = 12 if is_red else 10
        top_p3 = 4 if is_red else 3
    else:  # ply_mode == 4: adaptive 4-ply sniper
        s1_grid = 22 if is_red else (18 if is_mid else 16)
        s1_beam = 8 if is_red else 6
        s2_grid = 13 if is_red else 10
        top_p3 = 4 if is_red else 3

    s3_grid = 8 if is_red else 7
    s3_tmax = 7 if is_red else 6
    if s1_grid_ov > 0: s1_grid = s1_grid_ov
    if s1_beam_ov > 0: s1_beam = s1_beam_ov
    if s2_grid_ov > 0: s2_grid = s2_grid_ov
    if s3_grid_ov > 0: s3_grid = s3_grid_ov

    cand_xs, n_cands = gm_engine.generate_gm_xs_nb(bx, br, blv, bn, curr_level, W_V, RADII_V, s1_grid, 14.0, 10)
    if n_cands <= 0:
        return W_V * 0.5, -1e9

    # ---- PLY 1 ----
    s1_sc = np.empty(n_cands, dtype=np.float64)
    s1_gp = np.empty(n_cands, dtype=np.float64)
    s1_nv = np.empty(n_cands, dtype=np.int32)
    s1_dead = np.zeros(n_cands, dtype=np.int8)
    s1_bx = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_by = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_br = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_blv = np.empty((n_cands, MAX_ORBS), dtype=np.int32)
    s1_binvm = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_bn = np.empty(n_cands, dtype=np.int32)

    for i1 in range(n_cands):
        ox1, oy1, or1, olv1, oim1, n1, gp1, nv1, _, _, ws1, en1 = ov6.sim_drop_v6_ydown_nb(
            bx, by, br, blv, binvm, bn, cand_xs[i1], curr_level,
            420, 12, 4.0, 28)
        dead1 = _is_dead_v6(oy1, or1, n1, ws1, en1)
        ev1 = _eval_leaf_off_nb(
            ox1, oy1, or1, olv1, n1, ws1, en1, weights,
            f_mean, f_inv_std,
            W1, b1, W2, b2, W3, b3, y_scale,
            f_mean_b, f_inv_std_b,
            W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
            nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w)
        if dead1:
            s1_dead[i1] = 1
            ev1 -= 4000.0
        s1_sc[i1] = gp1 + float(nv1) * vanish_bonus + gamma_ply * ev1
        s1_gp[i1] = gp1
        s1_nv[i1] = nv1
        s1_bn[i1] = n1
        for q in range(n1):
            s1_bx[i1, q] = ox1[q]; s1_by[i1, q] = oy1[q]
            s1_br[i1, q] = or1[q]; s1_blv[i1, q] = olv1[q]; s1_binvm[i1, q] = oim1[q]

    ord1 = np.argsort(-s1_sc)
    k1_lim = s1_beam if s1_beam < n_cands else n_cands

    # ---- PLY 2 (+ PLY 3 / 4) ----
    s2_best = np.full(k1_lim, -1e18, dtype=np.float64)
    p2_best_x = np.zeros(k1_lim, dtype=np.float64)

    # Also store top Ply-2 boards for Ply-3/4 refinement
    max_b2 = 2
    b2_idx1 = np.empty((k1_lim, max_b2), dtype=np.int32)
    b2_v = np.full((k1_lim, max_b2), -1e18, dtype=np.float64)
    b2_gp = np.zeros((k1_lim, max_b2), dtype=np.float64)
    b2_nv = np.zeros((k1_lim, max_b2), dtype=np.int32)
    b2_dead = np.zeros((k1_lim, max_b2), dtype=np.int8)
    b2_bx = np.empty((k1_lim, max_b2, MAX_ORBS), dtype=np.float64)
    b2_by = np.empty((k1_lim, max_b2, MAX_ORBS), dtype=np.float64)
    b2_br = np.empty((k1_lim, max_b2, MAX_ORBS), dtype=np.float64)
    b2_blv = np.empty((k1_lim, max_b2, MAX_ORBS), dtype=np.int32)
    b2_binvm = np.empty((k1_lim, max_b2, MAX_ORBS), dtype=np.float64)
    b2_bn = np.zeros((k1_lim, max_b2), dtype=np.int32)
    b2_cnt = np.zeros(k1_lim, dtype=np.int32)

    for r1 in range(k1_lim):
        i1 = ord1[r1]
        if s1_dead[i1] != 0:
            s2_best[r1] = s1_sc[i1]
            continue
        b1n = s1_bn[i1]
        nxs, nnx = gm_engine.generate_gm_xs_nb(
            s1_bx[i1], s1_br[i1], s1_blv[i1], b1n, next_level, W_V, RADII_V, s2_grid, 16.0, 8)
        best2 = -1e18
        second2 = -1e18
        for j2 in range(nnx):
            ox2, oy2, or2, olv2, oim2, n2, gp2, nv2, _, _, ws2, en2 = ov6.sim_drop_v6_ydown_nb(
                s1_bx[i1], s1_by[i1], s1_br[i1], s1_blv[i1], s1_binvm[i1], b1n,
                nxs[j2], next_level,
                360, 10, 5.0, 24)
            dead2 = _is_dead_v6(oy2, or2, n2, ws2, en2)
            ev2 = _eval_leaf_off_nb(
                ox2, oy2, or2, olv2, n2, ws2, en2, weights,
                f_mean, f_inv_std,
                W1, b1, W2, b2, W3, b3, y_scale,
                f_mean_b, f_inv_std_b,
                W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w)
            if dead2:
                ev2 -= 1700.0
            v2 = s1_gp[i1] + float(s1_nv[i1]) * vanish_bonus + gamma_ply * (gp2 + float(nv2) * vanish_bonus + gamma_ply * ev2)
            if v2 > best2:
                # Shift old best into slot 1
                if b2_cnt[r1] >= 1:
                    second2 = best2
                    b2_v[r1, 1] = b2_v[r1, 0]; b2_gp[r1, 1] = b2_gp[r1, 0]
                    b2_nv[r1, 1] = b2_nv[r1, 0]; b2_dead[r1, 1] = b2_dead[r1, 0]
                    b2_bn[r1, 1] = b2_bn[r1, 0]
                    for q in range(b2_bn[r1, 0]):
                        b2_bx[r1, 1, q] = b2_bx[r1, 0, q]; b2_by[r1, 1, q] = b2_by[r1, 0, q]
                        b2_br[r1, 1, q] = b2_br[r1, 0, q]; b2_blv[r1, 1, q] = b2_blv[r1, 0, q]
                        b2_binvm[r1, 1, q] = b2_binvm[r1, 0, q]
                    b2_cnt[r1] = 2
                else:
                    b2_cnt[r1] = 1
                best2 = v2
                p2_best_x[r1] = nxs[j2]
                b2_v[r1, 0] = v2; b2_gp[r1, 0] = gp2; b2_nv[r1, 0] = nv2
                b2_dead[r1, 0] = 1 if dead2 else 0; b2_bn[r1, 0] = n2
                for q in range(n2):
                    b2_bx[r1, 0, q] = ox2[q]; b2_by[r1, 0, q] = oy2[q]
                    b2_br[r1, 0, q] = or2[q]; b2_blv[r1, 0, q] = olv2[q]; b2_binvm[r1, 0, q] = oim2[q]
            elif v2 > second2:
                second2 = v2
                b2_v[r1, 1] = v2; b2_gp[r1, 1] = gp2; b2_nv[r1, 1] = nv2
                b2_dead[r1, 1] = 1 if dead2 else 0; b2_bn[r1, 1] = n2
                for q in range(n2):
                    b2_bx[r1, 1, q] = ox2[q]; b2_by[r1, 1, q] = oy2[q]
                    b2_br[r1, 1, q] = or2[q]; b2_blv[r1, 1, q] = olv2[q]; b2_binvm[r1, 1, q] = oim2[q]
                b2_cnt[r1] = 2
        s2_best[r1] = best2

    # ---- PLY 3 / 4 REFINEMENT ----
    final_sc = s2_best.copy()
    if top_p3 > 0:
        ord2 = np.argsort(-s2_best)
        n_p3 = top_p3 if top_p3 < k1_lim else k1_lim
        do_p4_any = (ply_mode >= 4) and (is_red or is_mid)
        p4_mode = 5 if is_red else 3
        s4_grid = 6 if is_red else 5
        s4_tmax = 5 if is_red else 4
        b2_gap_lim = 55.0
        k3_gap_lim = 55.0

        for rr in range(n_p3):
            r1 = ord2[rr]
            i1 = ord1[r1]
            if s1_dead[i1] != 0 or b2_cnt[r1] == 0:
                continue
            best_p3 = -1e18
            top2_v = b2_v[r1, 0]
            nb2 = b2_cnt[r1] if do_p4_any or is_red else 1
            for slot in range(nb2):
                if slot > 0 and (top2_v - b2_v[r1, slot]) > b2_gap_lim:
                    break
                if b2_dead[r1, slot] != 0:
                    val3 = b2_v[r1, slot]
                else:
                    e3 = _ply3_expect_off_nb(
                        b2_bx[r1, slot], b2_by[r1, slot], b2_br[r1, slot], b2_blv[r1, slot], b2_binvm[r1, slot], b2_bn[r1, slot],
                        weights, f_mean, f_inv_std,
                        W1, b1, W2, b2, W3, b3, y_scale,
                        f_mean_b, f_inv_std_b,
                        W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                        nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w,
                        gamma_ply, cvar_a, vanish_bonus,
                        s3_grid, s3_tmax, do_p4_any, 2, k3_gap_lim, s4_grid, s4_tmax, p4_mode)
                    val3 = (s1_gp[i1] + float(s1_nv[i1]) * vanish_bonus
                            + gamma_ply * (b2_gp[r1, slot] + float(b2_nv[r1, slot]) * vanish_bonus + gamma_ply * e3))
                if val3 > best_p3:
                    best_p3 = val3
            final_sc[r1] = best_p3

        # Re-rank only evaluated top_p3 candidates cleanly against unrefined ones
        # Ensure unrefined candidates cannot accidentally beat refined ones on scale offset
        best_r1 = ord2[0]
        best_val = final_sc[best_r1]
        for rr in range(1, n_p3):
            r1 = ord2[rr]
            if final_sc[r1] > best_val:
                best_val = final_sc[r1]
                best_r1 = r1
    else:
        best_r1 = 0
        best_val = final_sc[0]
        for r1 in range(1, k1_lim):
            if final_sc[r1] > best_val:
                best_val = final_sc[r1]
                best_r1 = r1

    # ---- OPTIONAL MILD KNIFE-EDGE PERTURBATION GUARD (±pert_dx on top-3 finalists) ----
    if pert_dx > 0.0 and pert_w > 0.0:
        pool_n = top_p3 if (top_p3 > 0 and top_p3 < k1_lim) else (3 if k1_lim >= 3 else k1_lim)
        ord_f = np.argsort(-final_sc) if top_p3 == 0 else np.argsort(-s2_best)
        best_comb = -1e18
        best_x = cand_xs[ord1[best_r1]]
        for rr in range(pool_n):
            r1 = ord_f[rr]
            i1 = ord1[r1]
            sc_nom = final_sc[r1]
            if s1_dead[i1] != 0:
                comb = sc_nom
            else:
                # Check ±pert_dx at Ply 1 (fast 2-drop safety check against knife-edge spikes!)
                x0 = cand_xs[i1]
                p_min = 1e18
                for sgn in (-1.0, 1.0):
                    oxp, oyp, orp, olvp, _, np_, gpp, nvp, _, _, wsp, enp = ov6.sim_drop_v6_ydown_nb(
                        bx, by, br, blv, binvm, bn, x0 + sgn * pert_dx, curr_level,
                        360, 10, 5.0, 24)
                    deadp = _is_dead_v6(oyp, orp, np_, wsp, enp)
                    evp = _eval_leaf_off_nb(
                        oxp, oyp, orp, olvp, np_, wsp, enp, weights,
                        f_mean, f_inv_std,
                        W1, b1, W2, b2, W3, b3, y_scale,
                        f_mean_b, f_inv_std_b,
                        W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b,
                        nn_w, nn_b_w, heur_w, lcb_beta, off_guard_w)
                    if deadp:
                        evp -= 4000.0
                    vp = gpp + float(nvp) * vanish_bonus + gamma_ply * evp
                    if vp < p_min:
                        p_min = vp
                # Compare perturbed worst-case vs nominal Ply-1 score
                drop_delta = p_min - s1_sc[i1]
                if drop_delta > 0.0:
                    drop_delta = 0.0
                comb = sc_nom + pert_w * drop_delta
            if comb > best_comb:
                best_comb = comb
                best_x = cand_xs[i1]
        return best_x, best_comb

    return cand_xs[ord1[best_r1]], best_val
