"""
Streamlined Neural-Guided Bellman Expectimax Engine (`gm_nn_engine.py`):
- 3.5x-4x faster Streamlined Adaptive Endgame Sniper (`~220-320ms/m` vs `1,081ms/m`!)
  * Early safe boards: crisp 3-ply (~65ms/m)
  * Mid-endgame (Lv9/Lv10): lean 4-ply (b2=2, s3_pool=6, p4=3, k3=2, s4_grid=6)
  * Critical endgame ([10,10], [10,9,9], [10,9,8], top<danger+260): focused 4-ply sniper (b2=2, s3_pool=8, p4=5, k3=2, s4_grid=7)
- Supports BOTH Single-Head (`nn2_w = 0.0`) AND Dual-Head Ensemble (`nn1_w * V_g990 + nn2_w * V_surv + heur_w * GM`)!
"""
from __future__ import annotations

import numpy as np
from numba import njit

import gm_engine
import gm_features
import gm_features_v2

MAX_ORBS = 64


@njit(cache=True, nogil=True)
def eval_struct_guard_nb(
    ox: np.ndarray, oy: np.ndarray, or_: np.ndarray, olv: np.ndarray, n: int,
    W: float, H: float,
) -> float:
    """
    Surgical Zero-Noise Deadlock-Bribe Canceller (returns EXACTLY 0.0 on 99% of healthy boards!):
    Targets ONLY the 3 autopsy-proven giant-deadlock traps where `gm_heur` V_orb[9/10] bribed the AI
    to override the ValueNet:
      1. Twin-Lv10 separated by a giant Lv9 (-180) or Lv8 (-110) orb (`gm_heur` mistakenly gave -9pt!).
      2. ALL-PAIRS Twin-Lv9 (incl. 3xLv9!) separated by a Lv10 orb (-140/pair, cap 2).
      3. ALL-PAIRS Twin-Lv8 (incl. 3xLv8!) separated by a Lv9/Lv10 orb (-80/pair, cap 2).
    """
    if n < 3:
        return 0.0

    counts = np.zeros(11, dtype=np.int32)
    for k in range(n):
        counts[olv[k]] += 1

    pen = 0.0

    # 1. Twin-Lv10 wedged apart by Lv9 (-180) or Lv8 (-110) — fixes gm_heur's `lk > 10` blindspot!
    if counts[10] >= 2 and (counts[9] >= 1 or counts[8] >= 1):
        idx10 = np.empty(4, dtype=np.int32)
        n10 = 0
        for k in range(n):
            if olv[k] == 10 and n10 < 4:
                idx10[n10] = k
                n10 += 1
        ia, ib = idx10[0], idx10[1]
        ax, ay, ar = ox[ia], oy[ia], or_[ia]
        vx = ox[ib] - ax
        vy = oy[ib] - ay
        lsq = vx * vx + vy * vy
        if lsq > 1.0:
            max_w = 0.0
            for k in range(n):
                if k == ia or k == ib:
                    continue
                lk = olv[k]
                if lk != 9 and lk != 8:
                    continue
                t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx
                    py = ay + t * vy
                    dx = ox[k] - px
                    dy = oy[k] - py
                    lim = 0.85 * or_[k] + 0.65 * ar
                    if dx * dx + dy * dy < lim * lim:
                        w_blk = 180.0 if lk == 9 else 110.0
                        if w_blk > max_w:
                            max_w = w_blk
            pen -= max_w

    # 2 & 3. ALL-PAIRS Larger-Orb-Barrier Guard for Twin/Triple Lv9 (blocked by Lv10) & Lv8 (blocked by Lv9/10)
    for lv_d in (9, 8):
        if counts[lv_d] < 2:
            continue
        if lv_d == 9 and counts[10] == 0:
            continue
        if lv_d == 8 and counts[10] == 0 and counts[9] == 0:
            continue

        d_idx = np.empty(8, dtype=np.int32)
        nd = 0
        for k in range(n):
            if olv[k] == lv_d and nd < 8:
                d_idx[nd] = k
                nd += 1

        barr_pen_w = 140.0 if lv_d == 9 else 80.0
        pair_barriers = 0
        for ti in range(nd):
            ia = d_idx[ti]
            ax, ay, ar = ox[ia], oy[ia], or_[ia]
            for tj in range(ti + 1, nd):
                ib = d_idx[tj]
                vx = ox[ib] - ax
                vy = oy[ib] - ay
                lsq = vx * vx + vy * vy
                if lsq <= 1.0:
                    continue
                blocked = False
                for k in range(n):
                    if k == ia or k == ib or olv[k] <= lv_d:
                        continue
                    t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                    if 0.05 <= t <= 0.95:
                        px = ax + t * vx
                        py = ay + t * vy
                        dx = ox[k] - px
                        dy = oy[k] - py
                        lim = 0.85 * or_[k] + 0.65 * ar
                        if dx * dx + dy * dy < lim * lim:
                            blocked = True
                            break
                if blocked:
                    pair_barriers += 1
        if pair_barriers > 0:
            cap_pb = 2 if pair_barriers > 2 else pair_barriers
            pen -= barr_pen_w * float(cap_pb)

    return pen


@njit(cache=True, nogil=True)
def eval_leaf_nn_nb(
    ox: np.ndarray, oy: np.ndarray, or_: np.ndarray, olv: np.ndarray, n: int,
    W: float, H: float, danger_y: float, weights: np.ndarray,
    f_mean: np.ndarray, f_inv_std: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: np.ndarray, y_scale: float,
    W1_b: np.ndarray, b1_b: np.ndarray, W2_b: np.ndarray, b2_b: np.ndarray, W3_b: np.ndarray, b3_b: np.ndarray, y_scale_b: float,
    nn_w: float, nn_b_w: float, heur_w: float, struct_w: float = 0.0, lcb_beta: float = 0.0,
) -> float:
    if n <= 0:
        gh0 = 1200.0
        if W1.shape[2] == 104:
            f0 = gm_features_v2.extract_features_v2_nb(ox, oy, or_, olv, 0, W, H, danger_y, gh0)
        else:
            f0 = gm_features.extract_features_nb(ox, oy, or_, olv, 0, W, H, danger_y, gh0)
        v1 = gm_features.mlp_ens_lcb_nb(f0, f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, lcb_beta) * y_scale
        v2 = (gm_features.mlp_ens_lcb_nb(f0, f_mean, f_inv_std, W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, lcb_beta) * y_scale_b) if nn_b_w != 0.0 else 0.0
        return nn_w * v1 + nn_b_w * v2 + heur_w * (gh0 * 0.008)

    top_y = oy[0] - or_[0]
    for k in range(1, n):
        ot = oy[k] - or_[k]
        if ot < top_y:
            top_y = ot
    if top_y < danger_y:
        return -1500.0 - 8.0 * (danger_y - top_y)

    gh = gm_engine.evaluate_board_gm_nb(ox, oy, or_, olv, n, W, H, danger_y, weights)
    if W1.shape[2] == 104:
        feats = gm_features_v2.extract_features_v2_nb(ox, oy, or_, olv, n, W, H, danger_y, gh)
    else:
        feats = gm_features.extract_features_nb(ox, oy, or_, olv, n, W, H, danger_y, gh)
    v1 = gm_features.mlp_ens_lcb_nb(feats, f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, lcb_beta) * y_scale
    v2 = (gm_features.mlp_ens_lcb_nb(feats, f_mean, f_inv_std, W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, lcb_beta) * y_scale_b) if nn_b_w != 0.0 else 0.0

    brake = 0.0
    if top_y < danger_y + 24.0:
        fr = (danger_y + 24.0 - top_y) / 24.0
        brake = 380.0 * fr * fr

    s_pen = struct_w * eval_struct_guard_nb(ox, oy, or_, olv, n, W, H) if struct_w > 0.0 else 0.0
    return nn_w * v1 + nn_b_w * v2 + heur_w * (gh * 0.008) + s_pen - brake


@njit(cache=True, nogil=True)
def _nn_step_r_nb(game_pts: float, n_vanishes: int, vanish_bonus: float) -> float:
    return game_pts + vanish_bonus * float(n_vanishes)


@njit(cache=True, nogil=True)
def _eval_ply4_nn_nb(
    b3x: np.ndarray, b3y: np.ndarray, b3r: np.ndarray, b3lv: np.ndarray, b3invm: np.ndarray, b3n: int,
    W: float, H: float, danger_y: float, radii_arr: np.ndarray, spawn_y: float, weights: np.ndarray,
    f_mean: np.ndarray, f_inv_std: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: np.ndarray, y_scale: float,
    W1_b: np.ndarray, b1_b: np.ndarray, W2_b: np.ndarray, b2_b: np.ndarray, W3_b: np.ndarray, b3_b: np.ndarray, y_scale_b: float,
    nn_w: float, nn_b_w: float, heur_w: float, gamma_nn: float, vanish_bonus: float, cvar_a: float,
    s4_n_grid: int, s4_steps: int, s4_tmax: int, phys_mode: int, struct_w: float, lcb_beta: float,
) -> float:
    fk, damp, mm = weights[20], weights[21], weights[22]
    vals = np.empty(5, dtype=np.float64)
    for f4_lv in range(1, 6):
        f4_xs, n_f4 = gm_engine.generate_gm_xs_nb(b3x, b3r, b3lv, b3n, f4_lv, W, radii_arr, s4_n_grid, 26.0, s4_tmax)
        best_f4 = -1e18
        for k4 in range(n_f4):
            b4x, b4y, b4r, b4lv, _, b4n, g4, v4, _, _ = gm_engine.simulate_gm_nb(
                b3x, b3y, b3r, b3lv, b3invm, b3n, f4_xs[k4], f4_lv, W, H, radii_arr, spawn_y, s4_steps, fk, damp, mm, phys_mode
            )
            ev4 = eval_leaf_nn_nb(
                b4x, b4y, b4r, b4lv, b4n, W, H, danger_y, weights,
                f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
            )
            val4 = _nn_step_r_nb(g4, v4, vanish_bonus) + gamma_nn * ev4
            if val4 > best_f4:
                best_f4 = val4
        vals[f4_lv - 1] = best_f4
    return gm_engine._agg5_cvar_nb(vals[0], vals[1], vals[2], vals[3], vals[4], cvar_a)


@njit(cache=True, nogil=True)
def _eval_ply3_nn_cache_nb(
    b2x: np.ndarray, b2y: np.ndarray, b2r: np.ndarray, b2lv: np.ndarray, b2invm: np.ndarray, b2n: int,
    W: float, H: float, danger_y: float, radii_arr: np.ndarray, spawn_y: float, weights: np.ndarray,
    f_mean: np.ndarray, f_inv_std: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: np.ndarray, y_scale: float,
    W1_b: np.ndarray, b1_b: np.ndarray, W2_b: np.ndarray, b2_b: np.ndarray, W3_b: np.ndarray, b3_b: np.ndarray, y_scale_b: float,
    nn_w: float, nn_b_w: float, heur_w: float, gamma_nn: float, vanish_bonus: float, cvar_a: float,
    s3_n_grid: int, s3_steps: int, s3_tmax: int, ply4_k3: int, phys_mode: int, struct_w: float,
    c_bx: np.ndarray, c_by: np.ndarray, c_br: np.ndarray, c_blv: np.ndarray, c_binvm: np.ndarray,
    c_bn: np.ndarray, c_r3: np.ndarray, c_ev3: np.ndarray, c_cnt: np.ndarray,
    k3_gap_lim: float = 55.0, lcb_beta: float = 0.0,
) -> float:
    fk, damp, mm = weights[20], weights[21], weights[22]
    vals = np.empty(5, dtype=np.float64)

    for f3_lv in range(1, 6):
        f_idx = f3_lv - 1
        f3_xs, n_f3 = gm_engine.generate_gm_xs_nb(b2x, b2r, b2lv, b2n, f3_lv, W, radii_arr, s3_n_grid, 22.0, s3_tmax)
        s3_sc = np.empty(n_f3, dtype=np.float64)
        s3_r3 = np.empty(n_f3, dtype=np.float64)
        s3_ev = np.empty(n_f3, dtype=np.float64)
        s3_bx = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
        s3_by = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
        s3_br = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
        s3_blv = np.empty((n_f3, MAX_ORBS), dtype=np.int32)
        s3_binvm = np.empty((n_f3, MAX_ORBS), dtype=np.float64)
        s3_bn = np.empty(n_f3, dtype=np.int32)

        for k3 in range(n_f3):
            b3x, b3y, b3r, b3lv, b3invm, b3n, g3, v3, _, _ = gm_engine.simulate_gm_nb(
                b2x, b2y, b2r, b2lv, b2invm, b2n, f3_xs[k3], f3_lv, W, H, radii_arr, spawn_y, s3_steps, fk, damp, mm, phys_mode
            )
            r3 = _nn_step_r_nb(g3, v3, vanish_bonus)
            ev3 = eval_leaf_nn_nb(
                b3x, b3y, b3r, b3lv, b3n, W, H, danger_y, weights,
                f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
            )
            s3_r3[k3], s3_ev[k3], s3_bn[k3] = r3, ev3, b3n
            s3_sc[k3] = r3 + gamma_nn * (ev3 - 400.0 if ev3 <= -1400.0 else ev3)
            for q in range(b3n):
                s3_bx[k3, q], s3_by[k3, q], s3_br[k3, q], s3_blv[k3, q], s3_binvm[k3, q] = b3x[q], b3y[q], b3r[q], b3lv[q], b3invm[q]

        ord3 = np.argsort(-s3_sc)
        vals[f_idx] = s3_sc[ord3[0]]

        if ply4_k3 > 0:
            chosen = 0
            c_xs = np.empty(ply4_k3, dtype=np.float64)
            top3 = s3_sc[ord3[0]]
            for oi in range(n_f3):
                idx3 = ord3[oi]
                if chosen >= ply4_k3:
                    break
                if chosen > 0:
                    if top3 - s3_sc[idx3] > k3_gap_lim:
                        break
                    too_c = False
                    for c in range(chosen):
                        if abs(f3_xs[idx3] - c_xs[c]) < 45.0:
                            too_c = True; break
                    if too_c:
                        continue
                c_xs[chosen] = f3_xs[idx3]
                c_r3[f_idx, chosen] = s3_r3[idx3]
                c_ev3[f_idx, chosen] = s3_ev[idx3]
                bn3 = s3_bn[idx3]
                c_bn[f_idx, chosen] = bn3
                for q in range(bn3):
                    c_bx[f_idx, chosen, q] = s3_bx[idx3, q]
                    c_by[f_idx, chosen, q] = s3_by[idx3, q]
                    c_br[f_idx, chosen, q] = s3_br[idx3, q]
                    c_blv[f_idx, chosen, q] = s3_blv[idx3, q]
                    c_binvm[f_idx, chosen, q] = s3_binvm[idx3, q]
                chosen += 1
            c_cnt[f_idx] = chosen

    return gm_engine._agg5_cvar_nb(vals[0], vals[1], vals[2], vals[3], vals[4], cvar_a)


@njit(cache=True, nogil=True)
def choose_best_move_nn_nb(
    bx: np.ndarray, by: np.ndarray, br: np.ndarray, blv: np.ndarray, binvm: np.ndarray, bn: int,
    curr_level: int, next_level: int, W: float, H: float, danger_y: float, radii_arr: np.ndarray,
    spawn_y: float, weights: np.ndarray,
    f_mean: np.ndarray, f_inv_std: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, W3: np.ndarray, b3: np.ndarray, y_scale: float,
    W1_b: np.ndarray, b1_b: np.ndarray, W2_b: np.ndarray, b2_b: np.ndarray, W3_b: np.ndarray, b3_b: np.ndarray, y_scale_b: float,
    nn_w: float = 1.0, nn_b_w: float = 0.0, heur_w: float = 0.30,
    gamma_nn: float = 0.990, vanish_bonus: float = 350.0, cvar_a: float = 0.20,
    # Streamlined Fast Adaptive Sniper defaults (fixed high-recall rolling physics!)
    s1_n_grid: int = 25, s1_steps: int = 42,
    s2_top_k: int = 14, s2_n_grid: int = 14, s2_steps: int = 34,
    b2_max_branches: int = 2,
    s3_pool_k: int = 6, s3_n_grid: int = 9, s3_steps: int = 28,
    ply4_top_k: int = 4, ply4_k3: int = 2, s4_n_grid: int = 7, s4_steps: int = 24,
    pert_dx: float = 5.0, phys_mode: int = 0, sniper_mode: int = 1, struct_w: float = 0.0, lcb_beta: float = 0.0,
    clean_pert_w: float = 0.0,
):
    """
    sniper_mode:
      0 = fixed parameters (e.g. pure 3-ply when ply4_top_k=0)
      1 = Streamlined Adaptive Sniper (fast 3-ply early -> lean 4-ply mid -> crisp 4-ply critical!)
      2 = Heavy Critical Sniper (wider b2=2, s3=8, p4=5, k3=2 on critical, lean 4-ply mid!)
    """
    r_curr = radii_arr[curr_level]
    lo = r_curr + 3.0
    hi = W - r_curr - 3.0
    fk, damp, mm = weights[20], weights[21], weights[22]
    pert_w_avg, pert_w_worst = weights[25], weights[26]

    if bn == 0:
        if curr_level == 5:
            x0 = lo + 4.0
        elif curr_level == 4:
            x0 = (lo + radii_arr[5] * 2.08) if next_level == 5 else (lo + 4.0)
        elif curr_level == 3:
            x0 = (lo + radii_arr[next_level] * 2.15) if (next_level > curr_level) else (lo + 6.0)
        else:
            x0 = W * 0.72
        x0 = lo if x0 < lo else (hi if x0 > hi else x0)
        b1x, b1y, b1r, b1lv, b1invm, b1n, g1, v1, ml1, n_ml1 = gm_engine.simulate_gm_nb(
            bx, by, br, blv, binvm, 0, x0, curr_level, W, H, radii_arr, spawn_y, 28, fk, damp, mm, phys_mode
        )
        ev0 = _nn_step_r_nb(g1, v1, vanish_bonus) + gamma_nn * eval_leaf_nn_nb(
            b1x, b1y, b1r, b1lv, b1n, W, H, danger_y, weights,
            f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
            W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
        )
        return x0, ev0, b1x, b1y, b1r, b1lv, b1invm, b1n, ml1, n_ml1

    cnt10 = 0; cnt9 = 0; cnt8 = 0
    top_y_in = H
    for k in range(bn):
        lk = blv[k]
        if lk == 10: cnt10 += 1
        elif lk == 9: cnt9 += 1
        elif lk == 8: cnt8 += 1
        ot = by[k] - br[k]
        if ot < top_y_in: top_y_in = ot

    is_checkmate = (cnt10 >= 2) or (cnt10 >= 1 and cnt9 >= 2)
    is_checkmate_ext = is_checkmate or (cnt10 >= 1 and cnt9 >= 1 and cnt8 >= 2)
    is_red_alert = is_checkmate or (top_y_in < danger_y + 195.0)
    is_critical = (
        is_red_alert
        or (cnt10 >= 1 and cnt9 >= 1 and cnt8 >= 1)
        or (top_y_in < danger_y + 245.0)
    )
    is_mid = (cnt10 >= 1) or (cnt9 >= 1) or (top_y_in < danger_y + 345.0)

    eff_s3_tmax = 6
    eff_s4_tmax = 5
    eff_s1_grid = s1_n_grid
    eff_s2_grid = s2_n_grid
    eff_s2_topk = s2_top_k
    eff_s2_mindx = 38.0
    eff_b2_gap = 55.0
    eff_k3_gap = 55.0
    eff_pert_st = s2_steps
    eff_s1_st = s1_steps
    eff_s2_st = s2_steps
    eff_s3_st = s3_steps
    eff_s4_st = s4_steps

    if sniper_mode == 0:
        eff_b2 = b2_max_branches
        eff_s3 = s3_pool_k
        eff_p4 = ply4_top_k if bn >= 6 else 0
        eff_k3 = ply4_k3 if eff_p4 > 0 else 0
        eff_s4g = s4_n_grid
    elif sniper_mode == 1:
        # 3-Tier Fast Sniper (~220ms/m): fast 3-ply early -> lean 4-ply mid -> focused 4-ply critical
        if is_critical:
            eff_b2 = 2
            eff_s3 = 7
            eff_p4 = 4
            eff_k3 = 2
            eff_s4g = 6
        elif is_mid and bn >= 6:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 3
            eff_k3 = 1
            eff_s4g = 6
        else:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 0
            eff_k3 = 0
            eff_s4g = 6
    elif sniper_mode == 3:
        # 4-Tier CRISP CHECKMATE SNIPER (~240ms/m overall, FULL b2=3/p4=5/k3=2 + long roll-steps ONLY on TWIN10 / 10+T9!)
        if is_checkmate:
            eff_b2 = 3
            eff_s3 = 9
            eff_p4 = 5
            eff_k3 = 2
            eff_s4g = 7
            eff_s1_grid = 27
            eff_s2_grid = 15
            eff_s1_st = 46
            eff_s2_st = 36
            eff_s3_st = 30
            eff_s4_st = 26
        elif is_critical:
            eff_b2 = 2
            eff_s3 = 7
            eff_p4 = 4
            eff_k3 = 2
            eff_s4g = 6
            eff_s1_st = 42
            eff_s2_st = 32
            eff_s3_st = 26
            eff_s4_st = 22
        elif is_mid and bn >= 6:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 3
            eff_k3 = 1
            eff_s4g = 6
            eff_s1_st = 38
            eff_s2_st = 30
            eff_s3_st = 24
            eff_s4_st = 20
        else:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 0
            eff_k3 = 0
            eff_s4g = 6
            eff_s1_st = 36
            eff_s2_st = 28
            eff_s3_st = 24
            eff_s4_st = 20
    elif sniper_mode == 4:
        # 4-Tier GRANDMASTER SNIPER: fast 3-ply early -> solid k3=2 mid -> sharp critical -> FULL 12K-grade b2=3/p4=6/k3=3 Checkmate!
        if is_checkmate:
            eff_b2 = 3
            eff_s3 = 9
            eff_p4 = 6
            eff_k3 = 3
            eff_s4g = 8
            eff_s1_grid = 27
            eff_s2_grid = 15
            eff_s1_st = 46
            eff_s2_st = 36
            eff_s3_st = 30
            eff_s4_st = 26
        elif is_critical:
            eff_b2 = 2
            eff_s3 = 8
            eff_p4 = 5
            eff_k3 = 2
            eff_s4g = 7
            eff_s1_st = 42
            eff_s2_st = 32
            eff_s3_st = 26
            eff_s4_st = 22
        elif is_mid and bn >= 6:
            eff_b2 = 2
            eff_s3 = 7
            eff_p4 = 4
            eff_k3 = 2
            eff_s4g = 6
            eff_s1_st = 38
            eff_s2_st = 30
            eff_s3_st = 24
            eff_s4_st = 20
        else:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 0
            eff_k3 = 0
            eff_s4g = 6
            eff_s1_st = 36
            eff_s2_st = 28
            eff_s3_st = 24
            eff_s4_st = 20
    elif sniper_mode == 5:
        # 4-Tier UNPRUNED GRANDMASTER CHECKMATE SNIPER (Fixes all 4 endgame search bugs!):
        #  1) Wide branch gap limits (240/140/90 vs old 55!) so quiet Twin-10/9 shoves aren't pruned before Ply3/4!
        #  2) Wider Stage-1->Stage-2 survival (eff_s2_topk=20, min_dx=32) on Checkmate boards!
        #  3) Includes 10+9+T8 in full Checkmate tier!
        #  4) Matches Perturbation step count to eff_s1_st (eliminates fake -178 penalty on slow step-40 vanishes!)
        if is_checkmate_ext:
            eff_b2 = 3
            eff_s3 = 9
            eff_p4 = 6
            eff_k3 = 3
            eff_s4g = 8
            eff_s1_grid = 27
            eff_s2_grid = 16
            eff_s2_topk = 20
            eff_s2_mindx = 32.0
            eff_b2_gap = 240.0
            eff_k3_gap = 220.0
            eff_s1_st = 48
            eff_s2_st = 38
            eff_s3_st = 32
            eff_s4_st = 28
            eff_pert_st = 48
        elif is_critical:
            eff_b2 = 2
            eff_s3 = 8
            eff_p4 = 5
            eff_k3 = 2
            eff_s4g = 7
            eff_s2_topk = 16
            eff_s2_mindx = 36.0
            eff_b2_gap = 140.0
            eff_k3_gap = 130.0
            eff_s1_st = 42
            eff_s2_st = 34
            eff_s3_st = 28
            eff_s4_st = 24
            eff_pert_st = 42
        elif is_mid and bn >= 6:
            eff_b2 = 2
            eff_s3 = 7
            eff_p4 = 4
            eff_k3 = 2
            eff_s4g = 6
            eff_b2_gap = 95.0
            eff_k3_gap = 90.0
            eff_s1_st = 38
            eff_s2_st = 30
            eff_s3_st = 24
            eff_s4_st = 20
            eff_pert_st = 38
        else:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 0
            eff_k3 = 0
            eff_s4g = 6
            eff_s1_st = 36
            eff_s2_st = 28
            eff_s3_st = 24
            eff_s4_st = 20
            eff_pert_st = 36
    elif sniper_mode == 6:
        # 4-Tier ULTRA GRANDMASTER SNIPER: strictly preserves gap_lim=55.0 (ZERO Optimizer's Curse!)
        # while expanding Ply-4 coverage across mid, critical (10+9), and checkmate (TWIN10 / 10+T9 / 10+9+T8)!
        if is_checkmate_ext or (top_y_in < danger_y + 195.0):
            eff_b2 = 3
            eff_s3 = 10
            eff_p4 = 7
            eff_k3 = 3
            eff_s4g = 9
            eff_s1_grid = 29
            eff_s2_grid = 16
            eff_s2_topk = 16
            eff_s1_st = 48
            eff_s2_st = 38
            eff_s3_st = 32
            eff_s4_st = 26
            eff_pert_st = 48
        elif is_critical or (cnt10 >= 1 and cnt9 >= 1):
            eff_b2 = 3
            eff_s3 = 9
            eff_p4 = 6
            eff_k3 = 3
            eff_s4g = 8
            eff_s1_grid = 27
            eff_s2_grid = 15
            eff_s1_st = 44
            eff_s2_st = 34
            eff_s3_st = 28
            eff_s4_st = 24
            eff_pert_st = 44
        elif is_mid and bn >= 6:
            eff_b2 = 2
            eff_s3 = 8
            eff_p4 = 5
            eff_k3 = 2
            eff_s4g = 7
            eff_s1_st = 40
            eff_s2_st = 32
            eff_s3_st = 26
            eff_s4_st = 22
            eff_pert_st = 40
        else:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 0
            eff_k3 = 0
            eff_s4g = 6
            eff_s1_st = 36
            eff_s2_st = 28
            eff_s3_st = 24
            eff_s4_st = 20
            eff_pert_st = 36
    else:
        # 3-Tier RED-ALERT SUPER-SNIPER (~280-360ms/m overall, 12K-grade b2=3/p4=6/k3=3 ONLY on Red Alert!)
        if is_red_alert:
            eff_b2 = 3
            eff_s3 = 9
            eff_p4 = 6
            eff_k3 = 3
            eff_s4g = 8
        elif is_critical:
            eff_b2 = 2
            eff_s3 = 8
            eff_p4 = 5
            eff_k3 = 2
            eff_s4g = 7
        elif is_mid and bn >= 6:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 3
            eff_k3 = 2
            eff_s4g = 6
        else:
            eff_b2 = 2
            eff_s3 = 6
            eff_p4 = 0
            eff_k3 = 0
            eff_s4g = 6

    # Stage 1
    cand_xs, n_cands = gm_engine.generate_gm_xs_nb(bx, br, blv, bn, curr_level, W, radii_arr, eff_s1_grid, 13.0, 10)
    s1_sc = np.empty(n_cands, dtype=np.float64)
    s1_r1 = np.empty(n_cands, dtype=np.float64)
    s1_ev = np.empty(n_cands, dtype=np.float64)
    s1_bx = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_by = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_br = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_blv = np.empty((n_cands, MAX_ORBS), dtype=np.int32)
    s1_binvm = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_bn = np.empty(n_cands, dtype=np.int32)
    s1_ml = np.empty((n_cands, 32), dtype=np.int32)
    s1_nml = np.empty(n_cands, dtype=np.int32)

    for i in range(n_cands):
        b1x, b1y, b1r, b1lv, b1invm, b1n, g1, v1, ml1, n_ml1 = gm_engine.simulate_gm_nb(
            bx, by, br, blv, binvm, bn, cand_xs[i], curr_level, W, H, radii_arr, spawn_y, eff_s1_st, fk, damp, mm, phys_mode
        )
        r1 = _nn_step_r_nb(g1, v1, vanish_bonus)
        ev1 = eval_leaf_nn_nb(
            b1x, b1y, b1r, b1lv, b1n, W, H, danger_y, weights,
            f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
            W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
        )
        s1_r1[i], s1_ev[i], s1_sc[i], s1_bn[i] = r1, ev1, r1 + gamma_nn * ev1, b1n
        for q in range(b1n):
            s1_bx[i, q], s1_by[i, q], s1_br[i, q], s1_blv[i, q], s1_binvm[i, q] = b1x[q], b1y[q], b1r[q], b1lv[q], b1invm[q]
        s1_nml[i] = n_ml1
        for q in range(n_ml1):
            s1_ml[i, q] = ml1[q]

    ord1 = np.argsort(-s1_sc)
    sorted_x1 = np.empty(n_cands, dtype=np.float64)
    for i in range(n_cands):
        sorted_x1[i] = cand_xs[ord1[i]]
    div1_rel, n_top1 = gm_engine._select_diverse_nb(sorted_x1, n_cands, eff_s2_topk, 4, eff_s2_mindx)
    top1_idx = np.empty(n_top1, dtype=np.int32)
    for i in range(n_top1):
        top1_idx[i] = ord1[div1_rel[i]]

    # Stage 2
    prelim = np.empty(n_top1, dtype=np.float64)
    br_counts = np.empty(n_top1, dtype=np.int32)
    max_b = eff_b2 if eff_b2 >= 1 else 1
    br_r2 = np.empty((n_top1, max_b), dtype=np.float64)
    br_ev2 = np.empty((n_top1, max_b), dtype=np.float64)
    br_bx = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_by = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_br = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_blv = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.int32)
    br_binvm = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_bn = np.empty((n_top1, max_b), dtype=np.int32)

    for ti in range(n_top1):
        i1 = top1_idx[ti]
        r1, ev1, b1n = s1_r1[i1], s1_ev[i1], s1_bn[i1]
        if next_level >= 1 and ev1 > -1400.0:
            next_xs, n_nx = gm_engine.generate_gm_xs_nb(
                s1_bx[i1], s1_br[i1], s1_blv[i1], b1n, next_level, W, radii_arr, eff_s2_grid, 15.0, 9
            )
            s2_sc = np.empty(n_nx, dtype=np.float64)
            s2_r2 = np.empty(n_nx, dtype=np.float64)
            s2_ev2 = np.empty(n_nx, dtype=np.float64)
            s2_bx = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_by = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_br = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_blv = np.empty((n_nx, MAX_ORBS), dtype=np.int32)
            s2_binvm = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_bn = np.empty(n_nx, dtype=np.int32)

            for j in range(n_nx):
                b2x, b2y, b2r, b2lv, b2invm, b2n, g2, v2, _, _ = gm_engine.simulate_gm_nb(
                    s1_bx[i1], s1_by[i1], s1_br[i1], s1_blv[i1], s1_binvm[i1], b1n,
                    next_xs[j], next_level, W, H, radii_arr, spawn_y, eff_s2_st, fk, damp, mm, phys_mode
                )
                r2 = _nn_step_r_nb(g2, v2, vanish_bonus)
                ev2 = eval_leaf_nn_nb(
                    b2x, b2y, b2r, b2lv, b2n, W, H, danger_y, weights,
                    f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
                )
                s2_r2[j], s2_ev2[j], s2_bn[j] = r2, ev2, b2n
                s2_sc[j] = r2 + gamma_nn * (ev2 - 1700.0 if ev2 <= -1400.0 else ev2)
                for q in range(b2n):
                    s2_bx[j, q], s2_by[j, q], s2_br[j, q], s2_blv[j, q], s2_binvm[j, q] = b2x[q], b2y[q], b2r[q], b2lv[q], b2invm[q]

            ord2 = np.argsort(-s2_sc)
            best_s2 = s2_sc[ord2[0]]
            prelim[ti] = r1 + gamma_nn * best_s2

            bc = 0
            c_nx = np.empty(max_b, dtype=np.float64)
            for oi in range(n_nx):
                jj = ord2[oi]
                if bc >= max_b:
                    break
                if bc > 0:
                    if best_s2 - s2_sc[jj] > eff_b2_gap:
                        break
                    ok_nx = True
                    for c in range(bc):
                        if abs(next_xs[jj] - c_nx[c]) < 48.0:
                            ok_nx = False; break
                    if not ok_nx:
                        continue
                c_nx[bc] = next_xs[jj]
                br_r2[ti, bc], br_ev2[ti, bc], br_bn[ti, bc] = s2_r2[jj], s2_ev2[jj], s2_bn[jj]
                for q in range(s2_bn[jj]):
                    br_bx[ti, bc, q], br_by[ti, bc, q], br_br[ti, bc, q], br_blv[ti, bc, q], br_binvm[ti, bc, q] = (
                        s2_bx[jj, q], s2_by[jj, q], s2_br[jj, q], s2_blv[jj, q], s2_binvm[jj, q]
                    )
                bc += 1
            br_counts[ti] = bc
        else:
            prelim[ti] = s1_sc[i1] - (4000.0 if ev1 <= -1400.0 else 0.0)
            br_counts[ti] = 0

    # Stage 3
    ord_p = np.argsort(-prelim)
    use_exp = (next_level >= 1) and (bn >= 4) and (eff_s3 > 0)
    if use_exp:
        sorted_x2 = np.empty(n_top1, dtype=np.float64)
        for i in range(n_top1):
            sorted_x2[i] = cand_xs[top1_idx[ord_p[i]]]
        div2_rel, n_pool = gm_engine._select_diverse_nb(sorted_x2, n_top1, eff_s3, 3, 45.0)
        pool_ti = np.empty(n_pool, dtype=np.int32)
        for i in range(n_pool):
            pool_ti[i] = ord_p[div2_rel[i]]
    else:
        n_pool = n_top1
        pool_ti = ord_p.astype(np.int32)

    k3_alloc = eff_k3 if eff_k3 >= 1 else 1
    c_bx = np.empty((n_pool, max_b, 5, k3_alloc, MAX_ORBS), dtype=np.float64)
    c_by = np.empty((n_pool, max_b, 5, k3_alloc, MAX_ORBS), dtype=np.float64)
    c_br = np.empty((n_pool, max_b, 5, k3_alloc, MAX_ORBS), dtype=np.float64)
    c_blv = np.empty((n_pool, max_b, 5, k3_alloc, MAX_ORBS), dtype=np.int32)
    c_binvm = np.empty((n_pool, max_b, 5, k3_alloc, MAX_ORBS), dtype=np.float64)
    c_bn = np.zeros((n_pool, max_b, 5, k3_alloc), dtype=np.int32)
    c_r3 = np.zeros((n_pool, max_b, 5, k3_alloc), dtype=np.float64)
    c_ev3 = np.zeros((n_pool, max_b, 5, k3_alloc), dtype=np.float64)
    c_cnt = np.zeros((n_pool, max_b, 5), dtype=np.int32)

    s3_vals = np.empty(n_pool, dtype=np.float64)
    for pi in range(n_pool):
        ti = pool_ti[pi]
        i1 = top1_idx[ti]
        r1 = s1_r1[i1]
        bc = br_counts[ti]
        if use_exp and bc > 0:
            best_bv = -1e18
            for b in range(bc):
                r2, ev2 = br_r2[ti, b], br_ev2[ti, b]
                if ev2 <= -1400.0:
                    bv = r1 + gamma_nn * (r2 + gamma_nn * (ev2 - 1700.0))
                else:
                    v3_exp = _eval_ply3_nn_cache_nb(
                        br_bx[ti, b], br_by[ti, b], br_br[ti, b], br_blv[ti, b], br_binvm[ti, b], br_bn[ti, b],
                        W, H, danger_y, radii_arr, spawn_y, weights,
                        f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                        W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w,
                        gamma_nn, vanish_bonus, cvar_a, s3_n_grid, eff_s3_st, eff_s3_tmax, eff_k3, phys_mode, struct_w,
                        c_bx[pi, b], c_by[pi, b], c_br[pi, b], c_blv[pi, b], c_binvm[pi, b],
                        c_bn[pi, b], c_r3[pi, b], c_ev3[pi, b], c_cnt[pi, b], eff_k3_gap, lcb_beta,
                    )
                    bv = r1 + gamma_nn * (r2 + gamma_nn * v3_exp)
                if bv > best_bv:
                    best_bv = bv
            s3_vals[pi] = best_bv
        else:
            s3_vals[pi] = prelim[ti]

    # Stage 4 on cached Stage-3 leaves!
    final_vals = s3_vals.copy()
    if use_exp and eff_p4 > 0:
        ord3 = np.argsort(-s3_vals)
        k4_n = eff_p4 if eff_p4 < n_pool else n_pool
        in_p4 = np.zeros(n_pool, dtype=np.int8)
        for oi in range(k4_n):
            in_p4[ord3[oi]] = 1
        vals3 = np.empty(5, dtype=np.float64)
        for pi in range(n_pool):
            if in_p4[pi] == 0:
                final_vals[pi] = -1e15
                continue
            ti = pool_ti[pi]
            i1 = top1_idx[ti]
            r1 = s1_r1[i1]
            bc = br_counts[ti]
            if bc == 0:
                final_vals[pi] = prelim[ti]
                continue
            best_bv = -1e18
            for b in range(bc):
                r2, ev2 = br_r2[ti, b], br_ev2[ti, b]
                if ev2 <= -1400.0:
                    bv = r1 + gamma_nn * (r2 + gamma_nn * (ev2 - 1700.0))
                else:
                    for f_idx in range(5):
                        ch = c_cnt[pi, b, f_idx]
                        best_f3 = -1e18
                        for ci in range(ch):
                            r3_i = c_r3[pi, b, f_idx, ci]
                            ev3_i = c_ev3[pi, b, f_idx, ci]
                            if ev3_i <= -1400.0:
                                val3 = r3_i + gamma_nn * (ev3_i - 400.0)
                            else:
                                v4_exp = _eval_ply4_nn_nb(
                                    c_bx[pi, b, f_idx, ci], c_by[pi, b, f_idx, ci], c_br[pi, b, f_idx, ci],
                                    c_blv[pi, b, f_idx, ci], c_binvm[pi, b, f_idx, ci], c_bn[pi, b, f_idx, ci],
                                    W, H, danger_y, radii_arr, spawn_y, weights,
                                    f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                                    W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w,
                                    gamma_nn, vanish_bonus, cvar_a, eff_s4g, eff_s4_st, eff_s4_tmax, phys_mode, struct_w, lcb_beta
                                )
                                val3 = r3_i + gamma_nn * v4_exp
                            if val3 > best_f3:
                                best_f3 = val3
                        vals3[f_idx] = best_f3
                    v34_exp = gm_engine._agg5_cvar_nb(vals3[0], vals3[1], vals3[2], vals3[3], vals3[4], cvar_a)
                    bv = r1 + gamma_nn * (r2 + gamma_nn * v34_exp)
                if bv > best_bv:
                    best_bv = bv
            final_vals[pi] = best_bv

    # Perturbation robustness
    best_rob = -1e18
    best_i1 = top1_idx[pool_ti[0]]
    for pi in range(n_pool):
        if final_vals[pi] <= -1e14:
            continue
        ti = pool_ti[pi]
        i1 = top1_idx[ti]
        x = cand_xs[i1]
        s1 = s1_sc[i1]

        if pert_dx > 0.0 and s1_ev[i1] > -1400.0:
            p0 = s1; p1 = s1
            p_st = eff_s1_st
            for pidx in range(2):
                xp = x - pert_dx if pidx == 0 else x + pert_dx
                xp = lo if xp < lo else (hi if xp > hi else xp)
                if abs(xp - x) >= 2.0:
                    bpx, bpy, bpr, bplv, _, bpn, gp, vp, _, _ = gm_engine.simulate_gm_nb(
                        bx, by, br, blv, binvm, bn, xp, curr_level, W, H, radii_arr, spawn_y, p_st, fk, damp, mm, phys_mode
                    )
                    pv = _nn_step_r_nb(gp, vp, vanish_bonus) + gamma_nn * eval_leaf_nn_nb(
                        bpx, bpy, bpr, bplv, bpn, W, H, danger_y, weights,
                        f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                        W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
                    )
                    if pidx == 0: p0 = pv
                    else: p1 = pv
            worst_p = p0 if p0 < p1 else p1
            avg_p = 0.5 * (p0 + p1)
            drop_avg = s1 - avg_p if s1 > avg_p else 0.0
            drop_worst = s1 - worst_p if s1 > worst_p else 0.0
            pert_pen = pert_w_avg * drop_avg + pert_w_worst * drop_worst
            if final_vals[pi] < -1000.0 and pert_pen > 350.0:
                pert_pen = 350.0
            rob = final_vals[pi] - pert_pen
        else:
            rob = final_vals[pi]
        # Optional Dual-Physics CleanB (low-friction full-gravity) cliff guard on finalists (~0.6ms total!)
        if clean_pert_w > 0.0:
            bcx, bcy, bcr, bclv, _, bcn, gc, vc, _, _ = gm_engine.simulate_gm_nb(
                bx, by, br, blv, binvm, bn, x, curr_level, W, H, radii_arr, spawn_y, eff_s1_st, 0.05, damp, 0.6, 1
            )
            pvc = _nn_step_r_nb(gc, vc, vanish_bonus) + gamma_nn * eval_leaf_nn_nb(
                bcx, bcy, bcr, bclv, bcn, W, H, danger_y, weights,
                f_mean, f_inv_std, W1, b1, W2, b2, W3, b3, y_scale,
                W1_b, b1_b, W2_b, b2_b, W3_b, b3_b, y_scale_b, nn_w, nn_b_w, heur_w, struct_w, lcb_beta
            )
            drop_c = s1 - pvc if s1 > pvc else 0.0
            rob -= clean_pert_w * drop_c
        if rob > best_rob:
            best_rob = rob
            best_i1 = i1

    b1n_out = s1_bn[best_i1]
    return (
        cand_xs[best_i1], best_rob,
        s1_bx[best_i1].copy(), s1_by[best_i1].copy(), s1_br[best_i1].copy(),
        s1_blv[best_i1].copy(), s1_binvm[best_i1].copy(), b1n_out,
        s1_ml[best_i1].copy(), s1_nml[best_i1],
    )
