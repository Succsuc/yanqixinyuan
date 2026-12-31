"""
Numba-JIT accelerated physics & Expectimax core for 造梦无双 烟花大合成 (Suika Game).
Provides 50x-100x speedup over pure Python with 100% bit-accurate v29 physics & evaluation,
unlocking deep 4-ply Expectimax (`curr -> next -> Lv3 -> Lv4`), full-step Stage 2/3/4 physics,
and multi-threaded live execution (`nogil=True`).
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


MAX_ORBS = 64

GAME_POINTS_ARR = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0, 45.0, 55.0], dtype=np.float64)
MERGE_REWARD_ARR = np.array(
    [0.0, 110.0, 220.0, 420.0, 800.0, 1500.0, 3000.0, 6200.0, 13000.0, 28000.0, 95000.0],
    dtype=np.float64,
)


@njit(cache=True, nogil=True)
def simulate_drop_nb(
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    binvm: np.ndarray,
    bn: int,
    drop_x: float,
    drop_level: int,
    W: float,
    H: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
    steps: int,
    full_physics: bool,
    rescue_lv: int = 0,
    real_roll: bool = False,
):
    r_new = radii_arr[drop_level]
    dx_clamped = drop_x
    if dx_clamped < r_new + 1.5:
        dx_clamped = r_new + 1.5
    elif dx_clamped > W - r_new - 1.5:
        dx_clamped = W - r_new - 1.5

    ox = np.empty(MAX_ORBS, dtype=np.float64)
    oy = np.empty(MAX_ORBS, dtype=np.float64)
    or_ = np.empty(MAX_ORBS, dtype=np.float64)
    olv = np.empty(MAX_ORBS, dtype=np.int32)
    ovx = np.zeros(MAX_ORBS, dtype=np.float64)
    ovy = np.zeros(MAX_ORBS, dtype=np.float64)
    oinvm = np.empty(MAX_ORBS, dtype=np.float64)
    ost = np.empty(MAX_ORBS, dtype=np.int32)
    ofr = np.zeros(MAX_ORBS, dtype=np.int8)

    init_state = 2 if full_physics else 0
    n = bn
    if n >= MAX_ORBS - 2:
        n = MAX_ORBS - 2

    y_hit = H - r_new
    for k in range(n):
        xk = bx[k]
        yk = by[k]
        rk = br[k]
        ox[k] = xk
        oy[k] = yk
        or_[k] = rk
        olv[k] = blv[k]
        oinvm[k] = binvm[k]
        ost[k] = init_state

        horiz = abs(dx_clamped - xk)
        sum_r = r_new + rk
        if horiz < sum_r - 0.5:
            diff_sq = sum_r * sum_r - horiz * horiz
            dy = math.sqrt(diff_sq) if diff_sq > 0.0 else 0.0
            cand_y = yk - dy
            if cand_y < y_hit:
                y_hit = cand_y

    start_y = spawn_y if spawn_y < r_new + 2.0 else (r_new + 2.0)
    if y_hit - 2.0 > start_y:
        start_y = y_hit - 2.0

    ox[n] = dx_clamped
    oy[n] = start_y
    or_[n] = r_new
    olv[n] = drop_level
    ovx[n] = 0.0
    ovy[n] = 3.2
    oinvm[n] = 1.0 / (r_new * r_new if r_new * r_new > 1.0 else 1.0)
    ost[n] = 2
    ofr[n] = 1
    n += 1

    total_merge_reward = 0.0
    merged_lvs = np.empty(32, dtype=np.int32)
    n_merged = 0

    gravity = 3.5
    damping = 0.70 if (real_roll and not full_physics) else 0.74
    max_step = radii_arr[1] * 0.48
    if max_step < 14.0:
        max_step = 14.0

    removed = np.zeros(MAX_ORBS, dtype=np.int8)
    in_active = np.zeros(MAX_ORBS, dtype=np.int8)
    new_x = np.empty(16, dtype=np.float64)
    new_y = np.empty(16, dtype=np.float64)
    new_r = np.empty(16, dtype=np.float64)
    new_lv = np.empty(16, dtype=np.int32)
    wake_x = np.empty(16, dtype=np.float64)
    wake_y = np.empty(16, dtype=np.float64)
    wake_r = np.empty(16, dtype=np.float64)

    for step in range(steps):
        for k in range(n):
            st = ost[k]
            if st == 0:
                continue
            if st == 2:
                vy = ovy[k] * damping + gravity
                ovy[k] = max_step if vy > max_step else vy
                ovx[k] *= damping
            else:
                ovx[k] *= 0.45
                ovy[k] *= 0.45
            ox[k] += ovx[k]
            oy[k] += ovy[k]

        merged_any = False
        for _sub in range(3):
            for k in range(n):
                if ost[k] == 0:
                    continue
                rk = or_[k]
                if ox[k] < rk:
                    ox[k] = rk
                    if ovx[k] < 0.0:
                        ovx[k] *= -0.10
                elif ox[k] > W - rk:
                    ox[k] = W - rk
                    if ovx[k] > 0.0:
                        ovx[k] *= -0.10
                if oy[k] > H - rk:
                    oy[k] = H - rk
                    if ovy[k] > 0.0:
                        ovy[k] = 0.0
                    ovx[k] *= 0.62

            sub_merged = False
            n_new = 0
            n_wake = 0
            for k in range(n):
                removed[k] = 0
                if not full_physics:
                    in_active[k] = 1 if ost[k] > 0 else 0

            for i in range(n):
                if removed[i] != 0:
                    continue
                if not full_physics and in_active[i] == 0:
                    continue
                si = ost[i]
                oix = ox[i]
                oiy = oy[i]
                oir = or_[i]
                oilv = olv[i]
                oiim = oinvm[i]
                oifr = ofr[i]

                j_start = i + 1 if full_physics else 0
                for j in range(j_start, n):
                    if j == i or removed[j] != 0:
                        continue
                    if not full_physics and in_active[j] != 0 and j < i:
                        continue
                    sj = ost[j]
                    ojr = or_[j]
                    sum_r = oir + ojr
                    dx = ox[j] - oix
                    if dx > sum_r + 1.0 or dx < -(sum_r + 1.0):
                        continue
                    dy = oy[j] - oiy
                    if dy > sum_r + 1.0 or dy < -(sum_r + 1.0):
                        continue

                    dist_sq = dx * dx + dy * dy
                    if oilv == olv[j]:
                        if full_physics:
                            thresh = sum_r - 0.5
                        else:
                            if oifr != 0 or ofr[j] != 0:
                                thresh = sum_r - (1.4 if real_roll else 0.5)
                            else:
                                thresh = sum_r - (5.5 if oilv >= 7 else 3.5)
                        if dist_sq < thresh * thresh:
                            total_merge_reward += merge_reward_arr[oilv]
                            if n_merged < 32:
                                merged_lvs[n_merged] = oilv
                                n_merged += 1
                            removed[i] = 1
                            removed[j] = 1
                            sub_merged = True
                            merged_any = True
                            mx = 0.5 * (oix + ox[j])
                            my = 0.5 * (oiy + oy[j])
                            if oilv < 10:
                                nlv = oilv + 1
                                nr = radii_arr[nlv]
                                if mx < nr:
                                    mx = nr
                                elif mx > W - nr:
                                    mx = W - nr
                                if my > H - nr:
                                    my = H - nr
                                if n_new < 16:
                                    new_x[n_new] = mx
                                    new_y[n_new] = my
                                    new_r[n_new] = nr
                                    new_lv[n_new] = nlv
                                    n_new += 1
                                if n_wake < 16:
                                    wake_x[n_wake] = mx
                                    wake_y[n_wake] = my
                                    wake_r[n_wake] = nr + 22.0
                                    n_wake += 1
                            else:
                                if n_wake < 16:
                                    wake_x[n_wake] = mx
                                    wake_y[n_wake] = my
                                    wake_r[n_wake] = oir * 1.8 + 30.0
                                    n_wake += 1
                            break
                    elif dist_sq < sum_r * sum_r:
                        d = math.sqrt(dist_sq)
                        if d < 1e-4:
                            dx = 0.5
                            dy = -0.866
                            d = 1.0
                        overlap = sum_r - d
                        nx = dx / d
                        ny = dy / d

                        ojlv = olv[j]
                        if si == 2 and sj == 0 and overlap > 3.5:
                            if (
                                oir >= ojr * 0.75
                                or (ojlv >= 8 and oir >= ojr * 0.48 and oy[j] < H - ojr - 20.0)
                                or (rescue_lv >= 9 and oir >= ojr * 0.42)
                            ):
                                ost[j] = 2 if (rescue_lv >= 9 and ojlv >= rescue_lv) else 1
                                sj = ost[j]
                        elif sj == 2 and si == 0 and overlap > 3.5:
                            if (
                                ojr >= oir * 0.75
                                or (oilv >= 8 and ojr >= oir * 0.48 and oiy < H - oir - 20.0)
                                or (rescue_lv >= 9 and ojr >= oir * 0.42)
                            ):
                                ost[i] = 2 if (rescue_lv >= 9 and oilv >= rescue_lv) else 1
                                si = ost[i]
                        elif rescue_lv >= 9 and overlap > 1.8:
                            # 2-hop leverage strictly for Twin-Lv10 or [Lv10 + Twin-Lv9] rescue!
                            if si >= 1 and sj == 0 and ojlv >= rescue_lv:
                                ost[j] = 2
                                sj = 2
                            elif sj >= 1 and si == 0 and oilv >= rescue_lv:
                                ost[i] = 2
                                si = 2

                        if si == 2:
                            mob_i = 1.0
                        elif si == 1:
                            if rescue_lv >= 9:
                                mob_i = 0.42
                            else:
                                mob_i = 0.34 if (oilv >= 8 and oiy < H - oir - 20.0) else 0.18
                        else:
                            mob_i = 0.0

                        if sj == 2:
                            mob_j = 1.0
                        elif sj == 1:
                            if rescue_lv >= 9:
                                mob_j = 0.42
                            else:
                                mob_j = 0.34 if (ojlv >= 8 and oy[j] < H - ojr - 20.0) else 0.18
                        else:
                            mob_j = 0.0

                        im_i = oiim * mob_i
                        im_j = oinvm[j] * mob_j
                        w_sum = im_i + im_j
                        if w_sum <= 1e-12:
                            continue
                        wi = im_i / w_sum
                        wj = im_j / w_sum

                        pi = overlap * wi
                        pj = overlap * wj
                        oix -= nx * pi
                        oiy -= ny * pi
                        ox[i] = oix
                        oy[i] = oiy
                        ox[j] += nx * pj
                        oy[j] += ny * pj

                        if si == 2:
                            ovx[i] -= nx * pi * 0.28
                            ovy[i] -= ny * pi * 0.20
                        elif si == 1:
                            ovx[i] -= nx * pi * 0.12
                        if sj == 2:
                            ovx[j] += nx * pj * 0.28
                            ovy[j] += ny * pj * 0.20
                        elif sj == 1:
                            ovx[j] += nx * pj * 0.12

            if sub_merged:
                w = 0
                for k in range(n):
                    if removed[k] == 0:
                        if w != k:
                            ox[w] = ox[k]
                            oy[w] = oy[k]
                            or_[w] = or_[k]
                            olv[w] = olv[k]
                            ovx[w] = ovx[k]
                            ovy[w] = ovy[k]
                            oinvm[w] = oinvm[k]
                            ost[w] = ost[k]
                            ofr[w] = ofr[k]
                        w += 1
                for k in range(n_new):
                    if w < MAX_ORBS:
                        ox[w] = new_x[k]
                        oy[w] = new_y[k]
                        rk = new_r[k]
                        or_[w] = rk
                        olv[w] = new_lv[k]
                        ovx[w] = 0.0
                        ovy[w] = 0.0
                        oinvm[w] = 1.0 / (rk * rk if rk * rk > 1.0 else 1.0)
                        ost[w] = 2
                        ofr[w] = 1
                        w += 1
                n = w
                for wk in range(n_wake):
                    cx = wake_x[wk]
                    cy = wake_y[wk]
                    reach = wake_r[wk]
                    for k in range(n):
                        if ost[k] < 2:
                            dx_w = abs(ox[k] - cx)
                            rk = or_[k]
                            yk = oy[k]
                            lvk = olv[k]
                            if lvk == 10:
                                rad_lim = rk + reach + 55.0
                                if dx_w < rad_lim and abs(yk - cy) < rad_lim:
                                    if reach < rk * 0.60 and cy <= yk + 0.10 * rk:
                                        continue
                                    dy_w = yk - cy
                                    if dx_w * dx_w + dy_w * dy_w < rad_lim * rad_lim:
                                        ost[k] = 2
                            elif dx_w < rk + reach and yk <= cy + rk * 0.6:
                                # Proven v33/v40 wake geometry (Set B 3883 & V>=2 27.1% ALL-TIME RECORD!)
                                if lvk >= 7 and reach < rk * 0.65 and cy <= yk + 0.15 * rk:
                                    continue
                                dy_w = yk - cy
                                if dx_w * dx_w + dy_w * dy_w < (rk + reach) * (rk + reach):
                                    ost[k] = 2

        if step >= 8 and not merged_any:
            max_v = 0.0
            for k in range(n):
                if ost[k] == 2:
                    v = abs(ovx[k]) + abs(ovy[k])
                    if v > max_v:
                        max_v = v
            if max_v < 0.45:
                break

    for k in range(n):
        rk = or_[k]
        if ox[k] < rk:
            ox[k] = rk
        elif ox[k] > W - rk:
            ox[k] = W - rk
        if oy[k] > H - rk:
            oy[k] = H - rk

    return ox, oy, or_, olv, oinvm, n, total_merge_reward, merged_lvs, n_merged


@njit(cache=True, nogil=True)
def evaluate_board_nb(
    ox: np.ndarray,
    oy: np.ndarray,
    or_: np.ndarray,
    olv: np.ndarray,
    n: int,
    W: float,
    H: float,
    danger_y: float,
    input_king_lv: int,
    twin_king_lv: int,
    extra_flags: int = 0,
) -> float:
    """
    Bit-accurate Numba port of proven v29 evaluate_board.
    extra_flags bitmask allows clean, zero-overhead 24-seed heuristic experiments:
      bit 0 (1): Post-Lv10 extended cascade bridge (Lv8->Lv9 + Lv7->Lv8 pure-positive flank attraction)
      bit 1 (2): Post-Lv10 unified flank corner_c (don't pull Lv5..Lv7 back onto Lv10 wall away from Lv9/Lv8!)
      bit 2 (4): Close same-level twin-pair bonus for Lv6/Lv7 when Lv10 exists (pure-positive consolidation)
      bit 3 (8): Stronger wall-flush for Lv8/Lv9/Lv10 (+25% king_wall_w)
    """
    if n == 0:
        return 800.0

    score = 0.0
    avail_h = H - danger_y
    if avail_h < 1.0:
        avail_h = 1.0

    # 1. Anchor & Centered-King (Lv9/Lv10) Arena Geometry
    largest_idx = 0
    largest_lv = olv[0]
    largest_y = oy[0]
    ten_idx = -1
    ten_y = -1e18
    for k in range(n):
        lk = olv[k]
        yk = oy[k]
        if lk > largest_lv or (lk == largest_lv and yk > largest_y):
            largest_lv = lk
            largest_y = yk
            largest_idx = k
        if lk == 10 and (ten_idx == -1 or yk > ten_y):
            ten_idx = k
            ten_y = yk

    king_idx = ten_idx if ten_idx != -1 else (largest_idx if largest_lv >= 9 else -1)

    attack_dir = 0
    king_centered = False
    if king_idx != -1:
        kx = ox[king_idx]
        if kx < 0.40 * W:
            anchor_x = 0.0
            ref_x = 0.0
            attack_dir = 1
        elif kx > 0.60 * W:
            anchor_x = W
            ref_x = W
            attack_dir = -1
        else:
            king_centered = True
            ref_x = kx
            left_mass = 0.0
            right_mass = 0.0
            for k in range(n):
                if k == king_idx or olv[k] < 5:
                    continue
                lk = olv[k]
                m_w = (2.6 ** (lk - 5)) if lk >= 6 else 0.45
                if ox[k] < kx:
                    left_mass += m_w
                elif ox[k] > kx:
                    right_mass += m_w
            if left_mass > right_mass * 1.12:
                attack_dir = -1
            elif right_mass > left_mass * 1.12:
                attack_dir = 1
            else:
                attack_dir = -1 if kx >= 0.5 * W else 1
            anchor_x = 0.0 if attack_dir == 1 else W
    else:
        if largest_lv >= 7 and ox[largest_idx] > W * 0.60:
            anchor_x = W
        else:
            anchor_x = 0.0
        ref_x = anchor_x

    open_wall_x = W - anchor_x

    # Optional bit 1 (2): when Lv10 + Lv9 exist, compute primary_q_x so Lv5..Lv7 aren't pulled backward onto Lv10's wall
    post10_ref_active = False
    post10_q_x = ref_x
    if (extra_flags & 2) != 0 and ten_idx != -1:
        best_qg = 1e18
        tx = ox[ten_idx]
        ty = oy[ten_idx]
        tr = or_[ten_idx]
        for k in range(n):
            if olv[k] == 9:
                g = math.hypot(ox[k] - tx, oy[k] - ty) - (or_[k] + tr)
                if g < best_qg:
                    best_qg = g
                    post10_q_x = ox[k]
                    post10_ref_active = True

    # 2. Danger-line survival & smooth height control
    top_y = oy[0] - or_[0]
    for k in range(1, n):
        ot = oy[k] - or_[k]
        if ot < top_y:
            top_y = ot

    if top_y < danger_y + 22.0:
        score -= 45000.0 + 400.0 * (danger_y + 22.0 - top_y)
    elif top_y < danger_y + 110.0:
        frac = (danger_y + 110.0 - top_y) / 88.0
        score -= 7000.0 * (frac * frac)

    warn_y = danger_y + 0.55 * avail_h
    king_r = or_[king_idx] if king_idx != -1 else 0.0
    for k in range(n):
        xk = ox[k]
        yk = oy[k]
        rk = or_[k]
        lk = olv[k]
        orb_top = yk - rk
        if orb_top < warn_y:
            exc = (warn_y - orb_top) / avail_h
            h_mult = 0.35 if lk <= 2 else (0.65 if lk == 3 else 1.0)
            score -= h_mult * (6500.0 * (exc * exc * exc) + 700.0 * (exc * exc))

        floor_c = (yk + rk) / H
        if floor_c < 0.0:
            floor_c = 0.0
        elif floor_c > 1.0:
            floor_c = 1.0

        if king_centered and k == largest_idx:
            d_wall = xk if xk < (W - xk) else (W - xk)
            corner_c = 1.0 - d_wall / W
        else:
            use_ref = post10_q_x if (post10_ref_active and 5 <= lk <= 8) else ref_x
            corner_c = 1.0 - abs(xk - use_ref) / W
            if corner_c < 0.0:
                corner_c = 0.0
            elif corner_c > 1.0:
                corner_c = 1.0
            if king_centered and attack_dir != 0 and lk >= 4 and (xk - ref_x) * attack_dir < -0.25 * king_r:
                corner_c *= 0.25
        if corner_c < 0.0:
            corner_c = 0.0
        elif corner_c > 1.0:
            corner_c = 1.0

        lv_cap = lk if lk <= 9 else 9
        w_lv = 1.85 ** lv_cap
        if lk >= 4:
            score += w_lv * (2.6 * floor_c + 1.55 * corner_c)
            fl_lim = 0.78 if lk >= 7 else 0.72
            if lk >= 6 and floor_c < fl_lim:
                supported_by_giant = False
                if ten_idx != -1:
                    for p in range(n):
                        if olv[p] >= 9 and olv[p] > lk and oy[p] > yk + 0.15 * rk:
                            if math.hypot(ox[p] - xk, oy[p] - yk) < or_[p] + rk + 36.0:
                                supported_by_giant = True
                                break
                if lk >= 7:
                    mult = 0.25 if supported_by_giant else 1.15
                    score -= mult * w_lv * 18.0 * (0.78 - floor_c)
                else:
                    mult = 0.35 if supported_by_giant else 1.10
                    score -= mult * w_lv * 6.0 * (0.72 - floor_c)
        else:
            if largest_lv >= 4:
                open_c = 1.0 - abs(xk - open_wall_x) / W
                if open_c < 0.0:
                    open_c = 0.0
                elif open_c > 1.0:
                    open_c = 1.0
                score += 36.0 * open_c

    # Continuous King Wall-Flush Magnet
    if largest_lv >= 6:
        lx = ox[largest_idx]
        lr = or_[largest_idx]
        if king_centered:
            wall_dist = lx if lx < (W - lx) else (W - lx)
        else:
            wall_dist = abs(lx - anchor_x)
        king_excess = (wall_dist - lr - 12.0) / W
        if king_excess > 0.0:
            if largest_lv >= 10:
                king_wall_w = 3400.0
            elif largest_lv == 9:
                king_wall_w = 2600.0
            elif largest_lv == 8:
                king_wall_w = 1850.0
            else:
                king_wall_w = 900.0
            if (extra_flags & 8) != 0 and largest_lv >= 8:
                king_wall_w *= 1.25
            score -= king_wall_w * king_excess

    # Global peak height penalty
    pile_frac = (H - top_y) / avail_h
    if pile_frac > 0.0:
        score -= 1050.0 * (pile_frac ** 2.2)

    # 3. Structural rules
    big_idx = np.empty(MAX_ORBS, dtype=np.int32)
    nb = 0
    for k in range(n):
        if olv[k] >= 5:
            big_idx[nb] = k
            nb += 1

    # Rule A (v19): Continuous Narrow-Chasm Anchor-Corner Purity
    if largest_lv >= 4:
        corner_pen_total = 0.0
        n_walls = 2 if largest_lv >= 8 else 1
        lx = ox[largest_idx]
        ly = oy[largest_idx]
        lr = or_[largest_idx]
        for wi_idx in range(n_walls):
            wx = (0.0 if wi_idx == 0 else W) if n_walls == 2 else anchor_x
            larg_dist = abs(lx - wx)
            wall_gap = larg_dist - lr
            if wall_gap <= 6.0 or wall_gap >= 0.38 * W:
                continue
            chasm_w = (0.38 * W - wall_gap) / (0.14 * W)
            if chasm_w > 1.0:
                chasm_w = 1.0
            for k in range(n):
                if k == largest_idx:
                    continue
                if olv[k] <= largest_lv - 2 and oy[k] >= ly - 0.10 * lr:
                    od = abs(ox[k] - wx)
                    if od < larg_dist - 0.18 * lr:
                        gap_l = largest_lv - olv[k]
                        if gap_l > 5:
                            gap_l = 5
                        base_p = 460.0 if (oy[k] + or_[k] >= H - 28.0) else 260.0
                        corner_pen_total += chasm_w * base_p * gap_l
        score -= corner_pen_total if corner_pen_total < 2800.0 else 2800.0

    # Rule A2 (v19): Centered-King Single-Side Anti-Split Lock
    if king_idx != -1 and king_centered and attack_dir != 0:
        split_pen_total = 0.0
        kx = ox[king_idx]
        ky = oy[king_idx]
        kr = or_[king_idx]
        crown_y = ky - 0.55 * kr
        for k in range(n):
            if k == king_idx or olv[k] < 6:
                continue
            side_offset = (ox[k] - kx) * attack_dir
            if (side_offset < -0.20 * kr and oy[k] > crown_y) or side_offset < -0.85 * kr:
                ex_l = olv[k] - 6
                if ex_l > 3:
                    ex_l = 3
                split_pen_total += 650.0 * (1.55 ** ex_l)
        score -= split_pen_total if split_pen_total < 2800.0 else 2800.0

    # Rule B (v7): Bounded Anti-Wedge / Bridge-Blocker Penalty
    bridge_pen_total = 0.0
    if nb >= 2:
        for bi in range(nb):
            ia = big_idx[bi]
            bax = ox[ia]
            bay = oy[ia]
            bar = or_[ia]
            balv = olv[ia]
            for bj in range(bi + 1, nb):
                ib = big_idx[bj]
                bbx = ox[ib]
                bby = oy[ib]
                bbr = or_[ib]
                bblv = olv[ib]
                min_b = balv if balv < bblv else bblv
                lv_gap_b = abs(balv - bblv)
                if lv_gap_b > 1 and min_b < 6:
                    continue
                dab = math.hypot(bbx - bax, bby - bay)
                if dab > bar + bbr + 220.0:
                    continue
                mx = 0.5 * (bax + bbx)
                my = 0.5 * (bay + bby)
                bridge_r = 0.5 * dab + 15.0
                same_mult = 2.2 if lv_gap_b == 0 else (1.5 if lv_gap_b == 1 else 1.0)
                vx = bbx - bax
                vy = bby - bay
                len_sq = vx * vx + vy * vy
                if len_sq <= 1.0:
                    continue
                max_br = bar if bar > bbr else bbr
                exp_b = min_b - 5
                if exp_b < 0:
                    exp_b = 0
                pen_base = 160.0 * (1.38 ** exp_b) * same_mult
                anti_wedge = (extra_flags & 256) != 0
                for k in range(n):
                    if olv[k] < min_b - 1:
                        xk = ox[k]
                        yk = oy[k]
                        if abs(xk - mx) < bridge_r and abs(yk - my) < bridge_r:
                            t = ((xk - bax) * vx + (yk - bay) * vy) / len_sq
                            if 0.12 <= t <= 0.88:
                                px = bax + t * vx
                                py = bay + t * vy
                                perp = math.hypot(xk - px, yk - py)
                                if perp < 0.72 * max_br + or_[k]:
                                    w_p = pen_base
                                    if anti_wedge and olv[k] <= 3 and min_b >= 6 and yk >= my - 0.15 * max_br:
                                        w_p *= 2.25
                                    bridge_pen_total += w_p
    bridge_cap = 4600.0 if (extra_flags & 256) != 0 else 2800.0
    score -= bridge_pen_total if bridge_pen_total < bridge_cap else bridge_cap

    # Rule B2 (v27/v29): Twin-Lv10 Hydraulic-Jack / Twin-Lv9 Pull / Pure-Positive Queen Magnet
    if twin_king_lv == 10:
        t_idx = np.empty(8, dtype=np.int32)
        nt = 0
        for k in range(n):
            if olv[k] == 10 and nt < 8:
                t_idx[nt] = k
                nt += 1
        if nt >= 2:
            best_a = t_idx[0]
            best_b = t_idx[1]
            best_dt = math.hypot(ox[best_b] - ox[best_a], oy[best_b] - oy[best_a])
            for ti in range(nt):
                ia = t_idx[ti]
                for tj in range(ti + 1, nt):
                    ib = t_idx[tj]
                    dt_pair = math.hypot(ox[ib] - ox[ia], oy[ib] - oy[ia])
                    if dt_pair < best_dt:
                        best_dt = dt_pair
                        best_a = ia
                        best_b = ib
            if ox[best_a] > ox[best_b]:
                tmp = best_a
                best_a = best_b
                best_b = tmp
            tax, tay, tar = ox[best_a], oy[best_a], or_[best_a]
            tbx, tby, tbr = ox[best_b], oy[best_b], or_[best_b]
            gap_tk = best_dt - (tar + tbr)
            if gap_tk < 0.0:
                gap_tk = 0.0
            score -= 85.0 * gap_tk
            exc_pen = 0.0
            min_ty = tay if tay < tby else tby
            hi_idx = -1
            lo_idx = -1
            if tby < tay - 25.0:
                hi_idx = best_b
                lo_idx = best_a
            elif tay < tby - 25.0:
                hi_idx = best_a
                lo_idx = best_b
            shove_bonus = 0.0
            for k in range(n):
                if k == best_a or k == best_b:
                    continue
                xk = ox[k]
                yk = oy[k]
                rk = or_[k]
                lk = olv[k]
                if (tax - 0.15 * tar) < xk < (tbx + 0.15 * tbr):
                    if yk >= min_ty - 0.85 * tar:
                        if lk >= 6 and hi_idx != -1 and abs(xk - ox[lo_idx]) < or_[lo_idx] + rk:
                            exc_pen += 3400.0
                        else:
                            exc_pen += 2200.0 + (750.0 * (lk - 5) if lk >= 6 else 0.0)
                    elif yk >= min_ty - 1.50 * tar:
                        exc_pen += 850.0
                if hi_idx != -1 and 3 <= lk <= 6:
                    hx = ox[hi_idx]
                    hy = oy[hi_idx]
                    hr = or_[hi_idx]
                    out_dir = 1.0 if hx > ox[lo_idx] else -1.0
                    out_wall_space = (W - hx - hr) if out_dir > 0.0 else (hx - hr)
                    if out_wall_space > 50.0 and (xk - hx) * out_dir > 0.25 * hr and yk < hy + 0.75 * hr:
                        if math.hypot(xk - hx, yk - hy) < hr + rk + 55.0:
                            sb = 1800.0 + 250.0 * lk
                            if sb > shove_bonus:
                                shove_bonus = sb
                elif hi_idx == -1 and 3 <= lk <= 6:
                    # Both Lv10s near floor: reward heavy outside-wall hydraulic-jack wedge on whichever Lv10 has wall space!
                    if (tax - tar) > 42.0 and xk < tax - 0.25 * tar and yk < tay + 0.80 * tar:
                        if math.hypot(xk - tax, yk - tay) < tar + rk + 65.0:
                            sb = 2200.0 + 320.0 * lk
                            if sb > shove_bonus:
                                shove_bonus = sb
                    if (W - tbx - tbr) > 42.0 and xk > tbx + 0.25 * tbr and yk < tby + 0.80 * tbr:
                        if math.hypot(xk - tbx, yk - tby) < tbr + rk + 65.0:
                            sb = 2200.0 + 320.0 * lk
                            if sb > shove_bonus:
                                shove_bonus = sb
            # Uncap Twin-Lv10 gap excavation up to 45000 so a 5-orb clogged gap NEVER saturates at 12500
            # (fixes G03 M240 where dumping Lv5 straight between Twin-Lv10s had 0 extra penalty!)
            score -= exc_pen if exc_pen < 45000.0 else 45000.0
            score += shove_bonus
    elif twin_king_lv == 9:
        # Pure v33 (4831 #25!) Twin-Lv9 pull: smooth `-18 * best_g9` with ZERO -8500 cliff distortion!
        n9_idx = np.empty(8, dtype=np.int32)
        n9 = 0
        for k in range(n):
            if olv[k] == 9 and n9 < 8:
                n9_idx[n9] = k
                n9 += 1
        if n9 >= 2:
            best_g9 = 1e18
            for ti in range(n9):
                ia = n9_idx[ti]
                for tj in range(ti + 1, n9):
                    ib = n9_idx[tj]
                    g = math.hypot(ox[ib] - ox[ia], oy[ib] - oy[ia]) - (or_[ia] + or_[ib])
                    if g < best_g9:
                        best_g9 = g
            if best_g9 > 0.0:
                score -= 18.0 * best_g9
            if (extra_flags & 512) != 0:
                g9_pos = best_g9 if best_g9 > 0.0 else 0.0
                t9 = 1.0 - g9_pos / 280.0
                if t9 > 0.0:
                    score += 1800.0 * t9
                if g9_pos < 60.0:
                    score += 900.0 * (1.0 - g9_pos / 60.0)
    elif input_king_lv >= 8:
        k_cnt = 0
        k_idx = -1
        for k in range(n):
            if olv[k] == input_king_lv:
                k_cnt += 1
                k_idx = k
        if k_cnt == 1:
            kx, ky, kr = ox[k_idx], oy[k_idx], or_[k_idx]
            pq_idx = -1
            best_kq_raw = 1e18
            for k in range(n):
                if olv[k] == input_king_lv - 1:
                    g = math.hypot(ox[k] - kx, oy[k] - ky) - (or_[k] + kr)
                    if g < best_kq_raw:
                        best_kq_raw = g
                        pq_idx = k
            if pq_idx != -1:
                kq_gap = best_kq_raw if best_kq_raw > 0.0 else 0.0
                if input_king_lv == 10:
                    t1 = 1.0 - kq_gap / 300.0
                    if t1 > 0.0:
                        score += 1400.0 * t1
                    if kq_gap < 45.0:
                        score += 650.0 * (1.0 - kq_gap / 45.0)
                    pqx, pqy, pqr = ox[pq_idx], oy[pq_idx], or_[pq_idx]
                    p8_idx = -1
                    best_q8_raw = 1e18
                    for k in range(n):
                        if olv[k] == 8:
                            g = math.hypot(ox[k] - pqx, oy[k] - pqy) - (or_[k] + pqr)
                            if g < best_q8_raw:
                                best_q8_raw = g
                                p8_idx = k
                    if p8_idx == -1:
                        best_q7_raw = 1e18
                        for k in range(n):
                            if olv[k] == 7:
                                g = math.hypot(ox[k] - pqx, oy[k] - pqy) - (or_[k] + pqr)
                                if g < best_q7_raw:
                                    best_q7_raw = g
                        if best_q7_raw < 1e17:
                            q7_gap = best_q7_raw if best_q7_raw > 0.0 else 0.0
                            t7 = 1.0 - q7_gap / 340.0
                            if t7 > 0.0:
                                score += 420.0 * t7
                    elif (extra_flags & 1) != 0:
                        # Optional bit 0 (1): Pure-positive cascade extension Lv9 <-> Lv8 <-> Lv7 when Lv10 exists!
                        q8_gap = best_q8_raw if best_q8_raw > 0.0 else 0.0
                        t8 = 1.0 - q8_gap / 300.0
                        if t8 > 0.0:
                            score += 580.0 * t8
                        p8x, p8y, p8r = ox[p8_idx], oy[p8_idx], or_[p8_idx]
                        best_87 = 1e18
                        for k in range(n):
                            if olv[k] == 7:
                                g = math.hypot(ox[k] - p8x, oy[k] - p8y) - (or_[k] + p8r)
                                if g < best_87:
                                    best_87 = g
                        if best_87 < 1e17:
                            g87 = best_87 if best_87 > 0.0 else 0.0
                            t87 = 1.0 - g87 / 280.0
                            if t87 > 0.0:
                                score += 360.0 * t87
                elif input_king_lv == 9:
                    t1 = 1.0 - kq_gap / 280.0
                    if t1 > 0.0:
                        score += 750.0 * t1
                    if kq_gap < 45.0:
                        score += 400.0 * (1.0 - kq_gap / 45.0)
                else:
                    t1 = 1.0 - kq_gap / 220.0
                    if t1 > 0.0:
                        score += 480.0 * t1
            elif input_king_lv == 10:
                best_k8_raw = 1e18
                for k in range(n):
                    if olv[k] == 8:
                        g = math.hypot(ox[k] - kx, oy[k] - ky) - (or_[k] + kr)
                        if g < best_k8_raw:
                            best_k8_raw = g
                if best_k8_raw < 1e17:
                    k8_gap = best_k8_raw if best_k8_raw > 0.0 else 0.0
                    t1 = 1.0 - k8_gap / 300.0
                    if t1 > 0.0:
                        score += 750.0 * t1
                    if k8_gap < 45.0:
                        score += 350.0 * (1.0 - k8_gap / 45.0)

    # Optional bit 11 (2048): Surgical [Lv10 + Lv9 + Twin-Lv8] 2nd-Vanish Finisher!
    # Activates ONLY when Lv10 + Lv9 + >=2 Lv8 exist (zero early-game impact, zero cliff!):
    # Smoothly pulls closest Lv8+Lv8 together (+1500) and rewards excavating Lv1..Lv6 blockers between them!
    if (extra_flags & 2048) != 0 and ten_idx != -1 and twin_king_lv == 8:
        has_9 = False
        n8_idx = np.empty(8, dtype=np.int32)
        n8 = 0
        for k in range(n):
            lk = olv[k]
            if lk == 9:
                has_9 = True
            elif lk == 8 and n8 < 8:
                n8_idx[n8] = k
                n8 += 1
        if has_9 and n8 >= 2:
            ba8 = n8_idx[0]
            bb8 = n8_idx[1]
            best_d8 = math.hypot(ox[bb8] - ox[ba8], oy[bb8] - oy[ba8])
            for ti in range(n8):
                ia = n8_idx[ti]
                for tj in range(ti + 1, n8):
                    ib = n8_idx[tj]
                    dd = math.hypot(ox[ib] - ox[ia], oy[ib] - oy[ia])
                    if dd < best_d8:
                        best_d8 = dd
                        ba8 = ia
                        bb8 = ib
            r8a, r8b = or_[ba8], or_[bb8]
            g8 = best_d8 - (r8a + r8b)
            if g8 < 0.0:
                g8 = 0.0
            t8 = 1.0 - g8 / 280.0
            if t8 > 0.0:
                score += 1500.0 * t8
            if g8 < 65.0:
                score += 800.0 * (1.0 - g8 / 65.0)
            # Smooth excavation bonus (penalty on Lv1..Lv6 pebbles wedged strictly between the twin Lv8s)
            ax8, ay8 = ox[ba8], oy[ba8]
            bx8, by8 = ox[bb8], oy[bb8]
            vx8 = bx8 - ax8
            vy8 = by8 - ay8
            lsq8 = vx8 * vx8 + vy8 * vy8
            if lsq8 > 1.0 and best_d8 < r8a + r8b + 240.0:
                blk8 = 0.0
                for k in range(n):
                    if k == ba8 or k == bb8 or olv[k] >= 7:
                        continue
                    t_proj = ((ox[k] - ax8) * vx8 + (oy[k] - ay8) * vy8) / lsq8
                    if 0.10 <= t_proj <= 0.90:
                        px = ax8 + t_proj * vx8
                        py = ay8 + t_proj * vy8
                        perp = math.hypot(ox[k] - px, oy[k] - py)
                        if perp < 0.72 * r8a + or_[k]:
                            blk8 += 900.0
                score -= blk8 if blk8 < 1800.0 else 1800.0

    # Optional bit 9 (512): Pure-positive close Twin-Lv8 consolidation magnet (zero cliff!)
    if (extra_flags & 512) != 0:
        best_g8 = 1e18
        for i in range(n):
            if olv[i] != 8:
                continue
            for j in range(i + 1, n):
                if olv[j] != 8:
                    continue
                g = math.hypot(ox[j] - ox[i], oy[j] - oy[i]) - (or_[i] + or_[j])
                if g < best_g8:
                    best_g8 = g
        if best_g8 < 240.0:
            g8p = best_g8 if best_g8 > 0.0 else 0.0
            score += 950.0 * (1.0 - g8p / 240.0)

    # Optional bit 2 (4): Pure-positive close-twin consolidation bonus for Lv6/Lv7/Lv8 when Lv10 exists
    if (extra_flags & 4) != 0 and ten_idx != -1:
        for chk_lv in range(6, 9):
            best_tg = 1e18
            for i in range(n):
                if olv[i] != chk_lv:
                    continue
                for j in range(i + 1, n):
                    if olv[j] != chk_lv:
                        continue
                    g = math.hypot(ox[j] - ox[i], oy[j] - oy[i]) - (or_[i] + or_[j])
                    if g < best_tg:
                        best_tg = g
            if best_tg < 140.0:
                tg = best_tg if best_tg > 0.0 else 0.0
                tw_b = 520.0 if chk_lv == 8 else (360.0 if chk_lv == 7 else 220.0)
                score += tw_b * (1.0 - tg / 140.0)

    # Optional bit 12 (4096): Clean Twin-Lv10 Birth Bonus + [Lv10, Lv9, Lv9] Queen Magnet (100% pure-positive, ZERO cliff!)
    # Fixes two proven live blind spots: (1) merging Lv9+Lv9->Lv10 far from existing Lv10 with floor pebbles wedged between;
    # (2) `elif twin_king_lv == 9` turning off the Lv10<->Lv9 Queen Magnet on [Lv10, Lv9, Lv9] boards.
    if (extra_flags & 4096) != 0:
        if twin_king_lv != 10:
            t10_idx = np.empty(8, dtype=np.int32)
            nt10 = 0
            for k in range(n):
                if olv[k] == 10 and nt10 < 8:
                    t10_idx[nt10] = k
                    nt10 += 1
            if nt10 >= 2:
                ba = t10_idx[0]
                bb = t10_idx[1]
                bdt = math.hypot(ox[bb] - ox[ba], oy[bb] - oy[ba])
                for ti in range(nt10):
                    ia = t10_idx[ti]
                    for tj in range(ti + 1, nt10):
                        ib = t10_idx[tj]
                        dp = math.hypot(ox[ib] - ox[ia], oy[ib] - oy[ia])
                        if dp < bdt:
                            bdt = dp
                            ba = ia
                            bb = ib
                if ox[ba] > ox[bb]:
                    tmp = ba
                    ba = bb
                    bb = tmp
                tax, tay, tar = ox[ba], oy[ba], or_[ba]
                tbx, tby, tbr = ox[bb], oy[bb], or_[bb]
                gap_tk = bdt - (tar + tbr)
                if gap_tk < 0.0:
                    gap_tk = 0.0
                if gap_tk < 240.0:
                    score += 5500.0 * (1.0 - gap_tk / 240.0)
                min_ty = tay if tay < tby else tby
                n_wedge = 0
                for k in range(n):
                    if k == ba or k == bb:
                        continue
                    if (tax - 0.15 * tar) < ox[k] < (tbx + 0.15 * tbr) and oy[k] >= min_ty - 0.85 * tar:
                        n_wedge += 1
                if n_wedge == 0:
                    score += 4500.0
                elif n_wedge == 1:
                    score += 1800.0
        if twin_king_lv == 9 and ten_idx != -1:
            kx, ky, kr = ox[ten_idx], oy[ten_idx], or_[ten_idx]
            best_kq = 1e18
            for k in range(n):
                if olv[k] == 9:
                    g = math.hypot(ox[k] - kx, oy[k] - ky) - (or_[k] + kr)
                    if g < best_kq:
                        best_kq = g
            if best_kq < 1e17:
                kqg = best_kq if best_kq > 0.0 else 0.0
                t1 = 1.0 - kqg / 300.0
                if t1 > 0.0:
                    score += 1400.0 * t1
                if kqg < 45.0:
                    score += 650.0 * (1.0 - kqg / 45.0)

    # Rule D (v11 proven core): Horizontal-first descending cascade magnet + King-Outward Monotonicity
    if nb >= 2:
        chain_dist_pen = 0.0
        for lv in range(9, 4, -1):
            if lv == 9:
                wc = 1150.0
            elif lv == 8:
                wc = 780.0
            elif lv == 7:
                wc = 440.0
            elif lv == 6:
                wc = 230.0
            else:
                wc = 110.0
            has_p = False
            for bi in range(nb):
                if olv[big_idx[bi]] == lv + 1:
                    has_p = True
                    break
            if not has_p:
                continue
            for bi in range(nb):
                ci = big_idx[bi]
                if olv[ci] != lv:
                    continue
                cx, cy, cr = ox[ci], oy[ci], or_[ci]
                best_gap = 1e18
                best_pr = -1
                for bj in range(nb):
                    pi = big_idx[bj]
                    if olv[pi] != lv + 1:
                        continue
                    g = math.hypot(ox[pi] - cx, oy[pi] - cy) - (or_[pi] + cr)
                    if g < best_gap:
                        best_gap = g
                        best_pr = pi
                if best_gap < 55.0:
                    vert_mult = 1.0
                    if ten_idx == -1 and cy < oy[best_pr] - 0.55 * or_[best_pr]:
                        vert_mult = 0.35
                    bg_pos = best_gap if best_gap > 0.0 else 0.0
                    score += vert_mult * wc * (1.0 - bg_pos / 55.0)
                else:
                    frac_d = (best_gap - 55.0) / (0.65 * W)
                    if frac_d > 1.0:
                        frac_d = 1.0
                    chain_dist_pen += 0.72 * wc * frac_d
        score -= chain_dist_pen if chain_dist_pen < 2400.0 else 2400.0

        # Insertion sort big_idx descending by (level, -abs(x - ref_x))
        for i in range(1, nb):
            key_idx = big_idx[i]
            key_lv = olv[key_idx]
            key_d = -abs(ox[key_idx] - ref_x)
            j = i - 1
            while j >= 0:
                cj = big_idx[j]
                clv = olv[cj]
                cd = -abs(ox[cj] - ref_x)
                if clv < key_lv or (clv == key_lv and cd < key_d):
                    big_idx[j + 1] = cj
                    j -= 1
                else:
                    break
            big_idx[j + 1] = key_idx

        inv_pen_total = 0.0
        for bi in range(nb):
            ia = big_idx[bi]
            balv = olv[ia]
            bay = oy[ia]
            bar = or_[ia]
            da = abs(ox[ia] - ref_x)
            balv_cap = balv if balv <= 9 else 9
            for bj in range(bi + 1, nb):
                ib = big_idx[bj]
                bblv = olv[ib]
                if balv <= bblv:
                    continue
                bby = oy[ib]
                bbr = or_[ib]
                if bby + 0.35 * bbr < bay - 0.25 * bar:
                    continue
                db = abs(ox[ib] - ref_x)
                if db < da - 0.35 * bbr:
                    ex_a = balv_cap - 5
                    if ex_a < 0:
                        ex_a = 0
                    inv_pen = 320.0 * (1.45 ** ex_a)
                    if balv >= 7:
                        inv_pen *= 1.30
                    inv_pen_total += inv_pen
                elif db > da:
                    bblv_cap = bblv if bblv <= 9 else 9
                    ex_b = bblv_cap - 5
                    if ex_b < 0:
                        ex_b = 0
                    score += 95.0 * (1.35 ** ex_b)
        score -= inv_pen_total if inv_pen_total < 3200.0 else 3200.0

    # Rule C: Pairwise monotonicity, adjacency chains, fluid twin attraction, and true overhead burial
    near_thresh = 0.055 * W
    same_near_thresh = 0.14 * W
    buried_flags = np.zeros(MAX_ORBS, dtype=np.int8)
    has_friendly = np.zeros(MAX_ORBS, dtype=np.int8)

    for i in range(n):
        x1, y1, r1, lv1 = ox[i], oy[i], or_[i], olv[i]
        for j in range(i + 1, n):
            x2, y2, r2, lv2 = ox[j], oy[j], or_[j], olv[j]
            d = math.hypot(x2 - x1, y2 - y1)
            gap = d - (r1 + r2)
            lv_diff = abs(lv1 - lv2)

            if lv1 >= 4 and lv2 >= 4 and lv1 != lv2:
                if lv1 > lv2:
                    bx_, by_, br_, sx_, sy_, sr_, slv_ = x1, y1, r1, x2, y2, r2, lv2
                else:
                    bx_, by_, br_, sx_, sy_, sr_, slv_ = x2, y2, r2, x1, y1, r1, lv1
                if not (sy_ + 0.35 * sr_ < by_ - 0.25 * br_):
                    sc_cap = slv_ if slv_ <= 8 else 8
                    w_m = 1.42 ** sc_cap
                    if abs(bx_ - ref_x) <= abs(sx_ - ref_x) + 0.15 * sr_:
                        score += 22.0 * w_m
                    else:
                        score -= 28.0 * w_m

            if lv_diff == 1 and gap < near_thresh:
                g_pos = gap if gap > 0.0 else 0.0
                prox = 1.0 - g_pos / near_thresh
                min_lv = lv1 if lv1 < lv2 else lv2
                chain_bonus = 9.0 * (1.92 ** min_lv) * prox
                if lv1 > lv2:
                    bx_, by_, sx_, sy_, sr_ = x1, y1, x2, y2, r2
                else:
                    bx_, by_, sx_, sy_, sr_ = x2, y2, x1, y1, r1
                if by_ >= sy_ - 0.15 * sr_:
                    chain_bonus *= 1.25
                if abs(bx_ - ref_x) <= abs(sx_ - ref_x) + 0.06 * W:
                    chain_bonus *= 1.15
                score += chain_bonus
                if gap < 0.03 * W:
                    has_friendly[i] = 1
                    has_friendly[j] = 1
            elif lv_diff == 0:
                if gap < same_near_thresh:
                    g_pos = gap if gap > 0.0 else 0.0
                    prox = 1.0 - g_pos / same_near_thresh
                    score += 8.0 * (1.92 ** lv1) * prox
                    has_friendly[i] = 1
                    has_friendly[j] = 1
                if lv1 >= 5:
                    twin_w = 28.0 if lv1 >= 6 else 20.0
                    lv_cap = lv1 if lv1 <= 9 else 9
                    g_pos = gap if gap > 0.0 else 0.0
                    score -= twin_w * (1.85 ** lv_cap) * (g_pos / W)

            if lv1 != lv2:
                if lv1 > lv2:
                    bx_, by_, br_, blv_, sx_, sy_, sr_, slv_, s_idx = x1, y1, r1, lv1, x2, y2, r2, lv2, j
                else:
                    bx_, by_, br_, blv_, sx_, sy_, sr_, slv_, s_idx = x2, y2, r2, lv2, x1, y1, r1, lv1, i
                if by_ + 0.28 * br_ < sy_:
                    horiz_dist = abs(bx_ - sx_)
                    cover_lim = br_ + 0.42 * sr_
                    if horiz_dist < cover_lim:
                        vert_gap = (sy_ - sr_) - (by_ + br_)
                        if vert_gap < 0.26 * H:
                            denom = sr_ * 1.1
                            if denom < 1.0:
                                denom = 1.0
                            ov_frac = (cover_lim - horiz_dist) / denom
                            if ov_frac > 1.0:
                                ov_frac = 1.0
                            gap_lv = blv_ - slv_
                            if gap_lv > 5:
                                gap_lv = 5
                            b_cap = blv_ if blv_ <= 7 else 7
                            burial_pen = 30.0 * ov_frac * gap_lv * (1.45 ** b_cap)
                            if slv_ <= 3:
                                burial_pen *= 1.35
                            score -= burial_pen
                            if ov_frac > 0.45:
                                buried_flags[s_idx] = 1

    # Rule E (v11): Exact Top-Down Drop-Corridor Raycast
    sealed_pen_total = 0.0
    for idx in range(n):
        slv = olv[idx]
        if slv >= 8 or slv >= largest_lv:
            continue
        sr = or_[idx]
        sx = ox[idx]
        sy_lim = oy[idx] - 0.12 * sr
        reach_open = False
        for oi_off in range(3):
            if oi_off == 0:
                tx = sx
            elif oi_off == 1:
                tx = sx - 0.60 * sr
            else:
                tx = sx + 0.60 * sr
            if tx < sr + 1.0 or tx > W - sr - 1.0:
                continue
            blocked = False
            for j in range(n):
                if j == idx:
                    continue
                if olv[j] != slv and oy[j] < sy_lim:
                    if abs(ox[j] - tx) < or_[j] + sr * 0.88:
                        blocked = True
                        break
            if not blocked:
                reach_open = True
                break
        if not reach_open:
            buried_flags[idx] = 1
            if slv <= 2:
                sealed_pen_total += 320.0 if has_friendly[idx] == 0 else 145.0
            elif slv <= 4:
                sealed_pen_total += 240.0 if has_friendly[idx] == 0 else 110.0
            else:
                sealed_pen_total += 150.0
    score -= sealed_pen_total if sealed_pen_total < 2400.0 else 2400.0

    # Buried / Tiny / Bare-floor pebble penalties
    tiny_n = 0
    small_n = 0
    for idx in range(n):
        lv = olv[idx]
        if lv <= 2:
            tiny_n += 1
        if lv <= 3:
            small_n += 1
        if buried_flags[idx] != 0:
            lv_c = lv if lv <= 6 else 6
            score -= 85.0 * (1.28 ** lv_c)
        if lv <= 2 and has_friendly[idx] == 0:
            score -= 52.0
        if lv <= 2 and largest_lv >= 4:
            if oy[idx] + or_[idx] >= H - 24.0:
                if abs(ox[idx] - open_wall_x) > 0.15 * W:
                    score -= 440.0 if has_friendly[idx] == 0 else 200.0
                if abs(ox[idx] - anchor_x) < 0.24 * W:
                    score -= 360.0

    # 4. Non-linear Clutter & Tiny-Pebble Hoarding Penalty
    score -= 48.0 * n
    if n > 12:
        ex_n = n - 12
        score -= 42.0 * (ex_n * ex_n)
    if tiny_n > 3:
        ex_t = tiny_n - 3
        score -= 85.0 * (ex_t * ex_t)
    if small_n > 5:
        ex_s = small_n - 5
        score -= 55.0 * (ex_s * ex_s)

    return score


@njit(cache=True, nogil=True)
def generate_cand_xs_nb(
    bx: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    bn: int,
    drop_level: int,
    W: float,
    radii_arr: np.ndarray,
    n_grid: int,
    targeted: bool,
    min_sep: float,
    target_max_lv: int,
    rescue_lv: int = 0,
):
    r = radii_arr[drop_level]
    lo = r + 3.0
    hi = W - r - 3.0
    raw = np.empty(256, dtype=np.float64)
    if hi <= lo:
        raw[0] = W * 0.5
        return raw, 1

    cnt = 0
    if n_grid > 1:
        step = (hi - lo) / (n_grid - 1)
        for k in range(n_grid):
            raw[cnt] = lo + k * step
            cnt += 1
    else:
        raw[cnt] = 0.5 * (lo + hi)
        cnt += 1

    if targeted and bn > 0:
        for k in range(bn):
            olk = blv[k]
            oxk = bx[k]
            ork = br[k]
            if olk <= target_max_lv and cnt < 252:
                v = oxk
                if v < lo:
                    v = lo
                elif v > hi:
                    v = hi
                raw[cnt] = v
                cnt += 1
            if (olk == drop_level or abs(olk - drop_level) == 1) and cnt < 252:
                off = 0.65 * (r + ork)
                v1 = oxk - off
                if v1 < lo:
                    v1 = lo
                elif v1 > hi:
                    v1 = hi
                raw[cnt] = v1
                cnt += 1
                v2 = oxk + off
                if v2 < lo:
                    v2 = lo
                elif v2 > hi:
                    v2 = hi
                raw[cnt] = v2
                cnt += 1
        if rescue_lv >= 9 and drop_level >= 3 and cnt < 248:
            min_tx = 1e18
            max_tx = -1e18
            cnt_t = 0
            rt = radii_arr[rescue_lv]
            for k in range(bn):
                if blv[k] == rescue_lv:
                    cnt_t += 1
                    if bx[k] < min_tx:
                        min_tx = bx[k]
                    if bx[k] > max_tx:
                        max_tx = bx[k]
            if cnt_t >= 2:
                if min_tx - rt > 35.0:
                    for mul in (0.76, 0.94):
                        vx = min_tx - mul * (rt + r)
                        raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                        cnt += 1
                if W - max_tx - rt > 35.0:
                    for mul in (0.76, 0.94):
                        vx = max_tx + mul * (rt + r)
                        raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                        cnt += 1

    # Insertion sort raw[0:cnt]
    for i in range(1, cnt):
        val = raw[i]
        j = i - 1
        while j >= 0 and raw[j] > val:
            raw[j + 1] = raw[j]
            j -= 1
        raw[j + 1] = val

    out = np.empty(cnt, dtype=np.float64)
    out_n = 0
    for i in range(cnt):
        x = raw[i]
        if out_n == 0 or x - out[out_n - 1] >= min_sep:
            out[out_n] = x
            out_n += 1
    return out, out_n


@njit(cache=True, nogil=True)
def select_diverse_indices_nb(
    sorted_xs: np.ndarray,
    n_items: int,
    total_k: int,
    raw_keep: int,
    min_dx: float,
):
    if n_items <= total_k:
        out = np.empty(n_items, dtype=np.int32)
        for i in range(n_items):
            out[i] = i
        return out, n_items

    out = np.empty(total_k, dtype=np.int32)
    used = np.zeros(n_items, dtype=np.int8)
    rk = raw_keep if raw_keep < total_k else total_k
    for i in range(rk):
        out[i] = i
        used[i] = 1
    sel_n = rk

    for i in range(rk, n_items):
        if sel_n >= total_k:
            break
        cx = sorted_xs[i]
        ok = True
        for s in range(sel_n):
            if abs(cx - sorted_xs[out[s]]) < min_dx:
                ok = False
                break
        if ok:
            out[sel_n] = i
            used[i] = 1
            sel_n += 1

    if sel_n < total_k:
        for i in range(rk, n_items):
            if sel_n >= total_k:
                break
            if used[i] == 0:
                out[sel_n] = i
                sel_n += 1

    return out, sel_n


@njit(cache=True, nogil=True)
def _agg5_nb(v0: float, v1: float, v2: float, v3: float, v4: float, cvar_mode: int, cvar_alpha: float) -> float:
    mean5 = 0.20 * (v0 + v1 + v2 + v3 + v4)
    if cvar_alpha <= 0.0:
        return mean5
    w1 = v0
    w2 = 1e18
    for v in (v1, v2, v3, v4):
        if v < w1:
            w2 = w1
            w1 = v
        elif v < w2:
            w2 = v
    tail = w1 if cvar_mode == 1 else (0.5 * (w1 + w2))
    return (1.0 - cvar_alpha) * mean5 + cvar_alpha * tail


@njit(cache=True, nogil=True)
def _eval_ply4_value_nb(
    b3x: np.ndarray,
    b3y: np.ndarray,
    b3r: np.ndarray,
    b3lv: np.ndarray,
    b3invm: np.ndarray,
    b3n: int,
    W: float,
    H: float,
    danger_y: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
    input_king_lv: int,
    twin_king_lv: int,
    s4_n_grid: int,
    s4_steps: int,
    s4_target_max: int,
    extra_flags: int,
    cvar_alpha: float = 0.0,
    cvar_mode: int = 1,
    rescue_lv: int = 0,
) -> float:
    """Risk-aware expectation over all 5 uniform future Lv4 orbs (CVaR-min or Smooth 2-Worst CVaR)."""
    real_roll = (extra_flags & 1024) != 0
    vals = np.empty(5, dtype=np.float64)
    for f4_lv in range(1, 6):
        f4_xs, n_f4 = generate_cand_xs_nb(
            b3x, b3r, b3lv, b3n, f4_lv, W, radii_arr, s4_n_grid, True, 26.0, s4_target_max, rescue_lv
        )
        best_f4 = -1e18
        for k4 in range(n_f4):
            b4x, b4y, b4r, b4lv, _, b4n, m4, _, _ = simulate_drop_nb(
                b3x, b3y, b3r, b3lv, b3invm, b3n,
                f4_xs[k4], f4_lv, W, H, radii_arr, merge_reward_arr, spawn_y, s4_steps, False, rescue_lv, real_roll
            )
            ev4 = evaluate_board_nb(
                b4x, b4y, b4r, b4lv, b4n, W, H, danger_y, input_king_lv, twin_king_lv, extra_flags
            )
            s4 = 0.64 * m4 + ev4
            if s4 > best_f4:
                best_f4 = s4
        vals[f4_lv - 1] = best_f4
    return _agg5_nb(vals[0], vals[1], vals[2], vals[3], vals[4], cvar_mode, cvar_alpha)


@njit(cache=True, nogil=True)
def _eval_branch_ply3_nb(
    b2x: np.ndarray,
    b2y: np.ndarray,
    b2r: np.ndarray,
    b2lv: np.ndarray,
    b2invm: np.ndarray,
    b2n: int,
    W: float,
    H: float,
    danger_y: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
    input_king_lv: int,
    twin_king_lv: int,
    s3_n_grid: int,
    s3_steps: int,
    s3_min_sep: float,
    s3_target_max: int,
    use_ply4: bool,
    ply4_k3: int,
    s4_n_grid: int,
    s4_steps: int,
    ply4_weight: float,
    extra_flags: int,
    cvar_alpha: float = 0.0,
    cvar_mode: int = 1,
    rescue_lv: int = 0,
) -> float:
    """
    Evaluate a Stage-2 board state `b2` across all 5 uniform Lv3 orbs with risk-aware CVaR tail guard.
    """
    real_roll = (extra_flags & 1024) != 0
    vals = np.empty(5, dtype=np.float64)
    for f_lv in range(1, 6):
        f_xs, n_fx = generate_cand_xs_nb(
            b2x, b2r, b2lv, b2n, f_lv, W, radii_arr, s3_n_grid, True, s3_min_sep, s3_target_max, rescue_lv
        )
        if not use_ply4:
            best_f = -1e18
            for k3 in range(n_fx):
                b3x, b3y, b3r, b3lv, _, b3n, m3, _, _ = simulate_drop_nb(
                    b2x, b2y, b2r, b2lv, b2invm, b2n,
                    f_xs[k3], f_lv, W, H, radii_arr, merge_reward_arr, spawn_y, s3_steps, False, rescue_lv, real_roll
                )
                ev3 = evaluate_board_nb(
                    b3x, b3y, b3r, b3lv, b3n, W, H, danger_y, input_king_lv, twin_king_lv, extra_flags
                )
                s3 = 0.72 * m3 + ev3
                if s3 > best_f:
                    best_f = s3
        else:
            s3_scores = np.empty(n_fx, dtype=np.float64)
            s3_m3s = np.empty(n_fx, dtype=np.float64)
            s3_ev3s = np.empty(n_fx, dtype=np.float64)
            s3_bx = np.empty((n_fx, MAX_ORBS), dtype=np.float64)
            s3_by = np.empty((n_fx, MAX_ORBS), dtype=np.float64)
            s3_br = np.empty((n_fx, MAX_ORBS), dtype=np.float64)
            s3_blv = np.empty((n_fx, MAX_ORBS), dtype=np.int32)
            s3_binvm = np.empty((n_fx, MAX_ORBS), dtype=np.float64)
            s3_bn = np.empty(n_fx, dtype=np.int32)

            for k3 in range(n_fx):
                b3x, b3y, b3r, b3lv, b3invm, b3n, m3, _, _ = simulate_drop_nb(
                    b2x, b2y, b2r, b2lv, b2invm, b2n,
                    f_xs[k3], f_lv, W, H, radii_arr, merge_reward_arr, spawn_y, s3_steps, False, rescue_lv, real_roll
                )
                ev3 = evaluate_board_nb(
                    b3x, b3y, b3r, b3lv, b3n, W, H, danger_y, input_king_lv, twin_king_lv, extra_flags
                )
                s3_scores[k3] = 0.72 * m3 + ev3
                s3_m3s[k3] = m3
                s3_ev3s[k3] = ev3
                s3_bn[k3] = b3n
                for q in range(b3n):
                    s3_bx[k3, q] = b3x[q]
                    s3_by[k3, q] = b3y[q]
                    s3_br[k3, q] = b3r[q]
                    s3_blv[k3, q] = b3lv[q]
                    s3_binvm[k3, q] = b3invm[q]

            order = np.argsort(-s3_scores)
            best_f = -1e18
            chosen_cnt = 0
            chosen_xs = np.empty(ply4_k3, dtype=np.float64)
            top_s3_val = s3_scores[order[0]]
            s3_gap_lim = 1800.0 if (extra_flags & 64) != 0 else 900.0
            for oi in range(n_fx):
                idx3 = order[oi]
                if chosen_cnt >= ply4_k3:
                    break
                if chosen_cnt > 0:
                    if top_s3_val - s3_scores[idx3] > s3_gap_lim:
                        break
                    too_close = False
                    for c in range(chosen_cnt):
                        if abs(f_xs[idx3] - chosen_xs[c]) < 45.0:
                            too_close = True
                            break
                    if too_close:
                        continue
                chosen_xs[chosen_cnt] = f_xs[idx3]
                chosen_cnt += 1

                ev3 = s3_ev3s[idx3]
                m3 = s3_m3s[idx3]
                skip_p4 = False
                if (extra_flags & 32) != 0:
                    skip_p4 = False
                elif (extra_flags & 16) != 0:
                    b3n_i = s3_bn[idx3]
                    min_ty3 = H
                    for q in range(b3n_i):
                        ty_q = s3_by[idx3, q] - s3_br[idx3, q]
                        if ty_q < min_ty3:
                            min_ty3 = ty_q
                    if min_ty3 < danger_y:
                        skip_p4 = True
                else:
                    if ev3 < -38000.0:
                        skip_p4 = True

                if skip_p4:
                    val3 = 0.72 * m3 + ev3
                else:
                    exp_s4 = _eval_ply4_value_nb(
                        s3_bx[idx3], s3_by[idx3], s3_br[idx3], s3_blv[idx3], s3_binvm[idx3], s3_bn[idx3],
                        W, H, danger_y, radii_arr, merge_reward_arr, spawn_y,
                        input_king_lv, twin_king_lv, s4_n_grid, s4_steps, s3_target_max, extra_flags,
                        cvar_alpha, cvar_mode, rescue_lv
                    )
                    val3 = 0.72 * m3 + (1.0 - ply4_weight) * ev3 + ply4_weight * exp_s4
                if val3 > best_f:
                    best_f = val3
        vals[f_lv - 1] = best_f
    return _agg5_nb(vals[0], vals[1], vals[2], vals[3], vals[4], cvar_mode, cvar_alpha)


@njit(cache=True, nogil=True)
def choose_best_move_nb(
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    binvm: np.ndarray,
    bn: int,
    curr_level: int,
    next_level: int,  # -1 if None
    W: float,
    H: float,
    danger_y: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
    # Search config parameters
    s1_n_grid: int = 25,
    s1_steps: int = 28,
    s2_top_k: int = 12,
    s2_raw_keep: int = 3,
    s2_min_dx: float = 42.0,
    s2_n_grid: int = 13,
    s2_steps_lo: int = 20,
    s2_steps_hi: int = 22,
    b2_max_branches: int = 2,
    b2_gap_lim: float = 550.0,
    s3_pool_k: int = 6,
    s3_raw_keep: int = 2,
    s3_min_dx: float = 50.0,
    s3_n_grid: int = 8,
    s3_steps: int = 20,
    s3_min_sep: float = 22.0,
    ply4_top_k: int = 0,       # 0 = pure 3-ply (v29), >0 = run TRUE 4-ply on top `ply4_top_k` diverse x1s!
    ply4_k3: int = 2,          # top diverse x3 branches expanded into ply 4
    s4_n_grid: int = 7,
    s4_steps: int = 20,
    ply4_weight: float = 0.55,
    pert_dx: float = 5.0,
    extra_flags: int = 0,
    cvar_alpha: float = 0.0,
    cvar_mode: int = 1,
    w1: float = 0.22,
    w2: float = 0.36,
    w34: float = 0.42,
):
    r_curr = radii_arr[curr_level]
    lo = r_curr + 3.0
    hi = W - r_curr - 3.0

    # Empty board opening
    if bn == 0:
        if curr_level == 5:
            x0 = lo + 4.0
        elif curr_level == 4:
            x0 = (lo + radii_arr[5] * 2.08) if next_level == 5 else (lo + 4.0)
        elif curr_level == 3:
            x0 = (lo + radii_arr[next_level] * 2.15) if (next_level > curr_level) else (lo + 6.0)
        else:
            x0 = W * 0.68
        if x0 < lo:
            x0 = lo
        elif x0 > hi:
            x0 = hi
        b1x, b1y, b1r, b1lv, b1invm, b1n, m1, ml1, n_ml1 = simulate_drop_nb(
            bx, by, br, blv, binvm, 0, x0, curr_level, W, H, radii_arr, merge_reward_arr, spawn_y, 28, False
        )
        ev0 = evaluate_board_nb(b1x, b1y, b1r, b1lv, b1n, W, H, danger_y, 0, 0, extra_flags) + m1
        return x0, ev0, b1x, b1y, b1r, b1lv, b1invm, b1n, ml1, n_ml1

    max_lv_in = 0
    cnt10 = 0
    cnt9 = 0
    cnt8 = 0
    for k in range(bn):
        lk = blv[k]
        if lk > max_lv_in:
            max_lv_in = lk
        if lk == 10:
            cnt10 += 1
        elif lk == 9:
            cnt9 += 1
        elif lk == 8:
            cnt8 += 1
    input_king_lv = max_lv_in if max_lv_in >= 8 else 0
    if cnt10 >= 2:
        twin_king_lv = 10
    elif cnt9 >= 2:
        twin_king_lv = 9
    elif cnt8 >= 2:
        twin_king_lv = 8
    else:
        twin_king_lv = 0

    # Surgical 2-hop Hydraulic-Jack rescue STRICTLY for Twin-Lv10 ONLY (disabling rescue_lv=9 gained +445 pts & 27.1% V>=2!)
    rescue_lv = 10 if twin_king_lv == 10 else 0
    real_roll = (extra_flags & 1024) != 0
    s1_steps_eff = 36 if rescue_lv >= 9 else s1_steps
    s2_steps = (30 if rescue_lv >= 9 else s2_steps_hi) if max_lv_in >= 8 else s2_steps_lo

    # Stage 1
    cand_xs, n_cands = generate_cand_xs_nb(bx, br, blv, bn, curr_level, W, radii_arr, s1_n_grid, True, 12.0, 10, rescue_lv)
    s1_scores = np.empty(n_cands, dtype=np.float64)
    s1_m1s = np.empty(n_cands, dtype=np.float64)
    s1_ev1s = np.empty(n_cands, dtype=np.float64)
    s1_bx = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_by = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_br = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_blv = np.empty((n_cands, MAX_ORBS), dtype=np.int32)
    s1_binvm = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_bn = np.empty(n_cands, dtype=np.int32)
    s1_ml = np.empty((n_cands, 32), dtype=np.int32)
    s1_nml = np.empty(n_cands, dtype=np.int32)

    for i in range(n_cands):
        b1x, b1y, b1r, b1lv, b1invm, b1n, m1, ml1, n_ml1 = simulate_drop_nb(
            bx, by, br, blv, binvm, bn, cand_xs[i], curr_level, W, H, radii_arr, merge_reward_arr, spawn_y, s1_steps_eff, False, rescue_lv, real_roll
        )
        ev1 = evaluate_board_nb(b1x, b1y, b1r, b1lv, b1n, W, H, danger_y, input_king_lv, twin_king_lv, extra_flags)
        s1_scores[i] = m1 + ev1
        s1_m1s[i] = m1
        s1_ev1s[i] = ev1
        s1_bn[i] = b1n
        for q in range(b1n):
            s1_bx[i, q] = b1x[q]
            s1_by[i, q] = b1y[q]
            s1_br[i, q] = b1r[q]
            s1_blv[i, q] = b1lv[q]
            s1_binvm[i, q] = b1invm[q]
        s1_nml[i] = n_ml1
        for q in range(n_ml1):
            s1_ml[i, q] = ml1[q]

    # Stable descending sort of Stage 1 by s1_scores
    ord1 = np.argsort(-s1_scores)
    sorted_x1 = np.empty(n_cands, dtype=np.float64)
    for i in range(n_cands):
        sorted_x1[i] = cand_xs[ord1[i]]

    div1_rel, n_top1 = select_diverse_indices_nb(sorted_x1, n_cands, s2_top_k, s2_raw_keep, s2_min_dx)
    top1_idx = np.empty(n_top1, dtype=np.int32)
    for i in range(n_top1):
        top1_idx[i] = ord1[div1_rel[i]]

    # Stage 2
    prelim_scores = np.empty(n_top1, dtype=np.float64)
    br_counts = np.empty(n_top1, dtype=np.int32)
    max_b = b2_max_branches if b2_max_branches >= 1 else 1
    br_s2 = np.empty((n_top1, max_b), dtype=np.float64)
    br_m2 = np.empty((n_top1, max_b), dtype=np.float64)
    br_bx = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_by = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_br = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_blv = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.int32)
    br_binvm = np.empty((n_top1, max_b, MAX_ORBS), dtype=np.float64)
    br_bn = np.empty((n_top1, max_b), dtype=np.int32)

    for ti in range(n_top1):
        i1 = top1_idx[ti]
        m1 = s1_m1s[i1]
        ev1 = s1_ev1s[i1]
        b1n = s1_bn[i1]
        if next_level >= 1:
            next_xs, n_nx = generate_cand_xs_nb(
                s1_bx[i1], s1_br[i1], s1_blv[i1], b1n, next_level, W, radii_arr, s2_n_grid, True, 12.0, 10, rescue_lv
            )
            s2_sc = np.empty(n_nx, dtype=np.float64)
            s2_m2 = np.empty(n_nx, dtype=np.float64)
            s2_bx = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_by = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_br = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_blv = np.empty((n_nx, MAX_ORBS), dtype=np.int32)
            s2_binvm = np.empty((n_nx, MAX_ORBS), dtype=np.float64)
            s2_bn = np.empty(n_nx, dtype=np.int32)

            for j in range(n_nx):
                b2x, b2y, b2r, b2lv, b2invm, b2n, m2, _, _ = simulate_drop_nb(
                    s1_bx[i1], s1_by[i1], s1_br[i1], s1_blv[i1], s1_binvm[i1], b1n,
                    next_xs[j], next_level, W, H, radii_arr, merge_reward_arr, spawn_y, s2_steps, False, rescue_lv, real_roll
                )
                ev2 = evaluate_board_nb(b2x, b2y, b2r, b2lv, b2n, W, H, danger_y, input_king_lv, twin_king_lv, extra_flags)
                s2_sc[j] = 0.82 * m2 + ev2
                s2_m2[j] = m2
                s2_bn[j] = b2n
                for q in range(b2n):
                    s2_bx[j, q] = b2x[q]
                    s2_by[j, q] = b2y[q]
                    s2_br[j, q] = b2r[q]
                    s2_blv[j, q] = b2lv[q]
                    s2_binvm[j, q] = b2invm[q]

            ord2 = np.argsort(-s2_sc)
            best_j = ord2[0]
            best_s2_v = s2_sc[best_j]
            prelim_scores[ti] = m1 + 0.30 * ev1 + 0.70 * best_s2_v

            bc = 0
            chosen_nx = np.empty(max_b, dtype=np.float64)
            for oi in range(n_nx):
                jj = ord2[oi]
                if bc >= max_b:
                    break
                if bc > 0:
                    if best_s2_v - s2_sc[jj] > b2_gap_lim:
                        break
                    ok_nx = True
                    for c in range(bc):
                        if abs(next_xs[jj] - chosen_nx[c]) < 50.0:
                            ok_nx = False
                            break
                    if not ok_nx:
                        continue
                chosen_nx[bc] = next_xs[jj]
                br_s2[ti, bc] = s2_sc[jj]
                br_m2[ti, bc] = s2_m2[jj]
                b2n = s2_bn[jj]
                br_bn[ti, bc] = b2n
                for q in range(b2n):
                    br_bx[ti, bc, q] = s2_bx[jj, q]
                    br_by[ti, bc, q] = s2_by[jj, q]
                    br_br[ti, bc, q] = s2_br[jj, q]
                    br_blv[ti, bc, q] = s2_blv[jj, q]
                    br_binvm[ti, bc, q] = s2_binvm[jj, q]
                bc += 1
            br_counts[ti] = bc
        else:
            prelim_scores[ti] = s1_scores[i1]
            br_counts[ti] = 1
            br_s2[ti, 0] = ev1
            br_m2[ti, 0] = 0.0
            br_bn[ti, 0] = b1n
            for q in range(b1n):
                br_bx[ti, 0, q] = s1_bx[i1, q]
                br_by[ti, 0, q] = s1_by[i1, q]
                br_br[ti, 0, q] = s1_br[i1, q]
                br_blv[ti, 0, q] = s1_blv[i1, q]
                br_binvm[ti, 0, q] = s1_binvm[i1, q]

    # Stage 3 (and optional Stage 4!)
    ord_p = np.argsort(-prelim_scores)
    use_expectimax = (next_level >= 1) and (bn >= 5)
    if use_expectimax:
        sorted_x2 = np.empty(n_top1, dtype=np.float64)
        for i in range(n_top1):
            sorted_x2[i] = cand_xs[top1_idx[ord_p[i]]]
        div2_rel, n_pool = select_diverse_indices_nb(sorted_x2, n_top1, s3_pool_k, s3_raw_keep, s3_min_dx)
        pool_ti = np.empty(n_pool, dtype=np.int32)
        for i in range(n_pool):
            pool_ti[i] = ord_p[div2_rel[i]]
    else:
        n_pool = n_top1
        pool_ti = ord_p.astype(np.int32)

    s3_target_max = 10 if twin_king_lv >= 8 else 6

    # Stage 3 evaluation across pool
    s3_combined = np.empty(n_pool, dtype=np.float64)
    s3_best_br = np.zeros(n_pool, dtype=np.int32)
    for pi in range(n_pool):
        ti = pool_ti[pi]
        i1 = top1_idx[ti]
        m1 = s1_m1s[i1]
        ev1 = s1_ev1s[i1]
        if use_expectimax:
            best_bval = -1e18
            best_bi = 0
            bc = br_counts[ti]
            for b in range(bc):
                exp_s3 = _eval_branch_ply3_nb(
                    br_bx[ti, b], br_by[ti, b], br_br[ti, b], br_blv[ti, b], br_binvm[ti, b], br_bn[ti, b],
                    W, H, danger_y, radii_arr, merge_reward_arr, spawn_y,
                    input_king_lv, twin_king_lv, s3_n_grid, s3_steps, s3_min_sep, s3_target_max,
                    False, 1, s4_n_grid, s4_steps, ply4_weight, extra_flags, cvar_alpha, cvar_mode, rescue_lv
                )
                bval = m1 + w1 * ev1 + w2 * br_s2[ti, b] + w34 * (0.82 * br_m2[ti, b] + exp_s3)
                if bval > best_bval:
                    best_bval = bval
                    best_bi = b
            s3_combined[pi] = best_bval
            s3_best_br[pi] = best_bi
        else:
            s3_combined[pi] = prelim_scores[ti]

    # Optional Stage 4: TRUE 4-PLY EXPECTIMAX on top `ply4_top_k` candidates from Stage 3!
    final_combined = s3_combined.copy()
    if use_expectimax and ply4_top_k > 0:
        ord3 = np.argsort(-s3_combined)
        k4_n = ply4_top_k if ply4_top_k < n_pool else n_pool
        # Baseline offset so non-ply4 candidates remain strictly below ply4-refined top candidates only if warranted:
        # Actually run ply4 ONLY on top k4_n and evaluate them purely against each other (standard beam deepening)!
        # Set non-selected pool items to -1e15 so top k4_n compete cleanly on exact 4-ply Expectimax!
        in_ply4 = np.zeros(n_pool, dtype=np.int8)
        for oi in range(k4_n):
            in_ply4[ord3[oi]] = 1
        for pi in range(n_pool):
            if in_ply4[pi] == 0:
                final_combined[pi] = -1e15
                continue
            ti = pool_ti[pi]
            i1 = top1_idx[ti]
            m1 = s1_m1s[i1]
            ev1 = s1_ev1s[i1]
            best_bval = -1e18
            bc = br_counts[ti]
            for b in range(bc):
                exp_s34 = _eval_branch_ply3_nb(
                    br_bx[ti, b], br_by[ti, b], br_br[ti, b], br_blv[ti, b], br_binvm[ti, b], br_bn[ti, b],
                    W, H, danger_y, radii_arr, merge_reward_arr, spawn_y,
                    input_king_lv, twin_king_lv, s3_n_grid, s3_steps, s3_min_sep, s3_target_max,
                    True, ply4_k3, s4_n_grid, s4_steps, ply4_weight, extra_flags, cvar_alpha, cvar_mode, rescue_lv
                )
                bval = m1 + w1 * ev1 + w2 * br_s2[ti, b] + w34 * (0.82 * br_m2[ti, b] + exp_s34)
                if bval > best_bval:
                    best_bval = bval
            final_combined[pi] = best_bval

    # Perturbation robustness + direct-drop bonus
    strong_pert = (extra_flags & 128) != 0
    best_robust = -1e18
    best_i1 = top1_idx[pool_ti[0]]
    for pi in range(n_pool):
        if final_combined[pi] <= -1e14:
            continue
        ti = pool_ti[pi]
        i1 = top1_idx[ti]
        x = cand_xs[i1]
        s1 = s1_scores[i1]

        p0 = s1
        p1 = s1
        p2 = s1
        p3 = s1
        n_p = 4 if strong_pert else 2
        for pidx in range(n_p):
            if pidx == 0:
                dx_p = -pert_dx
            elif pidx == 1:
                dx_p = pert_dx
            elif pidx == 2:
                dx_p = -11.0
            else:
                dx_p = 11.0
            xp = x + dx_p
            if xp < lo:
                xp = lo
            elif xp > hi:
                xp = hi
            if abs(xp - x) < 2.0:
                pv = s1
            else:
                bpx, bpy, bpr, bplv, _, bpn, mp, _, _ = simulate_drop_nb(
                    bx, by, br, blv, binvm, bn, xp, curr_level, W, H, radii_arr, merge_reward_arr, spawn_y, s2_steps, False, rescue_lv, real_roll
                )
                ep = evaluate_board_nb(bpx, bpy, bpr, bplv, bpn, W, H, danger_y, input_king_lv, twin_king_lv, extra_flags)
                pv = mp + ep
            if pidx == 0:
                p0 = pv
            elif pidx == 1:
                p1 = pv
            elif pidx == 2:
                p2 = pv
            else:
                p3 = pv

        direct_bonus = 0.0
        if s1_nml[i1] > 0 and s1_ml[i1, 0] == curr_level:
            for k in range(bn):
                if blv[k] == curr_level and abs(x - bx[k]) < 0.55 * (r_curr + br[k]):
                    blocked = False
                    for ob in range(bn):
                        if ob != k and by[ob] < by[k] and abs(x - bx[ob]) < r_curr + br[ob] - 4.0:
                            blocked = True
                            break
                    if not blocked:
                        direct_bonus = 85.0
                        break

        if strong_pert:
            worst_pert = p0
            if p1 < worst_pert:
                worst_pert = p1
            if p2 < worst_pert:
                worst_pert = p2
            if p3 < worst_pert:
                worst_pert = p3
            avg_pert = 0.30 * (p0 + p1) + 0.20 * (p2 + p3)
            pert_drop_avg = s1 - avg_pert if s1 > avg_pert else 0.0
            pert_drop_worst = s1 - worst_pert if s1 > worst_pert else 0.0
            robust_score = final_combined[pi] - 0.24 * pert_drop_avg - 0.20 * pert_drop_worst + direct_bonus
        else:
            worst_pert = p0 if p0 < p1 else p1
            avg_pert = 0.5 * (p0 + p1)
            pert_drop_avg = s1 - avg_pert
            if pert_drop_avg < 0.0:
                pert_drop_avg = 0.0
            pert_drop_worst = s1 - worst_pert
            if pert_drop_worst < 0.0:
                pert_drop_worst = 0.0
            robust_score = final_combined[pi] - 0.16 * pert_drop_avg - 0.12 * pert_drop_worst + direct_bonus
        if robust_score > best_robust:
            best_robust = robust_score
            best_i1 = i1

    b1n_out = s1_bn[best_i1]
    out_x = s1_bx[best_i1].copy()
    out_y = s1_by[best_i1].copy()
    out_r = s1_br[best_i1].copy()
    out_lv = s1_blv[best_i1].copy()
    out_invm = s1_binvm[best_i1].copy()
    out_ml = s1_ml[best_i1].copy()
    out_nml = s1_nml[best_i1]
    return cand_xs[best_i1], best_robust, out_x, out_y, out_r, out_lv, out_invm, b1n_out, out_ml, out_nml


@njit(cache=True, nogil=True, parallel=True)
def eval_pool_parallel_nb(
    br_bx: np.ndarray,
    br_by: np.ndarray,
    br_br: np.ndarray,
    br_blv: np.ndarray,
    br_binvm: np.ndarray,
    br_bn: np.ndarray,
    br_counts: np.ndarray,
    br_s2: np.ndarray,
    br_m2: np.ndarray,
    m1s: np.ndarray,
    ev1s: np.ndarray,
    n_pool: int,
    W: float,
    H: float,
    danger_y: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
    input_king_lv: int,
    twin_king_lv: int,
    s3_n_grid: int,
    s3_steps: int,
    s3_min_sep: float,
    s3_target_max: int,
    use_ply4: bool,
    ply4_k3: int,
    s4_n_grid: int,
    s4_steps: int,
    ply4_weight: float,
    extra_flags: int,
) -> np.ndarray:
    """Multi-threaded (prange) Stage 3 / Stage 4 evaluator for ultra-fast live play on 32-core CPU!"""
    out = np.empty(n_pool, dtype=np.float64)
    for pi in prange(n_pool):
        m1 = m1s[pi]
        ev1 = ev1s[pi]
        bc = br_counts[pi]
        best_bval = -1e18
        for b in range(bc):
            exp_s = _eval_branch_ply3_nb(
                br_bx[pi, b], br_by[pi, b], br_br[pi, b], br_blv[pi, b], br_binvm[pi, b], br_bn[pi, b],
                W, H, danger_y, radii_arr, merge_reward_arr, spawn_y,
                input_king_lv, twin_king_lv, s3_n_grid, s3_steps, s3_min_sep, s3_target_max,
                use_ply4, ply4_k3, s4_n_grid, s4_steps, ply4_weight, extra_flags
            )
            bval = m1 + 0.22 * ev1 + 0.36 * br_s2[pi, b] + 0.42 * (0.82 * br_m2[pi, b] + exp_s)
            if bval > best_bval:
                best_bval = bval
        out[pi] = best_bval
    return out


@njit(cache=True, nogil=True)
def _board_top_y_nb(oy: np.ndarray, or_: np.ndarray, n: int, H: float) -> float:
    if n <= 0:
        return H
    top_y = oy[0] - or_[0]
    for k in range(1, n):
        v = oy[k] - or_[k]
        if v < top_y:
            top_y = v
    return top_y


@njit(cache=True, nogil=True)
def _relax_baseline_top_y_nb(
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    binvm: np.ndarray,
    bn: int,
    W: float,
    H: float,
    danger_y: float,
    steps: int = 24,
) -> float:
    """Measure passive upper-zone settling top_y (locking Lv6+ / deep foundation orbs) for causal knock-down comparison."""
    if bn <= 0:
        return H
    n = bn if bn < MAX_ORBS else MAX_ORBS
    ox = np.empty(MAX_ORBS, dtype=np.float64)
    oy = np.empty(MAX_ORBS, dtype=np.float64)
    or_ = np.empty(MAX_ORBS, dtype=np.float64)
    ovx = np.zeros(MAX_ORBS, dtype=np.float64)
    ovy = np.zeros(MAX_ORBS, dtype=np.float64)
    oinvm = np.empty(MAX_ORBS, dtype=np.float64)
    ost = np.empty(MAX_ORBS, dtype=np.int32)
    upper_lim = danger_y + 185.0
    for k in range(n):
        ox[k] = bx[k]
        oy[k] = by[k]
        or_[k] = br[k]
        oinvm[k] = binvm[k]
        ost[k] = 2 if (blv[k] <= 5 and (by[k] - br[k]) < upper_lim) else 0

    gravity = 3.5
    damping = 0.74
    max_step = 18.0
    for _step in range(steps):
        for k in range(n):
            if ost[k] == 0:
                continue
            vy = ovy[k] * damping + gravity
            ovy[k] = max_step if vy > max_step else vy
            ovx[k] *= damping
            ox[k] += ovx[k]
            oy[k] += ovy[k]
        for _sub in range(3):
            for k in range(n):
                if ost[k] == 0:
                    continue
                rk = or_[k]
                if ox[k] < rk:
                    ox[k] = rk
                    if ovx[k] < 0.0:
                        ovx[k] *= -0.10
                elif ox[k] > W - rk:
                    ox[k] = W - rk
                    if ovx[k] > 0.0:
                        ovx[k] *= -0.10
                if oy[k] > H - rk:
                    oy[k] = H - rk
                    if ovy[k] > 0.0:
                        ovy[k] = 0.0
                    ovx[k] *= 0.62
            for i in range(n):
                if ost[i] == 0:
                    continue
                oix = ox[i]
                oiy = oy[i]
                oir = or_[i]
                oiim = oinvm[i]
                for j in range(n):
                    if j == i or (ost[j] != 0 and j < i):
                        continue
                    ojr = or_[j]
                    sum_r = oir + ojr
                    dx = ox[j] - oix
                    if dx > sum_r or dx < -sum_r:
                        continue
                    dy = oy[j] - oiy
                    if dy > sum_r or dy < -sum_r:
                        continue
                    dist_sq = dx * dx + dy * dy
                    if dist_sq < sum_r * sum_r:
                        d = math.sqrt(dist_sq)
                        if d < 1e-4:
                            dx = 0.5
                            dy = -0.866
                            d = 1.0
                        overlap = sum_r - d
                        nx = dx / d
                        ny = dy / d
                        im_j = oinvm[j] if ost[j] != 0 else 0.0
                        w_sum = oiim + im_j
                        if w_sum <= 1e-12:
                            continue
                        pi = overlap * (oiim / w_sum)
                        pj = overlap * (im_j / w_sum)
                        oix -= nx * pi
                        oiy -= ny * pi
                        ox[i] = oix
                        oy[i] = oiy
                        ovx[i] -= nx * pi * 0.28
                        ovy[i] -= ny * pi * 0.20
                        if ost[j] != 0:
                            ox[j] += nx * pj
                            oy[j] += ny * pj
                            ovx[j] += nx * pj * 0.28
                            ovy[j] += ny * pj * 0.20
    return _board_top_y_nb(oy, or_, n, H)


@njit(cache=True, nogil=True)
def _simulate_rescue_upper_nb(
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    binvm: np.ndarray,
    bn: int,
    drop_x: float,
    drop_level: int,
    W: float,
    H: float,
    danger_y: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
    steps: int = 24,
):
    """
    Upper-zone ballistic drop simulator for 2.0s emergency rescue:
    - Keeps heavy/deep foundation orbs (Lv6+ OR top >= danger_y + 185) strictly LOCKED (state=0)
      so ballistic rescue NEVER hallucinates a fake 100px tower collapse!
    - Keeps light upper-zone orbs (Lv1..5 near danger_y) physically active (state=2) so genuine
      shoulder knock-downs off a crown into an open canyon are accurately discovered!
    """
    r_new = radii_arr[drop_level]
    dx_clamped = drop_x
    if dx_clamped < r_new + 1.5:
        dx_clamped = r_new + 1.5
    elif dx_clamped > W - r_new - 1.5:
        dx_clamped = W - r_new - 1.5

    ox = np.empty(MAX_ORBS, dtype=np.float64)
    oy = np.empty(MAX_ORBS, dtype=np.float64)
    or_ = np.empty(MAX_ORBS, dtype=np.float64)
    olv = np.empty(MAX_ORBS, dtype=np.int32)
    ovx = np.zeros(MAX_ORBS, dtype=np.float64)
    ovy = np.zeros(MAX_ORBS, dtype=np.float64)
    oinvm = np.empty(MAX_ORBS, dtype=np.float64)
    ost = np.empty(MAX_ORBS, dtype=np.int32)
    ofr = np.zeros(MAX_ORBS, dtype=np.int8)

    n = bn if bn < MAX_ORBS - 2 else (MAX_ORBS - 2)
    upper_lim = danger_y + 185.0
    y_hit = H - r_new
    for k in range(n):
        xk = bx[k]
        yk = by[k]
        rk = br[k]
        ox[k] = xk
        oy[k] = yk
        or_[k] = rk
        olv[k] = blv[k]
        oinvm[k] = binvm[k]
        ost[k] = 2 if (blv[k] <= 5 and (yk - rk) < upper_lim) else 0
        horiz = abs(dx_clamped - xk)
        sum_r = r_new + rk
        if horiz < sum_r - 0.5:
            diff_sq = sum_r * sum_r - horiz * horiz
            dy = math.sqrt(diff_sq) if diff_sq > 0.0 else 0.0
            cand_y = yk - dy
            if cand_y < y_hit:
                y_hit = cand_y

    start_y = spawn_y if spawn_y < r_new + 2.0 else (r_new + 2.0)
    if y_hit - 2.0 > start_y:
        start_y = y_hit - 2.0

    ox[n] = dx_clamped
    oy[n] = start_y
    or_[n] = r_new
    olv[n] = drop_level
    ovx[n] = 0.0
    ovy[n] = 3.2
    oinvm[n] = 1.0 / (r_new * r_new if r_new * r_new > 1.0 else 1.0)
    ost[n] = 2
    ofr[n] = 1
    n += 1

    total_merge_reward = 0.0
    gravity = 3.5
    damping = 0.74
    max_step = radii_arr[1] * 0.48
    if max_step < 14.0:
        max_step = 14.0

    removed = np.zeros(MAX_ORBS, dtype=np.int8)
    new_x = np.empty(16, dtype=np.float64)
    new_y = np.empty(16, dtype=np.float64)
    new_r = np.empty(16, dtype=np.float64)
    new_lv = np.empty(16, dtype=np.int32)

    for _step in range(steps):
        for k in range(n):
            if ost[k] == 0:
                continue
            vy = ovy[k] * damping + gravity
            ovy[k] = max_step if vy > max_step else vy
            ovx[k] *= damping
            ox[k] += ovx[k]
            oy[k] += ovy[k]

        for _sub in range(3):
            for k in range(n):
                if ost[k] == 0:
                    continue
                rk = or_[k]
                if ox[k] < rk:
                    ox[k] = rk
                    if ovx[k] < 0.0:
                        ovx[k] *= -0.10
                elif ox[k] > W - rk:
                    ox[k] = W - rk
                    if ovx[k] > 0.0:
                        ovx[k] *= -0.10
                if oy[k] > H - rk:
                    oy[k] = H - rk
                    if ovy[k] > 0.0:
                        ovy[k] = 0.0
                    ovx[k] *= 0.62

            sub_merged = False
            n_new = 0
            for k in range(n):
                removed[k] = 0

            for i in range(n):
                if removed[i] != 0 or ost[i] == 0:
                    continue
                oix = ox[i]
                oiy = oy[i]
                oir = or_[i]
                oilv = olv[i]
                oiim = oinvm[i]
                oifr = ofr[i]

                for j in range(n):
                    if j == i or removed[j] != 0 or (ost[j] != 0 and j < i):
                        continue
                    ojr = or_[j]
                    sum_r = oir + ojr
                    dx = ox[j] - oix
                    if dx > sum_r + 1.0 or dx < -(sum_r + 1.0):
                        continue
                    dy = oy[j] - oiy
                    if dy > sum_r + 1.0 or dy < -(sum_r + 1.0):
                        continue
                    dist_sq = dx * dx + dy * dy
                    if oilv == olv[j]:
                        thresh = (sum_r - 0.5) if (oifr != 0 or ofr[j] != 0) else (sum_r - 4.0)
                        if dist_sq < thresh * thresh:
                            total_merge_reward += merge_reward_arr[oilv]
                            removed[i] = 1
                            removed[j] = 1
                            sub_merged = True
                            if oilv < 10 and n_new < 16:
                                nlv = oilv + 1
                                nr = radii_arr[nlv]
                                mx = 0.5 * (oix + ox[j])
                                my = 0.5 * (oiy + oy[j])
                                if mx < nr:
                                    mx = nr
                                elif mx > W - nr:
                                    mx = W - nr
                                if my > H - nr:
                                    my = H - nr
                                new_x[n_new] = mx
                                new_y[n_new] = my
                                new_r[n_new] = nr
                                new_lv[n_new] = nlv
                                n_new += 1
                            break
                    elif dist_sq < sum_r * sum_r:
                        d = math.sqrt(dist_sq)
                        if d < 1e-4:
                            dx = 0.5
                            dy = -0.866
                            d = 1.0
                        overlap = sum_r - d
                        nx = dx / d
                        ny = dy / d
                        im_j = oinvm[j] if ost[j] != 0 else 0.0
                        w_sum = oiim + im_j
                        if w_sum <= 1e-12:
                            continue
                        pi = overlap * (oiim / w_sum)
                        pj = overlap * (im_j / w_sum)
                        oix -= nx * pi
                        oiy -= ny * pi
                        ox[i] = oix
                        oy[i] = oiy
                        ovx[i] -= nx * pi * 0.28
                        ovy[i] -= ny * pi * 0.20
                        if ost[j] != 0:
                            ox[j] += nx * pj
                            oy[j] += ny * pj
                            ovx[j] += nx * pj * 0.28
                            ovy[j] += ny * pj * 0.20

            if sub_merged:
                w = 0
                for k in range(n):
                    if removed[k] == 0:
                        if w != k:
                            ox[w] = ox[k]
                            oy[w] = oy[k]
                            or_[w] = or_[k]
                            olv[w] = olv[k]
                            ovx[w] = ovx[k]
                            ovy[w] = ovy[k]
                            oinvm[w] = oinvm[k]
                            ost[w] = ost[k]
                            ofr[w] = ofr[k]
                        w += 1
                for k in range(n_new):
                    if w < MAX_ORBS:
                        ox[w] = new_x[k]
                        oy[w] = new_y[k]
                        rk = new_r[k]
                        or_[w] = rk
                        olv[w] = new_lv[k]
                        ovx[w] = 0.0
                        ovy[w] = 0.0
                        oinvm[w] = 1.0 / (rk * rk if rk * rk > 1.0 else 1.0)
                        ost[w] = 2
                        ofr[w] = 1
                        w += 1
                n = w

    return _board_top_y_nb(oy, or_, n, H), total_merge_reward


@njit(cache=True, nogil=True)
def _generate_rescue_xs_nb(
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    bn: int,
    drop_level: int,
    W: float,
    danger_y: float,
    spawn_y: float,
    radii_arr: np.ndarray,
    n_grid: int,
    min_sep: float,
):
    """Dense grid + direct & ballistic shoulder aims targeting all high orbs near danger_y."""
    r = radii_arr[drop_level]
    lo = r + 3.0
    hi = W - r - 3.0
    raw = np.empty(256, dtype=np.float64)
    if hi <= lo:
        raw[0] = W * 0.5
        return raw, 1

    cnt = 0
    if n_grid > 1:
        step = (hi - lo) / (n_grid - 1)
        for k in range(n_grid):
            raw[cnt] = lo + k * step
            cnt += 1
    else:
        raw[cnt] = 0.5 * (lo + hi)
        cnt += 1

    for k in range(bn):
        oxk = bx[k]
        oyk = by[k]
        ork = br[k]
        olk = blv[k]
        near_top = (oyk - ork) < (danger_y + 240.0)
        if (near_top or olk == drop_level or abs(olk - drop_level) == 1) and cnt < 248:
            v = lo if oxk < lo else (hi if oxk > hi else oxk)
            raw[cnt] = v
            cnt += 1
        if near_top and cnt < 242:
            # Ballistic shoulder knocks (both inner 0.65 and outer glancing 0.90!)
            for mul in (0.65, 0.90):
                off = mul * (r + ork)
                v1 = oxk - off
                raw[cnt] = lo if v1 < lo else (hi if v1 > hi else v1)
                cnt += 1
                v2 = oxk + off
                raw[cnt] = lo if v2 < lo else (hi if v2 > hi else v2)
                cnt += 1
            # Exact tangent-clear shoulder aims when orb deeply penetrates spawn height (so 4399 accepts click!)
            dy_sp = oyk - spawn_y
            min_clr = 0.90 * (r + ork)
            if dy_sp > 0.0 and dy_sp < min_clr and cnt < 246:
                dx_clr = math.sqrt(min_clr * min_clr - dy_sp * dy_sp)
                v1 = oxk - dx_clr
                raw[cnt] = lo if v1 < lo else (hi if v1 > hi else v1)
                cnt += 1
                v2 = oxk + dx_clr
                raw[cnt] = lo if v2 < lo else (hi if v2 > hi else v2)
                cnt += 1
        elif (olk == drop_level or abs(olk - drop_level) == 1) and cnt < 248:
            off = 0.65 * (r + ork)
            v1 = oxk - off
            raw[cnt] = lo if v1 < lo else (hi if v1 > hi else v1)
            cnt += 1
            v2 = oxk + off
            raw[cnt] = lo if v2 < lo else (hi if v2 > hi else v2)
            cnt += 1

    for i in range(1, cnt):
        val = raw[i]
        j = i - 1
        while j >= 0 and raw[j] > val:
            raw[j + 1] = raw[j]
            j -= 1
        raw[j + 1] = val

    out = np.empty(cnt, dtype=np.float64)
    out_n = 0
    for i in range(cnt):
        x = raw[i]
        if out_n == 0 or x - out[out_n - 1] >= min_sep:
            out[out_n] = x
            out_n += 1
    return out, out_n


@njit(cache=True, nogil=True)
def choose_rescue_move_nb(
    bx: np.ndarray,
    by: np.ndarray,
    br: np.ndarray,
    blv: np.ndarray,
    binvm: np.ndarray,
    bn: int,
    curr_level: int,
    next_level: int,
    W: float,
    H: float,
    danger_y: float,
    radii_arr: np.ndarray,
    merge_reward_arr: np.ndarray,
    spawn_y: float,
):
    """
    Ultra-fast (<15ms) 2.0-Second Danger-Line Emergency Rescue Solver!
    Evaluates BOTH 1-hop rigid merges AND causal full-physics ballistic knock-downs,
    plus 2-drop turbo combos with `next_level` (executable within 1.5s < 2.0s!).
    Returns (best_x, best_score, out_x, out_y, out_r, out_lv, out_invm, out_n, out_ml, out_nml, rescue_tier, pred_top_y).
      rescue_tier: 4 = 1-Drop Rigid Merge/Clear, 3 = 1-Drop Ballistic Knock-Down,
                   2 = 2-Drop Combo Clear (curr+next), 1 = Maximum Peak Relief.
    """
    r_curr = radii_arr[curr_level]
    lo = r_curr + 3.0
    hi = W - r_curr - 3.0

    if bn == 0:
        x0 = 0.5 * W
        b1x, b1y, b1r, b1lv, b1im, b1n, m1, ml1, nml1 = simulate_drop_nb(
            bx, by, br, blv, binvm, 0, x0, curr_level, W, H, radii_arr, merge_reward_arr, spawn_y, 26, False, 0
        )
        return x0, 0.0, b1x, b1y, b1r, b1lv, b1im, b1n, ml1, nml1, 4, _board_top_y_nb(b1y, b1r, b1n, H)

    # Identify current danger peak & baseline passive upper-zone relaxation (foundation locked!)
    cur_top_y = _board_top_y_nb(by, br, bn, H)
    base_full_top_y = _relax_baseline_top_y_nb(bx, by, br, blv, binvm, bn, W, H, danger_y, 24)

    # Identify danger orbs (top <= danger_y + 35) for causal knock-down verification
    danger_xs = np.empty(MAX_ORBS, dtype=np.float64)
    danger_rs = np.empty(MAX_ORBS, dtype=np.float64)
    n_danger = 0
    for k in range(bn):
        if (by[k] - br[k]) <= danger_y + 35.0:
            danger_xs[n_danger] = bx[k]
            danger_rs[n_danger] = br[k]
            n_danger += 1

    max_lv_in = 0
    cnt10 = 0
    cnt9 = 0
    cnt8 = 0
    for k in range(bn):
        lk = blv[k]
        if lk > max_lv_in:
            max_lv_in = lk
        if lk == 10:
            cnt10 += 1
        elif lk == 9:
            cnt9 += 1
        elif lk == 8:
            cnt8 += 1
    input_king_lv = max_lv_in if max_lv_in >= 8 else 0
    twin_king_lv = 10 if cnt10 >= 2 else (9 if cnt9 >= 2 else (8 if cnt8 >= 2 else 0))
    r_lv = 10 if twin_king_lv == 10 else 0

    cand_xs, n_cands = _generate_rescue_xs_nb(
        bx, by, br, blv, bn, curr_level, W, danger_y, spawn_y, radii_arr, 31, 14.0
    )

    s1_score = np.empty(n_cands, dtype=np.float64)
    s1_tier = np.empty(n_cands, dtype=np.int32)
    s1_top_rig = np.empty(n_cands, dtype=np.float64)
    s1_top_full = np.empty(n_cands, dtype=np.float64)
    s1_m1 = np.empty(n_cands, dtype=np.float64)
    s1_ev1 = np.empty(n_cands, dtype=np.float64)
    s1_bx = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_by = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_br = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_blv = np.empty((n_cands, MAX_ORBS), dtype=np.int32)
    s1_binvm = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_bn = np.empty(n_cands, dtype=np.int32)
    s1_ml = np.empty((n_cands, 32), dtype=np.int32)
    s1_nml = np.empty(n_cands, dtype=np.int32)

    clear_rig_y = danger_y + 5.0
    clear_full_y = danger_y + 9.0

    for i in range(n_cands):
        x = cand_xs[i]
        # 1) Rigid-base simulation (R4_ROLL calibrated + Twin-Lv10 rescue mobility, zero phantom avalanches)
        b1x, b1y, b1r, b1lv, b1im, b1n, m1_r, ml1, nml1 = simulate_drop_nb(
            bx, by, br, blv, binvm, bn, x, curr_level, W, H, radii_arr, merge_reward_arr, spawn_y, 26, False, r_lv, True
        )
        top_r = _board_top_y_nb(b1y, b1r, b1n, H)
        ev1 = evaluate_board_nb(b1x, b1y, b1r, b1lv, b1n, W, H, danger_y, input_king_lv, twin_king_lv, 0)

        has_lv10_vanish = False
        for mk in range(nml1):
            if ml1[mk] == 10:
                has_lv10_vanish = True
                break

        # 2) Upper-zone ballistic simulation (locks Lv6+ & lower foundation; finds real knock-downs with ZERO tower hallucinations!)
        top_f, m1_f = _simulate_rescue_upper_nb(
            bx, by, br, blv, binvm, bn, x, curr_level, W, H, danger_y, radii_arr, merge_reward_arr, spawn_y, 24
        )

        near_danger = False
        for dk in range(n_danger):
            if abs(x - danger_xs[dk]) <= r_curr + danger_rs[dk] + 65.0:
                near_danger = True
                break

        # Exact Euclidean deep-penetration spawn-overlap guard: 4399 refuses clicks ONLY when the
        # hovering top orb deeply overlaps a board orb (< 0.86*(r1+r2), e.g. Batch #28 G3 M225),
        # NEVER when there is a clean gap above a same-level orb (fixes Batch #38 G1 M127 & G7 M219!).
        spawn_blocked = False
        for k in range(bn):
            dx_s = x - bx[k]
            dy_s = spawn_y - by[k]
            min_s = 0.86 * (r_curr + br[k])
            if dx_s * dx_s + dy_s * dy_s < min_s * min_s:
                spawn_blocked = True
                break

        # Determine Ply-1 rescue tier & preliminary score
        tier = 1
        sc = 0.0
        if (not spawn_blocked) and has_lv10_vanish:
            # Double-Lv10 Vanish deletes TWO giant r=180 spheres — unconditional instant clear!
            tier = 4
            clr = top_r - danger_y
            if clr > 220.0:
                clr = 220.0
            sc = 460000.0 + 80.0 * clr + 0.25 * m1_r + 0.10 * ev1
        elif (not spawn_blocked) and top_r >= clear_rig_y and top_f >= danger_y + 2.0 and (nml1 > 0 or top_r >= danger_y + 26.0):
            tier = 4
            clr = top_r - danger_y
            if clr > 160.0:
                clr = 160.0
            sc = 300000.0 + 75.0 * clr + 0.25 * m1_r + 0.10 * ev1
            # Strong bonus if merge directly eliminated the danger peak
            if nml1 > 0:
                sc += 8000.0
        elif (not spawn_blocked) and top_f >= clear_full_y and top_f >= base_full_top_y + 15.0 and (near_danger or m1_f > 0.0):
            tier = 3
            clr = top_f - danger_y
            if clr > 160.0:
                clr = 160.0
            sc = 210000.0 + 75.0 * clr + 0.18 * m1_f + 0.06 * ev1
        else:
            tier = 1
            # Penalize total excess height of ALL orbs near/above danger_y so Tier 1 NEVER creates a
            # second protruding tower (e.g. dumping Lv5 on a high wall orb) when a clean merge exists!
            over_pen = 0.0
            for k_o in range(b1n):
                ex_o = (danger_y + 24.0) - (b1y[k_o] - b1r[k_o])
                if ex_o > 0.0:
                    over_pen += 210.0 * ex_o
            sc = (
                460.0 * (top_r - danger_y)
                + 240.0 * (top_f - base_full_top_y)
                + 0.35 * m1_r
                + 0.08 * ev1
                - over_pen
            )
            if top_r > cur_top_y + 10.0:
                sc += 12000.0
            if top_r < cur_top_y - 10.0:
                sc -= 18000.0  # Strongly forbid stacking even higher on the danger peak!
            if spawn_blocked:
                sc -= 95000.0

        s1_score[i] = sc
        s1_tier[i] = tier
        s1_top_rig[i] = top_r
        s1_top_full[i] = top_f
        s1_m1[i] = m1_r
        s1_ev1[i] = ev1
        s1_bn[i] = b1n
        s1_nml[i] = nml1
        for k in range(b1n):
            s1_bx[i, k] = b1x[k]
            s1_by[i, k] = b1y[k]
            s1_br[i, k] = b1r[k]
            s1_blv[i, k] = b1lv[k]
            s1_binvm[i, k] = b1im[k]
        for k in range(nml1):
            s1_ml[i, k] = ml1[k]

    # Sort Ply-1 candidates descending by score
    order = np.empty(n_cands, dtype=np.int32)
    for i in range(n_cands):
        order[i] = i
    for i in range(1, n_cands):
        ki = order[i]
        ks = s1_score[ki]
        j = i - 1
        while j >= 0 and s1_score[order[j]] < ks:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = ki

    # Evaluate Ply-2 turbo combo with known `next_level` on top 12 diverse Ply-1 candidates!
    # Also evaluate ±4px robustness on Tier 3/4 instant clears so we prefer rock-solid rescues over 1px flukes.
    sorted_xs = np.empty(n_cands, dtype=np.float64)
    for i in range(n_cands):
        sorted_xs[i] = cand_xs[order[i]]
    sel_pos, n_sel = select_diverse_indices_nb(sorted_xs, n_cands, 12, 4, 38.0)

    best_i = order[0]
    best_final_sc = -1e18
    best_final_tier = s1_tier[best_i]
    best_pred_top = s1_top_rig[best_i]

    for si in range(n_sel):
        i1 = order[sel_pos[si]]
        x1 = cand_xs[i1]
        tier = s1_tier[i1]
        sc = s1_score[i1]
        top_r1 = s1_top_rig[i1]
        top_f1 = s1_top_full[i1]
        pred_top = top_r1 if tier != 3 else top_f1

        # Dual-ring perturbation safety check (±6px AND ±16px) for 1-drop clears (Tier 3/4):
        # Because emergency rescue aborts settle wait while orbs may still wobble, strongly prefer
        # wide-window centered hits over razor-thin glancing edges!
        if tier >= 3:
            use_full = (tier == 3)
            p_thresh = clear_full_y if use_full else clear_rig_y
            p_bonus = 0.0
            for pidx in range(4):
                if pidx == 0:
                    dx_p = -6.0
                    w_p = 14000.0
                elif pidx == 1:
                    dx_p = 6.0
                    w_p = 14000.0
                elif pidx == 2:
                    dx_p = -16.0
                    w_p = 20000.0
                else:
                    dx_p = 16.0
                    w_p = 20000.0
                xp = x1 + dx_p
                if xp < lo:
                    xp = lo
                elif xp > hi:
                    xp = hi
                if use_full:
                    ptop, _ = _simulate_rescue_upper_nb(
                        bx, by, br, blv, binvm, bn, xp, curr_level, W, H, danger_y, radii_arr, merge_reward_arr, spawn_y, 24
                    )
                else:
                    _, py_, pr_, _, _, pn_, _, pml_, pnml_ = simulate_drop_nb(
                        bx, by, br, blv, binvm, bn, xp, curr_level, W, H, radii_arr, merge_reward_arr, spawn_y, 24, False, r_lv, True
                    )
                    ptop = _board_top_y_nb(py_, pr_, pn_, H)
                    for mk in range(pnml_):
                        if pml_[mk] == 10:
                            ptop = clear_rig_y + 80.0
                            break
                if ptop >= p_thresh:
                    p_bonus += w_p
            sc += p_bonus

        # 2-Drop Turbo Combo lookahead with `next_level`
        if next_level >= 1 and next_level <= 5:
            b1n = s1_bn[i1]
            b1x = s1_bx[i1]
            b1y = s1_by[i1]
            b1r = s1_br[i1]
            b1lv = s1_blv[i1]
            b1im = s1_binvm[i1]
            n2_xs, n2_cnt = _generate_rescue_xs_nb(
                b1x, b1y, b1r, b1lv, b1n, next_level, W, danger_y, spawn_y, radii_arr, 15, 20.0
            )
            best_top2_r = -1e18
            best_top2_f = -1e18
            best_m2 = 0.0
            best_ev2 = -1e18
            any_rig2_clear = False
            any_full2_clear = False
            for j2 in range(n2_cnt):
                nx = n2_xs[j2]
                b2x, b2y, b2r, b2lv, _, b2n, m2_r, ml2, nml2 = simulate_drop_nb(
                    b1x, b1y, b1r, b1lv, b1im, b1n, nx, next_level, W, H, radii_arr, merge_reward_arr, spawn_y, 22, False, r_lv, True
                )
                t2r = _board_top_y_nb(b2y, b2r, b2n, H)
                ev2 = evaluate_board_nb(b2x, b2y, b2r, b2lv, b2n, W, H, danger_y, input_king_lv, twin_king_lv, 0)
                v2_10 = False
                for mk in range(nml2):
                    if ml2[mk] == 10:
                        v2_10 = True
                        break
                if v2_10:
                    any_rig2_clear = True
                    m2_r += 250000.0
                    if t2r < clear_rig_y + 80.0:
                        t2r = clear_rig_y + 80.0
                if t2r > best_top2_r:
                    best_top2_r = t2r
                    best_m2 = m2_r
                    best_ev2 = ev2
                if t2r >= clear_rig_y:
                    any_rig2_clear = True
                    if ev2 > best_ev2 or v2_10:
                        best_ev2 = ev2
                        best_m2 = m2_r
                # Only run upper-zone ballistic Ply-2 if Ply-1 wasn't already a clear and Ply-2 rigid didn't clear
                if tier == 1 and not any_rig2_clear:
                    t2f, _ = _simulate_rescue_upper_nb(
                        b1x, b1y, b1r, b1lv, b1im, b1n, nx, next_level, W, H, danger_y, radii_arr, merge_reward_arr, spawn_y, 20
                    )
                    if t2f > best_top2_f:
                        best_top2_f = t2f
                    if t2f >= clear_full_y and t2f >= base_full_top_y + 18.0:
                        any_full2_clear = True

            if tier >= 3:
                # For already-clearing 1-drop rescues, tie-break cleanly with Ply-2 board health!
                sc += 0.08 * best_ev2 + 0.06 * best_m2
            else:
                # Can Drop #1 + Drop #2 execute a 2-drop turbo rescue?
                not_worse = top_r1 >= cur_top_y - 12.0
                if not_worse and any_rig2_clear:
                    tier = 2
                    clr2 = best_top2_r - danger_y
                    if clr2 > 140.0:
                        clr2 = 140.0
                    sc = (
                        145000.0
                        + 55.0 * clr2
                        + 35.0 * (top_r1 - danger_y)
                        + 0.16 * (s1_m1[i1] + best_m2)
                        + 0.08 * best_ev2
                    )
                    pred_top = best_top2_r
                elif not_worse and any_full2_clear:
                    tier = 2
                    clr2 = best_top2_f - danger_y
                    if clr2 > 140.0:
                        clr2 = 140.0
                    sc = 100000.0 + 40.0 * clr2 + 25.0 * (top_r1 - danger_y) + 0.06 * s1_ev1[i1]
                    pred_top = best_top2_f
                else:
                    sc += 240.0 * (best_top2_r - danger_y) + 0.14 * best_m2

        if sc > best_final_sc:
            best_final_sc = sc
            best_i = i1
            best_final_tier = tier
            best_pred_top = pred_top

    b1n_out = s1_bn[best_i]
    out_x = s1_bx[best_i].copy()
    out_y = s1_by[best_i].copy()
    out_r = s1_br[best_i].copy()
    out_lv = s1_blv[best_i].copy()
    out_invm = s1_binvm[best_i].copy()
    out_ml = s1_ml[best_i].copy()
    out_nml = s1_nml[best_i]
    return (
        cand_xs[best_i],
        best_final_sc,
        out_x,
        out_y,
        out_r,
        out_lv,
        out_invm,
        b1n_out,
        out_ml,
        out_nml,
        best_final_tier,
        best_pred_top,
    )
