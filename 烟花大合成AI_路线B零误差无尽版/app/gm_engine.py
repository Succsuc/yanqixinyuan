"""
Grandmaster Suika Physics & Bellman Base Engine (`gm_engine.py`):
Active-list 3-substep wakeable Box2D-aware physics + potential-based board evaluation + 3/4-ply search.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

MAX_ORBS = 64
GAME_POINTS_ARR = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0, 45.0, 55.0], dtype=np.float64)

DEFAULT_WEIGHTS = np.array([
    # 0..9: V_orb intrinsic level potential (Lv1..Lv10)
    0.0, 120.0, 320.0, 760.0, 1700.0, 3700.0, 7920.0, 16840.0, 35580.0, 74760.0,
    # 10: R_vanish
    188000.0,
    # 11: game_pts_scale
    12.0,
    # 12..19: geometry multipliers
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    # 20..22: search physics (friction, damping, merge_margin)
    0.35, 0.72, 1.2,
    # 23..27: gamma_ply, cvar_alpha, pert_w_avg, pert_w_worst, vanish_bonus_gap
    0.97, 0.20, 0.16, 0.12, 6500.0,
    # 28..33: optional experimental terms (0.0 by default = proven GM3_BASE_3SUB!)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
], dtype=np.float64)


@njit(cache=True, nogil=True)
def _simulate_gm_rigid_nb(
    bx: np.ndarray, by: np.ndarray, br: np.ndarray, blv: np.ndarray, binvm: np.ndarray, bn: int,
    drop_x: float, drop_level: int, W: float, H: float, radii_arr: np.ndarray, spawn_y: float,
    steps: int,
):
    """
    Live-Safe 3-State 1-Hop Rigid-Base Physics (`phys_mode=2`):
    Combines v45.2's battle-tested live 4399 Box2D stability (0% phantom Vision-jitter earthquakes!)
    with Twin-Lv9/Lv10 hydraulic-jack rescue leverage & real_roll damping=0.70 / merge_margin=1.4px.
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
    ost = np.zeros(MAX_ORBS, dtype=np.int32)
    ofr = np.zeros(MAX_ORBS, dtype=np.int8)

    n = bn if bn < MAX_ORBS - 2 else MAX_ORBS - 2
    cnt10 = 0
    cnt9 = 0
    y_hit = H - r_new
    for k in range(n):
        xk = bx[k]
        yk = by[k]
        rk = br[k]
        lk = blv[k]
        ox[k] = xk
        oy[k] = yk
        or_[k] = rk
        olv[k] = lk
        oinvm[k] = binvm[k]
        ost[k] = 0
        if lk == 10:
            cnt10 += 1
        elif lk == 9:
            cnt9 += 1

        horiz = abs(dx_clamped - xk)
        sum_r = r_new + rk
        if horiz < sum_r - 0.5:
            diff_sq = sum_r * sum_r - horiz * horiz
            cand_y = yk - (math.sqrt(diff_sq) if diff_sq > 0.0 else 0.0)
            if cand_y < y_hit:
                y_hit = cand_y

    rescue_lv = 10 if cnt10 >= 2 else (9 if (cnt10 >= 1 and cnt9 >= 2) else 0)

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

    merged_lvs = np.empty(32, dtype=np.int32)
    n_merged = 0
    game_pts = 0.0
    n_vanishes = 0

    gravity = 3.5
    damping = 0.70
    max_step = radii_arr[1] * 0.48
    if max_step < 14.0:
        max_step = 14.0

    removed = np.zeros(MAX_ORBS, dtype=np.int8)
    in_aw = np.zeros(MAX_ORBS, dtype=np.int8)
    aw_list = np.empty(MAX_ORBS, dtype=np.int32)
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
            n_aw = 0
            for k in range(n):
                removed[k] = 0
                if ost[k] > 0:
                    in_aw[k] = 1
                    aw_list[n_aw] = k
                    n_aw += 1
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
                else:
                    in_aw[k] = 0

            sub_merged = False
            n_new = 0
            n_wake = 0

            for ai in range(n_aw):
                i = aw_list[ai]
                if removed[i] != 0:
                    continue
                si = ost[i]
                oix = ox[i]
                oiy = oy[i]
                oir = or_[i]
                oilv = olv[i]
                oiim = oinvm[i]
                oifr = ofr[i]

                for j in range(n):
                    if j == i or removed[j] != 0:
                        continue
                    if in_aw[j] != 0 and j < i:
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
                        if oifr != 0 or ofr[j] != 0:
                            thresh = sum_r - 1.4
                        elif si == 2 or sj == 2:
                            thresh = sum_r - (3.0 if oilv >= 7 else 2.4)
                        else:
                            thresh = sum_r - (5.5 if oilv >= 7 else 3.8)
                        if dist_sq < thresh * thresh:
                            game_pts += GAME_POINTS_ARR[oilv]
                            if oilv == 10:
                                n_vanishes += 1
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
                            if si >= 1 and sj == 0 and ojlv >= rescue_lv:
                                ost[j] = 2
                                sj = 2
                            elif sj >= 1 and si == 0 and oilv >= rescue_lv:
                                ost[i] = 2
                                si = 2

                        if si == 2:
                            mob_i = 1.0
                        elif si == 1:
                            mob_i = 0.42 if rescue_lv >= 9 else (0.34 if (oilv >= 8 and oiy < H - oir - 20.0) else 0.18)
                        else:
                            mob_i = 0.0

                        if sj == 2:
                            mob_j = 1.0
                        elif sj == 1:
                            mob_j = 0.42 if rescue_lv >= 9 else (0.34 if (ojlv >= 8 and oy[j] < H - ojr - 20.0) else 0.18)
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
                        rk = new_r[k]
                        ox[w] = new_x[k]
                        oy[w] = new_y[k]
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

    return ox, oy, or_, olv, oinvm, n, game_pts, n_vanishes, merged_lvs, n_merged


@njit(cache=True, nogil=True)
def _simulate_gm_live_box2d_nb(
    bx: np.ndarray, by: np.ndarray, br: np.ndarray, blv: np.ndarray, binvm: np.ndarray, bn: int,
    drop_x: float, drop_level: int, W: float, H: float, radii_arr: np.ndarray, spawn_y: float,
    steps: int, friction_k: float, damping: float, merge_margin: float,
):
    """
    Live-Safe Mass-Aware Closing-Velocity Box2D Physics (`phys_mode=3`):
    - Eliminates static Vision-overlap domino earthquakes (sleeping orbs have im_j=0 & only wake on
      REAL closing impact vn > 1.0, overlap > 2.8px, and mass-ratio guard, plus directional merge wake).
    - Preserves full Box2D rolling, pushing, corner-tucking, and Twin-Lv9/Lv10 shoulder shoves!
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
    asleep = np.zeros(MAX_ORBS, dtype=np.int8)
    fresh = np.zeros(MAX_ORBS, dtype=np.int8)

    n = bn if bn < MAX_ORBS - 2 else MAX_ORBS - 2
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
        asleep[k] = 1

        horiz = abs(dx_clamped - xk)
        sum_r = r_new + rk
        if horiz < sum_r - 0.5:
            diff_sq = sum_r * sum_r - horiz * horiz
            cand_y = yk - (math.sqrt(diff_sq) if diff_sq > 0.0 else 0.0)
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
    asleep[n] = 0
    fresh[n] = 1
    n += 1

    merged_lvs = np.empty(32, dtype=np.int32)
    n_merged = 0
    game_pts = 0.0
    n_vanishes = 0

    gravity = 3.5
    max_step = radii_arr[1] * 0.48
    if max_step < 14.0:
        max_step = 14.0
    floor_damp = 1.0 - friction_k
    if floor_damp < 0.20:
        floor_damp = 0.20
    elif floor_damp > 0.85:
        floor_damp = 0.85

    removed = np.zeros(MAX_ORBS, dtype=np.int8)
    in_aw = np.zeros(MAX_ORBS, dtype=np.int8)
    aw_list = np.empty(MAX_ORBS, dtype=np.int32)
    new_x = np.empty(16, dtype=np.float64)
    new_y = np.empty(16, dtype=np.float64)
    new_r = np.empty(16, dtype=np.float64)
    new_lv = np.empty(16, dtype=np.int32)

    for step in range(steps):
        for k in range(n):
            if asleep[k] != 0:
                continue
            vy = ovy[k] * damping + gravity
            ovy[k] = max_step if vy > max_step else vy
            ovx[k] *= damping
            ox[k] += ovx[k]
            oy[k] += ovy[k]

        merged_any = False
        for _sub in range(3):
            n_aw = 0
            for k in range(n):
                removed[k] = 0
                if asleep[k] == 0:
                    in_aw[k] = 1
                    aw_list[n_aw] = k
                    n_aw += 1
                    rk = or_[k]
                    if ox[k] < rk:
                        ox[k] = rk
                        if ovx[k] < 0.0:
                            ovx[k] *= -0.15
                    elif ox[k] > W - rk:
                        ox[k] = W - rk
                        if ovx[k] > 0.0:
                            ovx[k] *= -0.15
                    if oy[k] > H - rk:
                        oy[k] = H - rk
                        if ovy[k] > 0.0:
                            ovy[k] = 0.0
                        ovx[k] *= floor_damp
                else:
                    in_aw[k] = 0

            sub_merged = False
            n_new = 0

            for ai in range(n_aw):
                i = aw_list[ai]
                if removed[i] != 0:
                    continue
                oix = ox[i]
                oiy = oy[i]
                oir = or_[i]
                oilv = olv[i]
                oiim = oinvm[i]
                fri = fresh[i]
                for j in range(n):
                    if j == i or removed[j] != 0:
                        continue
                    if in_aw[j] != 0 and j < i:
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
                        if fri != 0 or fresh[j] != 0:
                            thresh = sum_r - 1.4
                        else:
                            thresh = sum_r - (2.4 if oilv >= 7 else 2.2)
                        if dist_sq < thresh * thresh:
                            game_pts += GAME_POINTS_ARR[oilv]
                            if oilv == 10:
                                n_vanishes += 1
                            if n_merged < 32:
                                merged_lvs[n_merged] = oilv
                                n_merged += 1
                            removed[i] = 1
                            removed[j] = 1
                            sub_merged = True
                            merged_any = True
                            if oiy > oy[j]:
                                mx = 0.54 * oix + 0.46 * ox[j]
                                my = 0.54 * oiy + 0.46 * oy[j]
                            else:
                                mx = 0.46 * oix + 0.54 * ox[j]
                                my = 0.46 * oiy + 0.54 * oy[j]
                            nr_eff = oir
                            if oilv < 10:
                                nlv = oilv + 1
                                nr = radii_arr[nlv]
                                nr_eff = nr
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
                            reach = (oir * 1.8 + 45.0) if oilv == 10 else (nr_eff + 32.0)
                            for q in range(n):
                                if asleep[q] != 0 and removed[q] == 0:
                                    rq = or_[q]
                                    yq = oy[q]
                                    lvq = olv[q]
                                    dxw = abs(ox[q] - mx)
                                    dyw = yq - my
                                    lim = rq + reach
                                    if dxw < lim and abs(dyw) < lim:
                                        if yq <= my + 0.35 * rq:
                                            if lvq >= 7 and reach < rq * 0.62 and my <= yq + 0.15 * rq:
                                                continue
                                            if dxw * dxw + dyw * dyw < lim * lim:
                                                asleep[q] = 0
                                        elif oilv >= lvq - 2 or oilv == 10:
                                            lim2 = rq + reach * 0.85
                                            if dxw * dxw + dyw * dyw < lim2 * lim2:
                                                asleep[q] = 0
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

                        asj = asleep[j]
                        if asj != 0:
                            vn = ovx[i] * nx + ovy[i] * ny
                            if overlap > 2.8 and vn > 1.0 and (oir >= ojr * 0.58 or (olv[j] >= 9 and oir >= ojr * 0.40)):
                                asleep[j] = 0
                                asj = 0

                        im_i = oiim
                        im_j = oinvm[j] if asj == 0 else 0.0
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
                        if asj == 0:
                            ox[j] += nx * pj
                            oy[j] += ny * pj

                        rvx = ovx[j] - ovx[i]
                        rvy = ovy[j] - ovy[i]
                        tx = -ny
                        ty = nx
                        vt = rvx * tx + rvy * ty
                        f_imp = vt * friction_k * 0.55
                        ovx[i] += tx * f_imp * wi - nx * pi * 0.24
                        ovy[i] += ty * f_imp * wi - ny * pi * 0.18
                        if asj == 0:
                            ovx[j] -= tx * f_imp * wj - nx * pj * 0.24
                            ovy[j] -= ty * f_imp * wj - ny * pj * 0.18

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
                            asleep[w] = asleep[k]
                            fresh[w] = fresh[k]
                        w += 1
                for k in range(n_new):
                    if w < MAX_ORBS:
                        rk = new_r[k]
                        ox[w] = new_x[k]
                        oy[w] = new_y[k]
                        or_[w] = rk
                        olv[w] = new_lv[k]
                        ovx[w] = 0.0
                        ovy[w] = -2.0
                        oinvm[w] = 1.0 / (rk * rk if rk * rk > 1.0 else 1.0)
                        asleep[w] = 0
                        fresh[w] = 1
                        w += 1
                n = w

        if step >= 10 and not merged_any:
            any_awake = False
            for k in range(n):
                if asleep[k] == 0:
                    spd = abs(ovx[k]) + abs(ovy[k])
                    if spd < 0.72:
                        ovx[k] = 0.0
                        ovy[k] = 0.0
                        asleep[k] = 1
                    else:
                        any_awake = True
            if not any_awake:
                break

    for k in range(n):
        rk = or_[k]
        if ox[k] < rk:
            ox[k] = rk
        elif ox[k] > W - rk:
            ox[k] = W - rk
        if oy[k] > H - rk:
            oy[k] = H - rk

    return ox, oy, or_, olv, oinvm, n, game_pts, n_vanishes, merged_lvs, n_merged


@njit(cache=True, nogil=True)
def simulate_gm_nb(
    bx: np.ndarray, by: np.ndarray, br: np.ndarray, blv: np.ndarray, binvm: np.ndarray, bn: int,
    drop_x: float, drop_level: int, W: float, H: float, radii_arr: np.ndarray, spawn_y: float,
    steps: int, friction_k: float, damping: float, merge_margin: float, phys_mode: int,
):
    if phys_mode == 2:
        return _simulate_gm_rigid_nb(
            bx, by, br, blv, binvm, bn, drop_x, drop_level, W, H, radii_arr, spawn_y, steps
        )
    if phys_mode == 3:
        return _simulate_gm_live_box2d_nb(
            bx, by, br, blv, binvm, bn, drop_x, drop_level, W, H, radii_arr, spawn_y,
            steps, friction_k, damping, merge_margin
        )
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
    asleep = np.zeros(MAX_ORBS, dtype=np.int8)
    fresh = np.zeros(MAX_ORBS, dtype=np.int8)

    n = bn if bn < MAX_ORBS - 2 else MAX_ORBS - 2
    init_sleep = 1 if phys_mode == 0 else 0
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
        asleep[k] = init_sleep

        horiz = abs(dx_clamped - xk)
        sum_r = r_new + rk
        if horiz < sum_r - 0.5:
            diff_sq = sum_r * sum_r - horiz * horiz
            cand_y = yk - (math.sqrt(diff_sq) if diff_sq > 0.0 else 0.0)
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
    asleep[n] = 0
    fresh[n] = 1
    n += 1

    merged_lvs = np.empty(32, dtype=np.int32)
    n_merged = 0
    game_pts = 0.0
    n_vanishes = 0

    gravity = 3.5
    max_step = radii_arr[1] * 0.48
    if max_step < 14.0:
        max_step = 14.0
    floor_damp = 1.0 - friction_k
    if floor_damp < 0.20:
        floor_damp = 0.20
    elif floor_damp > 0.85:
        floor_damp = 0.85

    removed = np.zeros(MAX_ORBS, dtype=np.int8)
    in_aw = np.zeros(MAX_ORBS, dtype=np.int8)
    aw_list = np.empty(MAX_ORBS, dtype=np.int32)
    new_x = np.empty(16, dtype=np.float64)
    new_y = np.empty(16, dtype=np.float64)
    new_r = np.empty(16, dtype=np.float64)
    new_lv = np.empty(16, dtype=np.int32)

    for step in range(steps):
        for k in range(n):
            if asleep[k] != 0:
                continue
            vy = ovy[k] * damping + gravity
            ovy[k] = max_step if vy > max_step else vy
            ovx[k] *= damping
            ox[k] += ovx[k]
            oy[k] += ovy[k]

        merged_any = False
        for _sub in range(3):
            n_aw = 0
            for k in range(n):
                removed[k] = 0
                if asleep[k] == 0:
                    in_aw[k] = 1
                    aw_list[n_aw] = k
                    n_aw += 1
                    rk = or_[k]
                    if ox[k] < rk:
                        ox[k] = rk
                        if ovx[k] < 0.0:
                            ovx[k] *= -0.15
                    elif ox[k] > W - rk:
                        ox[k] = W - rk
                        if ovx[k] > 0.0:
                            ovx[k] *= -0.15
                    if oy[k] > H - rk:
                        oy[k] = H - rk
                        if ovy[k] > 0.0:
                            ovy[k] = 0.0
                        ovx[k] *= floor_damp
                else:
                    in_aw[k] = 0

            sub_merged = False
            n_new = 0

            for ai in range(n_aw):
                i = aw_list[ai]
                if removed[i] != 0:
                    continue
                oix = ox[i]
                oiy = oy[i]
                oir = or_[i]
                oilv = olv[i]
                oiim = oinvm[i]
                fri = fresh[i]
                for j in range(n):
                    if j == i or removed[j] != 0:
                        continue
                    if in_aw[j] != 0 and j < i:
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
                        if fri != 0 or fresh[j] != 0:
                            thresh = sum_r - merge_margin
                        else:
                            thresh = sum_r - 1.5
                        if dist_sq < thresh * thresh:
                            game_pts += GAME_POINTS_ARR[oilv]
                            if oilv == 10:
                                n_vanishes += 1
                            if n_merged < 32:
                                merged_lvs[n_merged] = oilv
                                n_merged += 1
                            removed[i] = 1
                            removed[j] = 1
                            sub_merged = True
                            merged_any = True
                            if oiy > oy[j]:
                                mx = 0.54 * oix + 0.46 * ox[j]
                                my = 0.54 * oiy + 0.46 * oy[j]
                            else:
                                mx = 0.46 * oix + 0.54 * ox[j]
                                my = 0.46 * oiy + 0.54 * oy[j]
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
                            wrad = oir * 2.2 + 95.0
                            for q in range(n):
                                if asleep[q] != 0:
                                    if abs(ox[q] - mx) < wrad and abs(oy[q] - my) < wrad:
                                        asleep[q] = 0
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

                        asj = asleep[j]
                        if asj != 0 and overlap > 1.8:
                            asleep[j] = 0
                            asj = 0

                        im_i = oiim
                        im_j = oinvm[j]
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

                        rvx = ovx[j] - ovx[i]
                        rvy = ovy[j] - ovy[i]
                        tx = -ny
                        ty = nx
                        vt = rvx * tx + rvy * ty
                        f_imp = vt * friction_k * 0.55
                        ovx[i] += tx * f_imp * wi - nx * pi * 0.24
                        ovy[i] += ty * f_imp * wi - ny * pi * 0.18
                        ovx[j] -= tx * f_imp * wj - nx * pj * 0.24
                        ovy[j] -= ty * f_imp * wj - ny * pj * 0.18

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
                            asleep[w] = asleep[k]
                            fresh[w] = fresh[k]
                        w += 1
                for k in range(n_new):
                    if w < MAX_ORBS:
                        rk = new_r[k]
                        ox[w] = new_x[k]
                        oy[w] = new_y[k]
                        or_[w] = rk
                        olv[w] = new_lv[k]
                        ovx[w] = 0.0
                        ovy[w] = -2.5
                        oinvm[w] = 1.0 / (rk * rk if rk * rk > 1.0 else 1.0)
                        asleep[w] = 0
                        fresh[w] = 1
                        w += 1
                n = w

        if step >= 10 and not merged_any:
            any_awake = False
            for k in range(n):
                if asleep[k] == 0:
                    spd = abs(ovx[k]) + abs(ovy[k])
                    if spd < 0.72:
                        ovx[k] = 0.0
                        ovy[k] = 0.0
                        asleep[k] = 1
                    else:
                        any_awake = True
            if not any_awake:
                break

    for k in range(n):
        rk = or_[k]
        if ox[k] < rk:
            ox[k] = rk
        elif ox[k] > W - rk:
            ox[k] = W - rk
        if oy[k] > H - rk:
            oy[k] = H - rk

    return ox, oy, or_, olv, oinvm, n, game_pts, n_vanishes, merged_lvs, n_merged


@njit(cache=True, nogil=True)
def evaluate_board_gm_nb(
    ox: np.ndarray, oy: np.ndarray, or_: np.ndarray, olv: np.ndarray, n: int,
    W: float, H: float, danger_y: float, weights: np.ndarray,
) -> float:
    if n == 0:
        return 1200.0

    w_wall = weights[12]
    w_twin = weights[13]
    w_barr = weights[14]
    w_casc = weights[15]
    w_buri = weights[16]
    w_hght = weights[17]
    w_clut = weights[18]
    w_mono = weights[19]
    vanish_ready_b = weights[27]

    avail_h = H - danger_y
    if avail_h < 1.0:
        avail_h = 1.0

    score = 0.0
    counts = np.zeros(11, dtype=np.int32)
    top_y = oy[0] - or_[0]
    king_idx = 0
    king_lv = olv[0]
    king_y = oy[0]

    for k in range(n):
        lk = olv[k]
        yk = oy[k]
        rk = or_[k]
        counts[lk] += 1
        score += weights[lk - 1]
        ot = yk - rk
        if ot < top_y:
            top_y = ot
        if lk > king_lv or (lk == king_lv and yk > king_y):
            king_lv = lk
            king_y = yk
            king_idx = k

    if top_y < danger_y:
        return -180000.0 - 500.0 * (danger_y - top_y)
    elif top_y < danger_y + 28.0:
        frac0 = (danger_y + 28.0 - top_y) / 28.0
        score -= w_hght * (36000.0 * frac0 * frac0 + 8000.0 * frac0)
    elif top_y < danger_y + 135.0:
        frac1 = (danger_y + 135.0 - top_y) / 107.0
        score -= w_hght * (9500.0 * frac1 * frac1 * frac1 + 2200.0 * frac1 * frac1)

    kx = ox[king_idx]
    ky = oy[king_idx]
    kr = or_[king_idx]
    if king_lv >= 7:
        anchor_x = 0.0 if kx <= 0.5 * W else W
    elif king_lv >= 5 and kx > 0.60 * W:
        anchor_x = W
    else:
        anchor_x = 0.0
    open_wall_x = W - anchor_x

    if king_lv >= 6:
        wall_gap = abs(kx - anchor_x) - kr
        if wall_gap < 0.0:
            wall_gap = 0.0
        if king_lv == 10:
            score -= w_wall * (22.0 * wall_gap + 0.055 * wall_gap * wall_gap)
            fl_gap_k = (H - kr) - ky
            if fl_gap_k > 18.0:
                score -= w_wall * 16.0 * (fl_gap_k - 18.0)
        elif king_lv == 9:
            score -= w_wall * (16.0 * wall_gap + 0.038 * wall_gap * wall_gap)
            fl_gap_k = (H - kr) - ky
            if fl_gap_k > 18.0:
                score -= w_wall * 12.0 * (fl_gap_k - 18.0)
        elif king_lv == 8:
            score -= w_wall * (10.5 * wall_gap + 0.022 * wall_gap * wall_gap)
        elif king_lv == 7:
            score -= w_wall * (5.5 * wall_gap + 0.010 * wall_gap * wall_gap)
        else:
            score -= w_wall * (2.5 * wall_gap)

    if king_lv >= 5:
        king_dist = abs(kx - anchor_x)
        king_gap = king_dist - kr
        if king_gap > 4.0:
            chasm_pen = 0.0
            for k in range(n):
                if k == king_idx:
                    continue
                lk = olv[k]
                if lk <= king_lv - 2 and oy[k] >= ky - 0.15 * kr:
                    od = abs(ox[k] - anchor_x)
                    if od < king_dist - 0.10 * kr:
                        on_floor = (oy[k] + or_[k]) >= H - 28.0
                        gap_lv = king_lv - lk
                        if gap_lv > 5:
                            gap_lv = 5
                        bp = 850.0 if on_floor else 450.0
                        if king_lv >= 9:
                            bp *= 1.50
                        chasm_pen += bp * gap_lv
            score -= w_wall * (chasm_pen if chasm_pen < 9000.0 else 9000.0)

    warn_y = danger_y + 0.56 * avail_h
    tiny_n = 0
    small_n = 0
    for k in range(n):
        xk = ox[k]
        yk = oy[k]
        rk = or_[k]
        lk = olv[k]
        if lk <= 2:
            tiny_n += 1
        if lk <= 3:
            small_n += 1

        orb_top = yk - rk
        if orb_top < warn_y:
            exc = (warn_y - orb_top) / avail_h
            hm = 0.40 if lk <= 2 else (0.70 if lk == 3 else 1.0)
            score -= w_hght * hm * (7200.0 * exc * exc * exc + 850.0 * exc * exc)

        floor_c = (yk + rk) / H
        if floor_c < 0.0:
            floor_c = 0.0
        elif floor_c > 1.0:
            floor_c = 1.0

        if lk >= 4:
            corner_c = 1.0 - abs(xk - anchor_x) / W
            if corner_c < 0.0:
                corner_c = 0.0
            lv_c = lk if lk <= 9 else 9
            w_lv = 1.82 ** lv_c
            score += w_mono * w_lv * (2.5 * floor_c + 1.35 * corner_c)
            fl_lim = 0.78 if lk >= 7 else 0.72
            if lk >= 6 and floor_c < fl_lim:
                sup_giant = False
                if king_lv >= 9:
                    for p in range(n):
                        if olv[p] >= 9 and olv[p] > lk and oy[p] > yk + 0.15 * rk:
                            if math.hypot(ox[p] - xk, oy[p] - yk) < or_[p] + rk + 36.0:
                                sup_giant = True
                                break
                if lk >= 7:
                    mult = 0.25 if sup_giant else 1.15
                    score -= w_mono * mult * w_lv * 16.0 * (0.78 - floor_c)
                else:
                    mult = 0.35 if sup_giant else 1.10
                    score -= w_mono * mult * w_lv * 5.5 * (0.72 - floor_c)
        else:
            if king_lv >= 4:
                open_c = 1.0 - abs(xk - open_wall_x) / W
                if open_c < 0.0:
                    open_c = 0.0
                score += w_mono * 42.0 * open_c
                if lk <= 2 and (yk + rk) >= H - 24.0:
                    if abs(xk - anchor_x) < 0.26 * W:
                        score -= w_clut * 620.0
                    elif abs(xk - open_wall_x) > 0.18 * W:
                        score -= w_clut * 260.0

    pile_frac = (H - top_y) / avail_h
    if pile_frac > 0.0:
        score -= w_hght * 1150.0 * (pile_frac ** 2.2)

    for lv_d in range(6, 11):
        cnt_d = counts[lv_d]
        if cnt_d < 2:
            continue
        if cnt_d >= 3 and lv_d >= 7:
            ex_c = cnt_d - 2
            if lv_d == 9:
                score -= w_twin * 14000.0 * ex_c
            elif lv_d == 8:
                score -= w_twin * 7500.0 * ex_c
            elif lv_d == 7:
                score -= w_twin * 3200.0 * ex_c

        d_idx = np.empty(8, dtype=np.int32)
        nd = 0
        for k in range(n):
            if olv[k] == lv_d and nd < 8:
                d_idx[nd] = k
                nd += 1

        ba = d_idx[0]
        bb = d_idx[1]
        best_dist = math.hypot(ox[bb] - ox[ba], oy[bb] - oy[ba])
        for ti in range(nd):
            ia = d_idx[ti]
            for tj in range(ti + 1, nd):
                ib = d_idx[tj]
                dd = math.hypot(ox[ib] - ox[ia], oy[ib] - oy[ia])
                if dd < best_dist:
                    best_dist = dd
                    ba = ia
                    bb = ib

        if ox[ba] > ox[bb]:
            tmp = ba
            ba = bb
            bb = tmp
        ax, ay, ar = ox[ba], oy[ba], or_[ba]
        bx_, by_, br_ = ox[bb], oy[bb], or_[bb]
        gap = best_dist - (ar + br_)
        if gap < 0.0:
            gap = 0.0

        if lv_d == 10:
            gap_w, small_blk_w, big_barr_w = 72.0, 3200.0, 18000.0
        elif lv_d == 9:
            gap_w, small_blk_w, big_barr_w = 34.0, 2100.0, 14500.0
        elif lv_d == 8:
            gap_w, small_blk_w, big_barr_w = 19.0, 1250.0, 9500.0
        elif lv_d == 7:
            gap_w, small_blk_w, big_barr_w = 9.5, 650.0, 5000.0
        else:
            gap_w, small_blk_w, big_barr_w = 4.5, 320.0, 2400.0

        score -= w_twin * gap_w * gap

        vx = bx_ - ax
        vy = by_ - ay
        len_sq = vx * vx + vy * vy
        n_small_blk = 0
        n_big_barr = 0
        min_ty = ay if ay < by_ else by_
        if len_sq > 1.0:
            for k in range(n):
                if k == ba or k == bb:
                    continue
                xk, yk, rk, lk = ox[k], oy[k], or_[k], olv[k]
                t = ((xk - ax) * vx + (yk - ay) * vy) / len_sq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx
                    py = ay + t * vy
                    perp = math.hypot(xk - px, yk - py)
                    if lk > lv_d:
                        if perp < 0.85 * rk + 0.65 * ar:
                            n_big_barr += 1
                    else:
                        if perp < 0.78 * ar + rk:
                            n_small_blk += 1
                elif lv_d == 10 and (ax - 0.15 * ar) < xk < (bx_ + 0.15 * br_) and yk >= min_ty - 0.85 * ar:
                    if lk < 10:
                        n_small_blk += 1

        if n_big_barr > 0:
            score -= w_barr * big_barr_w * n_big_barr
        if n_small_blk > 0:
            blk_pen = small_blk_w * n_small_blk
            cap_b = 45000.0 if lv_d == 10 else (14000.0 if lv_d == 9 else 8000.0)
            score -= w_twin * (blk_pen if blk_pen < cap_b else cap_b)

        if lv_d == 10:
            if gap < 140.0 and n_small_blk == 0:
                score += vanish_ready_b * (1.0 - gap / 140.0)
            shove_b = 0.0
            for k in range(n):
                if k == ba or k == bb:
                    continue
                lk = olv[k]
                if 3 <= lk <= 6:
                    xk, yk, rk = ox[k], oy[k], or_[k]
                    if (ax - ar) > 42.0 and xk < ax - 0.25 * ar and yk < ay + 0.80 * ar:
                        if math.hypot(xk - ax, yk - ay) < ar + rk + 65.0:
                            sb = 2200.0 + 300.0 * lk
                            if sb > shove_b:
                                shove_b = sb
                    if (W - bx_ - br_) > 42.0 and xk > bx_ + 0.25 * br_ and yk < by_ + 0.80 * br_:
                        if math.hypot(xk - bx_, yk - by_) < br_ + rk + 65.0:
                            sb = 2200.0 + 300.0 * lk
                            if sb > shove_b:
                                shove_b = sb
            score += shove_b
        elif lv_d >= 8 and gap < 75.0 and n_small_blk == 0 and n_big_barr == 0:
            score += w_twin * (2400.0 if lv_d == 9 else 1200.0) * (1.0 - gap / 75.0)

    big_idx = np.empty(MAX_ORBS, dtype=np.int32)
    nb = 0
    for k in range(n):
        if olv[k] >= 5:
            big_idx[nb] = k
            nb += 1

    if nb >= 2:
        casc_pen = 0.0
        casc_barr_pen = 0.0
        for lv in range(9, 4, -1):
            if counts[lv] == 0 or counts[lv + 1] == 0:
                continue
            if lv == 9:
                wc, wb_c = 2200.0, 6000.0
            elif lv == 8:
                wc, wb_c = 1250.0, 3600.0
            elif lv == 7:
                wc, wb_c = 680.0, 2000.0
            elif lv == 6:
                wc, wb_c = 340.0, 1000.0
            else:
                wc, wb_c = 160.0, 450.0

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
                if best_pr == -1:
                    continue
                g_pos = best_gap if best_gap > 0.0 else 0.0
                if g_pos < 85.0:
                    vm = 0.55 if (counts[10] == 0 and cy < oy[best_pr] - 0.65 * or_[best_pr]) else 1.0
                    score += w_casc * vm * wc * (1.0 - g_pos / 85.0)
                else:
                    frac_d = (g_pos - 85.0) / (0.65 * W)
                    if frac_d > 1.0:
                        frac_d = 1.0
                    casc_pen += 0.85 * wc * frac_d

                if g_pos > 25.0:
                    px1, py1 = ox[best_pr], oy[best_pr]
                    vx = px1 - cx
                    vy = py1 - cy
                    lsq = vx * vx + vy * vy
                    if lsq > 1.0:
                        for bk in range(nb):
                            ik = big_idx[bk]
                            if ik == ci or ik == best_pr:
                                continue
                            if olv[ik] > lv + 1:
                                t = ((ox[ik] - cx) * vx + (oy[ik] - cy) * vy) / lsq
                                if 0.08 <= t <= 0.92:
                                    qx = cx + t * vx
                                    qy = cy + t * vy
                                    if math.hypot(ox[ik] - qx, oy[ik] - qy) < 0.85 * or_[ik] + 0.55 * cr:
                                        casc_barr_pen += wb_c
                                        break

        score -= w_casc * (casc_pen if casc_pen < 5500.0 else 5500.0)
        score -= w_barr * (casc_barr_pen if casc_barr_pen < 12000.0 else 12000.0)

        bridge_pen = 0.0
        for bi in range(nb):
            ia = big_idx[bi]
            bax, bay, bar, balv = ox[ia], oy[ia], or_[ia], olv[ia]
            for bj in range(bi + 1, nb):
                ib = big_idx[bj]
                bbx, bby, bbr, bblv = ox[ib], oy[ib], or_[ib], olv[ib]
                if abs(balv - bblv) != 1:
                    continue
                min_b = balv if balv < bblv else bblv
                dab = math.hypot(bbx - bax, bby - bay)
                if dab > bar + bbr + 210.0:
                    continue
                vx = bbx - bax
                vy = bby - bay
                lsq = vx * vx + vy * vy
                if lsq <= 1.0:
                    continue
                max_br = bar if bar > bbr else bbr
                exp_b = min_b - 5
                if exp_b < 0:
                    exp_b = 0
                pen_base = 220.0 * (1.42 ** exp_b)
                for k in range(n):
                    if olv[k] < min_b - 1:
                        t = ((ox[k] - bax) * vx + (oy[k] - bay) * vy) / lsq
                        if 0.12 <= t <= 0.88:
                            px = bax + t * vx
                            py = bay + t * vy
                            if math.hypot(ox[k] - px, oy[k] - py) < 0.72 * max_br + or_[k]:
                                bridge_pen += pen_base
        score -= w_casc * (bridge_pen if bridge_pen < 4000.0 else 4000.0)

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
                    w_m = 1.44 ** sc_cap
                    if abs(bx_ - anchor_x) <= abs(sx_ - anchor_x) + 0.15 * sr_:
                        score += w_mono * 24.0 * w_m
                    else:
                        score -= w_mono * 34.0 * w_m

            if lv_diff == 1 and gap < near_thresh:
                g_pos = gap if gap > 0.0 else 0.0
                prox = 1.0 - g_pos / near_thresh
                min_lv = lv1 if lv1 < lv2 else lv2
                cb = 10.0 * (1.88 ** min_lv) * prox
                if lv1 > lv2:
                    by_, sy_, sr_ = y1, y2, r2
                else:
                    by_, sy_, sr_ = y2, y1, r1
                if by_ >= sy_ - 0.15 * sr_:
                    cb *= 1.25
                score += w_casc * cb
                if gap < 0.03 * W:
                    has_friendly[i] = 1
                    has_friendly[j] = 1
            elif lv_diff == 0:
                if gap < same_near_thresh:
                    g_pos = gap if gap > 0.0 else 0.0
                    prox = 1.0 - g_pos / same_near_thresh
                    score += w_casc * 9.0 * (1.88 ** lv1) * prox
                    has_friendly[i] = 1
                    has_friendly[j] = 1
                if lv1 == 5:
                    g_pos = gap if gap > 0.0 else 0.0
                    score -= w_twin * 2.2 * g_pos

            if lv1 != lv2:
                if lv1 > lv2:
                    bx_, by_, br_, blv_, sx_, sy_, sr_, slv_, s_idx = x1, y1, r1, lv1, x2, y2, r2, lv2, j
                else:
                    bx_, by_, br_, blv_, sx_, sy_, sr_, slv_, s_idx = x2, y2, r2, lv2, x1, y1, r1, lv1, i
                if by_ + 0.25 * br_ < sy_:
                    horiz_dist = abs(bx_ - sx_)
                    cover_lim = br_ + 0.45 * sr_
                    if horiz_dist < cover_lim:
                        vert_gap = (sy_ - sr_) - (by_ + br_)
                        if vert_gap < 0.26 * H:
                            denom = sr_ * 1.1 if sr_ * 1.1 > 1.0 else 1.0
                            ov_frac = (cover_lim - horiz_dist) / denom
                            if ov_frac > 1.0:
                                ov_frac = 1.0
                            gap_lv = blv_ - slv_
                            if gap_lv > 5:
                                gap_lv = 5
                            b_cap = blv_ if blv_ <= 7 else 7
                            bp = 34.0 * ov_frac * gap_lv * (1.45 ** b_cap)
                            if slv_ <= 3:
                                bp *= 1.40
                            score -= w_buri * bp
                            if ov_frac > 0.42:
                                buried_flags[s_idx] = 1

    sealed_pen = 0.0
    for idx in range(n):
        slv = olv[idx]
        if slv >= 8 or slv >= king_lv:
            continue
        sr = or_[idx]
        sx = ox[idx]
        sy_lim = oy[idx] - 0.12 * sr
        reach_open = False
        for oi_off in range(3):
            tx = sx if oi_off == 0 else (sx - 0.60 * sr if oi_off == 1 else sx + 0.60 * sr)
            if tx < sr + 1.0 or tx > W - sr - 1.0:
                continue
            blocked = False
            for j in range(n):
                if j != idx and olv[j] != slv and oy[j] < sy_lim:
                    if abs(ox[j] - tx) < or_[j] + sr * 0.88:
                        blocked = True
                        break
            if not blocked:
                reach_open = True
                break
        if not reach_open:
            buried_flags[idx] = 1
            if slv <= 2:
                sealed_pen += 360.0 if has_friendly[idx] == 0 else 160.0
            elif slv <= 4:
                sealed_pen += 260.0 if has_friendly[idx] == 0 else 120.0
            else:
                sealed_pen += 180.0
    score -= w_buri * (sealed_pen if sealed_pen < 3200.0 else 3200.0)

    for idx in range(n):
        lv = olv[idx]
        if buried_flags[idx] != 0:
            lv_c = lv if lv <= 6 else 6
            score -= w_buri * 95.0 * (1.28 ** lv_c)
        if lv <= 2 and has_friendly[idx] == 0:
            score -= w_clut * 58.0

    score -= w_clut * 55.0 * n
    if n > 11:
        ex_n = n - 11
        score -= w_clut * 50.0 * (ex_n * ex_n)
    if tiny_n > 3:
        ex_t = tiny_n - 3
        score -= w_clut * 95.0 * (ex_t * ex_t)
    if small_n > 5:
        ex_s = small_n - 5
        score -= w_clut * 60.0 * (ex_s * ex_s)

    return score


@njit(cache=True, nogil=True)
def generate_gm_xs_nb(
    bx: np.ndarray, br: np.ndarray, blv: np.ndarray, bn: int,
    drop_level: int, W: float, radii_arr: np.ndarray,
    n_grid: int, min_sep: float, target_max_lv: int,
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

    cnt10 = 0
    cnt9 = 0
    min_10x = 1e18
    max_10x = -1e18
    min_9x = 1e18
    max_9x = -1e18
    for k in range(bn):
        olk = blv[k]
        oxk = bx[k]
        ork = br[k]
        if olk == 10:
            cnt10 += 1
            if oxk < min_10x: min_10x = oxk
            if oxk > max_10x: max_10x = oxk
        elif olk == 9:
            cnt9 += 1
            if oxk < min_9x: min_9x = oxk
            if oxk > max_9x: max_9x = oxk
        if olk <= target_max_lv and cnt < 252:
            v = lo if oxk < lo else (hi if oxk > hi else oxk)
            raw[cnt] = v
            cnt += 1
        if (olk == drop_level or abs(olk - drop_level) == 1) and cnt < 250:
            off = 0.65 * (r + ork)
            v1 = oxk - off
            raw[cnt] = lo if v1 < lo else (hi if v1 > hi else v1)
            cnt += 1
            v2 = oxk + off
            raw[cnt] = lo if v2 < lo else (hi if v2 > hi else v2)
            cnt += 1

    if cnt10 >= 2 and drop_level >= 2 and cnt < 232:
        r10 = radii_arr[10]
        if min_10x - r10 > 35.0:
            for mul in (0.58, 0.76, 0.94):
                vx = min_10x - mul * (r10 + r)
                raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                cnt += 1
        if W - max_10x - r10 > 35.0:
            for mul in (0.58, 0.76, 0.94):
                vx = max_10x + mul * (r10 + r)
                raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                cnt += 1
        # Surgical excavation aims onto any small blocker wedged between Twin-Lv10!
        for k in range(bn):
            if blv[k] <= 5 and min_10x < bx[k] < max_10x and cnt < 246:
                oxk = bx[k]; off = 0.42 * (r + br[k])
                for vx in (oxk, oxk - off, oxk + off):
                    raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                    cnt += 1
    elif cnt9 >= 2 and drop_level >= 2 and cnt < 232:
        # Outside-shoulder shove aims + wedge-blocker excavation for Twin-Lv9 (kills 10+T9 stalemate deaths!)
        r9 = radii_arr[9]
        if drop_level >= 3:
            if min_9x - r9 > 35.0:
                for mul in (0.58, 0.76, 0.94):
                    vx = min_9x - mul * (r9 + r)
                    raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                    cnt += 1
            if W - max_9x - r9 > 35.0:
                for mul in (0.58, 0.76, 0.94):
                    vx = max_9x + mul * (r9 + r)
                    raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
                    cnt += 1
        for k in range(bn):
            if blv[k] <= 5 and min_9x < bx[k] < max_9x and cnt < 246:
                oxk = bx[k]; off = 0.42 * (r + br[k])
                for vx in (oxk, oxk - off, oxk + off):
                    raw[cnt] = lo if vx < lo else (hi if vx > hi else vx)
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
def _select_diverse_nb(sorted_xs: np.ndarray, n_items: int, total_k: int, raw_keep: int, min_dx: float):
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
def _agg5_cvar_nb(v0: float, v1: float, v2: float, v3: float, v4: float, alpha: float) -> float:
    mean5 = 0.20 * (v0 + v1 + v2 + v3 + v4)
    if alpha <= 0.0:
        return mean5
    w1 = v0
    w2 = 1e18
    for v in (v1, v2, v3, v4):
        if v < w1:
            w2 = w1
            w1 = v
        elif v < w2:
            w2 = v
    return (1.0 - alpha) * mean5 + alpha * (0.5 * (w1 + w2))


@njit(cache=True, nogil=True)
def _step_reward_nb(game_pts: float, n_vanishes: int, weights: np.ndarray) -> float:
    return weights[11] * game_pts + weights[10] * float(n_vanishes)


@njit(cache=True, nogil=True)
def _eval_ply3_gm_fast_nb(
    b2x: np.ndarray, b2y: np.ndarray, b2r: np.ndarray, b2lv: np.ndarray, b2invm: np.ndarray, b2n: int,
    W: float, H: float, danger_y: float, radii_arr: np.ndarray, spawn_y: float,
    weights: np.ndarray, s3_n_grid: int, s3_steps: int, phys_mode: int,
) -> float:
    fk, damp, mm, alpha = weights[20], weights[21], weights[22], weights[24]
    vals = np.empty(5, dtype=np.float64)
    for f3_lv in range(1, 6):
        f3_xs, n_f3 = generate_gm_xs_nb(b2x, b2r, b2lv, b2n, f3_lv, W, radii_arr, s3_n_grid, 22.0, 6)
        best_f = -1e18
        for k3 in range(n_f3):
            b3x, b3y, b3r, b3lv, _, b3n, g3, v3, _, _ = simulate_gm_nb(
                b2x, b2y, b2r, b2lv, b2invm, b2n, f3_xs[k3], f3_lv, W, H, radii_arr, spawn_y, s3_steps, fk, damp, mm, phys_mode
            )
            sc3 = _step_reward_nb(g3, v3, weights) + evaluate_board_gm_nb(b3x, b3y, b3r, b3lv, b3n, W, H, danger_y, weights)
            if sc3 > best_f:
                best_f = sc3
        vals[f3_lv - 1] = best_f
    return _agg5_cvar_nb(vals[0], vals[1], vals[2], vals[3], vals[4], alpha)


@njit(cache=True, nogil=True)
def choose_best_move_gm_fast_nb(
    bx: np.ndarray, by: np.ndarray, br: np.ndarray, blv: np.ndarray, binvm: np.ndarray, bn: int,
    curr_level: int, next_level: int, W: float, H: float, danger_y: float, radii_arr: np.ndarray,
    spawn_y: float, weights: np.ndarray,
    s1_n_grid: int = 21, s1_steps: int = 30, s2_top_k: int = 10, s2_n_grid: int = 11, s2_steps: int = 24,
    b2_max_branches: int = 1, s3_pool_k: int = 5, s3_n_grid: int = 8, s3_steps: int = 22,
    pert_dx: float = 5.0, phys_mode: int = 0,
):
    """Ultra-fast 2/3-ply GM teacher for rapid Round-1 self-play generation (~18ms/move!)."""
    r_curr = radii_arr[curr_level]
    lo = r_curr + 3.0
    hi = W - r_curr - 3.0
    fk, damp, mm, gamma = weights[20], weights[21], weights[22], weights[23]

    if bn == 0:
        x0 = (lo + 4.0) if curr_level == 5 else ((lo + radii_arr[5] * 2.08) if (curr_level == 4 and next_level == 5) else (lo + 4.0 if curr_level >= 3 else W * 0.72))
        x0 = lo if x0 < lo else (hi if x0 > hi else x0)
        return x0

    cand_xs, n_cands = generate_gm_xs_nb(bx, br, blv, bn, curr_level, W, radii_arr, s1_n_grid, 14.0, 10)
    s1_sc = np.empty(n_cands, dtype=np.float64)
    s1_r1 = np.empty(n_cands, dtype=np.float64)
    s1_ev = np.empty(n_cands, dtype=np.float64)
    s1_bx = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_by = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_br = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_blv = np.empty((n_cands, MAX_ORBS), dtype=np.int32)
    s1_binvm = np.empty((n_cands, MAX_ORBS), dtype=np.float64)
    s1_bn = np.empty(n_cands, dtype=np.int32)

    for i in range(n_cands):
        b1x, b1y, b1r, b1lv, b1invm, b1n, g1, v1, _, _ = simulate_gm_nb(
            bx, by, br, blv, binvm, bn, cand_xs[i], curr_level, W, H, radii_arr, spawn_y, s1_steps, fk, damp, mm, phys_mode
        )
        r1 = _step_reward_nb(g1, v1, weights)
        ev1 = evaluate_board_gm_nb(b1x, b1y, b1r, b1lv, b1n, W, H, danger_y, weights)
        s1_r1[i], s1_ev[i], s1_sc[i], s1_bn[i] = r1, ev1, r1 + ev1, b1n
        for q in range(b1n):
            s1_bx[i, q], s1_by[i, q], s1_br[i, q], s1_blv[i, q], s1_binvm[i, q] = b1x[q], b1y[q], b1r[q], b1lv[q], b1invm[q]

    ord1 = np.argsort(-s1_sc)
    sx1 = np.empty(n_cands, dtype=np.float64)
    for i in range(n_cands):
        sx1[i] = cand_xs[ord1[i]]
    div1, n_top1 = _select_diverse_nb(sx1, n_cands, s2_top_k, 3, 40.0)
    top1_idx = np.empty(n_top1, dtype=np.int32)
    for i in range(n_top1):
        top1_idx[i] = ord1[div1[i]]

    prelim = np.empty(n_top1, dtype=np.float64)
    max_b = b2_max_branches if b2_max_branches >= 1 else 1
    br_cnt = np.zeros(n_top1, dtype=np.int32)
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
        if next_level >= 1 and ev1 > -170000.0:
            nxs, nnx = generate_gm_xs_nb(s1_bx[i1], s1_br[i1], s1_blv[i1], b1n, next_level, W, radii_arr, s2_n_grid, 16.0, 9)
            s2_sc = np.empty(nnx, dtype=np.float64)
            s2_r2 = np.empty(nnx, dtype=np.float64)
            s2_ev2 = np.empty(nnx, dtype=np.float64)
            s2_bx = np.empty((nnx, MAX_ORBS), dtype=np.float64)
            s2_by = np.empty((nnx, MAX_ORBS), dtype=np.float64)
            s2_br = np.empty((nnx, MAX_ORBS), dtype=np.float64)
            s2_blv = np.empty((nnx, MAX_ORBS), dtype=np.int32)
            s2_binvm = np.empty((nnx, MAX_ORBS), dtype=np.float64)
            s2_bn = np.empty(nnx, dtype=np.int32)
            for j in range(nnx):
                b2x, b2y, b2r, b2lv, b2invm, b2n, g2, v2, _, _ = simulate_gm_nb(
                    s1_bx[i1], s1_by[i1], s1_br[i1], s1_blv[i1], s1_binvm[i1], b1n,
                    nxs[j], next_level, W, H, radii_arr, spawn_y, s2_steps, fk, damp, mm, phys_mode
                )
                r2 = _step_reward_nb(g2, v2, weights)
                ev2 = evaluate_board_gm_nb(b2x, b2y, b2r, b2lv, b2n, W, H, danger_y, weights)
                s2_r2[j], s2_ev2[j], s2_sc[j], s2_bn[j] = r2, ev2, r2 + ev2, b2n
                for q in range(b2n):
                    s2_bx[j, q], s2_by[j, q], s2_br[j, q], s2_blv[j, q], s2_binvm[j, q] = b2x[q], b2y[q], b2r[q], b2lv[q], b2invm[q]
            ord2 = np.argsort(-s2_sc)
            prelim[ti] = r1 + 0.08 * ev1 + 0.92 * gamma * s2_sc[ord2[0]]
            bc = 0
            for oi in range(nnx):
                if bc >= max_b:
                    break
                jj = ord2[oi]
                br_r2[ti, bc], br_ev2[ti, bc], br_bn[ti, bc] = s2_r2[jj], s2_ev2[jj], s2_bn[jj]
                for q in range(s2_bn[jj]):
                    br_bx[ti, bc, q], br_by[ti, bc, q], br_br[ti, bc, q], br_blv[ti, bc, q], br_binvm[ti, bc, q] = (
                        s2_bx[jj, q], s2_by[jj, q], s2_br[jj, q], s2_blv[jj, q], s2_binvm[jj, q]
                    )
                bc += 1
            br_cnt[ti] = bc
        else:
            prelim[ti] = s1_sc[i1]

    ord_p = np.argsort(-prelim)
    if s3_pool_k <= 0 or bn < 4 or next_level < 1:
        return cand_xs[top1_idx[ord_p[0]]]

    n_pool = s3_pool_k if s3_pool_k < n_top1 else n_top1
    best_sc = -1e18
    best_x = cand_xs[top1_idx[ord_p[0]]]
    for pi in range(n_pool):
        ti = ord_p[pi]
        i1 = top1_idx[ti]
        r1, ev1 = s1_r1[i1], s1_ev[i1]
        bc = br_cnt[ti]
        if bc == 0:
            val = prelim[ti]
        else:
            val = -1e18
            for b in range(bc):
                r2, ev2 = br_r2[ti, b], br_ev2[ti, b]
                if ev2 <= -170000.0:
                    bv = r1 + gamma * (r2 + ev2)
                else:
                    v3 = _eval_ply3_gm_fast_nb(
                        br_bx[ti, b], br_by[ti, b], br_br[ti, b], br_blv[ti, b], br_binvm[ti, b], br_bn[ti, b],
                        W, H, danger_y, radii_arr, spawn_y, weights, s3_n_grid, s3_steps, phys_mode
                    )
                    bv = r1 + 0.06 * ev1 + 0.94 * gamma * (r2 + 0.12 * ev2 + 0.88 * gamma * v3)
                if bv > val:
                    val = bv
        if val > best_sc:
            best_sc = val
            best_x = cand_xs[i1]
    return best_x
