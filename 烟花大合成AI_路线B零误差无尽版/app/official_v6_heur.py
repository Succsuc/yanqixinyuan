"""
official_v6_heur.py
Pillar 1: Official-4399-v6-Native Monotonic Ping-Pong Cascade Evaluator & Fine Tangent-Shoulder Candidate Generator.

Designed specifically from first-principles physics of YanQiXinYuanRound v6:
  - W = 526 (in view W_V = 941, S = 1.78897), zero ball-ball bounce (e=0),
    strong floor Coulomb friction (-360*dt), strict sleep-locking -> giants glued to floor!
  - Official scores: [0, 1, 3, 6, 10, 15, 24, 40, 70, 120, 200] (Lv10+10 VANISH = +200!)
  - Core Grandmaster Topology for Infinite Ping-Pong Vanishes:
      1. Strict monotonic rank order from active wall:
         [Wall | Lv10 (-158) | Lv9 (+37, SEALED to Lv10!) | Open Well (+133..+263) with Lv8 -> Lv7 -> Lv6!]
      2. ZERO "Berlin Wall" splits: NEVER let Lv10 drift to center splitting two Lv9s OR Lv9 + Lv8!
      3. ZERO floor-buried pebbles under/between giants (permanently entombed in Official v6!).
      4. Dense tangent-shoulder & valley-midpoint candidate X generation to thread zero-bounce rolls!
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

import official_v6_fast as ov6

W_V = ov6.W_VIEW
H_V = ov6.H_VIEW
DY_V = ov6.DANGER_Y_VIEW
AVAIL_H = H_V - DY_V
RADII_V = ov6.RADII_VIEW
WALL_R_V = ov6.WALL_RADII_VIEW
MAX_ORBS = 64

# Official-v6-aligned level potentials (strictly super-additive matching exact official score curve!)
# Official merge scores: 1->1, 2->3, 3->6, 4->10, 5->15, 6->24, 7->40, 8->70, 9->120, 10->200
# Exact cumulative build cost from Lv1..5 drops + space compression bonus:
#   V[1]=0, V[2]=8, V[3]=24, V[4]=62, V[5]=148, V[6]=340, V[7]=765, V[8]=1700, V[9]=3740, V[10]=8160
#   R_vanish = 19200 (> 2 * 8160 = 16320 -> +2880 + 200*gp_scale net vanish incentive!)
DEFAULT_V6_HPARAMS = np.array([
    # 0..9: V_lv[1..10]
    0.0, 8.0, 24.0, 62.0, 148.0, 340.0, 765.0, 1700.0, 3740.0, 8160.0,
    # 10: R_vanish, 11: gp_scale
    19200.0, 1.5,
    # 12: w_height, 13: w_anchor_wall, 14: w_mono_order, 15: w_cascade_seal
    1.0, 1.0, 1.0, 1.0,
    # 16: w_berlin_wall, 17: w_buried, 18: w_dups, 19: w_merge_adj
    1.0, 1.0, 1.0, 1.0,
    # 20: w_count_clutter, 21: w_valley_flat
    1.0, 1.0,
], dtype=np.float64)


@njit(cache=True, nogil=True)
def gen_off_xs_nb(bx, br, blv, bn, drop_level, n_grid=22, min_sep=10.0):
    """
    Official-v6-native candidate X generator:
      - Dense uniform grid + exact wall clamps
      - Exact merge target centers + left/right kissing shoulders (±0.20, ±0.55, ±0.92 of r+rk)
      - Surface valley midpoints between adjacent exposed orbs
      - Twin-Lv10 / Twin-Lv9 outside-shoulder shove aims & wedge-blocker excavation
    """
    r = WALL_R_V[drop_level]
    rc = RADII_V[drop_level]
    lo = r + 0.5
    hi = W_V - r - 0.5
    raw = np.empty(320, dtype=np.float64)
    cnt = 0

    # 1. Uniform grid including exact walls
    if n_grid > 1:
        step = (hi - lo) / float(n_grid - 1)
        for k in range(n_grid):
            raw[cnt] = lo + k * step
            cnt += 1
    else:
        raw[cnt] = 0.5 * (lo + hi)
        cnt += 1

    # 2. Target orbs (same level, ±1 level, and shoulders of large orbs to guide rolling!)
    cnt10 = 0; cnt9 = 0
    min_10x = 1e18; max_10x = -1e18
    min_9x = 1e18; max_9x = -1e18
    for k in range(bn):
        lk = blv[k]; xk = bx[k]; rk = br[k]
        if lk == 10:
            cnt10 += 1
            if xk < min_10x: min_10x = xk
            if xk > max_10x: max_10x = xk
        elif lk == 9:
            cnt9 += 1
            if xk < min_9x: min_9x = xk
            if xk > max_9x: max_9x = xk

        # Direct drop on any orb <= 8
        if lk <= 8 and cnt < 310:
            v = lo if xk < lo else (hi if xk > hi else xk)
            raw[cnt] = v; cnt += 1

        # Fine tangent shoulders for exact same-level or +1 cascade rolling
        if (lk == drop_level or lk == drop_level + 1 or lk == drop_level - 1) and cnt < 304:
            for mul in (0.35, 0.78):
                off = mul * (rc + rk)
                v1 = xk - off
                raw[cnt] = lo if v1 < lo else (hi if v1 > hi else v1); cnt += 1
                v2 = xk + off
                raw[cnt] = lo if v2 < lo else (hi if v2 > hi else v2); cnt += 1
        elif lk >= 7 and cnt < 306:
            # Rolling shoulders off giant orbs (lets ball roll down left vs right side!)
            off = 0.62 * (rc + rk)
            v1 = xk - off
            raw[cnt] = lo if v1 < lo else (hi if v1 > hi else v1); cnt += 1
            v2 = xk + off
            raw[cnt] = lo if v2 < lo else (hi if v2 > hi else v2); cnt += 1

    # 3. Twin-Lv10 / Twin-Lv9 outside-shoulder shove aims & center wedge excavation
    if cnt10 >= 2 and drop_level >= 2 and cnt < 280:
        r10 = RADII_V[10]
        if min_10x - r10 > 28.0:
            for mul in (0.55, 0.78, 0.96):
                vx = min_10x - mul * (r10 + rc)
                raw[cnt] = lo if vx < lo else (hi if vx > hi else vx); cnt += 1
        if W_V - max_10x - r10 > 28.0:
            for mul in (0.55, 0.78, 0.96):
                vx = max_10x + mul * (r10 + rc)
                raw[cnt] = lo if vx < lo else (hi if vx > hi else vx); cnt += 1
        for k in range(bn):
            if blv[k] <= 5 and min_10x < bx[k] < max_10x and cnt < 295:
                oxk = bx[k]; off = 0.40 * (rc + br[k])
                for vx in (oxk, oxk - off, oxk + off):
                    raw[cnt] = lo if vx < lo else (hi if vx > hi else vx); cnt += 1
    elif cnt9 >= 2 and drop_level >= 2 and cnt < 280:
        r9 = RADII_V[9]
        if min_9x - r9 > 28.0:
            for mul in (0.55, 0.78, 0.96):
                vx = min_9x - mul * (r9 + rc)
                raw[cnt] = lo if vx < lo else (hi if vx > hi else vx); cnt += 1
        if W_V - max_9x - r9 > 28.0:
            for mul in (0.55, 0.78, 0.96):
                vx = max_9x + mul * (r9 + rc)
                raw[cnt] = lo if vx < lo else (hi if vx > hi else vx); cnt += 1

    # Insertion sort + dedup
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
def eval_off_v6_gm_nb(ox, oy, or_, olv, n, warn_steps, ended, hp):
    """
    Official-v6-Native Grandmaster Board Evaluator:
    Strictly enforces the Ping-Pong Monotonic Corner Cascade topology that unlocks V=3..V=10+!
    """
    if n <= 0:
        return 1200.0

    # Find top_y, orb counts, and top-2 kings
    top_y = H_V
    counts = np.zeros(11, dtype=np.int32)
    king_idx = 0; king_lv = -1; king_y = -1e18
    val = 0.0

    for k in range(n):
        lk = olv[k]; yk = oy[k]; rk = or_[k]
        counts[lk] += 1
        val += hp[lk - 1]
        ot = yk - rk
        if ot < top_y:
            top_y = ot
        if lk > king_lv or (lk == king_lv and yk > king_y):
            king_lv = lk; king_y = yk; king_idx = k

    if ended != 0 or warn_steps >= 60 or top_y <= DY_V:
        over = DY_V - top_y
        if over < 0.0:
            over = 0.0
        return -25000.0 - 80.0 * over

    w_hght = hp[12]; w_wall = hp[13]; w_mono = hp[14]; w_seal = hp[15]
    w_berl = hp[16]; w_bury = hp[17]; w_dups = hp[18]; w_adj  = hp[19]
    w_clut = hp[20]; w_flat = hp[21]

    # 1. Danger headroom & smooth cubic height pressure
    headroom = top_y - DY_V
    if headroom < 45.0:
        fr = (45.0 - headroom) / 45.0
        val -= w_hght * (3800.0 * fr * fr + 800.0 * fr)
    elif headroom < 180.0:
        fr = (180.0 - headroom) / 135.0
        val -= w_hght * (950.0 * fr * fr * fr + 220.0 * fr * fr)

    pile_frac = (H_V - top_y) / AVAIL_H
    if pile_frac > 0.0:
        val -= w_hght * 260.0 * (pile_frac ** 2.3)

    # 2. Active Anchor Wall: determined by king (Lv >= 5) or weighted big mass
    kx = ox[king_idx]; ky = oy[king_idx]; kr = or_[king_idx]
    if king_lv >= 6:
        anchor_left = (kx <= 0.5 * W_V)
    else:
        wm_x = 0.0; wm_s = 0.0
        for k in range(n):
            w = float(1 << (olv[k] - 1))
            wm_x += ox[k] * w; wm_s += w
        anchor_left = (wm_x / max(1.0, wm_s)) <= 0.5 * W_V
    anchor_x = 0.0 if anchor_left else W_V

    # Signed canonical coordinate u in [0, W_V]: 0 = anchor wall, W_V = open wall!
    u = np.empty(n, dtype=np.float64)
    for k in range(n):
        u[k] = ox[k] if anchor_left else (W_V - ox[k])

    # 3. LAW 1A: Anchor the King (Lv >= 6) TIGHT to anchor_wall AND on the floor!
    #    Eliminates the #1 Berlin Wall root cause (king sitting at center x=0)!
    if king_lv >= 6:
        # Distance from anchor wall surface (u[king] - wall_r)
        wgap = u[king_idx] - WALL_R_V[king_lv]
        if wgap < 0.0:
            wgap = 0.0
        # Floor gap from floor
        fgap = (H_V - WALL_R_V[king_lv]) - ky
        if fgap < 0.0:
            fgap = 0.0
        if king_lv == 10:
            # Allow slight 0..30px wiggle, BRUTAL penalty for drifting to center (>100px)!
            val -= w_wall * (2.8 * wgap + 0.012 * wgap * wgap + 2.2 * fgap)
        elif king_lv == 9:
            val -= w_wall * (2.2 * wgap + 0.008 * wgap * wgap + 1.8 * fgap)
        elif king_lv == 8:
            val -= w_wall * (1.5 * wgap + 0.005 * wgap * wgap + 1.2 * fgap)
        elif king_lv == 7:
            val -= w_wall * (0.9 * wgap + 0.003 * wgap * wgap + 0.8 * fgap)
        else:
            val -= w_wall * (0.45 * wgap + 0.4 * fgap)

        # Chasm penalty: any smaller orb trapped BEHIND the king (between king and anchor wall!)
        if wgap > 6.0:
            chasm_pen = 0.0
            for k in range(n):
                if k == king_idx:
                    continue
                lk = olv[k]
                if lk <= king_lv - 2 and u[k] < u[king_idx] - 0.10 * kr and oy[k] >= ky - 0.25 * kr:
                    on_fl = (oy[k] + WALL_R_V[lk]) >= H_V - 24.0
                    bp = 180.0 if on_fl else 85.0
                    if king_lv >= 9:
                        bp *= 1.6
                    chasm_pen += bp * float(min(5, king_lv - lk))
            val -= w_wall * (chasm_pen if chasm_pen < 1800.0 else 1800.0)

    # 4. LAW 1B: STRICT MONOTONIC SNAKE ORDER & SEALED CASCADE (10 - 9 - 8 - 7 - 6)!
    #    For every adjacent pair of levels (L, L-1) with L >= 6:
    #      - Best L-1 orb should be SEALED next to L (gap ≈ 0) AND on the OPEN side (u[L-1] > u[L])!
    #      - NO smaller/other orb wedged between L and L-1!
    for lv_hi in range(10, 5, -1):
        if counts[lv_hi] == 0:
            continue
        # Weight rises exponentially with level
        if lv_hi == 10:   w_pair = 1.00
        elif lv_hi == 9:  w_pair = 0.62
        elif lv_hi == 8:  w_pair = 0.36
        elif lv_hi == 7:  w_pair = 0.18
        else:             w_pair = 0.08

        # Find lowest/most-anchored orb of lv_hi
        i_hi = -1; best_u_hi = 1e18
        for k in range(n):
            if olv[k] == lv_hi and u[k] < best_u_hi:
                best_u_hi = u[k]; i_hi = k

        # Check relationship with EVERY orb of lv_lo = lv_hi - 1
        lv_lo = lv_hi - 1
        if counts[lv_lo] > 0:
            best_gap = 1e18; best_lo = -1
            for k in range(n):
                if olv[k] != lv_lo:
                    continue
                d = math.hypot(ox[k] - ox[i_hi], oy[k] - oy[i_hi])
                g = d - (or_[k] + or_[i_hi])
                if g < 0.0: g = 0.0
                if g < best_gap:
                    best_gap = g; best_lo = k
            # Reward SEALED contact (gap < 45px) and penalize opposite-wall chasm (gap > 60px)!
            if best_gap < 45.0:
                val += w_seal * w_pair * 360.0 * (1.0 - best_gap / 45.0)
            else:
                val -= w_seal * w_pair * (1.8 * (best_gap - 45.0) + 0.004 * (best_gap - 45.0) ** 2)

            # Check monotonicity: L-1 should sit on the OPEN side of L (u[lo] > u[hi] - 0.15*r_hi)
            if u[best_lo] < u[i_hi] - 0.15 * or_[i_hi]:
                # Inverted order! (e.g. Lv9 trapped behind Lv10 against wall!)
                val -= w_mono * w_pair * 420.0

            # Check wedges between i_hi and best_lo (especially floor pebbles or giant blockers!)
            if best_gap > 15.0:
                ax = ox[i_hi]; ay = oy[i_hi]; ar = or_[i_hi]
                bx = ox[best_lo]; by = oy[best_lo]; br = or_[best_lo]
                vx = bx - ax; vy = by - ay; lsq = vx * vx + vy * vy
                if lsq > 1.0:
                    w_pen = 0.0
                    for k in range(n):
                        if k == i_hi or k == best_lo:
                            continue
                        t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                        if 0.06 <= t <= 0.94:
                            px = ax + t * vx; py = ay + t * vy
                            lim = 0.80 * or_[k] + 0.55 * br
                            if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                                lk = olv[k]
                                w_pen += (260.0 if lk >= lv_lo else (140.0 if lk >= 5 else 85.0))
                    val -= w_seal * w_pair * (w_pen if w_pen < 750.0 else 750.0)

        # 5. LAW 1C: PRE-BERLIN-WALL GUARD!!
        #    When you have lv_hi (e.g. Lv10) and lv_lo (e.g. Lv9), EVERY lv_hi-2 (Lv8) and second lv_lo (Lv9)
        #    MUST be on the SAME SIDE of lv_hi as the primary lv_lo (NEVER on the opposite side of lv_hi!!)!
        if lv_hi >= 8 and counts[lv_hi - 1] >= 1:
            # Find primary lv_lo side relative to i_hi
            i_lo1 = -1; best_g1 = 1e18
            for k in range(n):
                if olv[k] == lv_hi - 1:
                    g = math.hypot(ox[k] - ox[i_hi], oy[k] - oy[i_hi]) - (or_[k] + or_[i_hi])
                    if g < best_g1:
                        best_g1 = g; i_lo1 = k
            side_lo1 = u[i_lo1] - u[i_hi]  # positive if on open side
            if abs(side_lo1) > 25.0:
                for k in range(n):
                    if k == i_hi or k == i_lo1:
                        continue
                    lk = olv[k]
                    if lk == lv_hi - 1 or lk == lv_hi - 2:
                        side_k = u[k] - u[i_hi]
                        # Opposite side of lv_hi from primary lv_lo!! (Berlin Wall!)
                        if side_k * side_lo1 < 0.0 and abs(side_k) > 35.0:
                            bw_pen = 950.0 if lk == lv_hi - 1 else 360.0
                            val -= w_berl * w_pair * bw_pen

    # 6. Twin-Orb Cohesion & Duplicate Overcrowding (Lv6..Lv10)
    for lv_d in range(6, 11):
        cd = counts[lv_d]
        if cd < 2:
            continue
        if cd >= 3 and lv_d >= 7:
            val -= w_dups * (1800.0 if lv_d == 9 else (950.0 if lv_d == 8 else 420.0)) * float(cd - 2)

        # Find all pairs of lv_d (especially check closest pair AND any barrier between them!)
        idxs = np.empty(8, dtype=np.int32)
        nd = 0
        for k in range(n):
            if olv[k] == lv_d and nd < 8:
                idxs[nd] = k; nd += 1

        # Closest pair gap + ALL-PAIRS larger-orb barrier!
        min_gap = 1e18; ba = idxs[0]; bb = idxs[1]
        big_barriers = 0
        for ti in range(nd):
            ia = idxs[ti]; ax = ox[ia]; ay = oy[ia]; ar = or_[ia]
            for tj in range(ti + 1, nd):
                ib = idxs[tj]; bx = ox[ib]; by = oy[ib]; br = or_[ib]
                d = math.hypot(bx - ax, by - ay)
                g = d - (ar + br)
                if g < 0.0: g = 0.0
                if g < min_gap:
                    min_gap = g; ba = ia; bb = ib
                vx = bx - ax; vy = by - ay; lsq = vx * vx + vy * vy
                if lsq > 1.0:
                    for k in range(n):
                        if k == ia or k == ib:
                            continue
                        lk = olv[k]
                        # For Twin-Lv10, Lv8/Lv9 is a giant blocker; for Lv9, Lv10 is a Berlin Wall!
                        is_big_blk = (lk >= 8) if lv_d == 10 else (lk > lv_d)
                        if not is_big_blk:
                            continue
                        t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                        if 0.05 <= t <= 0.95:
                            px = ax + t * vx; py = ay + t * vy
                            lim = 0.85 * or_[k] + 0.62 * ar
                            if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                                big_barriers += 1
                                break

        if lv_d == 10:   gw, bw_m, sb_m = 6.5, 2200.0, 420.0
        elif lv_d == 9:  gw, bw_m, sb_m = 3.2, 1650.0, 260.0
        elif lv_d == 8:  gw, bw_m, sb_m = 1.8, 950.0, 140.0
        elif lv_d == 7:  gw, bw_m, sb_m = 0.9, 450.0, 70.0
        else:            gw, bw_m, sb_m = 0.4, 200.0, 35.0

        val -= w_dups * gw * min_gap
        if big_barriers > 0:
            cap_bb = 2 if big_barriers > 2 else big_barriers
            val -= w_berl * bw_m * float(cap_bb)

        # Count small blockers between closest twin pair (ba, bb)
        ax = ox[ba]; ay = oy[ba]; ar = or_[ba]
        bx = ox[bb]; by = oy[bb]; br = or_[bb]
        vx = bx - ax; vy = by - ay; lsq = vx * vx + vy * vy
        n_sblk = 0
        if lsq > 1.0 and min_gap > 10.0:
            for k in range(n):
                if k == ba or k == bb:
                    continue
                t = ((ox[k] - ax) * vx + (oy[k] - ay) * vy) / lsq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx; py = ay + t * vy
                    lim = 0.78 * ar + or_[k]
                    if (ox[k] - px) ** 2 + (oy[k] - py) ** 2 < lim * lim:
                        n_sblk += 1
            if n_sblk > 0:
                val -= w_dups * sb_m * float(min(4, n_sblk))
        if lv_d == 10 and min_gap < 110.0 and n_sblk == 0 and big_barriers == 0:
            val += 1800.0 * (1.0 - min_gap / 110.0)

    # 7. LAW 2: BRUTAL BURIED PEBBLE & FLOOR-UNDER-GIANT PENALTY (Official v6 killer!)
    #    Every orb trapped BELOW a larger orb (lv_big > lk) cannot escape in Official v6!
    buried_pen = 0.0
    for k in range(n):
        lk = olv[k]; xk = ox[k]; yk = oy[k]; rk = or_[k]
        # General monotonic positional preference: bigger orbs lower & closer to anchor wall
        fl_c = (yk + rk) / H_V
        if fl_c > 1.0: fl_c = 1.0
        anc_c = 1.0 - u[k] / W_V
        if lk >= 5:
            w_l = 1.85 ** float(min(9, lk))
            val += w_mono * w_l * (0.42 * fl_c + 0.28 * anc_c)
        elif lk <= 3 and king_lv >= 5:
            # Keep small pebbles toward OPEN wall and OFF the floor!
            val += w_mono * 6.0 * (u[k] / W_V)
            if (yk + WALL_R_V[lk]) >= H_V - 20.0:
                # Pebble on floor! Way worse near anchor wall or middle!
                if u[k] < 0.65 * W_V:
                    buried_pen += 145.0 if lk <= 2 else 95.0
                else:
                    buried_pen += 45.0 if lk <= 2 else 28.0

        # Check direct burial under larger orbs
        over_cnt = 0
        max_over_lv = 0
        for p in range(n):
            if p == k:
                continue
            lp = olv[p]
            if lp <= lk:
                continue
            if oy[p] < yk - 0.10 * rk:
                dx = abs(ox[p] - xk)
                if dx < 0.90 * (or_[p] + rk):
                    over_cnt += 1
                    if lp > max_over_lv:
                        max_over_lv = lp
        if over_cnt > 0:
            gap_l = max_over_lv - lk
            # Deeply buried small orb under Lv8/9/10 is catastrophic in Official v6!
            depth_mult = 1.0 + 0.8 * ((yk - DY_V) / AVAIL_H)
            p_b = (28.0 + 22.0 * float(gap_l)) * depth_mult * float(min(3, over_cnt))
            if lk <= 3 and max_over_lv >= 7:
                p_b *= 1.8
            elif lk >= 6 and max_over_lv >= 9:
                p_b *= 1.5
            buried_pen += p_b

    val -= w_bury * (buried_pen if buried_pen < 4800.0 else 4800.0)

    # 8. Merge Readiness & Adjacent Chain Bonus (Lv1..Lv9) + Orb Count Clutter Control
    adj_bonus = 0.0
    for i in range(n):
        li = olv[i]; xi = ox[i]; yi = oy[i]; ri = or_[i]
        for j in range(i + 1, n):
            lj = olv[j]
            diff = li - lj
            if diff < -1 or diff > 1:
                continue
            d = math.hypot(ox[j] - xi, oy[j] - yi)
            gap = d - (ri + or_[j])
            if gap < 65.0:
                closeness = 1.0 - (gap if gap > 0.0 else 0.0) / 65.0
                if diff == 0:
                    adj_bonus += (18.0 * (1.42 ** float(min(9, li)))) * closeness
                else:
                    lm = li if li > lj else lj
                    adj_bonus += (8.5 * (1.36 ** float(min(9, lm)))) * closeness
    val += w_adj * (adj_bonus if adj_bonus < 1600.0 else 1600.0)

    # Orb count clutter penalty (fewer orbs = cleaner, more compressible board!)
    if n > 10:
        ex_n = float(n - 10)
        val -= w_clut * (22.0 * ex_n + 2.8 * ex_n * ex_n)

    # Smoothness of 6-column skyline (avoid extreme single-column towers!)
    col6 = np.full(6, H_V, dtype=np.float64)
    col_w = W_V / 6.0
    for k in range(n):
        ci = int(ox[k] / col_w)
        if ci < 0: ci = 0
        elif ci > 5: ci = 5
        ot = oy[k] - or_[k]
        if ot < col6[ci]:
            col6[ci] = ot
    c_min = col6[0]; c_max = col6[0]
    for ci in range(1, 6):
        if col6[ci] < c_min: c_min = col6[ci]
        if col6[ci] > c_max: c_max = col6[ci]
    if c_max - c_min > 320.0:
        val -= w_flat * 0.45 * (c_max - c_min - 320.0)

    return val


@njit(cache=True, nogil=True)
def _ply3_v6_heur_nb(b2x, b2y, b2r, b2lv, b2invm, b2n, hp, gamma_ply, cvar_a, s3_grid):
    R_van = hp[10]; gp_sc = hp[11]
    vals = np.empty(5, dtype=np.float64)
    for fi in range(5):
        f3_lv = fi + 1
        f3_xs, n_f3 = gen_off_xs_nb(b2x, b2r, b2lv, b2n, f3_lv, s3_grid, 22.0)
        best_f3 = -1e18
        for k3 in range(n_f3):
            ox3, oy3, or3, olv3, _, n3, gp3, nv3, _, _, ws3, en3 = ov6.sim_drop_v6_ydown_nb(
                b2x, b2y, b2r, b2lv, b2invm, b2n, f3_xs[k3], f3_lv,
                280, 10, 5.0, 20)
            ev3 = eval_off_v6_gm_nb(ox3, oy3, or3, olv3, n3, ws3, en3, hp)
            v3 = gp3 * gp_sc + float(nv3) * R_van + gamma_ply * ev3
            if v3 > best_f3:
                best_f3 = v3
        vals[fi] = best_f3
    mean_v = 0.2 * (vals[0] + vals[1] + vals[2] + vals[3] + vals[4])
    m1 = 1e18; m2 = 1e18
    for fi in range(5):
        v = vals[fi]
        if v < m1: m2 = m1; m1 = v
        elif v < m2: m2 = v
    return (1.0 - cvar_a) * mean_v + cvar_a * (0.5 * (m1 + m2))


@njit(cache=True, nogil=True)
def choose_best_move_v6_heur_nb(
    bx, by, br, blv, binvm, bn, curr_level, next_level, hp,
    ply_mode=2, gamma_ply=0.98, cvar_a=0.20,
    s1_grid=22, s1_beam=8, s2_grid=14, top_p3=3, s3_grid=7,
):
    if bn == 0:
        # Opening anchor: tight left wall!
        return WALL_R_V[curr_level] + 1.0, 0.0

    R_van = hp[10]; gp_sc = hp[11]
    cand_xs, n_cands = gen_off_xs_nb(bx, br, blv, bn, curr_level, s1_grid, 11.0)
    if n_cands <= 0:
        return W_V * 0.5, -1e9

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
            400, 12, 4.0, 26)
        ev1 = eval_off_v6_gm_nb(ox1, oy1, or1, olv1, n1, ws1, en1, hp)
        if ev1 < -20000.0:
            s1_dead[i1] = 1
            ev1 -= 20000.0
        s1_sc[i1] = gp1 * gp_sc + float(nv1) * R_van + gamma_ply * ev1
        s1_gp[i1] = gp1; s1_nv[i1] = nv1; s1_bn[i1] = n1
        for q in range(n1):
            s1_bx[i1, q] = ox1[q]; s1_by[i1, q] = oy1[q]
            s1_br[i1, q] = or1[q]; s1_blv[i1, q] = olv1[q]; s1_binvm[i1, q] = oim1[q]

    ord1 = np.argsort(-s1_sc)
    k1_lim = s1_beam if s1_beam < n_cands else n_cands

    s2_best = np.full(k1_lim, -1e18, dtype=np.float64)
    b2_bx = np.empty((k1_lim, MAX_ORBS), dtype=np.float64)
    b2_by = np.empty((k1_lim, MAX_ORBS), dtype=np.float64)
    b2_br = np.empty((k1_lim, MAX_ORBS), dtype=np.float64)
    b2_blv = np.empty((k1_lim, MAX_ORBS), dtype=np.int32)
    b2_binvm = np.empty((k1_lim, MAX_ORBS), dtype=np.float64)
    b2_bn = np.zeros(k1_lim, dtype=np.int32)
    b2_gp = np.zeros(k1_lim, dtype=np.float64)
    b2_nv = np.zeros(k1_lim, dtype=np.int32)
    b2_dead = np.zeros(k1_lim, dtype=np.int8)

    for r1 in range(k1_lim):
        i1 = ord1[r1]
        if s1_dead[i1] != 0:
            s2_best[r1] = s1_sc[i1]
            b2_dead[r1] = 1
            continue
        b1n = s1_bn[i1]
        nxs, nnx = gen_off_xs_nb(s1_bx[i1], s1_br[i1], s1_blv[i1], b1n, next_level, s2_grid, 14.0)
        best2 = -1e18
        for j2 in range(nnx):
            ox2, oy2, or2, olv2, oim2, n2, gp2, nv2, _, _, ws2, en2 = ov6.sim_drop_v6_ydown_nb(
                s1_bx[i1], s1_by[i1], s1_br[i1], s1_blv[i1], s1_binvm[i1], b1n,
                nxs[j2], next_level,
                340, 10, 5.0, 22)
            ev2 = eval_off_v6_gm_nb(ox2, oy2, or2, olv2, n2, ws2, en2, hp)
            is_d2 = ev2 < -20000.0
            if is_d2:
                ev2 -= 8000.0
            v2 = s1_gp[i1] * gp_sc + float(s1_nv[i1]) * R_van + gamma_ply * (gp2 * gp_sc + float(nv2) * R_van + gamma_ply * ev2)
            if v2 > best2:
                best2 = v2
                b2_gp[r1] = gp2; b2_nv[r1] = nv2; b2_bn[r1] = n2
                b2_dead[r1] = 1 if is_d2 else 0
                for q in range(n2):
                    b2_bx[r1, q] = ox2[q]; b2_by[r1, q] = oy2[q]
                    b2_br[r1, q] = or2[q]; b2_blv[r1, q] = olv2[q]; b2_binvm[r1, q] = oim2[q]
        s2_best[r1] = best2

    if ply_mode >= 3 and top_p3 > 0:
        ord2 = np.argsort(-s2_best)
        np3 = top_p3 if top_p3 < k1_lim else k1_lim
        best_r1 = ord2[0]; best_val = -1e18
        for rr in range(np3):
            r1 = ord2[rr]; i1 = ord1[r1]
            if s1_dead[i1] != 0 or b2_dead[r1] != 0:
                val3 = s2_best[r1]
            else:
                e3 = _ply3_v6_heur_nb(
                    b2_bx[r1], b2_by[r1], b2_br[r1], b2_blv[r1], b2_binvm[r1], b2_bn[r1],
                    hp, gamma_ply, cvar_a, s3_grid)
                val3 = s1_gp[i1] * gp_sc + float(s1_nv[i1]) * R_van + gamma_ply * (b2_gp[r1] * gp_sc + float(b2_nv[r1]) * R_van + gamma_ply * e3)
            if val3 > best_val:
                best_val = val3; best_r1 = r1
        return cand_xs[ord1[best_r1]], best_val

    best_r1 = 0; best_val = s2_best[0]
    for r1 in range(1, k1_lim):
        if s2_best[r1] > best_val:
            best_val = s2_best[r1]; best_r1 = r1
    return cand_xs[ord1[best_r1]], best_val


if __name__ == "__main__":
    import argparse, concurrent.futures, os, sys, time
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import official_sim_nb as off

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="V6_HEUR")
    ap.add_argument("--suite", default="fast", choices=["fast", "mid", "val", "full"])
    ap.add_argument("--ply", type=int, default=2)
    ap.add_argument("--max-moves", type=int, default=1500)
    ap.add_argument("--s1-grid", type=int, default=22)
    ap.add_argument("--s1-beam", type=int, default=8)
    ap.add_argument("--s2-grid", type=int, default=14)
    ap.add_argument("--top-p3", type=int, default=3)
    ap.add_argument("--s3-grid", type=int, default=7)
    ap.add_argument("--rescue", action="store_true", help="Enable official 2.0s countdown rescue drops (like live bot.py)")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    args = ap.parse_args()

    SEEDS_12 = [42, 77, 101, 202, 303, 555, 1, 2, 3, 4, 5, 6]
    SEEDS_24 = [42, 77, 101, 202, 303, 555] + list(range(1, 19))
    SEEDS_VAL_24 = list(range(1001, 1025))
    seeds = SEEDS_12 if args.suite == "fast" else (SEEDS_24 if args.suite == "mid" else (SEEDS_VAL_24 if args.suite == "val" else SEEDS_24 + SEEDS_VAL_24))

    def _run_one(seed):
        sim = off.OfficialSimV6(seed)
        hp = DEFAULT_V6_HPARAMS.copy()
        bx = np.zeros(64); by = np.zeros(64); br = np.zeros(64); blv = np.zeros(64, dtype=np.int32); binvm = np.zeros(64)
        t0 = time.perf_counter(); moves = 0; peak = 0; ai_ms = 0.0
        while sim.ended == 0 and moves < args.max_moves:
            bn = sim.n
            for i in range(bn):
                li = int(sim.lv[i]); rv = RADII_V[li]
                if li > peak: peak = li
                bx[i] = (sim.x[i] + 263.0) * ov6.S_OFF; by[i] = H_V - (sim.y[i] + 315.0) * ov6.S_OFF
                br[i] = rv; blv[i] = li; binvm[i] = 1.0 / (rv * rv)
            ta = time.perf_counter()
            xv, _ = choose_best_move_v6_heur_nb(
                bx, by, br, blv, binvm, bn, int(sim.cur), int(sim.nxt), hp,
                args.ply, 0.98, 0.20, args.s1_grid, args.s1_beam, args.s2_grid, args.top_p3, args.s3_grid)
            ai_ms += (time.perf_counter() - ta) * 1000.0
            req_x = xv / ov6.S_OFF - 263.0
            if args.rescue:
                # Official 2.0s rescue: drop, then step until sleeping OR (warn_steps >= 60 and cooldown == 0)
                ok, sim.cur, sim.nxt, sim.rng, sim.n, sim.serial, sim.cooldown, sim.sleeping = off.drop_ball_v6_nb(
                    req_x, sim.cur, sim.nxt, sim.rng,
                    sim.n, sim.serial, sim.cooldown, sim.warn_steps, sim.sleeping, sim.ended,
                    sim.bid, sim.lv, sim.rad, sim.crad, sim.x, sim.y, sim.vx, sim.vy,
                    sim.ox, sim.oy, sim.sx, sim.sy, sim.rx, sim.ry, sim.lim,
                    sim.ent, sim.tch, sim.md, sim.slp, sim.st, sim.sup_cnt)
                t_s = 0
                while sim.ended == 0 and t_s < 720:
                    if sim.sleeping != 0 and sim.cooldown == 0:
                        break
                    if sim.warn_steps >= 55 and sim.cooldown == 0:
                        break
                    (sim.n, sim.serial, sim.score, sim.merges, sim.vanishes,
                     sim.tick, sim.cooldown, sim.warn_steps, sim.sleeping, sim.ended) = off.step_tick_v6_nb(
                        sim.n, sim.serial, sim.score, sim.merges, sim.vanishes,
                        sim.tick, sim.cooldown, sim.warn_steps, sim.sleeping, sim.ended,
                        sim.bid, sim.lv, sim.rad, sim.crad, sim.x, sim.y, sim.vx, sim.vy,
                        sim.ox, sim.oy, sim.sx, sim.sy, sim.rx, sim.ry, sim.lim,
                        sim.ent, sim.tch, sim.md, sim.slp, sim.st, sim.sup_cnt,
                        sim.sup_id, sim.sup_x, sim.sup_y)
                    t_s += 1
            else:
                ok, _ = sim.drop_and_settle(req_x, 720)
                if not ok:
                    dropped = False
                    for sx in np.linspace(-220.0, 220.0, 19):
                        ok2, _ = sim.drop_and_settle(float(sx), 720)
                        if ok2: dropped = True; break
                    if not dropped:
                        for _ in range(250):
                            if sim.ended: break
                            (sim.n, sim.serial, sim.score, sim.merges, sim.vanishes,
                             sim.tick, sim.cooldown, sim.warn_steps, sim.sleeping, sim.ended) = off.step_tick_v6_nb(
                                sim.n, sim.serial, sim.score, sim.merges, sim.vanishes,
                                sim.tick, sim.cooldown, sim.warn_steps, sim.sleeping, sim.ended,
                                sim.bid, sim.lv, sim.rad, sim.crad, sim.x, sim.y, sim.vx, sim.vy,
                                sim.ox, sim.oy, sim.sx, sim.sy, sim.rx, sim.ry, sim.lim,
                                sim.ent, sim.tch, sim.md, sim.slp, sim.st, sim.sup_cnt,
                                sim.sup_id, sim.sup_x, sim.sup_y)
            moves += 1
            for i in range(sim.n):
                if int(sim.lv[i]) > peak: peak = int(sim.lv[i])
        return {"seed": seed, "score": int(sim.score), "vanishes": int(sim.vanishes), "peak": peak,
                "moves": moves, "alive": int(sim.ended == 0), "ms_m": ai_ms / max(1, moves)}

    # Warmup JIT
    print(f"[{args.tag}] Warming up Official-v6-Native Heuristic JIT...", flush=True)
    # Use top-level helper via process pool? Run 2-move warmup directly:
    sim_w = off.OfficialSimV6(1)
    bx_w = np.zeros(64); by_w = np.zeros(64); br_w = np.zeros(64); blv_w = np.zeros(64, dtype=np.int32); binvm_w = np.zeros(64)
    choose_best_move_v6_heur_nb(bx_w, by_w, br_w, blv_w, binvm_w, 0, 1, 2, DEFAULT_V6_HPARAMS, args.ply, 0.98, 0.20, args.s1_grid, args.s1_beam, args.s2_grid, args.top_p3, args.s3_grid)
    sim_w.drop_and_settle(0.0, 200)
    bx_w[0] = (sim_w.x[0]+263)*ov6.S_OFF; by_w[0] = H_V-(sim_w.y[0]+315)*ov6.S_OFF; br_w[0] = RADII_V[int(sim_w.lv[0])]; blv_w[0] = int(sim_w.lv[0]); binvm_w[0] = 1.0/(br_w[0]**2)
    choose_best_move_v6_heur_nb(bx_w, by_w, br_w, blv_w, binvm_w, 1, 2, 3, DEFAULT_V6_HPARAMS, args.ply, 0.98, 0.20, args.s1_grid, args.s1_beam, args.s2_grid, args.top_p3, args.s3_grid)

    # Note: Windows ProcessPoolExecutor requires top-level function -> run via ThreadPoolExecutor (Numba nogil=True!)
    print(f"[{args.tag}] Launching {len(seeds)} Official-v6 games (ply={args.ply}, rescue={args.rescue}) on {min(args.workers, len(seeds))} nogil threads...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
        futs = {ex.submit(_run_one, s): s for s in seeds}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            cur_avg = np.mean([x["score"] for x in results])
            st = "ALIVE" if r["alive"] else "DEAD "
            print(f"  [{len(results):2d}/{len(seeds)}] seed={r['seed']:4d} | {st} | score={r['score']:6d} | "
                  f"V={r['vanishes']:2d} | pk=L{r['peak']:2d} | m={r['moves']:4d} | {r['ms_m']:5.1f}ms/m | run_avg={cur_avg:7.1f}", flush=True)

    dt = time.perf_counter() - t0
    sc = np.array([r["score"] for r in results], dtype=np.float64)
    va = np.array([r["vanishes"] for r in results], dtype=np.int32)
    print(f"\n=== [{args.tag}] SUMMARY ({len(results)}G, {dt:.1f}s wall, {np.mean([r['ms_m'] for r in results]):.1f}ms/m) ===", flush=True)
    print(f"  Avg={np.mean(sc):,.1f} | Med={np.median(sc):,.1f} | Min={np.min(sc):,.0f} | Max={np.max(sc):,.0f}", flush=True)
    print(f"  V>=1:{np.sum(va>=1)}/{len(results)} ({100*np.mean(va>=1):.0f}%) | V>=2:{np.sum(va>=2)}/{len(results)} | "
          f"V>=3:{np.sum(va>=3)}/{len(results)} | V>=4:{np.sum(va>=4)}/{len(results)} | AvgV={np.mean(va):.2f}", flush=True)
    print(f"  >=5000:{np.sum(sc>=5000)}/{len(results)} | >=10000:{np.sum(sc>=10000)}/{len(results)} | ALIVE:{sum(r['alive'] for r in results)}/{len(results)}", flush=True)
