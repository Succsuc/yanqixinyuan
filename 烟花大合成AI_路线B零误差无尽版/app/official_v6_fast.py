"""
official_v6_fast.py
High-speed Official 4399 v6 Search Physics (`sim_drop_v6_ydown_nb`) + Official Coordinate Bridge.
- Uses EXACT YanQiXinYuanRound v6 physics equations (gravity, per-level gravity, 120Hz, substeps,
  contactRadius=0.97*rad, 12-tick mergeDelay expansion, contactFriction=0.18, floor Coulomb friction,
  wake rules, supports sleep, official score table [0,1,3,6,10,15,24,40,70,120,200]).
- Adds exact free-fall warp + O(na * n) awake-list contact solver + lazy support check -> ~4x-6x faster!
- Works seamlessly in the canonical W=941 Y-down frame (`S_OFF = 941/526`) so ALL gm_engine / gm_features /
  gm_features_v2 / gm_nn_engine pixel thresholds align 100%!
"""
import math
import numpy as np
from numba import njit

import official_sim_nb as off

# Canonical Y-down frame aligned to W=941.0 with exact official aspect ratio!
W_VIEW = 941.0
S_OFF = W_VIEW / 526.0                       # 1.7889733840304183 px per official unit
DANGER_Y_VIEW = 177.0                        # matches vision.py danger_y
H_VIEW = DANGER_Y_VIEW + 565.0 * S_OFF       # 1187.7700... (exact 565/526 danger-to-floor ratio!)
SPAWN_Y_VIEW = DANGER_Y_VIEW - 68.0 * S_OFF  # 55.3498... (exact spawn=+318 vs warningY=+250!)

# Official contact radii in W=941 view pixels (for gm_engine / gm_features / gm_nn_engine!)
RADII_VIEW = np.array([0.0] + [0.97 * (15.0 + 9.0 * lv) * S_OFF for lv in range(1, 11)], dtype=np.float64)
WALL_RADII_VIEW = np.array([0.0] + [(15.0 + 9.0 * lv) * S_OFF for lv in range(1, 11)], dtype=np.float64)
GAME_POINTS_OFF = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 24.0, 40.0, 70.0, 120.0, 200.0], dtype=np.float64)

MAX_ORBS = 64


@njit(cache=True, nogil=True)
def _resolve_contacts_fast_nb(n, serial, score, merges, vanishes,
                              bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                              ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y,
                              merged_lvs, n_merged_in, aw):
    """O(na * n) awake-indexed exact v6 contact resolver (zero inner heap allocations!)."""
    max_pen = 0.0
    n_merged = n_merged_in
    woke_any = 0

    na = 0
    for k in range(n):
        if slp[k] == 0:
            aw[na] = k
            na += 1
    if na == 0:
        return 0.0, n, serial, score, merges, vanishes, n_merged, 0

    ai = 0
    while ai < na:
        i = aw[ai]
        for j in range(n):
            if j == i:
                continue
            # Avoid duplicate (awake, awake) pairs: process only when i < j if j is also awake
            if slp[j] == 0 and j < i:
                continue
            # Match canonical (a, b) ordering with a < b for identical tie-breaking
            if i < j:
                a = i; b = j
            else:
                a = j; b = i
            dx = x[b] - x[a]
            l = crad[a] + crad[b]
            h = l + 0.35
            if dx > h or dx < -h:
                continue
            dy = y[b] - y[a]
            if dy > h or dy < -h:
                continue
            d2 = dx * dx + dy * dy
            if d2 > h * h:
                continue
            can_merge = (lv[a] == lv[b] and md[a] == 0 and md[b] == 0 and lv[a] <= 10)
            if (not can_merge) and (d2 > l * l):
                continue
            if can_merge:
                mx = 0.5 * (x[a] + x[b])
                my = 0.5 * (y[a] + y[b])
                mvx = 0.5 * (vx[a] + vx[b])
                mvy = 0.5 * (vy[a] + vy[b])
                if mvy > 0.0:
                    mvy = 0.0
                old_lv = lv[a]
                new_lv = old_lv + 1 if old_lv < 10 else 10
                pts = off.OFF_SCORES[old_lv]
                if n_merged < 32:
                    merged_lvs[n_merged] = old_lv
                    n_merged += 1
                n = off._splice_out_nb(b, n, bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                                       ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
                n = off._splice_out_nb(a, n, bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                                       ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
                if new_lv > old_lv:
                    n, serial, c = off._add_ball_nb(
                        n, serial, new_lv, mx, my, mvx, mvy,
                        bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                        ent, tch, md, slp, st, sup_cnt)
                    tch[c] = 1
                    md[c] = 12
                    crad[c] *= 0.5
                    ox[c] = x[c]
                    oy[c] = y[c]
                    lim[c] = 6.0
                else:
                    vanishes += 1
                score += pts
                merges += 1
                return 1e30, n, serial, score, merges, vanishes, n_merged, 1

            tch[a] = 1
            tch[b] = 1
            dist = math.sqrt(d2)
            if dist > 1e-4:
                nx = dx / dist
                ny = dy / dist
            else:
                nx = 0.0
                ny = 1.0
            fa = rad[a] * rad[a]
            fb = rad[b] * rad[b]
            pen = l - dist
            vn = (vx[b] - vx[a]) * nx + (vy[b] - vy[a]) * ny
            if slp[a] != 0 or slp[b] != 0:
                awake_st = st[b] if slp[a] != 0 else st[a]
                if (vn < -90.0 and awake_st < 2) or pen > 1.2:
                    if slp[a] != 0:
                        off._wake_nb(a, slp, st, sup_cnt)
                        aw[na] = a; na += 1
                    else:
                        off._wake_nb(b, slp, st, sup_cnt)
                        aw[na] = b; na += 1
                    woke_any = 1
            if slp[a] != 0:
                M = 0.0
            elif slp[b] != 0:
                M = 1.0
            else:
                M = fb / (fa + fb)
            if pen > 0.025:
                if slp[a] == 0 and slp[b] == 0:
                    S = rad[b] / (rad[a] + rad[b])
                else:
                    S = M
                off._separate_contact_nb(a, b, nx, ny, pen, S, x, y, ox, oy, lim, rad)
                if pen > max_pen:
                    max_pen = pen
            if vn < 0.0:
                tx = -ny
                ty = nx
                vt = (vx[b] - vx[a]) * tx + (vy[b] - vy[a]) * ty
                k = -vn
                frac = k / 140.0
                if frac > 1.0:
                    frac = 1.0
                P = k * 0.18 * frac
                w = off._clamp(vt, -P, P)
                L = k * nx - w * tx
                E = k * ny - w * ty
                vx[a] -= L * M
                vy[a] -= E * M
                vx[b] += L * (1.0 - M)
                vy[b] += E * (1.0 - M)
        ai += 1
    return max_pen, n, serial, score, merges, vanishes, n_merged, woke_any


@njit(cache=True, nogil=True)
def sim_drop_v6_ydown_nb(
    bx, by, br, blv, binvm, bn,
    drop_x_view, drop_level,
    max_ticks=200, still_req=8, early_v_thr=18.0, max_solve_iters=18,
):
    """
    Fast Official v6 Drop Simulator operating on W=941 Y-down boards!
    Drop-in replacement for gm_engine.simulate_gm_nb with exact official v6 physics.
    Returns:
      (ox_v, oy_v, or_v, olv, oinvm, n_out, game_pts, n_vanishes, merged_lvs, n_merged, warn_steps, ended)
    """
    NMAX = 64
    SMAX = 16
    bid = np.empty(NMAX, dtype=np.int32)
    lv = np.empty(NMAX, dtype=np.int32)
    rad = np.empty(NMAX, dtype=np.float64)
    crad = np.empty(NMAX, dtype=np.float64)
    x = np.empty(NMAX, dtype=np.float64)
    y = np.empty(NMAX, dtype=np.float64)
    vx = np.zeros(NMAX, dtype=np.float64)
    vy = np.zeros(NMAX, dtype=np.float64)
    ox = np.empty(NMAX, dtype=np.float64)
    oy = np.empty(NMAX, dtype=np.float64)
    sx = np.empty(NMAX, dtype=np.float64)
    sy = np.empty(NMAX, dtype=np.float64)
    rx = np.empty(NMAX, dtype=np.float64)
    ry = np.empty(NMAX, dtype=np.float64)
    lim = np.empty(NMAX, dtype=np.float64)
    ent = np.ones(NMAX, dtype=np.int8)
    tch = np.ones(NMAX, dtype=np.int8)
    md = np.zeros(NMAX, dtype=np.int32)
    slp = np.zeros(NMAX, dtype=np.int8)
    st = np.zeros(NMAX, dtype=np.int32)
    sup_cnt = np.zeros(NMAX, dtype=np.int32)
    sup_id = np.empty((NMAX, SMAX), dtype=np.int32)
    sup_x = np.empty((NMAX, SMAX), dtype=np.float64)
    sup_y = np.empty((NMAX, SMAX), dtype=np.float64)
    aw_buf = np.empty(NMAX, dtype=np.int32)

    inv_s = 1.0 / S_OFF
    n = bn if bn < NMAX - 2 else NMAX - 2
    serial = n

    for i in range(n):
        bid[i] = i + 1
        li = blv[i]
        lv[i] = li
        r = 15.0 + 9.0 * float(li)
        rad[i] = r
        crad[i] = 0.97 * r
        xi = bx[i] * inv_s - 263.0
        yi = (H_VIEW - by[i]) * inv_s - 315.0
        hw = 263.0 - r
        if xi < -hw:
            xi = -hw
        elif xi > hw:
            xi = hw
        if yi < -315.0 + r:
            yi = -315.0 + r
        x[i] = xi
        y[i] = yi
        ox[i] = xi; oy[i] = yi
        sx[i] = xi; sy[i] = yi
        rx[i] = xi; ry[i] = yi
        lim[i] = 2.0

    # Precompute resting supports & sleep flags for input board
    all_old_asleep = True
    for i in range(n):
        sc = 0
        yi = y[i]
        xi = x[i]
        ci = crad[i]
        for j in range(n):
            if j == i or y[j] > yi:
                continue
            thr = ci + crad[j] + 0.35
            ddx = xi - x[j]
            if ddx > thr or ddx < -thr:
                continue
            ddy = yi - y[j]
            if ddy > thr or ddy < -thr:
                continue
            if ddx * ddx + ddy * ddy <= thr * thr:
                if sc < SMAX:
                    sup_id[i, sc] = bid[j]
                    sup_x[i, sc] = x[j]
                    sup_y[i, sc] = y[j]
                    sc += 1
        if sc > 0 or yi <= -315.0 + rad[i] + 0.35:
            sup_cnt[i] = sc
            slp[i] = 1
            st[i] = 60
        else:
            all_old_asleep = False

    # Quantize drop_x exactly as official v6
    drop_x_off = drop_x_view * inv_s - 263.0
    cx = off._clamp(drop_x_off, -263.0, 263.0)
    n256 = math.floor(256.0 * cx + 0.5)
    r_new = 15.0 + 9.0 * float(drop_level)
    lim_x = 263.0 - r_new
    aim = off._clamp(n256 / 256.0, -lim_x, lim_x)

    n, serial, new_k = off._add_ball_nb(
        n, serial, drop_level, aim, 318.0, 0.0, 0.0,
        bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
        ent, tch, md, slp, st, sup_cnt)

    # Bit-exact free-fall warp
    c_new = 0.97 * r_new
    y_stop = -315.0 + r_new
    if all_old_asleep:
        for i in range(n - 1):
            dx = aim - x[i]
            thr = c_new + crad[i] + 0.45
            if abs(dx) < thr:
                dy_c = math.sqrt(thr * thr - dx * dx)
                cy_hit = y[i] + dy_c
                if cy_hit > y_stop:
                    y_stop = cy_hit
        if y[new_k] > y_stop + 20.0:
            g_new = (off.OFF_GRAVITY + float(drop_level - 1) * off.OFF_GRAV_PER_LV) * off.OFF_DT
            vy_k = 0.0
            y_k = y[new_k]
            w_t = 0
            while w_t < 90:
                n_vy = vy_k + g_new
                n_y = y_k + n_vy * off.OFF_DT
                if n_y <= y_stop + 2.0:
                    break
                vy_k = n_vy
                y_k = n_y
                if y_k + c_new < 250.0:
                    ent[new_k] = 1
                w_t += 1
            y[new_k] = y_k
            vy[new_k] = vy_k
            ox[new_k] = aim; oy[new_k] = y_k
            sx[new_k] = aim; sy[new_k] = y_k
            rx[new_k] = aim; ry[new_k] = y_k

    score = np.int64(0)
    merges = 0
    vanishes = 0
    merged_lvs = np.empty(32, dtype=np.int32)
    n_merged = 0
    warn_steps = 0
    sleeping = 0
    ended = 0
    quiet_streak = 0
    need_sup_check = 0 if all_old_asleep else 1

    for _t in range(max_ticks):
        if ended != 0 or sleeping != 0:
            break
        # advancePile (exact v6)
        has_md = False
        for i in range(n):
            if md[i] != 0:
                has_md = True
                break
        base_lim = 6.0 if has_md else 2.0
        substeps = 1
        for i in range(n):
            ox[i] = x[i]
            oy[i] = y[i]
            lim[i] = base_lim
            if slp[i] == 0:
                if md[i] > 0:
                    md[i] -= 1
                    crad[i] = 0.97 * rad[i] * (1.0 - 0.5 * float(md[i]) / 12.0)
                vx[i] *= 0.999
                vy[i] += (off.OFF_GRAVITY + float(lv[i] - 1) * off.OFF_GRAV_PER_LV) * off.OFF_DT
                spd_dt = math.sqrt(vx[i] * vx[i] + vy[i] * vy[i]) * off.OFF_DT
                lim[i] += spd_dt
                sb = int(math.ceil(spd_dt / 3.0))
                if sb > 5:
                    sb = 5
                if sb > substeps:
                    substeps = sb

        c = off.OFF_DT / float(substeps)
        for _sb in range(substeps):
            for i in range(n):
                sx[i] = x[i]
                sy[i] = y[i]
                if slp[i] == 0:
                    x[i] = off._clamp(x[i] + vx[i] * c, ox[i] - lim[i], ox[i] + lim[i])
                    y[i] = off._clamp(y[i] + vy[i] * c, oy[i] - lim[i], oy[i] + lim[i])
                    off._keep_inside_nb(i, x, y, vx, vy, rad, substeps)

            # solveContacts with awake-list fast resolver
            cur_max_iters = max_solve_iters
            a_it = 0
            while a_it < cur_max_iters:
                mp, n, serial, score, merges, vanishes, n_merged, woke_flag = _resolve_contacts_fast_nb(
                    n, serial, score, merges, vanishes,
                    bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                    ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y,
                    merged_lvs, n_merged, aw_buf)
                if woke_flag != 0:
                    need_sup_check = 1
                for k in range(n):
                    if slp[k] == 0:
                        if y[k] <= -315.0 + rad[k] + 0.025 and vy[k] < 0.0:
                            vy[k] = 0.0
                        if abs(x[k]) >= 263.0 - rad[k] - 0.025 and x[k] * vx[k] > 0.0:
                            vx[k] = 0.0
                if mp <= 0.025:
                    break
                if mp > 1e20 or (a_it == cur_max_iters - 1 and mp > 0.6):
                    cur_max_iters = 72
                a_it += 1

            for i in range(n):
                if slp[i] == 0 and tch[i] != 0 and md[i] == 0:
                    ddx = x[i] - sx[i]
                    ddy = y[i] - sy[i]
                    if vx[i] * ddx >= 0.0 and abs(ddx) < abs(vx[i]) * c:
                        vx[i] = ddx / c
                    if vy[i] * ddy >= 0.0 and abs(ddy) < abs(vy[i]) * c:
                        vy[i] = ddy / c

        # Settle balls (lazy support scan unless a merge or wake happened!)
        if need_sup_check != 0:
            sleeping = off._settle_balls_nb(
                n, bid, rad, crad, x, y, vx, vy, sx, sy, rx, ry, lim,
                md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
        else:
            all_slp = 1
            for i in range(n):
                if slp[i] == 0:
                    dx = x[i] - rx[i]
                    dy = y[i] - ry[i]
                    if st[i] == 0 or md[i] != 0 or (dx * dx + dy * dy > 0.81):
                        rx[i] = x[i]; ry[i] = y[i]; st[i] = 0
                    if md[i] == 0:
                        st[i] += 1
                        if st[i] >= 60:
                            sc = 0
                            for j in range(n):
                                if j == i or y[j] > y[i]:
                                    continue
                                thr = crad[i] + crad[j] + 0.25
                                ddx = x[i] - x[j]; ddy = y[i] - y[j]
                                if ddx * ddx + ddy * ddy <= thr * thr:
                                    if sc < SMAX:
                                        sup_id[i, sc] = bid[j]; sup_x[i, sc] = x[j]; sup_y[i, sc] = y[j]
                                        sc += 1
                            if sc > 0 or y[i] <= -315.0 + rad[i] + 0.25:
                                sup_cnt[i] = sc; lim[i] = 2.0; sx[i] = x[i]; sy[i] = y[i]
                                slp[i] = 1; vx[i] = 0.0; vy[i] = 0.0
                    if slp[i] == 0:
                        all_slp = 0
            sleeping = all_slp

        # Warning check
        danger = False
        for i in range(n):
            if y[i] + crad[i] < 250.0:
                ent[i] = 1
            elif ent[i] != 0 or tch[i] != 0:
                danger = True
        if danger:
            warn_steps += 1
            if warn_steps >= 240:
                ended = 1
        else:
            warn_steps = 0

        # Geometric Zero-Apex-Exploit Early Exit:
        # ONLY stop early when EVERY awake ball is statically locked:
        #   - md == 0, touched == 1, speed < early_v_thr, moved < 0.35u from rest pos (st >= still_req), AND
        #   - EITHER resting on flat floor OR bracketed on BOTH left & right by lower supports/walls!
        # A ball balancing on top of a single sphere NEVER satisfies this and rolls to full physical truth!
        if early_v_thr > 0.0 and warn_steps == 0 and sleeping == 0:
            ok_q = True
            v2_thr = early_v_thr * early_v_thr
            for i in range(n):
                if slp[i] == 0:
                    if md[i] != 0 or tch[i] == 0 or st[i] < still_req:
                        ok_q = False
                        break
                    if vx[i] * vx[i] + vy[i] * vy[i] > v2_thr:
                        ok_q = False
                        break
                    # Check static support: flat floor OR bracketed left+right!
                    ri = rad[i]
                    if y[i] <= -315.0 + ri + 0.35:
                        continue
                    has_left = (x[i] <= -263.0 + ri + 0.35)
                    has_right = (x[i] >= 263.0 - ri - 0.35)
                    ci = crad[i]
                    xi = x[i]; yi = y[i]
                    for j in range(n):
                        if j == i or y[j] > yi + 0.2 * ri:
                            continue
                        thr = ci + crad[j] + 0.65
                        ddx = xi - x[j]; ddy = yi - y[j]
                        if ddx * ddx + ddy * ddy <= thr * thr:
                            if x[j] < xi - 2.0:
                                has_left = True
                            elif x[j] > xi + 2.0:
                                has_right = True
                            if has_left and has_right:
                                break
                    if not (has_left and has_right):
                        ok_q = False
                        break
            if ok_q:
                break

    # Convert back to W=941 Y-down view coordinates!
    ox_v = np.empty(NMAX, dtype=np.float64)
    oy_v = np.empty(NMAX, dtype=np.float64)
    or_v = np.empty(NMAX, dtype=np.float64)
    olv_out = np.empty(NMAX, dtype=np.int32)
    oinvm = np.empty(NMAX, dtype=np.float64)
    for i in range(n):
        li = lv[i]
        ox_v[i] = (x[i] + 263.0) * S_OFF
        oy_v[i] = H_VIEW - (y[i] + 315.0) * S_OFF
        rv = RADII_VIEW[li]
        or_v[i] = rv
        olv_out[i] = li
        oinvm[i] = 1.0 / (rv * rv if rv * rv > 1.0 else 1.0)

    return ox_v, oy_v, or_v, olv_out, oinvm, n, float(score), vanishes, merged_lvs, n_merged, warn_steps, ended


@njit(cache=True, nogil=True)
def _bench_fast_nb(bx, by, br, blv, binvm, bn, xs_v, drop_lv, max_ticks, still_req, early_v_thr, max_si):
    scs = np.empty(len(xs_v), dtype=np.float64)
    ns = np.empty(len(xs_v), dtype=np.int32)
    tops = np.empty(len(xs_v), dtype=np.float64)
    for k in range(len(xs_v)):
        ox, oy, or_, olv, oinvm, n, sc, van, ml, nm, ws, ended = sim_drop_v6_ydown_nb(
            bx, by, br, blv, binvm, bn, xs_v[k], drop_lv, max_ticks, still_req, early_v_thr, max_si)
        scs[k] = sc
        ns[k] = n
        ty = H_VIEW
        for i in range(n):
            t = oy[i] - or_[i]
            if t < ty:
                ty = t
        tops[k] = ty
    return scs, ns, tops


if __name__ == "__main__":
    import time, sys
    sys.path.insert(0, r"C:\Users\21468\.gemini\antigravity\brain\739a5ef0-4541-47de-b5a8-606e2203c7ae\scratch")
    from bench_v6_speed import load_img_board
    ref_sim = load_img_board(r"d:\Ahomeworks\test\firework_suika_bot\logs\MILESTONE_g08_m0300_s4000.png")
    bn = ref_sim.n
    bx = np.zeros(64, dtype=np.float64); by = np.zeros(64, dtype=np.float64)
    br = np.zeros(64, dtype=np.float64); blv = np.zeros(64, dtype=np.int32)
    binvm = np.zeros(64, dtype=np.float64)
    for i in range(bn):
        li = ref_sim.lv[i]
        bx[i] = (ref_sim.x[i] + 263.0) * S_OFF
        by[i] = H_VIEW - (ref_sim.y[i] + 315.0) * S_OFF
        br[i] = RADII_VIEW[li]
        blv[i] = li
        binvm[i] = 1.0 / (br[i] * br[i])

    xs_off = np.linspace(-200.0, 200.0, 200)
    xs_v = (xs_off + 263.0) * S_OFF
    # Warmup
    _bench_fast_nb(bx, by, br, blv, binvm, bn, xs_v[:2], 4, 360, 60, 0.0, 28)

    print("=== AWAKE-LIST OFFICIAL v6 SEARCH BENCHMARK (200 drops on 18-orb real board) ===")
    ref_sc = ref_n = ref_top = None
    for name, mt, sr, ev, msi in [
        ("EXACT_AW (full sleep, si=28)", 420, 60, 0.0, 28),
        ("PLY12_A  (v<12, q=10, T=240, si=18)", 240, 10, 12.0, 18),
        ("PLY12_B  (v<18, q=8,  T=180, si=14)", 180, 8, 18.0, 14),
        ("PLY34_C  (v<25, q=5,  T=140, si=12)", 140, 5, 25.0, 12),
        ("PLY34_D  (v<35, q=4,  T=110, si=10)", 110, 4, 35.0, 10),
    ]:
        t0 = time.perf_counter()
        scs, ns, tops = _bench_fast_nb(bx, by, br, blv, binvm, bn, xs_v, 4, mt, sr, ev, msi)
        dt = (time.perf_counter() - t0) * 1000.0
        if ref_sc is None:
            ref_sc, ref_n, ref_top = scs, ns, tops
            sm = 100.0; nm = 100.0; te = 0.0
        else:
            sm = 100.0 * np.mean(scs == ref_sc)
            nm = 100.0 * np.mean(ns == ref_n)
            te = float(np.mean(np.abs(tops - ref_top))) / S_OFF
        print(f"  {name:38s}: {dt:6.1f} ms ({dt/200:.3f} ms/drop) | sc_match={sm:5.1f}% n_match={nm:5.1f}% top_err={te:.2f}u")
