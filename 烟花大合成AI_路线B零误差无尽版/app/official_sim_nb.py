"""
official_sim_nb.py
100% Bit-Exact Numba port of official 4399 造梦无双 · 焰启新元 (YanQiXinYuanRound v6).
Extracted directly from official Cocos bundle YanQiXinYuanRound / YanQiXinYuanReplay / consts.
"""
import math
import numpy as np
from numba import njit

# ---- Official Constants (v6, yanqiSettle + yanqiLevel + YanQiXinYuanReplay.BOARD) ----
OFF_W = 526.0
OFF_HALF_W = 263.0
OFF_BOTTOM = -315.0
OFF_WARNING_Y = 250.0
OFF_SPAWN_Y = 318.0
OFF_CEIL_Y = 326.0          # spawn + 8
OFF_DT = 1.0 / 120.0        # 120 Hz fixed physics tick
OFF_DROP_CD = 51            # Math.ceil(0.42 / (1/120))
OFF_WARNING_LIMIT = 240     # Math.ceil(2.0 / (1/120))
OFF_GRAVITY = -1550.0
OFF_GRAV_PER_LV = -75.0
OFF_FRICTION = 0.18
OFF_MERGE_DELAY = 12
OFF_RAD_BASE = 15.0
OFF_RAD_STEP = 9.0
OFF_MAX_LEVEL = 10
OFF_N_MAX = 64
OFF_SUP_MAX = 16

OFF_SCORES = np.array([0, 1, 3, 6, 10, 15, 24, 40, 70, 120, 200], dtype=np.int64)
OFF_RADII = np.array([0.0] + [15.0 + 9.0 * lv for lv in range(1, 11)], dtype=np.float64)
OFF_CRADII = OFF_RADII * 0.97


@njit(cache=True, nogil=True)
def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@njit(cache=True, nogil=True)
def _lcg_next(state_u64):
    """Exact JS (Math.imul(s, 1664525) + 1013904223) >>> 0 -> (new_state, level 1..5)."""
    ns = (state_u64 * np.uint64(1664525) + np.uint64(1013904223)) & np.uint64(0xFFFFFFFF)
    lv = int(math.floor((float(ns) / 4294967296.0) * 5.0)) + 1
    if lv < 1:
        lv = 1
    elif lv > 5:
        lv = 5
    return ns, lv


@njit(cache=True, nogil=True)
def _keep_inside_nb(k, x, y, vx, vy, rad, substeps):
    hw = OFF_HALF_W - rad[k]
    xk = x[k]
    if xk < -hw or xk > hw:
        xk = _clamp(xk, -hw, hw)
        x[k] = xk
        if xk * vx[k] > 0.0:
            if abs(vx[k]) > 180.0:
                vx[k] = -0.16 * vx[k]
            else:
                vx[k] = 0.0
    yk = y[k]
    rk = rad[k]
    if yk - rk < OFF_BOTTOM:
        y[k] = OFF_BOTTOM + rk
        vyk = vy[k]
        if vyk < -180.0:
            vy[k] = -0.065 * vyk
        else:
            vy[k] = vyk if vyk > 0.0 else 0.0
        l = 0.987 if substeps == 1 else (1.0 - 0.013 / float(substeps))
        vxk = vx[k]
        fric = 360.0 * OFF_DT / float(substeps)
        if vxk > 0.0:
            nv = vxk * l - fric
            vx[k] = nv if nv > 0.0 else 0.0
        elif vxk < 0.0:
            nv = (-vxk) * l - fric
            vx[k] = -nv if nv > 0.0 else 0.0
    elif yk > OFF_CEIL_Y:
        y[k] = OFF_CEIL_Y
        if vy[k] > 0.0:
            vy[k] = 0.0


@njit(cache=True, nogil=True)
def _separate_contact_nb(i, j, nx, ny, pen, S, x, y, ox, oy, lim, rad):
    hi = OFF_HALF_W - rad[i]
    hj = OFF_HALF_W - rad[j]
    mi = OFF_BOTTOM + rad[i]
    mj = OFF_BOTTOM + rad[j]
    f = 1.0 - S
    for _ in range(4):
        if pen <= 0.025:
            break
        xi = x[i]; yi = y[i]; xj = x[j]; yj = y[j]
        wi_x = S if (xi > -hi if nx >= 0.0 else xi < hi) else 0.0
        wi_y = S if (yi > mi if ny >= 0.0 else yi < OFF_CEIL_Y) else 0.0
        wj_x = f if (xj < hj if nx >= 0.0 else xj > -hj) else 0.0
        wj_y = f if (yj < OFF_CEIL_Y if ny >= 0.0 else yj > mj) else 0.0
        denom = (wi_x + wj_x) * nx * nx + (wi_y + wj_y) * ny * ny
        if denom <= 1e-6:
            break
        b = pen - 0.0125  # version >= 6 divides by 1
        nxi = _clamp(_clamp(xi - nx * b * wi_x, -hi, hi), ox[i] - lim[i], ox[i] + lim[i])
        nyi = _clamp(_clamp(yi - ny * b * wi_y, mi, OFF_CEIL_Y), oy[i] - lim[i], oy[i] + lim[i])
        nxj = _clamp(_clamp(xj + nx * b * wj_x, -hj, hj), ox[j] - lim[j], ox[j] + lim[j])
        nyj = _clamp(_clamp(yj + ny * b * wj_y, mj, OFF_CEIL_Y), oy[j] - lim[j], oy[j] + lim[j])
        w = nx * (nxj - xj - nxi + xi) + ny * (nyj - yj - nyi + yi)
        if w <= 1e-6:
            break
        pen -= w
        x[i] = nxi; y[i] = nyi; x[j] = nxj; y[j] = nyj


@njit(cache=True, nogil=True)
def _wake_nb(k, slp, st, sup_cnt):
    slp[k] = 0
    st[k] = 0
    sup_cnt[k] = 0


@njit(cache=True, nogil=True)
def _splice_out_nb(idx, n, bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                   ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y):
    for k in range(idx, n - 1):
        nk = k + 1
        bid[k] = bid[nk]
        lv[k] = lv[nk]
        rad[k] = rad[nk]
        crad[k] = crad[nk]
        x[k] = x[nk]
        y[k] = y[nk]
        vx[k] = vx[nk]
        vy[k] = vy[nk]
        ox[k] = ox[nk]
        oy[k] = oy[nk]
        sx[k] = sx[nk]
        sy[k] = sy[nk]
        rx[k] = rx[nk]
        ry[k] = ry[nk]
        lim[k] = lim[nk]
        ent[k] = ent[nk]
        tch[k] = tch[nk]
        md[k] = md[nk]
        slp[k] = slp[nk]
        st[k] = st[nk]
        sc = sup_cnt[nk]
        sup_cnt[k] = sc
        for s in range(sc):
            sup_id[k, s] = sup_id[nk, s]
            sup_x[k, s] = sup_x[nk, s]
            sup_y[k, s] = sup_y[nk, s]
    return n - 1


@njit(cache=True, nogil=True)
def _add_ball_nb(n, serial, level, bx, by, bvx, bvy,
                 bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                 ent, tch, md, slp, st, sup_cnt):
    serial += 1
    k = n
    r = OFF_RAD_BASE + float(level) * OFF_RAD_STEP
    bid[k] = serial
    lv[k] = level
    rad[k] = r
    crad[k] = 0.97 * r
    x[k] = bx
    y[k] = by
    vx[k] = bvx
    vy[k] = bvy
    ent[k] = 0
    tch[k] = 0
    md[k] = 0
    _keep_inside_nb(k, x, y, vx, vy, rad, 1)
    slp[k] = 0
    st[k] = 0
    sx[k] = x[k]
    sy[k] = y[k]
    ox[k] = x[k]
    oy[k] = y[k]
    rx[k] = x[k]
    ry[k] = y[k]
    lim[k] = 2.0
    sup_cnt[k] = 0
    return n + 1, serial, k


@njit(cache=True, nogil=True)
def _resolve_contacts_nb(n, serial, score, merges, vanishes,
                         bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                         ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y):
    max_pen = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if slp[i] != 0 and slp[j] != 0:
                continue
            dx = x[j] - x[i]
            dy = y[j] - y[i]
            l = crad[i] + crad[j]
            d2 = dx * dx + dy * dy
            h = l + 0.35
            if d2 > h * h:
                continue
            can_merge = (lv[i] == lv[j] and md[i] == 0 and md[j] == 0 and lv[i] <= OFF_MAX_LEVEL)
            if (not can_merge) and (d2 > l * l):
                continue
            if can_merge:
                mx = 0.5 * (x[i] + x[j])
                my = 0.5 * (y[i] + y[j])
                mvx = 0.5 * (vx[i] + vx[j])
                mvy = 0.5 * (vy[i] + vy[j])
                if mvy > 0.0:
                    mvy = 0.0
                old_lv = lv[i]
                new_lv = old_lv + 1 if old_lv < OFF_MAX_LEVEL else OFF_MAX_LEVEL
                pts = OFF_SCORES[old_lv]
                # Splice j first (j > i), then i
                n = _splice_out_nb(j, n, bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                                   ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
                n = _splice_out_nb(i, n, bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                                   ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
                if new_lv > old_lv:
                    n, serial, c = _add_ball_nb(
                        n, serial, new_lv, mx, my, mvx, mvy,
                        bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                        ent, tch, md, slp, st, sup_cnt)
                    tch[c] = 1
                    md[c] = OFF_MERGE_DELAY
                    crad[c] *= 0.5
                    ox[c] = x[c]
                    oy[c] = y[c]
                    lim[c] = 6.0
                else:
                    vanishes += 1
                score += pts
                merges += 1
                return 1e30, n, serial, score, merges, vanishes

            tch[i] = 1
            tch[j] = 1
            dist = math.sqrt(d2)
            if dist > 1e-4:
                nx = dx / dist
                ny = dy / dist
            else:
                nx = 0.0
                ny = 1.0
            fi = rad[i] * rad[i]
            fj = rad[j] * rad[j]
            pen = l - dist
            vn = (vx[j] - vx[i]) * nx + (vy[j] - vy[i]) * ny
            if slp[i] != 0 or slp[j] != 0:
                awake_st = st[j] if slp[i] != 0 else st[i]
                if (vn < -90.0 and awake_st < 2) or pen > 1.2:
                    if slp[i] != 0:
                        _wake_nb(i, slp, st, sup_cnt)
                    else:
                        _wake_nb(j, slp, st, sup_cnt)
            if slp[i] != 0:
                M = 0.0
            elif slp[j] != 0:
                M = 1.0
            else:
                M = fj / (fi + fj)
            if pen > 0.025:
                if slp[i] == 0 and slp[j] == 0:
                    S = rad[j] / (rad[i] + rad[j])
                else:
                    S = M
                _separate_contact_nb(i, j, nx, ny, pen, S, x, y, ox, oy, lim, rad)
                if pen > max_pen:
                    max_pen = pen
            if vn < 0.0:
                tx = -ny
                ty = nx
                vt = (vx[j] - vx[i]) * tx + (vy[j] - vy[i]) * ty
                k = -vn
                frac = k / 140.0
                if frac > 1.0:
                    frac = 1.0
                P = k * OFF_FRICTION * frac
                w = _clamp(vt, -P, P)
                L = k * nx - w * tx
                E = k * ny - w * ty
                vx[i] -= L * M
                vy[i] -= E * M
                vx[j] += L * (1.0 - M)
                vy[j] += E * (1.0 - M)
    return max_pen, n, serial, score, merges, vanishes


@njit(cache=True, nogil=True)
def _solve_contacts_nb(n, serial, score, merges, vanishes,
                       bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                       ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y):
    max_iters = 28
    a = 0
    while a < max_iters:
        mp, n, serial, score, merges, vanishes = _resolve_contacts_nb(
            n, serial, score, merges, vanishes,
            bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
            ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
        for k in range(n):
            if y[k] <= OFF_BOTTOM + rad[k] + 0.025 and vy[k] < 0.0:
                vy[k] = 0.0
            if abs(x[k]) >= OFF_HALF_W - rad[k] - 0.025 and x[k] * vx[k] > 0.0:
                vx[k] = 0.0
        if mp <= 0.025:
            break
        if mp > 1e20 or (a == 27 and mp > 0.6):
            max_iters = 96
        a += 1
    return n, serial, score, merges, vanishes


@njit(cache=True, nogil=True)
def _settle_balls_nb(n, bid, rad, crad, x, y, vx, vy, sx, sy, rx, ry, lim,
                     md, slp, st, sup_cnt, sup_id, sup_x, sup_y):
    all_asleep = True
    for i in range(n):
        if slp[i] != 0:
            sc = sup_cnt[i]
            wake_me = False
            for s in range(sc):
                sid = sup_id[i, s]
                found = -1
                for j in range(n):
                    if bid[j] == sid:
                        found = j
                        break
                if found < 0 or abs(x[found] - sup_x[i, s]) > 1.2 or abs(y[found] - sup_y[i, s]) > 1.2:
                    wake_me = True
                    break
            if wake_me:
                _wake_nb(i, slp, st, sup_cnt)
        if slp[i] == 0:
            dx = x[i] - rx[i]
            dy = y[i] - ry[i]
            if st[i] == 0 or md[i] != 0 or (dx * dx + dy * dy > 0.81):
                rx[i] = x[i]
                ry[i] = y[i]
                st[i] = 0
            if md[i] == 0:
                st[i] += 1
                if st[i] >= 60:
                    sc = 0
                    for j in range(n):
                        if j == i or y[j] > y[i]:
                            continue
                        thr = crad[i] + crad[j] + 0.25
                        ddx = x[i] - x[j]
                        ddy = y[i] - y[j]
                        if ddx * ddx + ddy * ddy <= thr * thr:
                            if sc < OFF_SUP_MAX:
                                sup_id[i, sc] = bid[j]
                                sup_x[i, sc] = x[j]
                                sup_y[i, sc] = y[j]
                                sc += 1
                    if sc > 0 or y[i] <= OFF_BOTTOM + rad[i] + 0.25:
                        sup_cnt[i] = sc
                        lim[i] = 2.0
                        sx[i] = x[i]
                        sy[i] = y[i]
                        slp[i] = 1
                        vx[i] = 0.0
                        vy[i] = 0.0
            if slp[i] == 0:
                all_asleep = False
    return 1 if all_asleep else 0


@njit(cache=True, nogil=True)
def step_tick_v6_nb(n, serial, score, merges, vanishes, tick, cooldown, warn_steps, sleeping, ended,
                    bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                    ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y):
    tick += 1
    if cooldown > 0:
        cooldown -= 1
    if sleeping == 0:
        # advancePile (version 6)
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
                    crad[i] = 0.97 * rad[i] * (1.0 - 0.5 * float(md[i]) / float(OFF_MERGE_DELAY))
                vx[i] *= 0.999
                vy[i] += (OFF_GRAVITY + float(lv[i] - 1) * OFF_GRAV_PER_LV) * OFF_DT
                spd_dt = math.sqrt(vx[i] * vx[i] + vy[i] * vy[i]) * OFF_DT
                lim[i] += spd_dt
                sb = int(math.ceil(spd_dt / 3.0))
                if sb > 5:
                    sb = 5
                if sb > substeps:
                    substeps = sb

        c = OFF_DT / float(substeps)
        for _ in range(substeps):
            for i in range(n):
                sx[i] = x[i]
                sy[i] = y[i]
                if slp[i] == 0:
                    x[i] = _clamp(x[i] + vx[i] * c, ox[i] - lim[i], ox[i] + lim[i])
                    y[i] = _clamp(y[i] + vy[i] * c, oy[i] - lim[i], oy[i] + lim[i])
                    _keep_inside_nb(i, x, y, vx, vy, rad, substeps)
            n, serial, score, merges, vanishes = _solve_contacts_nb(
                n, serial, score, merges, vanishes,
                bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
            for i in range(n):
                if slp[i] == 0 and tch[i] != 0 and md[i] == 0:
                    ddx = x[i] - sx[i]
                    ddy = y[i] - sy[i]
                    if vx[i] * ddx >= 0.0 and abs(ddx) < abs(vx[i]) * c:
                        vx[i] = ddx / c
                    if vy[i] * ddy >= 0.0 and abs(ddy) < abs(vy[i]) * c:
                        vy[i] = ddy / c

        sleeping = _settle_balls_nb(
            n, bid, rad, crad, x, y, vx, vy, sx, sy, rx, ry, lim,
            md, slp, st, sup_cnt, sup_id, sup_x, sup_y)

    # Warning check
    danger = False
    for i in range(n):
        if y[i] + crad[i] < OFF_WARNING_Y:
            ent[i] = 1
        elif ent[i] != 0 or tch[i] != 0:
            danger = True
    if danger:
        warn_steps += 1
    else:
        warn_steps = 0
    if warn_steps >= OFF_WARNING_LIMIT:
        ended = 1

    return n, serial, score, merges, vanishes, tick, cooldown, warn_steps, sleeping, ended


@njit(cache=True, nogil=True)
def drop_ball_v6_nb(req_x, cur_lv, nxt_lv, rng_state,
                    n, serial, cooldown, warn_steps, sleeping, ended,
                    bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                    ent, tch, md, slp, st, sup_cnt):
    if ended != 0 or cooldown > 0 or n >= OFF_N_MAX:
        return 0, cur_lv, nxt_lv, rng_state, n, serial, cooldown, sleeping
    cx = _clamp(req_x, -OFF_HALF_W, OFF_HALF_W)
    n256 = math.floor(256.0 * cx + 0.5)
    lim_x = OFF_HALF_W - (OFF_RAD_BASE + float(cur_lv) * OFF_RAD_STEP)
    aim = _clamp(n256 / 256.0, -lim_x, lim_x)
    if warn_steps > 0:
        sr = 0.97 * (OFF_RAD_BASE + float(cur_lv) * OFF_RAD_STEP)
        for i in range(n):
            dx = x[i] - aim
            dy = y[i] - OFF_SPAWN_Y
            m = crad[i] + sr
            if dx * dx + dy * dy < m * m:
                return 0, cur_lv, nxt_lv, rng_state, n, serial, cooldown, sleeping
    n, serial, _ = _add_ball_nb(
        n, serial, cur_lv, aim, OFF_SPAWN_Y, 0.0, 0.0,
        bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
        ent, tch, md, slp, st, sup_cnt)
    sleeping = 0
    cur_lv = nxt_lv
    rng_state, nxt_lv = _lcg_next(rng_state)
    cooldown = OFF_DROP_CD
    return 1, cur_lv, nxt_lv, rng_state, n, serial, cooldown, sleeping


@njit(cache=True, nogil=True)
def drop_and_settle_v6_nb(req_x, cur_lv, nxt_lv, rng_state, max_ticks,
                          n, serial, score, merges, vanishes, tick, cooldown, warn_steps, sleeping, ended,
                          bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
                          ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y):
    ok, cur_lv, nxt_lv, rng_state, n, serial, cooldown, sleeping = drop_ball_v6_nb(
        req_x, cur_lv, nxt_lv, rng_state,
        n, serial, cooldown, warn_steps, sleeping, ended,
        bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
        ent, tch, md, slp, st, sup_cnt)
    t = 0
    while ended == 0 and (sleeping == 0 or cooldown > 0) and t < max_ticks:
        n, serial, score, merges, vanishes, tick, cooldown, warn_steps, sleeping, ended = step_tick_v6_nb(
            n, serial, score, merges, vanishes, tick, cooldown, warn_steps, sleeping, ended,
            bid, lv, rad, crad, x, y, vx, vy, ox, oy, sx, sy, rx, ry, lim,
            ent, tch, md, slp, st, sup_cnt, sup_id, sup_x, sup_y)
        t += 1
    return (ok, cur_lv, nxt_lv, rng_state,
            n, serial, score, merges, vanishes, tick, cooldown, warn_steps, sleeping, ended, t)


class OfficialSimV6:
    """Thin Python wrapper around the bit-exact Numba v6 physics kernel."""
    def __init__(self, seed=12345):
        self.bid = np.zeros(OFF_N_MAX, dtype=np.int32)
        self.lv = np.zeros(OFF_N_MAX, dtype=np.int32)
        self.rad = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.crad = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.x = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.y = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.vx = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.vy = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.ox = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.oy = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.sx = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.sy = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.rx = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.ry = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.lim = np.zeros(OFF_N_MAX, dtype=np.float64)
        self.ent = np.zeros(OFF_N_MAX, dtype=np.int8)
        self.tch = np.zeros(OFF_N_MAX, dtype=np.int8)
        self.md = np.zeros(OFF_N_MAX, dtype=np.int32)
        self.slp = np.zeros(OFF_N_MAX, dtype=np.int8)
        self.st = np.zeros(OFF_N_MAX, dtype=np.int32)
        self.sup_cnt = np.zeros(OFF_N_MAX, dtype=np.int32)
        self.sup_id = np.zeros((OFF_N_MAX, OFF_SUP_MAX), dtype=np.int32)
        self.sup_x = np.zeros((OFF_N_MAX, OFF_SUP_MAX), dtype=np.float64)
        self.sup_y = np.zeros((OFF_N_MAX, OFF_SUP_MAX), dtype=np.float64)
        self.reset(seed)

    def reset(self, seed):
        self.seed = int(seed) & 0xFFFFFFFF
        self.rng = np.uint64(self.seed)
        self.rng, self.cur = _lcg_next(self.rng)
        self.rng, self.nxt = _lcg_next(self.rng)
        self.n = 0
        self.serial = 0
        self.score = 0
        self.merges = 0
        self.vanishes = 0
        self.tick = 0
        self.cooldown = 0
        self.warn_steps = 0
        self.sleeping = 0
        self.ended = 0
        self.drops = 0

    def drop_and_settle(self, req_x, max_ticks=720):
        res = drop_and_settle_v6_nb(
            float(req_x), self.cur, self.nxt, self.rng, int(max_ticks),
            self.n, self.serial, self.score, self.merges, self.vanishes,
            self.tick, self.cooldown, self.warn_steps, self.sleeping, self.ended,
            self.bid, self.lv, self.rad, self.crad, self.x, self.y, self.vx, self.vy,
            self.ox, self.oy, self.sx, self.sy, self.rx, self.ry, self.lim,
            self.ent, self.tch, self.md, self.slp, self.st, self.sup_cnt,
            self.sup_id, self.sup_x, self.sup_y)
        (ok, self.cur, self.nxt, self.rng,
         self.n, self.serial, self.score, self.merges, self.vanishes,
         self.tick, self.cooldown, self.warn_steps, self.sleeping, self.ended, t) = res
        if ok:
            self.drops += 1
        return bool(ok), t


if __name__ == "__main__":
    import json, time
    trace_path = r"C:\Users\21468\.gemini\antigravity\brain\739a5ef0-4541-47de-b5a8-606e2203c7ae\scratch\oracle_v6_trace.json"
    with open(trace_path, "r") as f:
        oracle = json.load(f)
    # Warmup JIT
    sim = OfficialSimV6(1)
    sim.drop_and_settle(0.0, 10)

    t0 = time.perf_counter()
    max_pos_err = 0.0
    max_vel_err = 0.0
    score_mismatches = 0
    ball_mismatches = 0
    tick_mismatches = 0
    total_moves = 0

    for run in oracle:
        seed = run["seed"]
        sim = OfficialSimV6(seed)
        for d in run["drops"]:
            total_moves += 1
            ok, _ = sim.drop_and_settle(d["reqX"], max_ticks=720)
            if sim.score != d["score"]:
                score_mismatches += 1
                print(f"[SCORE MISMATCH] seed={seed} m={d['move']} py={sim.score} js={d['score']}")
            if sim.tick != d["tick"]:
                tick_mismatches += 1
                print(f"[TICK MISMATCH] seed={seed} m={d['move']} py={sim.tick} js={d['tick']}")
            js_balls = d["balls"]
            if sim.n != len(js_balls):
                ball_mismatches += 1
                print(f"[BALL COUNT MISMATCH] seed={seed} m={d['move']} py={sim.n} js={len(js_balls)}")
                break
            for k in range(sim.n):
                jb = js_balls[k]
                if sim.lv[k] != jb["lv"] or sim.bid[k] != jb["id"]:
                    ball_mismatches += 1
                    print(f"[BALL ID/LV MISMATCH] seed={seed} m={d['move']} k={k} py=({sim.bid[k]},{sim.lv[k]}) js=({jb['id']},{jb['lv']})")
                    break
                pe = max(abs(sim.x[k] - jb["x"]), abs(sim.y[k] - jb["y"]))
                ve = max(abs(sim.vx[k] - jb["vx"]), abs(sim.vy[k] - jb["vy"]))
                if pe > max_pos_err:
                    max_pos_err = pe
                if ve > max_vel_err:
                    max_vel_err = ve
        print(f"Seed {seed}: moves={len(run['drops'])} py_score={sim.score} js_score={run['finalScore']} py_tick={sim.tick} ended={sim.ended}")
    dt = time.perf_counter() - t0
    print(f"\n=== PARITY REPORT ({total_moves} moves in {dt*1000:.1f} ms) ===")
    print(f"score_mismatches = {score_mismatches}")
    print(f"tick_mismatches  = {tick_mismatches}")
    print(f"ball_mismatches  = {ball_mismatches}")
    print(f"max_pos_err      = {max_pos_err:.3e} px")
    print(f"max_vel_err      = {max_vel_err:.3e} px/s")
