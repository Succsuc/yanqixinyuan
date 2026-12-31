"""
Mirror-Invariant 104-Feature X-Ray Geometric Board Encoder (`gm_features_v2.py`)
for AlphaZero Round-5 on 造梦无双 · 烟花大合成.

Strict superset of the proven 68 features (`f[0..67]`) + 36 X-Ray Endgame Features (`f[68..103]`):
  - f[68..85]  : Canonical (lv/10, ox/W, (oy-danger_y)/avail_h) of the Top-6 largest orbs!
  - f[86..91]  : Exact Twin-Lv10 giant-blocker level (`L9=0.9` vs `L1=0.1`!), blocking mass,
                 min outside wall gap, y-diff, shove pocket flag, valley headroom!
  - f[92..95]  : ALL-PAIRS multi-giant barrier & max-gap for Lv9 (incl. 3xL9) and Lv8 (incl. 3xL8)!
  - f[96..103] : Fine 8-column skyline `(col8_top - danger_y) / avail_h`!
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

import gm_features

N_FEATS_V2 = 104
MAX_ORBS = 64


@njit(cache=True, nogil=True)
def extract_features_v2_nb(
    ox_in: np.ndarray, oy: np.ndarray, or_: np.ndarray, olv: np.ndarray, n: int,
    W: float, H: float, danger_y: float, gm_heur: float = 0.0,
) -> np.ndarray:
    f = np.zeros(N_FEATS_V2, dtype=np.float64)
    f68 = gm_features.extract_features_nb(ox_in, oy, or_, olv, n, W, H, danger_y, gm_heur)
    for i in range(68):
        f[i] = f68[i]

    if n <= 0:
        f[88] = 1.0
        f[91] = 1.0
        for c in range(8):
            f[96 + c] = 1.0
        return f

    avail_h = H - danger_y
    if avail_h < 1.0:
        avail_h = 1.0

    # Exact same canonical mirror flip as gm_features.extract_features_nb!
    king_idx = 0
    king_lv = olv[0]
    king_y = oy[0]
    counts = np.zeros(11, dtype=np.int32)
    for k in range(n):
        lk = olv[k]
        yk = oy[k]
        counts[lk] += 1
        if lk > king_lv or (lk == king_lv and yk > king_y):
            king_lv = lk
            king_y = yk
            king_idx = k

    flip = False
    if king_lv >= 5:
        if ox_in[king_idx] > 0.5 * W:
            flip = True
    else:
        wm_x = 0.0
        wm_s = 0.0
        for k in range(n):
            w_m = float(1 << (olv[k] - 1))
            wm_x += ox_in[k] * w_m
            wm_s += w_m
        if wm_s > 0.0 and (wm_x / wm_s) > 0.5 * W:
            flip = True

    ox = np.empty(n, dtype=np.float64)
    if flip:
        for k in range(n):
            ox[k] = W - ox_in[k]
    else:
        for k in range(n):
            ox[k] = ox_in[k]

    # 1. f[68..85]: Top-6 largest orbs sorted by (-lv, -y, x) -> canonical (lv/10, ox/W, (oy-danger_y)/avail_h)
    used = np.zeros(n, dtype=np.int8)
    k_top = 6 if n >= 6 else n
    for slot in range(k_top):
        best_i = -1
        best_lv = -1
        best_y = -1e18
        best_x = 1e18
        for k in range(n):
            if used[k] != 0:
                continue
            lk = olv[k]
            yk = oy[k]
            xk = ox[k]
            if (
                lk > best_lv
                or (lk == best_lv and yk > best_y + 1.0)
                or (lk == best_lv and abs(yk - best_y) <= 1.0 and xk < best_x)
            ):
                best_lv = lk
                best_y = yk
                best_x = xk
                best_i = k
        if best_i >= 0:
            used[best_i] = 1
            base = 68 + slot * 3
            f[base] = float(olv[best_i]) / 10.0
            f[base + 1] = ox[best_i] / W
            f[base + 2] = (oy[best_i] - danger_y) / avail_h

    # 2. f[86..91]: Exact Twin-Lv10 Giant-Blocker & Shove-Pocket X-Ray!
    if counts[10] >= 2:
        idx10 = np.empty(4, dtype=np.int32)
        n10 = 0
        for k in range(n):
            if olv[k] == 10 and n10 < 4:
                idx10[n10] = k
                n10 += 1
        ia, ib = idx10[0], idx10[1]
        if ox[ia] > ox[ib]:
            tmp = ia; ia = ib; ib = tmp
        ax, ay, ar = ox[ia], oy[ia], or_[ia]
        bx_, by_, br_ = ox[ib], oy[ib], or_[ib]
        vx = bx_ - ax
        vy = by_ - ay
        lsq = vx * vx + vy * vy

        max_blk_lv = 0
        sum_blk_mass = 0.0
        valley_top = H
        min_ty = ay if ay < by_ else by_
        for k in range(n):
            if k == ia or k == ib:
                continue
            xk, yk, rk, lk = ox[k], oy[k], or_[k], olv[k]
            if (ax - 0.15 * ar) < xk < (bx_ + 0.15 * br_):
                ot = yk - rk
                if ot < valley_top:
                    valley_top = ot
            is_blk = False
            if lsq > 1.0:
                t = ((xk - ax) * vx + (yk - ay) * vy) / lsq
                if 0.05 <= t <= 0.95:
                    px = ax + t * vx
                    py = ay + t * vy
                    if math.hypot(xk - px, yk - py) < 0.80 * ar + rk:
                        is_blk = True
                elif (ax - 0.15 * ar) < xk < (bx_ + 0.15 * br_) and yk >= min_ty - 0.85 * ar:
                    is_blk = True
            if is_blk:
                if lk > max_blk_lv:
                    max_blk_lv = lk
                sum_blk_mass += float(1 << (lk - 1))

        out_l = ax - ar
        if out_l < 0.0: out_l = 0.0
        out_r = W - bx_ - br_
        if out_r < 0.0: out_r = 0.0
        min_out = out_l if out_l < out_r else out_r
        max_out = out_l if out_l > out_r else out_r

        f[86] = float(max_blk_lv) / 10.0
        f[87] = math.log(sum_blk_mass + 1.0) / 10.0
        f[88] = min_out / W
        f[89] = abs(ay - by_) / avail_h
        f[90] = 1.0 if max_out > 40.0 else (max_out / 40.0)
        f[91] = (valley_top - danger_y) / avail_h
    else:
        f[88] = 1.0
        f[91] = 1.0

    # 3. f[92..95]: ALL-PAIRS Multi-Giant Barrier & Max-Gap for Lv9 (incl. 3xL9) and Lv8 (incl. 3xL8)!
    for slot_p, lv_d in enumerate((9, 8)):
        if counts[lv_d] < 2:
            continue
        d_idx = np.empty(8, dtype=np.int32)
        nd = 0
        for k in range(n):
            if olv[k] == lv_d and nd < 8:
                d_idx[nd] = k
                nd += 1
        pair_barr = 0
        max_gap = 0.0
        for ti in range(nd):
            ia = d_idx[ti]
            ax, ay, ar = ox[ia], oy[ia], or_[ia]
            for tj in range(ti + 1, nd):
                ib = d_idx[tj]
                vx = ox[ib] - ax
                vy = oy[ib] - ay
                lsq = vx * vx + vy * vy
                dd = math.sqrt(lsq) - (ar + or_[ib])
                if dd > max_gap:
                    max_gap = dd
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
                    pair_barr += 1
        f[92 + slot_p * 2] = float(pair_barr) * 0.5
        f[93 + slot_p * 2] = max_gap / W

    # 4. f[96..103]: Fine 8-column skyline `(col8_top - danger_y) / avail_h`
    col8 = np.full(8, H, dtype=np.float64)
    col_w = W * 0.125
    for k in range(n):
        xk, yk, rk = ox[k], oy[k], or_[k]
        ot = yk - rk
        c0 = int((xk - 0.72 * rk) / col_w)
        c1 = int((xk + 0.72 * rk) / col_w)
        if c0 < 0: c0 = 0
        if c1 > 7: c1 = 7
        for ci in range(c0, c1 + 1):
            if ot < col8[ci]:
                col8[ci] = ot
    for ci in range(8):
        f[96 + ci] = (col8[ci] - danger_y) / avail_h

    return f


@njit(parallel=True, nogil=True)
def extract_batch_v2_nb(
    ox_norm: np.ndarray, oy_norm: np.ndarray, olv_arr: np.ndarray, bn_arr: np.ndarray, gh_arr: np.ndarray,
    W: float, H: float, danger_y: float, radii_arr: np.ndarray,
) -> np.ndarray:
    """Blazing multi-core batch extractor: 350k raw boards -> (N, 104) float32 in ~1.5s!"""
    N = bn_arr.shape[0]
    X_out = np.empty((N, N_FEATS_V2), dtype=np.float32)
    for idx in prange(N):
        n = int(bn_arr[idx])
        bx = np.empty(32, dtype=np.float64)
        by = np.empty(32, dtype=np.float64)
        br = np.empty(32, dtype=np.float64)
        blv = np.empty(32, dtype=np.int32)
        for k in range(n):
            lv = int(olv_arr[idx, k])
            bx[k] = float(ox_norm[idx, k]) * W
            by[k] = float(oy_norm[idx, k]) * H
            blv[k] = lv
            br[k] = radii_arr[lv]
        f = extract_features_v2_nb(bx, by, br, blv, n, W, H, danger_y, float(gh_arr[idx]))
        for d in range(N_FEATS_V2):
            X_out[idx, d] = np.float32(f[d])
    return X_out
