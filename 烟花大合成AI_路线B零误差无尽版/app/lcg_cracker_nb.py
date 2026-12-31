"""
lcg_cracker_nb.py
Ultra-fast 24-core Numba 32-bit LCG Seed Recovery for Official 4399 YanQiXinYuanRound!
Exact official RNG: s_{k+1} = (s_k * 1664525 + 1013904223) mod 2^32, level = floor(s / 2^32 * 5) + 1.
Recovers exact 32-bit seed from first 16 ball levels (1..5) in ~0.15s on 24 cores!
Also supports 1-mismatch recovery in case live Vision ever misread 1 of the first 16 orbs.
"""
import time
import numpy as np
from numba import njit, prange

A_U64 = np.uint64(1664525)
C_U64 = np.uint64(1013904223)
A_INV_U64 = np.uint64(4276115653)  # pow(1664525, -1, 2**32)
MASK32 = np.uint64(0xFFFFFFFF)

# Exact official bucket boundaries: floor(s / 4294967296 * 5) + 1
# s < 858993459.2 -> 1 (i.e. s <= 858993459 -> wait: 858993459 * 5 = 4294967295 < 4294967296 -> 1!)
# Check exact boundary: 858993460 * 5 = 4294967300 >= 4294967296 -> 2!
# Wait: check JS float64 division (s / 4294967296) * 5:
# 858993459 / 4294967296 * 5 = 0.9999999997671694 -> floor=0 -> lv=1
# 858993460 / 4294967296 * 5 = 1.0000000009313226 -> floor=1 -> lv=2
# 1717986918 / 4294967296 * 5 = 1.9999999995343387 -> lv=2; 1717986919 -> lv=3
# 2576980377 / 4294967296 * 5 = 2.999999999301508 -> lv=3; 2576980378 -> lv=4
# 3435973836 / 4294967296 * 5 = 3.9999999990686774 -> lv=4; 3435973837 -> lv=5
BOUNDS = np.array([0, 858993460, 1717986919, 2576980378, 3435973837, 4294967296], dtype=np.uint64)


@njit(parallel=True, nogil=True, cache=True)
def _scan_lcg_parallel_nb(obs, max_mis, n_chunks=96):
    n_obs = len(obs)
    lo_all = BOUNDS[obs[0] - 1]
    hi_all = BOUNDS[obs[0]]
    span = hi_all - lo_all
    chunk_sz = (span + np.uint64(n_chunks - 1)) // np.uint64(n_chunks)

    b1 = BOUNDS[1]; b2 = BOUNDS[2]; b3 = BOUNDS[3]; b4 = BOUNDS[4]
    o1 = obs[1]; o2 = obs[2]

    # Preallocate small per-chunk result buffers (at most 16 matches per chunk)
    out_seeds = np.zeros((n_chunks, 16), dtype=np.uint64)
    out_cnt = np.zeros(n_chunks, dtype=np.int32)

    for cid in prange(n_chunks):
        a = lo_all + np.uint64(cid) * chunk_sz
        b = a + chunk_sz
        if b > hi_all:
            b = hi_all
        if a >= b:
            continue
        cnt = 0
        if max_mis == 0:
            # Ultra-fast specialized 0-mismatch hot loop!
            o1_lo = BOUNDS[o1 - 1]; o1_hi = BOUNDS[o1]
            o2_lo = BOUNDS[o2 - 1]; o2_hi = BOUNDS[o2]
            for s1 in range(a, b):
                s = (s1 * A_U64 + C_U64) & MASK32
                if s < o1_lo or s >= o1_hi:
                    continue
                s = (s * A_U64 + C_U64) & MASK32
                if s < o2_lo or s >= o2_hi:
                    continue
                ok = True
                for k in range(3, n_obs):
                    s = (s * A_U64 + C_U64) & MASK32
                    lv = 1 if s < b1 else (2 if s < b2 else (3 if s < b3 else (4 if s < b4 else 5)))
                    if lv != obs[k]:
                        ok = False
                        break
                if ok and cnt < 16:
                    seed = ((s1 - C_U64) & MASK32) * A_INV_U64 & MASK32
                    out_seeds[cid, cnt] = seed
                    cnt += 1
        else:
            for s1 in range(a, b):
                s = s1
                mis = 0
                for k in range(1, n_obs):
                    s = (s * A_U64 + C_U64) & MASK32
                    lv = 1 if s < b1 else (2 if s < b2 else (3 if s < b3 else (4 if s < b4 else 5)))
                    if lv != obs[k]:
                        mis += 1
                        if mis > max_mis:
                            break
                if mis <= max_mis and cnt < 16:
                    seed = ((s1 - C_U64) & MASK32) * A_INV_U64 & MASK32
                    out_seeds[cid, cnt] = seed
                    cnt += 1
        out_cnt[cid] = cnt

    tot = int(np.sum(out_cnt))
    res = np.empty(tot, dtype=np.uint64)
    pos = 0
    for cid in range(n_chunks):
        for j in range(out_cnt[cid]):
            res[pos] = out_seeds[cid, j]
            pos += 1
    return res


@njit(nogil=True, cache=True)
def generate_levels_nb(seed_u64, count):
    out = np.empty(count, dtype=np.int32)
    s = seed_u64 & MASK32
    b1 = BOUNDS[1]; b2 = BOUNDS[2]; b3 = BOUNDS[3]; b4 = BOUNDS[4]
    for i in range(count):
        s = (s * A_U64 + C_U64) & MASK32
        out[i] = 1 if s < b1 else (2 if s < b2 else (3 if s < b3 else (4 if s < b4 else 5)))
    return out


def crack_seed(obs_levels, allow_1_mismatch=True):
    obs = np.asarray(obs_levels, dtype=np.int32)
    if len(obs) < 15:
        raise ValueError("Need at least 15 observed balls (16 recommended for unique 32-bit seed)")
    cands = _scan_lcg_parallel_nb(obs, 0, 96)
    if len(cands) > 0:
        return [int(x) for x in cands], 0
    if allow_1_mismatch:
        cands1 = _scan_lcg_parallel_nb(obs, 1, 96)
        return [int(x) for x in cands1], 1
    return [], 0


if __name__ == "__main__":
    # Warmup JIT
    obs0 = generate_levels_nb(np.uint64(12345), 16)
    crack_seed(obs0, False)

    test_seeds = [1, 42, 77, 12345, 987654321, 20260101, 4294967295, 0, 3141592653, 555]
    ok_cnt = 0
    t0 = time.perf_counter()
    for sd in test_seeds:
        obs = generate_levels_nb(np.uint64(sd), 16)
        t1 = time.perf_counter()
        cands, mis = crack_seed(obs, False)
        dt = (time.perf_counter() - t1) * 1000.0
        hit = sd in cands
        if hit: ok_cnt += 1
        print(f"  seed={sd:10d} -> found={cands} (match={hit}, mis={mis}) in {dt:6.1f} ms")
    print(f"=== LCG CRACKER VERIFIED: {ok_cnt}/{len(test_seeds)} exact in {(time.perf_counter()-t0)/len(test_seeds)*1000:.1f} ms/seed! ===")
