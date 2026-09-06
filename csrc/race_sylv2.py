#!/usr/bin/env python3
"""Race the candidate Sylvester kernel (csrc/sylv_lower2.so, sylv_lower_c2)
against the shipped one (csrc/sylv_lower.so, sylv_lower_c), kernel-only and
end-to-end through eig32_refined, on Ginibre n=250/500/1000. Interleaved, min
of 3, agreement < 1e-12 vs the Python reference and eigenvalue accuracy
< 1e-11 (nearest match, every row) asserted before any time is printed.

    python3 csrc/race_sylv2.py          # no arguments; builds nothing
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import numpy as np
import scipy.linalg as sla
from ssj.schur_refine import (block_bounds, _lower_mask, sylv_lower,
                              _sylv_lower_c, eig32_refined, HAVE_C)
from ssj.schur_refine_fast import _sylv_lower_c2, eig32_refined_fast, HAVE_C2

assert HAVE_C and HAVE_C2, "build both: make -C csrc sylv_lower.so sylv_lower2.so"
load = float(open("/proc/loadavg").read().split()[0])
print(f"loadavg {load}" + ("   (load > 0.5: times are PROVISIONAL)" if load > 0.5 else ""))


def matched(w, v, nrm):
    v = list(np.asarray(v, dtype=complex)); tot = 0.0
    for x in np.asarray(w, dtype=complex):
        d = np.abs(x - np.array(v)); i = int(np.argmin(d)); tot = max(tot, float(d[i])); v.pop(i)
    return tot / nrm


def best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return min(ts)


rows = []
for n in (250, 500, 1000):
    A = np.random.default_rng(2).standard_normal((n, n)) / np.sqrt(n)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q = Q32.astype(np.float64); Q = Q @ (1.5 * np.eye(n) - 0.5 * (Q.T @ Q))
    T = Q.T @ (A @ Q); mask = _lower_mask(n, bounds); L = np.where(mask, T, 0.0); T_up = T - L
    Kp = sylv_lower(T_up, L, bounds); nk = np.linalg.norm(Kp)
    d1 = np.linalg.norm(_sylv_lower_c(T_up, L, bounds) - Kp) / nk
    d2 = np.linalg.norm(_sylv_lower_c2(T_up, L, bounds) - Kp) / nk
    assert d1 < 1e-12 and d2 < 1e-12, (d1, d2)
    wref = np.linalg.eigvals(A); nrm = np.linalg.norm(A, 2)
    w1 = eig32_refined(A)[0]; w2 = eig32_refined_fast(A)[0]
    e1, e2 = matched(w1, wref, nrm), matched(w2, wref, nrm)
    assert e1 < 1e-11 and e2 < 1e-11, (e1, e2)
    G = np.random.default_rng(0).standard_normal((n, n)); G @ G
    tg = t1 = t2 = T1 = T2 = np.inf
    for _ in range(3):                    # interleaved, min of 3
        tg = min(tg, best(lambda: G @ G, 1))
        t1 = min(t1, best(lambda: _sylv_lower_c(T_up, L, bounds), 1))
        t2 = min(t2, best(lambda: _sylv_lower_c2(T_up, L, bounds), 1))
        T1 = min(T1, best(lambda: eig32_refined(A), 1))
        T2 = min(T2, best(lambda: eig32_refined_fast(A), 1))
    rows.append((n, tg, t1, t2, T1, T2, d2, e2))

print(f"{'n':>5} {'gemm ms':>8} {'base ms':>8} {'cand ms':>8} {'base geq':>8} {'cand geq':>8} "
      f"{'kernel x':>8} {'e2e base':>9} {'e2e cand':>9} {'e2e x':>6} {'agree':>8} {'dlam':>8}")
for n, tg, t1, t2, T1, T2, d2, e2 in rows:
    print(f"{n:5d} {tg*1e3:8.1f} {t1*1e3:8.1f} {t2*1e3:8.1f} {t1/tg:8.2f} {t2/tg:8.2f} "
          f"{t1/t2:8.2f} {T1*1e3:9.1f} {T2*1e3:9.1f} {T1/T2:6.2f} {d2:8.1e} {e2:8.1e}")
print(f"loadavg at end {float(open('/proc/loadavg').read().split()[0])}")
