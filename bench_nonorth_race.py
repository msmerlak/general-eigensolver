#!/usr/bin/env python3
"""Race: eigvals32_nonorth (non-orthogonal chart) vs shipped eigvals32_refined
vs numpy.linalg.eigvals. Interleaved, min of 3, accuracy asserted by NEAREST
MATCH (never sorting) on every row before any time is believed.

Run with no arguments from anywhere:
    python3 /path/to/bench_nonorth_race.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import numpy as np                                            # noqa: E402
import scipy.linalg as sla                                    # noqa: E402
from ssj.schur_refine import eigvals32_refined, HAVE_C        # noqa: E402
from ssj.schur_refine_nonorth import eigvals32_nonorth, HAVE_NPBLAS  # noqa: E402

TOL = 1e-11


def matched(w, v, nrm):
    """max over w of the distance to its nearest UNUSED element of v, / nrm."""
    v = np.asarray(v, dtype=complex).copy()
    used = np.zeros(len(v), bool)
    tot = 0.0
    for x in np.asarray(w, dtype=complex):
        d = np.abs(x - v)
        d[used] = np.inf
        i = int(np.argmin(d))
        tot = max(tot, float(d[i]))
        used[i] = True
    return tot / nrm


def ginibre(n, s=2):
    return np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)


def near_sym(n, s=2, k=0.05):
    W = np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)
    return (W + W.T) / 2 + k * (W - W.T) / 2


def planted(n, condV=1e2, s=2):
    """A = V Lam V^-1 with a real quasi-diagonal Lam (Ginibre spectrum) and
    cond(V) = condV (singular values geometric from 1 to condV)."""
    rng = np.random.default_rng(s)
    T, _ = sla.schur(ginibre(n, s))
    Lam = np.zeros((n, n))
    i = 0
    while i < n:
        if i + 1 < n and T[i + 1, i] != 0.0:
            Lam[i:i + 2, i:i + 2] = T[i:i + 2, i:i + 2]
            i += 2
        else:
            Lam[i, i] = T[i, i]
            i += 1
    Uo, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Wo, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V = Uo @ np.diag(np.geomspace(1.0, condV, n)) @ Wo.T
    return V @ Lam @ np.linalg.inv(V)


def best_of(f, reps=3):
    b = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        b = min(b, time.perf_counter() - t0)
    return b * 1e3


def main():
    load = open("/proc/loadavg").read().split()[:3]
    print(f"loadavg {load}   HAVE_C={HAVE_C}  HAVE_NPBLAS={HAVE_NPBLAS}")
    if float(load[0]) > 1.0:
        print("WARNING: load > 1.0, absolute times are contaminated; ratios only")
    cases = [("ginibre", 250), ("ginibre", 500), ("ginibre", 1000),
             ("near-sym", 250), ("near-sym", 500), ("near-sym", 1000)]
    if "--full" in sys.argv:
        cases.append(("planted1e2", 300))
    mk = {"ginibre": ginibre, "near-sym": near_sym, "planted1e2": planted}
    print(f"{'class':>11} {'n':>5} {'dgeev':>7} {'shipped':>8} {'nonorth':>8} "
          f"{'err_ship':>9} {'err_non':>9} {'non/ship':>9} {'non/dgeev':>10}")
    for cls, n in cases:
        A = mk[cls](n)
        nrm = np.linalg.norm(A, 2)
        wref = np.linalg.eigvals(A)
        ws = eigvals32_refined(A)
        wn = eigvals32_nonorth(A)
        es, en = matched(ws, wref, nrm), matched(wn, wref, nrm)
        assert es < TOL, f"shipped inaccurate on {cls} {n}: {es:.1e}"
        assert en < TOL, f"nonorth inaccurate on {cls} {n}: {en:.1e}"
        t_ref = t_s = t_n = np.inf
        for _ in range(3):                      # interleaved, min of 3
            t_ref = min(t_ref, best_of(lambda: np.linalg.eigvals(A), 1))
            t_s = min(t_s, best_of(lambda: eigvals32_refined(A), 1))
            t_n = min(t_n, best_of(lambda: eigvals32_nonorth(A), 1))
        print(f"{cls:>11} {n:>5} {t_ref:7.0f} {t_s:8.0f} {t_n:8.0f} "
              f"{es:9.1e} {en:9.1e} {t_s / t_n:8.2f}x {t_ref / t_n:9.2f}x")
    print("loadavg after", open("/proc/loadavg").read().split()[:3])


if __name__ == "__main__":
    main()
