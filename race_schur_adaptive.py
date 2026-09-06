"""Race: eig32_refined_adaptive (candidate) vs the shipped eig32_refined
(sweeps=2, baseline), interleaved min-of-3, n=250/500/1000, Ginibre and
near-symmetric. Accuracy asserted on the candidate on every row: residual
||L||_F/||A||_F < 1e-12 and nearest-match eigenvalue error < 1e-11 ||A||_2.
The baseline's accuracy is printed and flagged, not asserted, because it is
KNOWN to be out of spec on near-sym n>=500 (OPTIMIZATION_LOG #44 addendum).

    python3 race_schur_adaptive.py          (no arguments; sets its own path)
"""
from __future__ import annotations

import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "src"))

import numpy as np                                   # noqa: E402
from ssj.schur_refine import eig32_refined, HAVE_C, _lower_mask, block_bounds  # noqa: E402
from ssj.schur_refine_adaptive import eig32_refined_adaptive             # noqa: E402


def ginibre(n, s=2):
    return np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)


def near_sym(n, s=2, k=0.05):
    W = np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)
    return (W + W.T) / 2 + k * (W - W.T) / 2


def match_err(w, v, nrm):
    """Greedy nearest-match max |w_i - v_j| / nrm (never sorted)."""
    v = np.asarray(v, dtype=complex).copy()
    alive = np.ones(len(v), dtype=bool)
    tot = 0.0
    for x in np.asarray(w, dtype=complex):
        d = np.abs(x - v)
        d[~alive] = np.inf
        i = int(np.argmin(d))
        tot = max(tot, float(d[i]))
        alive[i] = False
    return tot / nrm


def resid_of(A, Q, T):
    """Independent residual: ||A - Q T Q^T||_F / ||A||_F plus the strictly
    block-lower part of T (bounds re-read from T itself)."""
    n = A.shape[0]
    bounds = block_bounds(T, tol=1e-12 * np.linalg.norm(A, "fro"))
    Lr = np.linalg.norm(np.where(_lower_mask(n, bounds), T, 0.0)) / np.linalg.norm(A, "fro")
    Sr = np.linalg.norm(A - Q @ T @ Q.T, "fro") / np.linalg.norm(A, "fro")
    return Lr, Sr


def main():
    load = open("/proc/loadavg").read().split()[:3]
    print(f"/proc/loadavg = {' '.join(load)}   HAVE_C = {HAVE_C}   "
          f"(ratios are the honest numbers; absolute ms depend on load)")
    print(f"{'class':>9} {'n':>5} {'base ms':>8} {'cand ms':>8} {'cand/base':>9} "
          f"{'sw':>3} {'resid base':>10} {'resid cand':>10} {'err base':>9} "
          f"{'err cand':>9}  note")
    reps = 3
    for name, mk in (("ginibre", ginibre), ("near-sym", near_sym)):
        for n in (250, 500, 1000):
            A = mk(n)
            wref = np.linalg.eigvals(A)
            nrm2 = np.linalg.norm(A, 2)
            tb, tc = [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                wb, Qb, Tb, hb = eig32_refined(A, sweeps=2)
                tb.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                wc, Qc, Tc, hc, info = eig32_refined_adaptive(A)
                tc.append(time.perf_counter() - t0)
            eb, ec = match_err(wb, wref, nrm2), match_err(wc, wref, nrm2)
            Lb, Sb = resid_of(A, Qb, Tb)
            Lc, Sc = resid_of(A, Qc, Tc)
            note = []
            if not (Lb < 1e-12 and eb < 1e-11):
                note.append("baseline not to spec")
            assert info["reason"] == "converged", info
            assert Lc < 1e-12, (name, n, Lc)
            assert Sc < 1e-12, (name, n, Sc)
            assert ec < 1e-11, (name, n, ec)
            mb, mc = min(tb) * 1e3, min(tc) * 1e3
            print(f"{name:>9} {n:>5} {mb:8.1f} {mc:8.1f} {mc / mb:9.2f}x "
                  f"{info['sweeps']:>3} {Lb:10.1e} {Lc:10.1e} {eb:9.1e} "
                  f"{ec:9.1e}  {'; '.join(note)}")
    print("all candidate rows to spec (residual < 1e-12, eig err < 1e-11 ||A||_2)")


if __name__ == "__main__":
    main()
