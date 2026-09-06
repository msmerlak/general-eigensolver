#!/usr/bin/env python3
"""Race the OpenMP-task Sylvester (csrc/sylv_lower_par.so) against the serial
C one (csrc/sylv_lower.so), and eig32_refined end to end with each.

No arguments. Builds nothing: both .so files must exist
(`make -C csrc sylv_lower.so sylv_lower_par.so`). Interleaved, min of 3,
n = 250/500/1000 (Ginibre). Asserts parallel-vs-serial agreement < 1e-12
relative on every Sylvester call and eigenvalue accuracy < 1e-11 (nearest
match, every row) on every end-to-end solve, BEFORE any time is reported.

Three Sylvester columns, because a "speedup" can come from starving the
baseline rather than from parallelism:
    serial4   serial C, OpenBLAS at its default thread count (the baseline)
    serial1   serial C, OpenBLAS pinned to 1 thread (par_depth=0, blas_mode=1)
              -- isolates the effect of the BLAS pool on the small gemms
    par       OpenMP tasks, OpenBLAS pinned to 1 thread inside the call
"""
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_here), "src"))

import numpy as np                                            # noqa: E402
import scipy.linalg as sla                                    # noqa: E402
import ssj.schur_refine as S                                  # noqa: E402
import ssj.schur_refine_par as P                              # noqa: E402

assert S.HAVE_C, "csrc/sylv_lower.so not built"
assert P.HAVE_C_PAR, "csrc/sylv_lower_par.so not built"

PAR = dict(par_depth=3, blas_mode=1)
SER1 = dict(par_depth=0, blas_mode=1)
SIZES = (250, 500, 1000)
REPS = 3


def loadavg():
    return open("/proc/loadavg").read().split()[0]


def ginibre(n, s):
    return np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)


def matched(w, v, nrm):
    v = list(np.asarray(v, dtype=complex))
    tot = 0.0
    for x in np.asarray(w, dtype=complex):
        d = np.abs(x - np.array(v))
        i = int(np.argmin(d))
        tot = max(tot, float(d[i]))
        v.pop(i)
    return tot / nrm


def sylv_inputs(A):
    n = A.shape[0]
    T32, Q32 = sla.schur(A.astype(np.float32))
    b = S.block_bounds(T32)
    Q = Q32.astype(float)
    T = Q.T @ A @ Q
    L = np.where(S._lower_mask(n, b), T, 0.0)
    return T - L, L, b


print(f"nproc={os.cpu_count()} loadavg={loadavg()} "
      f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
      f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')} "
      f"blas_threads={P.blas_threads()} PAR={PAR}")
print("\n--- Sylvester solve, ms, min of %d interleaved ---" % REPS)
print(f"{'n':>5} {'gemm':>7} {'serial4':>8} {'serial1':>8} {'par':>8} "
      f"{'par/ser4':>8} {'par/ser1':>8} {'agree':>8} {'tasks':>6} {'team':>4} {'load':>5}")
for n in SIZES:
    A = ginibre(n, n)
    Tu, L, b = sylv_inputs(A)
    X = np.random.default_rng(0).standard_normal((n, n))
    Kref = S._sylv_lower_c(Tu, L, b)
    nrm = np.linalg.norm(Kref)
    t = {"gemm": 1e9, "serial4": 1e9, "serial1": 1e9, "par": 1e9}
    agree = 0.0
    for _ in range(REPS):
        t0 = time.perf_counter(); X @ X; t["gemm"] = min(t["gemm"], time.perf_counter() - t0)
        t0 = time.perf_counter(); K = S._sylv_lower_c(Tu, L, b); t["serial4"] = min(t["serial4"], time.perf_counter() - t0)
        assert np.linalg.norm(K - Kref) < 1e-12 * nrm
        t0 = time.perf_counter(); K = P.sylv_lower_c_par(Tu, L, b, **SER1); t["serial1"] = min(t["serial1"], time.perf_counter() - t0)
        assert np.linalg.norm(K - Kref) < 1e-12 * nrm
        t0 = time.perf_counter(); K = P.sylv_lower_c_par(Tu, L, b, **PAR); t["par"] = min(t["par"], time.perf_counter() - t0)
        d = np.linalg.norm(K - Kref) / nrm
        assert d < 1e-12, d
        agree = max(agree, d)
        assert P.blas_threads() >= 1
    st = P.last_stats
    print(f"{n:5d} {t['gemm']*1e3:7.1f} {t['serial4']*1e3:8.1f} {t['serial1']*1e3:8.1f} "
          f"{t['par']*1e3:8.1f} {t['serial4']/t['par']:7.2f}x {t['serial1']/t['par']:7.2f}x "
          f"{agree:8.1e} {st['tasks']:6d} {st['omp_threads']:4d} {loadavg():>5}")

print("\n--- eig32_refined end to end (2 sweeps), ms, min of %d interleaved ---" % REPS)
print(f"{'n':>5} {'dgeev+V':>8} {'serial':>8} {'par':>8} {'ser/par':>8} "
      f"{'dlam ser':>9} {'dlam par':>9} {'resid':>8} {'load':>5}")
for n in SIZES:
    A = ginibre(n, n + 1)
    nrm = np.linalg.norm(A, 2)
    wref = np.linalg.eigvals(A)
    t = {"dgeev": 1e9, "serial": 1e9, "par": 1e9}
    acc = {}
    for _ in range(REPS):
        t0 = time.perf_counter(); sla.eig(A); t["dgeev"] = min(t["dgeev"], time.perf_counter() - t0)
        t0 = time.perf_counter(); w, Q, T, h = S.eig32_refined(A, sweeps=2); t["serial"] = min(t["serial"], time.perf_counter() - t0)
        acc["serial"] = matched(w, wref, nrm)
        t0 = time.perf_counter(); w2, Q2, T2, h2 = P.eig32_refined_par(A, sweeps=2, **PAR); t["par"] = min(t["par"], time.perf_counter() - t0)
        acc["par"] = matched(w2, wref, nrm)
        assert acc["serial"] < 1e-11 and acc["par"] < 1e-11, acc
        assert h2[-1] < 1e-12, h2
        assert np.linalg.norm(Q2 @ T2 @ Q2.T - A) < 1e-12 * np.linalg.norm(A)
    print(f"{n:5d} {t['dgeev']*1e3:8.1f} {t['serial']*1e3:8.1f} {t['par']*1e3:8.1f} "
          f"{t['serial']/t['par']:7.2f}x {acc['serial']:9.1e} {acc['par']:9.1e} {h2[-1]:8.1e} {loadavg():>5}")
print("\nall agreement / accuracy assertions passed")
