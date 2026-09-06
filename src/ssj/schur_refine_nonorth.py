"""Eigenvalues-only Schur refinement in a NON-ORTHOGONAL chart (idea 3 of the
post-#45 search; see OPTIMIZATION_LOG). Nothing in `schur_refine` is modified.

`eigvals32_refined` applies each sweep as an orthogonal similarity: Q(I+K-K^T),
a Newton-Schulz polar (2 gemms) and Q^T A Q (2 gemms) -- 5 gemms per sweep.
For EIGENVALUES the similarity need not be orthogonal. With K block-strictly-
lower and ||K|| ~ 1e-5 (Ginibre) .. 1e-3 (near-sym), I+K is unit lower-
triangular, its inverse is exact and cheap, and

    T_1 = (I+K)^-1 T_0 (I+K)      lower part O(K^2), eigenvalues EXACT

costs one gemm (W = T_0 + T_0 K) and one unit-lower triangular solve
((I+K)^-1 W, n^3 flops = 0.5 gemm at gemm rate; measured 0.78 gemm-eq through
NumPy's OpenBLAS at n=1000) instead of five gemms. The second Sylvester and the
O(n^2) block correction T_II + (UK-KU)_II are as in the shipped routine.

THE START. The fp32 Q32 is orthogonal to ~1e-5 only. In the orthogonal chart
one Newton-Schulz step (2 gemms) leaves a defect ~1e-10 which the sweep's own
polar removes; here nothing removes it, so Q^T A Q with a once-polished Q is a
similarity only to 1e-10 and the eigenvalues carry that error (measured; the
'polar1' start is kept below as the negative control). Two exact options:

    'lu'     T_0 = Q32^-1 (A Q32):  1 gemm + dgetrf(Q32) + dgetrs
             (paper 2.33 gemm-eq, measured ~3.2 through NumPy's pool)
    'polar2' two NS steps (4 gemms, defect 1e-20) then Q^T A Q: 6 gemms

Gemm-equivalents per solve (gemms + solve flops at gemm rate):
    shipped eigvals32_refined     9 gemms            + 2 Sylvester
    this, 'lu' start              1 + 1/3 + 1  + 1 + 0.5 = 3.83  + 2 Sylvester
    this, 'polar2' start          6 + 1 + 0.5            = 7.5   + 2 Sylvester

LAPACK/BLAS calls go through NumPy's own OpenBLAS via ctypes (the same
`scipy_*_64_` symbols `csrc/sylv_lower.c` links) because scipy's wrappers live
in a SECOND OpenBLAS thread pool and alternating pools costs 2-40x per call
(OPTIMIZATION_LOG #41; re-measured here: scipy's solve_triangular in a
recursion ran at 19 gemm-eq for 0.5 gemm-eq of flops). scipy is the fallback.
"""
from __future__ import annotations

import ctypes as _ct
import glob as _glob

import numpy as np
import scipy.linalg as sla

from .schur_refine import (HAVE_C, _lower_mask, _sylv_lower_c, block_bounds,
                           sylv_lower)

__all__ = ["eigvals32_nonorth", "HAVE_NPBLAS"]

# ---------------------------------------------------------------------------
# NumPy's OpenBLAS through ctypes: dtrsm, dgetrf, dgetrs (64-bit ints).
_lib = None
for _pat in ("/usr/local/lib/python3.11/dist-packages/numpy.libs/libscipy_openblas64*.so",
             "/usr/lib/python3*/*-packages/numpy.libs/libscipy_openblas64*.so",
             "/usr/local/lib/python3*/*-packages/numpy.libs/libscipy_openblas64*.so"):
    _hits = _glob.glob(_pat)
    if _hits:
        try:
            _lib = _ct.CDLL(_hits[0])
            _lib.scipy_dtrsm_64_
            _lib.scipy_dgetrf_64_
            _lib.scipy_dgetrs_64_
        except (OSError, AttributeError):       # pragma: no cover
            _lib = None
        break
HAVE_NPBLAS = _lib is not None

_i64 = _ct.c_int64


def _ri(x):
    return _ct.byref(_i64(x))


def _ptr(a):
    return a.ctypes.data_as(_ct.c_void_p)


def _trsm_unit_lower(Lm, B):
    """X = Lm^-1 B, Lm unit lower-triangular (only its strict lower part is
    read). Overwrites B, which must be Fortran-ordered."""
    n, m = B.shape
    if _lib is None:
        return sla.solve_triangular(Lm, B, lower=True, unit_diagonal=True,
                                    check_finite=False)
    Lm = np.asfortranarray(Lm)
    _lib.scipy_dtrsm_64_(b"L", b"L", b"N", b"U", _ri(n), _ri(m),
                         _ct.byref(_ct.c_double(1.0)), _ptr(Lm), _ri(n),
                         _ptr(B), _ri(n))
    return B


def _lu_solve(Q, B):
    """Q^-1 B. Q is overwritten (Fortran order); B overwritten (Fortran)."""
    n, m = B.shape
    if _lib is None:
        return sla.lu_solve(sla.lu_factor(Q, check_finite=False), B,
                            check_finite=False)
    Q = np.asfortranarray(Q)
    ipiv = np.empty(n, dtype=np.int64)
    info = _i64(0)
    _lib.scipy_dgetrf_64_(_ri(n), _ri(n), _ptr(Q), _ri(n), _ptr(ipiv),
                          _ct.byref(info))
    if info.value != 0:
        raise np.linalg.LinAlgError(f"dgetrf info={info.value}")
    _lib.scipy_dgetrs_64_(b"N", _ri(n), _ri(m), _ptr(Q), _ri(n), _ptr(ipiv),
                          _ptr(B), _ri(n), _ct.byref(info))
    if info.value != 0:
        raise np.linalg.LinAlgError(f"dgetrs info={info.value}")
    return B


def _sylv(U, L, bounds):
    return _sylv_lower_c(U, L, bounds) if HAVE_C else sylv_lower(U, L, bounds)


def _corrected_eigvals(T, U, K, bounds):
    """Eigenvalues of the diagonal blocks T_II + (U K - K U)_II, vectorized
    over 1x1 and 2x2 blocks exactly as in `eigvals32_refined`."""
    n = T.shape[0]
    bd = np.asarray(bounds)
    sizes = bd[1:] - bd[:-1]
    s1 = bd[:-1][sizes == 1]
    s2 = bd[:-1][sizes == 2]
    w = np.empty(n, dtype=complex)
    if len(s1):
        d1 = (np.einsum("in,ni->i", U[s1, :], K[:, s1])
              - np.einsum("in,ni->i", K[s1, :], U[:, s1]))
        w[s1] = T[s1, s1] + d1
    if len(s2):
        r2 = np.stack([s2, s2 + 1], axis=1).ravel()
        U2, K2 = U[r2, :].reshape(-1, 2, n), K[r2, :].reshape(-1, 2, n)
        Uc, Kc = U[:, r2].reshape(n, -1, 2), K[:, r2].reshape(n, -1, 2)
        blk = (T[r2][:, r2].reshape(-1, 2, len(s2), 2)
               [np.arange(len(s2)), :, np.arange(len(s2)), :]
               + np.einsum("bin,nbj->bij", U2, Kc)
               - np.einsum("bin,nbj->bij", K2, Uc))
        w[r2] = np.linalg.eigvals(blk).ravel()
    return w


def eigvals32_nonorth(A, start="lu", count=None, info=None):
    """Eigenvalues of a real square A: fp32 sgees, one NON-ORTHOGONAL fp64
    sweep T <- (I+K)^-1 T (I+K), a second Sylvester and the O(n^2) block
    correction. `start` in {'lu', 'polar2', 'polar1'} (see module docstring;
    'polar1' is the inexact negative control). `count` accumulates
    gemm-equivalents ('gemm', 'solve_flops' in gemm units, 'sylv'); `info`
    receives ||K1||, ||L0||, ||L1||."""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    mask = _lower_mask(n, bounds)
    Q = Q32.astype(np.float64)

    if start == "lu":
        B = np.asfortranarray(A @ Q)                       # 1 gemm
        T = _lu_solve(Q.copy(order="F"), B)                # 1/3 + 1 gemm-eq
        T = np.ascontiguousarray(T)
        if count is not None:
            count["gemm"] += 1
            count["solve"] += 1.0 / 3.0 + 1.0
    else:
        eye = np.eye(n)
        steps = 2 if start == "polar2" else 1
        for _ in range(steps):
            Q = Q @ (1.5 * eye - 0.5 * (Q.T @ Q))          # 2 gemms each
        T = Q.T @ (A @ Q)                                  # 2 gemms
        if count is not None:
            count["gemm"] += 2 * steps + 2

    L = np.where(mask, T, 0.0)
    K = _sylv(T - L, L, bounds)
    if info is not None:
        info["L0"] = np.linalg.norm(L)
        info["K1"] = np.linalg.norm(K, 2)
    # T <- (I+K)^-1 (T + T K): exact similarity, lower part O(K^2)
    W = np.asfortranarray(T + T @ K)                       # 1 gemm
    Lm = np.asfortranarray(np.eye(n) + K)
    T = np.ascontiguousarray(_trsm_unit_lower(Lm, W))      # 0.5 gemm-eq
    L = np.where(mask, T, 0.0)
    U = T - L
    K = _sylv(U, L, bounds)
    if info is not None:
        info["L1"] = np.linalg.norm(L)
    if count is not None:
        count["gemm"] += 1
        count["solve"] += 0.5
        count["sylv"] += 2
    return _corrected_eigvals(T, U, K, bounds)
