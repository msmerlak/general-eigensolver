"""Adaptive sweep count and a trust region for the fp64 Schur refinement.

Candidate for OPTIMIZATION_LOG idea 1 (robustness). The shipped `refine_schur`
runs a FIXED number of sweeps (2) and takes the full Newton-like step
Q <- polar(Q (I + K - K^T)). This module leaves the shipped functions alone and
adds:

  * `refine_schur_adaptive`: sweep until ||L||_F/||A||_F < tol (default
    1e-12), capped at max_sweeps (default 8). The residual entering each
    sweep is the same quantity the shipped code computes anyway, so on input
    where two sweeps suffice the cost is IDENTICAL to sweeps=2 (same number
    of gemms and Sylvester solves; the exit test is free).

  * a trust region on K, two flavours, both measuring ||K||_2 by a few power
    iterations on K^T K (O(n^2) each):
      mode="damp": K <- s K with s = min(1, tau/||K||_2)     (uniform scaling)
      mode="cap" : singular values of K clipped at tau        (SVD; a study
                   instrument, O(n^3) and not meant to ship)

  * divergence detection with an optional fp64 LAPACK fallback (`fallback`):
    if a sweep GROWS the residual by more than `grow_max` (or K is not
    finite) the refinement is abandoned and scipy's `schur` (dgees) is
    called on A. The fp32 start plus the sweeps already spent are wasted, but
    the answer is to spec.

`eig32_refined_adaptive(A, ...)` is the drop-in counterpart of
`eig32_refined` and returns (w, Q, T, hist, info) with info holding the
per-sweep diagnostics (||K||_2, ||K||_F/||L||_F, damping s) and the exit
reason.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .schur_refine import (HAVE_C, _lower_mask, _sylv_lower_c, sylv_lower,
                           block_bounds, schur_eigvals)

__all__ = ["refine_schur_adaptive", "eig32_refined_adaptive", "norm2_est"]


def norm2_est(K, iters=10, rng=None):
    """||K||_2 by power iteration on K^T K. An UNDER-estimate in principle,
    but ten iterations from a random start are within a few percent for the
    matrices here, and a trust region only needs the scale."""
    n = K.shape[1]
    rng = np.random.default_rng(0) if rng is None else rng
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    s = 0.0
    for _ in range(iters):
        y = K @ x
        s = np.linalg.norm(y)
        x = K.T @ y
        nx = np.linalg.norm(x)
        if nx == 0.0:
            return 0.0
        x /= nx
    return float(s)


def _solve_K(T_up, L, bounds):
    return _sylv_lower_c(T_up, L, bounds) if HAVE_C else sylv_lower(T_up, L, bounds)


def refine_schur_adaptive(A, Q, bounds, tol=1e-14, max_sweeps=8, tau=None,
                          mode="damp", grow_max=10.0, count=None):
    """Refine Schur vectors Q of A until ||L||_F/||A||_F < tol.

    Returns (Q, T, hist, info). hist[k] is the residual entering sweep k, and
    hist[-1] the residual at exit; len(hist) - 1 is the number of sweeps
    (Sylvester solves) spent. info: dict with 'sweeps', 'reason' in
    {'converged', 'max_sweeps', 'diverged'}, and per-sweep lists 'knorm2'
    (||K||_2 estimate), 'ratio' (||K||_F/||L||_F), 's' (damping applied).

    tau=None disables the trust region. grow_max: a sweep whose residual
    exceeds grow_max * previous (or goes non-finite) is counted as divergence
    and the loop stops (the caller may fall back); None disables the test.
    A sweep that merely fails to shrink the residual is NOT divergence:
    planted cond=1e2 n=150 measured 3.0e-7 -> 6.7e-7 -> 2.6e-10 -> 5.1e-14.
    """
    n = A.shape[0]
    eye = np.eye(n)
    mask = _lower_mask(n, bounds)
    nrm = np.linalg.norm(A, "fro")

    def polar_ns(Q):
        if count is not None:
            count["gemm"] += 2
        return Q @ (1.5 * eye - 0.5 * (Q.T @ Q))

    Q = polar_ns(Q)
    hist, kn, ratio, ss = [], [], [], []
    reason = "max_sweeps"
    T = Q.T @ (A @ Q)
    L = np.where(mask, T, 0.0)
    h = np.linalg.norm(L) / nrm
    hist.append(h)
    if count is not None:
        count["gemm"] += 2
    for sweep in range(max_sweeps):
        if h < tol:
            reason = "converged"
            break
        T_up = T - L
        K = _solve_K(T_up, L, bounds)
        if count is not None:
            count["sylv"] += 1
        if not np.all(np.isfinite(K)):
            reason = "diverged"
            break
        k2 = norm2_est(K)
        kn.append(k2)
        ratio.append(np.linalg.norm(K) / max(np.linalg.norm(L), 1e-300))
        s = 1.0
        if tau is not None and k2 > tau:
            if mode == "damp":
                s = tau / k2
                K = s * K
            elif mode == "cap":
                try:
                    U, sv, Vt = np.linalg.svd(K, full_matrices=False)
                except np.linalg.LinAlgError:     # K already astronomically large
                    reason = "diverged"
                    break
                K = (U * np.minimum(sv, tau)) @ Vt
                s = tau / k2
            else:
                raise ValueError(mode)
        ss.append(s)
        Q = polar_ns(Q @ (eye + (K - K.T)))
        if count is not None:
            count["gemm"] += 1
        T = Q.T @ (A @ Q)
        L = np.where(mask, T, 0.0)
        h_new = np.linalg.norm(L) / nrm
        if count is not None:
            count["gemm"] += 2
        hist.append(h_new)
        if not np.isfinite(h_new) or (grow_max is not None
                                      and h_new > grow_max * h and h_new > tol):
            reason = "diverged"
            h = h_new
            break
        h = h_new
    else:
        if h < tol:
            reason = "converged"
    info = {"sweeps": len(hist) - 1, "reason": reason, "knorm2": kn,
            "ratio": ratio, "s": ss}
    return Q, T, hist, info


def eig32_refined_adaptive(A, tol=1e-14, max_sweeps=8, tau=None, mode="damp",
                           grow_max=10.0, fallback=False, count=None):
    """fp32 sgees, then adaptive fp64 sweeps. Returns (w, Q, T, hist, info).

    With fallback=True, a refinement that exits with reason 'diverged' or
    'max_sweeps' is discarded and A is handed to fp64 dgees (scipy.linalg.
    schur); info['reason'] is then suffixed with '+fallback'."""
    A = np.asarray(A, dtype=np.float64)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q, T, hist, info = refine_schur_adaptive(
        A, Q32.astype(np.float64), bounds, tol=tol, max_sweeps=max_sweeps,
        tau=tau, mode=mode, grow_max=grow_max, count=count)
    if fallback and info["reason"] != "converged":
        T, Q = sla.schur(A)
        bounds = block_bounds(T)
        mask = _lower_mask(A.shape[0], bounds)
        hist = hist + [np.linalg.norm(np.where(mask, T, 0.0))
                       / np.linalg.norm(A, "fro")]
        info = dict(info, reason=info["reason"] + "+fallback")
    if not np.all(np.isfinite(T)):
        w = np.full(A.shape[0], np.nan + 0j)
    else:
        w = schur_eigvals(T, bounds)
    return w, Q, T, hist, info
