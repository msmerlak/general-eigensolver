"""fp32 LAPACK Schur form + fp64 orthogonal refinement, in real arithmetic.

The non-symmetric analogue of `purify_eigh`'s architecture (cheap coarse
solve + refinement ladder), found in OPTIMIZATION_LOG #44. The symmetric ladder fails
on non-symmetric input because it re-orthonormalizes EIGENVECTORS, which are
not orthogonal (#24). The real SCHUR form A = Q T Q^T is orthogonal by
definition, so refine that instead:

    T = Q^T A Q,   L = the part of T below its diagonal blocks
    find block-strictly-lower K with   (T_up K - K T_up)_lower = -L
    Q <- polar( Q (I + K - K^T) )

(I + K - K^T) is a rotation to second order and zeroes L to O(||K||^2), so
each sweep squares the residual. Measured on Ginibre n=300/600 from an fp32
`sgees` start: 1.4e-06 -> 1.8e-11 -> 9.1e-16 in two sweeps, with
||Q^T Q - I|| = 1.5e-15 and eigenvalues within 5e-15 of dgeev's.

The 2x2 diagonal blocks of a real Schur form are ATOMIC -- a complex pair
cannot be separated by a real rotation -- so K vanishes inside them and their
subdiagonal is structure, not error. Block boundaries come from the fp32
form and are kept fixed.

Four things that each cost a failed run to learn (all measured):

  * THE OPERATOR MUST USE T_up, NOT T. T = T_up + L and (L K - K L) is second
    order, so dropping it is correct -- and it is also mechanically required:
    LAPACK's dtrsyl detects 2x2 blocks by a nonzero subdiagonal, and every
    subdiagonal of the perturbed T is nonzero, so passing T makes it read the
    whole matrix as 2x2 blocks and return ||K|| = 1.3e3 for ||L|| = 5e-3.
  * THE fp32 Q IS ORTHOGONAL ONLY TO ~1e-5. Q^T A Q is a similarity only for
    orthogonal Q, so it must be polished before the first sweep; without that
    the reported residual fell to 8.5e-16 while the true one was 1.1e-6.
  * POLAR EVERY SWEEP. Q(I + Ks) has defect ~||K||^2; letting it accumulate
    and polishing once at the end applies a SYMMETRIC correction, which is not
    a rotation and puts ~||E|| ||T|| back below the diagonal.
  * THE "COUPLING OVER GAP" SHORTCUT DIVERGES. K_ij = -L_ij/(t_i - t_j) -- the
    IPT/SSJ step -- drops the (U K - K U) terms, U = strict-upper(T), which are
    O(||U|| ||K||); for Ginibre ||U||_F ~ ||A||_F/sqrt(2) against gaps ~1/n.
    Measured: 1.6e-3 -> 1.6e-3 -> 2.1e-3 -> 2.4e-3. The full triangular
    Sylvester solve is not optional on non-normal input.

WHERE IT STANDS. fp32 sgees is 1.66x-2.0x faster than dgees on this box
(#44 re-measured this; `refine_eig`'s docstring recorded the opposite under
the #41 packaging bug). The refinement budget to beat dgeev is therefore ~33
gemm-equivalents, and two sweeps need ~9 gemms plus two Sylvester solves. In
this Python implementation the recursive Sylvester costs 13-17 gemm-eq at
n=1000 -- ~90% call overhead over n^3/3 flops -- so the whole solver LOSES,
0.35x-0.60x of dgeev. With the same recursion in C at gemm rate the model
says 1.1x dgeev (eigenvalues), 1.3x dgees, 1.4x dgeev with vectors. That is
the first non-symmetric CPU architecture in this repository whose model beats
LAPACK; it is not yet a measured win.

NOT YET ROBUST ON HIGHLY NON-NORMAL INPUT. Schur vectors are 1/sep-sensitive,
and for cond(V) = 100 the fp32 vectors sit 0.1 away from the fp64 ones despite
a 1e-7 residual; ||K||/||L|| measured 2.8e5, the linearization breaks, and the
sweep diverges at n=600. A trust region on K (the SSJ saturation, applied
here for the reason SSJ needed it) is the obvious next step and is untested.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack

__all__ = ["eig32_refined", "refine_schur", "block_bounds", "sylv_lower"]

_dtrsyl = lapack.dtrsyl
LEAF = 48


def block_bounds(T, tol=0.0):
    """Boundaries of the diagonal blocks of a real quasi-triangular T."""
    n = T.shape[0]
    b = [0]
    i = 0
    while i < n:
        i += 2 if (i + 1 < n and abs(T[i + 1, i]) > tol) else 1
        b.append(i)
    return b


def _mid(bounds):
    k = len(bounds) - 1
    return bounds[k // 2] if k > 1 else None


def _sylv(A, B, C, ba, bb):
    """X with A X - X B = C; A, B quasi-upper-triangular with block bounds
    ba, bb. Recursive; every operation above the leaves is a gemm."""
    m, k = A.shape[0], B.shape[0]
    if (m <= LEAF and k <= LEAF) or (len(ba) <= 2 and len(bb) <= 2):
        X, scale, info = _dtrsyl(A, B, C, isgn=-1)
        if info < 0:
            raise np.linalg.LinAlgError(f"dtrsyl info={info}")
        return X / scale
    if len(ba) > 2 and (m >= k or len(bb) <= 2):
        p = _mid(ba)
        i = ba.index(p)
        X2 = _sylv(A[p:, p:], B, C[p:], [x - p for x in ba[i:]], bb)
        X1 = _sylv(A[:p, :p], B, C[:p] - A[:p, p:] @ X2, ba[:i + 1], bb)
        return np.vstack([X1, X2])
    q = _mid(bb)
    j = bb.index(q)
    X1 = _sylv(A, B[:q, :q], C[:, :q], ba, bb[:j + 1])
    X2 = _sylv(A, B[q:, q:], C[:, q:] + X1 @ B[:q, q:], ba,
               [x - q for x in bb[j:]])
    return np.hstack([X1, X2])


def _lower_mask(n, bounds):
    """True strictly below the diagonal BLOCKS."""
    M = np.tri(n, k=-1, dtype=bool)
    for a, b in zip(bounds[:-1], bounds[1:]):
        M[a:b, a:b] = False
    return M


def sylv_lower(T_up, L, bounds):
    """Block-strictly-lower K with (T_up K - K T_up)_lower = -L.

    Split at a block boundary: the (2,1) block is a standard Sylvester
    equation, and the diagonal blocks recurse with gemm-updated right-hand
    sides. Verified against a dense solve of the same linear system to 3e-18.
    """
    n = T_up.shape[0]
    K = np.zeros_like(T_up)
    if len(bounds) <= 2:
        return K
    m = _mid(bounds)
    i = bounds.index(m)
    b1, b2 = bounds[:i + 1], [x - m for x in bounds[i:]]
    T11, T12, T22 = T_up[:m, :m], T_up[:m, m:], T_up[m:, m:]
    K21 = _sylv(T22, T11, -L[m:, :m], b2, b1)
    K[m:, :m] = K21
    L11 = L[:m, :m] + np.where(_lower_mask(m, b1), T12 @ K21, 0.0)
    L22 = L[m:, m:] - np.where(_lower_mask(n - m, b2), K21 @ T12, 0.0)
    K[:m, :m] = sylv_lower(T11, L11, b1)
    K[m:, m:] = sylv_lower(T22, L22, b2)
    return K


def refine_schur(A, Q, bounds, sweeps=2, count=None):
    """Refine Schur vectors Q of A. Returns (Q, T, hist) with hist the
    residual ||L||_F/||A||_F entering each sweep and at exit."""
    n = A.shape[0]
    eye = np.eye(n)
    mask = _lower_mask(n, bounds)
    nrm = np.linalg.norm(A, "fro")

    def polar_ns(Q):
        if count is not None:
            count["gemm"] += 2
        return Q @ (1.5 * eye - 0.5 * (Q.T @ Q))

    Q = polar_ns(Q)                       # an fp32 Q is orthogonal to ~1e-5
    hist = []
    for _ in range(sweeps):
        T = Q.T @ (A @ Q)
        L = np.where(mask, T, 0.0)
        hist.append(np.linalg.norm(L) / nrm)
        if count is not None:
            count["gemm"] += 2
        K = sylv_lower(np.where(mask, 0.0, T), L, bounds)
        if count is not None:
            count["sylv"] += 1
        Q = polar_ns(Q @ (eye + (K - K.T)))
        if count is not None:
            count["gemm"] += 1
    T = Q.T @ (A @ Q)
    hist.append(np.linalg.norm(np.where(mask, T, 0.0)) / nrm)
    if count is not None:
        count["gemm"] += 2
    return Q, T, hist


def schur_eigvals(T, bounds):
    w = np.empty(T.shape[0], dtype=complex)
    for a, b in zip(bounds[:-1], bounds[1:]):
        w[a:b] = T[a, a] if b - a == 1 else np.linalg.eigvals(T[a:b, a:b])
    return w


def eig32_refined(A, sweeps=2, count=None):
    """Eigenvalues and a real Schur form of A: fp32 sgees, then `sweeps` fp64
    refinement sweeps. Returns (w, Q, T, hist)."""
    A = np.asarray(A, dtype=np.float64)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q, T, hist = refine_schur(A, Q32.astype(np.float64), bounds,
                              sweeps=sweeps, count=count)
    return schur_eigvals(T, bounds), Q, T, hist
