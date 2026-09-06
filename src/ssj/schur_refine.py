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

WHERE IT STANDS (OPTIMIZATION_LOG #44 and addendum). fp32 sgees is
1.66x-2.0x faster than dgees on this box (`refine_eig`'s docstring recorded
the opposite under the #41 packaging bug). The Sylvester solve is the whole
budget, and it had to go to C: the Python recursion is call-bound at 13-17
gemm-eq (n=1000); LAPACK's dtrsyl runs at ~0.16 GFLOP/s so the leaf work
dominates at EVERY leaf size, and OpenBLAS's level-3 dtrsyl3 measured slower
still. csrc/sylv_lower.c is the same recursion with a hand-written leaf
(`make -C csrc sylv_lower.so`; loaded via ctypes if present, else the Python
reference runs). Measured, min of 3 interleaved, fp64 accuracy asserted:

    Ginibre     vs dgeev+vectors   1.22x / 1.34x / 1.11x / 1.02x   n=250..1500
                vs dgees           0.81x / 1.21x / 1.01x / 0.88x
                vs dgeev (values)  0.58x / 0.74x / 0.78x / 0.64x

The first non-symmetric CPU win in this repository, for the problem dgeev+V
and dgees solve. For eigenvalues only, dgeev skips the Schur vectors and a
Schur-form method is structurally the wrong tool. Two sweeps are not enough
for near-symmetric input above n~500 (residual 8e-11); see below.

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

__all__ = ["eig32_refined", "eigvals32_refined", "refine_schur",
           "block_bounds", "sylv_lower", "HAVE_C"]

_dtrsyl = lapack.dtrsyl
LEAF = 48

# ---------------------------------------------------------------------------
# The same recursion in C (csrc/sylv_lower.c, `make -C csrc sylv_lower.so`),
# linked against NumPy's own OpenBLAS. Loaded if present; the Python recursion
# below is the fallback and the reference.
import ctypes as _ct
import os as _os

_lib = None
_so = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__)))), "csrc", "sylv_lower.so")
if _os.path.exists(_so):
    try:
        _lib = _ct.CDLL(_so)
        _lib.sylv_lower_c.restype = _ct.c_int64
        _lib.sylv_lower_c.argtypes = [
            _ct.c_int64, _ct.c_void_p, _ct.c_void_p, _ct.c_int64,
            _ct.c_void_p, _ct.c_int64, _ct.c_void_p]
    except OSError:                      # pragma: no cover
        _lib = None
HAVE_C = _lib is not None


C_LEAF = 8      # measured: cost falls monotonically with the leaf size once the
                # leaf solver is the hand-written one (2.8 gemm-eq at n=600)


def _sylv_lower_c(T_up, L, bounds, mask=None, leaf=None):
    """C path. L must be zero outside the block-strictly-lower part; the C
    code writes only that part, so -L doubles as the output buffer."""
    n = T_up.shape[0]
    Tf = np.asfortranarray(T_up, dtype=np.float64)
    K = np.array(-L, dtype=np.float64, order="F")
    bd = np.ascontiguousarray(bounds, dtype=np.int64)
    W = np.empty((n, n), dtype=np.float64, order="F")
    err = _lib.sylv_lower_c(n, Tf.ctypes.data, bd.ctypes.data, len(bd) - 1,
                            K.ctypes.data, C_LEAF if leaf is None else leaf,
                            W.ctypes.data)
    if err:
        raise np.linalg.LinAlgError(f"sylv_lower_c error {err}")
    return K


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


def refine_schur(A, Q, bounds, sweeps=2, count=None, sylv=None):
    """Refine Schur vectors Q of A. Returns (Q, T, hist) with hist the
    residual ||L||_F/||A||_F entering each sweep and at exit.

    `sylv(T_up, L, bounds) -> K` overrides the Sylvester solve (used by
    `schur_refine_par` to plug in the OpenMP variant); default is the C
    recursion if built, else the Python reference."""
    if sylv is None:
        sylv = _sylv_lower_c if HAVE_C else sylv_lower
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
        T_up = T - L
        K = sylv(T_up, L, bounds)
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


def eigvals32_refined(A, count=None):
    """Eigenvalues only: fp32 sgees, ONE fp64 sweep, then an O(n^2) correction
    in place of the second sweep.

    After one sweep the lower residual L is ~1e-11 but the diagonal blocks'
    eigenvalues are still off by ~1e-10, first order in L. The second sweep
    exists to remove that -- and it does so through a similarity whose effect
    on the DIAGONAL BLOCKS is known in closed form from the Sylvester solution
    K it computes anyway:

        (I+K)^-1 T (I+K) = T + [T, K] + O(K^2),
        [T, K]_II = (U K)_II - (K U)_II,     U = T - L (the block-upper part)

    and the lower part of that matrix is O(K^2). So the eigenvalues of the
    corrected blocks T_II + (UK - KU)_II are A's to O(K^2) ~ 1e-18, with no
    Q update, no polar, no final Q^T A Q: the second Sylvester solve plus n
    block-row dot products replaces five gemms. Measured against the two-
    sweep path: 4.5e-15 vs 4.7e-15 (Ginibre 300), 8.4e-15 vs 7.9e-15 (1000).
    Both commutator terms are required -- dropping (KU)_II, which is NOT zero
    because U_JI for J<I is the upper part, leaves the error at 1.7e-10.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    eye = np.eye(n)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    mask = _lower_mask(n, bounds)
    Q = Q32.astype(np.float64)
    Q = Q @ (1.5 * eye - 0.5 * (Q.T @ Q))
    T = Q.T @ (A @ Q)
    L = np.where(mask, T, 0.0)
    K = _sylv_lower_c(T - L, L, bounds) if HAVE_C else sylv_lower(T - L, L, bounds)
    Q = Q @ (eye + (K - K.T))
    Q = Q @ (1.5 * eye - 0.5 * (Q.T @ Q))
    T = Q.T @ (A @ Q)
    L = np.where(mask, T, 0.0)
    U = T - L
    K = _sylv_lower_c(U, L, bounds) if HAVE_C else sylv_lower(U, L, bounds)
    if count is not None:
        count["gemm"] += 9
        count["sylv"] += 2
    # Block-diagonal of (U K - K U), vectorized: the 1x1 blocks are a single
    # einsum; the 2x2 blocks are gathered and done as one batched einsum. A
    # per-block Python loop measured ~700 tiny matmuls per call and ate the
    # five gemms this path saves.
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
        r2 = np.stack([s2, s2 + 1], axis=1).ravel()            # rows of all 2x2
        U2, K2 = U[r2, :].reshape(-1, 2, n), K[r2, :].reshape(-1, 2, n)
        Uc, Kc = U[:, r2].reshape(n, -1, 2), K[:, r2].reshape(n, -1, 2)
        blk = (T[r2][:, r2].reshape(-1, 2, len(s2), 2)
               [np.arange(len(s2)), :, np.arange(len(s2)), :]
               + np.einsum("bin,nbj->bij", U2, Kc)
               - np.einsum("bin,nbj->bij", K2, Uc))
        ev = np.linalg.eigvals(blk)                              # batched 2x2
        w[r2] = ev.ravel()
    return w


def eig32_refined(A, sweeps=2, count=None, sylv=None):
    """Eigenvalues and a real Schur form of A: fp32 sgees, then `sweeps` fp64
    refinement sweeps. Returns (w, Q, T, hist). `sylv` as in `refine_schur`."""
    A = np.asarray(A, dtype=np.float64)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q, T, hist = refine_schur(A, Q32.astype(np.float64), bounds,
                              sweeps=sweeps, count=count, sylv=sylv)
    return schur_eigvals(T, bounds), Q, T, hist
