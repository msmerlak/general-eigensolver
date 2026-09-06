"""Candidate Sylvester kernel (csrc/sylv_lower2.c) wired side by side with the
shipped one in `ssj.schur_refine`. Same contract as `_sylv_lower_c`; the
solver entry points here are copies of `refine_schur` / `eig32_refined` with
the kernel swapped, so the two can be raced in one process.

Build: `make -C csrc sylv_lower2.so`. See the C file's header for what changed
and OPTIMIZATION_LOG for the measurements.
"""
from __future__ import annotations

import ctypes as _ct
import os as _os

import numpy as np
import scipy.linalg as sla

from ssj.schur_refine import (block_bounds, _lower_mask, schur_eigvals,
                              sylv_lower)

__all__ = ["HAVE_C2", "_sylv_lower_c2", "refine_schur_fast",
           "eig32_refined_fast", "set_flags"]

_lib = None
_so = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__)))), "csrc", "sylv_lower2.so")
if _os.path.exists(_so):
    try:
        _lib = _ct.CDLL(_so)
        _lib.sylv_lower_c2.restype = _ct.c_int64
        _lib.sylv_lower_c2.argtypes = [
            _ct.c_int64, _ct.c_void_p, _ct.c_void_p, _ct.c_int64,
            _ct.c_void_p, _ct.c_int64, _ct.c_void_p]
        _lib.sylv2_set_flags.argtypes = [_ct.c_int64]
        _lib.sylv2_get_flags.restype = _ct.c_int64
    except OSError:                      # pragma: no cover
        _lib = None
HAVE_C2 = _lib is not None

C2_LEAF = 16    # see the bench: the new leaf's cost per flop is ~10x lower,
                # so the optimum moved up from 8


def set_flags(f):
    """bit 0: new leaf; bit 1: block-lower-only restricted updates."""
    _lib.sylv2_set_flags(int(f))


def _sylv_lower_c2(T_up, L, bounds, leaf=None, flags=None):
    n = T_up.shape[0]
    Tf = np.asfortranarray(T_up, dtype=np.float64)
    K = np.array(-L, dtype=np.float64, order="F")
    bd = np.ascontiguousarray(bounds, dtype=np.int64)
    W = np.empty((n, n), dtype=np.float64, order="F")
    if flags is not None:
        old = _lib.sylv2_get_flags()
        _lib.sylv2_set_flags(int(flags))
    err = _lib.sylv_lower_c2(n, Tf.ctypes.data, bd.ctypes.data, len(bd) - 1,
                             K.ctypes.data, C2_LEAF if leaf is None else leaf,
                             W.ctypes.data)
    if flags is not None:
        _lib.sylv2_set_flags(old)
    if err:
        raise np.linalg.LinAlgError(f"sylv_lower_c2 error {err}")
    return K


def _solve(T_up, L, bounds):
    return _sylv_lower_c2(T_up, L, bounds) if HAVE_C2 else sylv_lower(T_up, L, bounds)


def refine_schur_fast(A, Q, bounds, sweeps=2, count=None):
    n = A.shape[0]
    eye = np.eye(n)
    mask = _lower_mask(n, bounds)
    nrm = np.linalg.norm(A, "fro")

    def polar_ns(Q):
        if count is not None:
            count["gemm"] += 2
        return Q @ (1.5 * eye - 0.5 * (Q.T @ Q))

    Q = polar_ns(Q)
    hist = []
    for _ in range(sweeps):
        T = Q.T @ (A @ Q)
        L = np.where(mask, T, 0.0)
        hist.append(np.linalg.norm(L) / nrm)
        if count is not None:
            count["gemm"] += 2
        K = _solve(T - L, L, bounds)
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


def eig32_refined_fast(A, sweeps=2, count=None):
    A = np.asarray(A, dtype=np.float64)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q, T, hist = refine_schur_fast(A, Q32.astype(np.float64), bounds,
                                   sweeps=sweeps, count=count)
    return schur_eigvals(T, bounds), Q, T, hist
