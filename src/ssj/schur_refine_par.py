"""OpenMP-task variant of the C Sylvester solve behind `ssj.schur_refine`.

Loads csrc/sylv_lower_par.so (`make -C csrc sylv_lower_par.so`, built with
-fopenmp) next to, not instead of, the serial csrc/sylv_lower.so, so the two
can be raced in one process. See csrc/sylv_lower_par.c for the DAG: the
diagonal sub-problems of the block-lower recursion fork as tasks, and the
(2,1) Sylvester uses a 2x2 grid split (X21, then X11 || X22, then X12).

Two ways of living with OpenBLAS's own thread pool inside OpenMP tasks:

    blas_mode=0   leave OpenBLAS multithreaded; tasks only at the top levels
    blas_mode=1   OpenBLAS pinned to 1 thread for the duration of the call
                  (restored on exit); tasks to any depth

`sylv_lower_c_par` returns K exactly as `schur_refine._sylv_lower_c` does;
`eig32_refined_par` is `schur_refine.eig32_refined` with this solve plugged
in through its `sylv=` hook.
"""
from __future__ import annotations

import ctypes as _ct
import os as _os

import numpy as np

from . import schur_refine as _S

__all__ = ["sylv_lower_c_par", "eig32_refined_par", "refine_schur_par",
           "HAVE_C_PAR", "last_stats", "blas_threads"]

_lib = None
_so = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__)))), "csrc", "sylv_lower_par.so")
if _os.path.exists(_so):
    try:
        _lib = _ct.CDLL(_so)
        _lib.sylv_lower_c_par.restype = _ct.c_int64
        _lib.sylv_lower_c_par.argtypes = [
            _ct.c_int64, _ct.c_void_p, _ct.c_void_p, _ct.c_int64,
            _ct.c_void_p, _ct.c_int64, _ct.c_void_p,
            _ct.c_int64, _ct.c_int64, _ct.c_int64, _ct.c_void_p]
        _lib.scipy_openblas_get_num_threads64_.restype = _ct.c_int
        _lib.scipy_openblas_get_num_threads64_.argtypes = []
        _lib.scipy_openblas_set_num_threads64_.restype = None
        _lib.scipy_openblas_set_num_threads64_.argtypes = [_ct.c_int]
    except (OSError, AttributeError):        # pragma: no cover
        _lib = None
HAVE_C_PAR = _lib is not None

# Defaults chosen by measurement (see OPTIMIZATION_LOG idea 4).
PAR_DEPTH = 4
BLAS_MODE = 1
NTHREADS = 0

last_stats = {"tasks": 0, "omp_threads": 0, "blas_threads_inside": 0,
              "blas_parallel_model": 0}


def blas_threads():
    """OpenBLAS's current thread count, read through the loaded library."""
    return int(_lib.scipy_openblas_get_num_threads64_()) if HAVE_C_PAR else -1


def sylv_lower_c_par(T_up, L, bounds, mask=None, leaf=None, par_depth=None,
                     blas_mode=None, nthreads=None):
    """Block-strictly-lower K with (T_up K - K T_up)_lower = -L, in parallel.
    Same contract as `schur_refine._sylv_lower_c`."""
    n = T_up.shape[0]
    Tf = np.asfortranarray(T_up, dtype=np.float64)
    K = np.array(-L, dtype=np.float64, order="F")
    bd = np.ascontiguousarray(bounds, dtype=np.int64)
    W = np.empty((n, n), dtype=np.float64, order="F")
    stats = np.zeros(4, dtype=np.int64)
    err = _lib.sylv_lower_c_par(
        n, Tf.ctypes.data, bd.ctypes.data, len(bd) - 1, K.ctypes.data,
        _S.C_LEAF if leaf is None else leaf, W.ctypes.data,
        PAR_DEPTH if par_depth is None else par_depth,
        BLAS_MODE if blas_mode is None else blas_mode,
        NTHREADS if nthreads is None else nthreads,
        stats.ctypes.data)
    last_stats.update(tasks=int(stats[0]), omp_threads=int(stats[1]),
                      blas_threads_inside=int(stats[2]),
                      blas_parallel_model=int(stats[3]))
    if err:
        raise np.linalg.LinAlgError(f"sylv_lower_c_par error {err}")
    return K


def refine_schur_par(A, Q, bounds, sweeps=2, count=None, **kw):
    sylv = (lambda T_up, L, b: sylv_lower_c_par(T_up, L, b, **kw))
    return _S.refine_schur(A, Q, bounds, sweeps=sweeps, count=count, sylv=sylv)


def eig32_refined_par(A, sweeps=2, count=None, **kw):
    """`schur_refine.eig32_refined` with the OpenMP Sylvester."""
    sylv = (lambda T_up, L, b: sylv_lower_c_par(T_up, L, b, **kw))
    return _S.eig32_refined(A, sweeps=sweeps, count=count, sylv=sylv)
