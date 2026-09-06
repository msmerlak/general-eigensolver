import numpy as np
import scipy.linalg as sla
import pytest

from ssj.schur_refine import (eig32_refined, block_bounds, sylv_lower,
                              _lower_mask)


def _matched(w, v, nrm):
    v = list(np.asarray(v, dtype=complex))
    tot = 0.0
    for x in np.asarray(w, dtype=complex):
        d = np.abs(x - np.array(v))
        i = int(np.argmin(d))
        tot = max(tot, float(d[i]))
        v.pop(i)
    return tot / nrm


def _ginibre(n, s=2):
    return np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)


def _near_sym(n, s=2, k=0.05):
    W = np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)
    return (W + W.T) / 2 + k * (W - W.T) / 2


def test_block_bounds_match_complex_pair_count():
    A = _ginibre(80)
    T, _ = sla.schur(A)
    b = block_bounds(T)
    n2 = sum(1 for x, y in zip(b[:-1], b[1:]) if y - x == 2)
    assert n2 == int((np.abs(np.linalg.eigvals(A).imag) > 0).sum()) // 2
    assert b[-1] == 80


def test_sylv_lower_against_dense_solve():
    n = 24
    A = _ginibre(n, s=n)
    T0, Q0 = sla.schur(A)
    bounds = block_bounds(T0)
    Qp, _ = np.linalg.qr(Q0 + 1e-3 * np.random.default_rng(1)
                         .standard_normal((n, n)))
    T = Qp.T @ A @ Qp
    mask = _lower_mask(n, bounds)
    L = np.where(mask, T, 0.0)
    Tc = np.where(mask, 0.0, T)
    idx = np.argwhere(mask)
    M = np.zeros((len(idx), len(idx)))
    for c, (i, j) in enumerate(idx):
        E = np.zeros((n, n))
        E[i, j] = 1.0
        M[:, c] = (Tc @ E - E @ Tc)[mask]
    Kb = np.zeros((n, n))
    Kb[mask] = np.linalg.solve(M, -L[mask])
    K = sylv_lower(Tc, L, bounds)
    assert np.linalg.norm(K - Kb) < 1e-12 * max(1.0, np.linalg.norm(Kb))


def test_c_path_matches_python():
    import ssj.schur_refine as S
    if not S.HAVE_C:
        pytest.skip("csrc/sylv_lower.so not built")
    n = 200
    A = _ginibre(n, s=5)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q = Q32.astype(float)
    T = Q.T @ A @ Q
    mask = _lower_mask(n, bounds)
    L = np.where(mask, T, 0.0)
    Kp = sylv_lower(T - L, L, bounds)
    for leaf in (4, 8, 32):
        Kc = S._sylv_lower_c(T - L, L, bounds, leaf=leaf)
        assert np.linalg.norm(Kc - Kp) < 1e-12 * np.linalg.norm(Kp)
        # nothing written outside the block-strictly-lower part
        assert np.abs(np.where(mask, 0.0, Kc)).max() == 0.0


@pytest.mark.parametrize("mk", [_ginibre, _near_sym])
def test_c2_path_matches_python(mk):
    import ssj.schur_refine_fast as F
    if not F.HAVE_C2:
        pytest.skip("csrc/sylv_lower2.so not built")
    n = 210
    A = mk(n, s=7)
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q = Q32.astype(float)
    T = Q.T @ A @ Q
    mask = _lower_mask(n, bounds)
    L = np.where(mask, T, 0.0)
    Kp = sylv_lower(T - L, L, bounds)
    for flags in (1, 2, 3):
        for leaf in (4, 16, 48):
            Kc = F._sylv_lower_c2(T - L, L, bounds, leaf=leaf, flags=flags)
            assert np.linalg.norm(Kc - Kp) < 1e-12 * np.linalg.norm(Kp)
            assert np.abs(np.where(mask, 0.0, Kc)).max() == 0.0
    w, Qr, Tr, hist = F.eig32_refined_fast(A, sweeps=2)
    assert hist[-1] < 1e-12
    assert _matched(w, np.linalg.eigvals(A), np.linalg.norm(A, 2)) < 1e-11


@pytest.mark.parametrize("mk", [_ginibre, _near_sym])
@pytest.mark.parametrize("n", [120, 300])
def test_two_sweeps_reach_fp64(mk, n):
    A = mk(n)
    nrm = np.linalg.norm(A, 2)
    w, Q, T, hist = eig32_refined(A, sweeps=2)
    assert hist[0] > 1e-8                       # the fp32 start is coarse
    assert hist[-1] < 1e-12                     # the refined form is fp64
    assert np.linalg.norm(Q.T @ Q - np.eye(n), 2) < 1e-12
    assert _matched(w, np.linalg.eigvals(A), nrm) < 1e-11
    # and the Schur form is a genuine similarity of A
    assert np.linalg.norm(Q @ T @ Q.T - A, "fro") < 1e-12 * np.linalg.norm(A, "fro")


@pytest.mark.parametrize("n", [120, 300])
def test_eigvals_one_sweep_plus_correction_matches_two_sweeps(n):
    from ssj.schur_refine import eigvals32_refined
    A = _ginibre(n, s=3)
    nrm = np.linalg.norm(A, 2)
    wref = np.linalg.eigvals(A)
    w1 = eigvals32_refined(A)
    w2, _, _, _ = eig32_refined(A, sweeps=2)
    assert _matched(w1, wref, nrm) < 1e-13
    assert _matched(w1, w2, nrm) < 1e-13


def test_quadratic_per_sweep_on_ginibre():
    A = _ginibre(200)
    _, _, _, hist = eig32_refined(A, sweeps=2)
    # each sweep should square the residual (to within roundoff at the end)
    assert hist[1] < 1e-3 * hist[0]
    assert hist[2] < 1e-3 * hist[1] or hist[2] < 5e-15
