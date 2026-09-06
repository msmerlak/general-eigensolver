import numpy as np
import pytest

from ssj.schur_refine import eig32_refined
from ssj.schur_refine_adaptive import eig32_refined_adaptive, norm2_est


def _matched(w, v, nrm):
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


def _ginibre(n, s=2):
    return np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)


def _near_sym(n, s=2, k=0.05):
    W = np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)
    return (W + W.T) / 2 + k * (W - W.T) / 2


def _planted(n, cond, s=2):
    rng = np.random.default_rng(s)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    W, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V = (U * np.geomspace(1.0, cond, n)) @ W.T
    d = np.concatenate([rng.uniform(-1.5, -0.5, n // 2),
                        rng.uniform(0.5, 1.5, n - n // 2)])
    rng.shuffle(d)
    return np.linalg.solve(V.T, (V * d).T).T


def test_norm2_est_close_to_svd():
    K = np.tril(_ginibre(90), -1)
    exact = np.linalg.norm(K, 2)
    est = norm2_est(K, iters=10)
    assert est <= exact * (1 + 1e-12)
    assert est > 0.9 * exact


@pytest.mark.parametrize("mk", [_ginibre, _near_sym])
def test_adaptive_matches_baseline_on_easy_input(mk):
    """Where two sweeps suffice the adaptive loop must spend exactly two and
    return the same Schur form as the shipped fixed-count refiner."""
    A = mk(130)
    nrm = np.linalg.norm(A, 2)
    wb, Qb, Tb, hb = eig32_refined(A, sweeps=2)
    wc, Qc, Tc, hc, info = eig32_refined_adaptive(A)
    assert info["reason"] == "converged" and info["sweeps"] == 2
    assert np.allclose(hb, hc)
    assert np.array_equal(Qb, Qc)          # identical arithmetic, identical Q
    assert hc[-1] < 1e-12
    assert _matched(wc, np.linalg.eigvals(A), nrm) < 1e-11


def test_adaptive_takes_extra_sweeps_where_two_are_short():
    """planted cond(V)=1e2 n=150: the shipped two sweeps stop at ~1e-10; the
    adaptive loop continues to fp64 (measured 3 sweeps)."""
    A = _planted(150, 1e2)
    nrm = np.linalg.norm(A, 2)
    _, _, _, hb = eig32_refined(A, sweeps=2)
    wc, Qc, Tc, hc, info = eig32_refined_adaptive(A)
    assert hb[-1] > 1e-12                  # the baseline is not to spec here
    assert info["reason"] == "converged" and 3 <= info["sweeps"] <= 8
    assert hc[-1] < 1e-12
    assert _matched(wc, np.linalg.eigvals(A), nrm) < 1e-11
    assert np.linalg.norm(Qc @ Tc @ Qc.T - A, "fro") < 1e-12 * np.linalg.norm(A, "fro")


def test_divergence_is_detected_and_fallback_is_to_spec():
    """planted cond(V)=1e3 n=150 diverges (||K||_2 = 0.6 on the first
    sweep); the detector must stop early, and fallback must hand back an
    fp64 Schur form."""
    A = _planted(150, 1e3)
    nrm = np.linalg.norm(A, 2)
    w, Q, T, hist, info = eig32_refined_adaptive(A)
    assert info["reason"] == "diverged"
    assert info["sweeps"] <= 3
    assert np.all(np.isfinite(T))          # stopped before overflow
    w, Q, T, hist, info = eig32_refined_adaptive(A, fallback=True)
    assert info["reason"].endswith("+fallback")
    assert hist[-1] < 1e-12
    assert _matched(w, np.linalg.eigvals(A), nrm) < 1e-11
    assert np.linalg.norm(Q @ T @ Q.T - A, "fro") < 1e-12 * np.linalg.norm(A, "fro")


def test_trust_region_bounds_the_step_but_does_not_converge():
    """The damped step keeps K bounded on the divergent case, but the
    measured outcome is stagnation, not convergence -- the record of the
    refuted idea, kept as a test so a future change that DOES rescue this
    case is noticed."""
    A = _planted(150, 1e3)
    w, Q, T, hist, info = eig32_refined_adaptive(A, tau=0.05, mode="damp",
                                                 grow_max=None, max_sweeps=4)
    assert all(s <= 1.0 for s in info["s"]) and info["s"][0] < 1.0
    assert np.all(np.isfinite(hist)) and hist[-1] < 1e-3
    assert hist[-1] > 1e-12


def test_exit_criterion_implies_eigenvalue_spec():
    """Verifier-found defect (#46): tol=1e-12 on the residual declared
    convergence after 2 sweeps on near-symmetric input while the eigenvalue
    error was 1.6e-11..7.3e-11 (error ~ 100-450x the residual). With the
    default tightened to 1e-14 a third sweep is taken and the spec holds."""
    import numpy as np
    from ssj.schur_refine_adaptive import eig32_refined_adaptive
    for n, s in ((250, 4), (300, 3), (300, 6)):
        W = np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)
        A = (W + W.T) / 2 + 0.1 * (W - W.T) / 2
        nrm = np.linalg.norm(A, 2)
        w, Q, T, hist, info = eig32_refined_adaptive(A)
        ref = list(np.linalg.eigvals(A))
        err = 0.0
        for x in w:
            d = np.abs(x - np.array(ref)); i = int(np.argmin(d))
            err = max(err, float(d[i])); ref.pop(i)
        assert err / nrm < 1e-11, (n, s, err / nrm, hist)
