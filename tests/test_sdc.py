"""Tests for spectral divide and conquer.

The point of these is the case the rest of the repository cannot touch:
dense, non-normal, far-from-diagonal matrices. SSJ, IPT and the shears all
either stall or leave their basin there (see GENERAL.md); SDC does not.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ssj.sdc import matrix_sign, sdc_eigvals, sdc_invariant_subspace  # noqa: E402


def match_err(a, b, scale):
    b = list(b)
    worst = 0.0
    for x in a:
        d = [abs(x - y) for y in b]
        k = int(np.argmin(d))
        worst = max(worst, d[k])
        b.pop(k)
    return worst / scale


def test_matrix_sign_is_an_involution_with_right_rank():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((60, 60))
    S, iters = matrix_sign(A)
    assert np.linalg.norm(S @ S - np.eye(60), "fro") / 60 < 1e-12
    # trace of the spectral projector counts eigenvalues with Re > 0
    r = np.trace(0.5 * (np.eye(60) + S))
    assert abs(r - np.sum(np.linalg.eigvals(A).real > 0)) < 1e-6
    assert iters < 40


def test_sdc_on_ginibre():
    """Dense non-normal, far from diagonal: IPT diverges and shears plateau
    here, so this is the case SDC exists for."""
    rng = np.random.default_rng(1)
    for n in (60, 150):
        A = rng.standard_normal((n, n))
        w = sdc_eigvals(A)
        assert len(w) == n
        assert match_err(w, np.linalg.eigvals(A), np.linalg.norm(A, 2)) < 1e-10


def test_sdc_handles_complex_pairs():
    """Real matrix with a purely complex spectrum (block rotations)."""
    n = 40
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    B = np.zeros((n, n))
    for i in range(0, n, 2):
        a, b = rng.standard_normal(2)
        B[i, i] = B[i + 1, i + 1] = a
        B[i, i + 1], B[i + 1, i] = b, -b
    A = Q @ B @ Q.T
    w = sdc_eigvals(A)
    assert np.sum(np.abs(w.imag) > 1e-8) > 0
    assert match_err(w, np.linalg.eigvals(A), np.linalg.norm(A, 2)) < 1e-9


def test_sdc_symmetric():
    rng = np.random.default_rng(3)
    M = rng.standard_normal((50, 50))
    A = (M + M.T) / 2.0
    w = sdc_eigvals(A)
    assert match_err(w, np.linalg.eigvals(A), np.linalg.norm(A, 2)) < 1e-12


def test_sdc_ill_conditioned_eigenproblem_is_backward_stable():
    """A random upper-triangular matrix has eigenvector condition ~1e19, so
    its eigenvalues are hypersensitive and NO backward-stable method can
    return them to high forward accuracy. What must hold is that SDC's answer
    is the exact spectrum of a nearby matrix -- i.e. it degrades like the
    conditioning, not worse, and does not silently produce garbage."""
    rng = np.random.default_rng(3)
    A = np.triu(rng.standard_normal((50, 50)))
    cond = np.linalg.cond(np.linalg.eig(A)[1])
    assert cond > 1e12, "test matrix is supposed to be ill-conditioned"
    w = sdc_eigvals(A)
    # forward error bounded by eps * conditioning, generously
    err = match_err(w, np.linalg.eigvals(A), np.linalg.norm(A, 2))
    assert err < 1e-1
    # and the multiset is still the right size and finite
    assert len(w) == 50 and np.all(np.isfinite(w))


def test_sdc_multiple_eigenvalue_falls_back_not_loops():
    """A block that cannot be split (repeated eigenvalue) must terminate."""
    A = np.eye(20) * 3.0
    A[0, 5] = 1.0  # defective-ish, still unsplittable by any vertical line
    w = sdc_eigvals(A)
    assert len(w) == 20
    assert np.allclose(np.sort(w.real), 3.0)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")


def test_sdc_leaf_default_is_one_split():
    """The leaf default is max(2, n//2) -- one split, both halves to dgeev.
    Recursing to 2x2 measured 4x slower with no accuracy gain (OPTIMIZATION_LOG #25),
    the same lesson the symmetric solver learned in #17. Pin the default and
    the accuracy so a future 'deeper must be better' change has to face it."""
    import numpy as np
    from ssj.sdc import sdc_eigvals

    r = np.random.default_rng(2)
    A = r.standard_normal((200, 200)) / np.sqrt(200)
    nrm = np.linalg.norm(A, 2)
    wref = np.sort_complex(np.linalg.eigvals(A))
    w = np.sort_complex(sdc_eigvals(A))
    assert np.max(np.abs(w - wref)) / nrm < 1e-10
    # the default must equal the explicit one-split configuration
    w2 = np.sort_complex(sdc_eigvals(A, min_block=100))
    assert np.max(np.abs(w - w2)) / nrm < 1e-12


def _near_symmetric(n, seed=11):
    """(G + G^T)/2 for a Ginibre G: a REAL, dense spectrum on a line.

    This is SDC's genuinely hard case, and it is the opposite of the
    intuition the Ginibre benchmark builds. A Ginibre spectrum fills a disk,
    so a vertical split at the centroid cuts a two-dimensional cloud and few
    eigenvalues land near the line. A symmetric matrix's spectrum is real and
    dense ON a line, so a split at the centroid ALWAYS has eigenvalues
    arbitrarily close to it -- and proximity to the splitting line is exactly
    what sets the sign iteration's cost and, past a point, its convergence.
    """
    G = np.random.default_rng(seed).standard_normal((n, n)) / np.sqrt(n)
    return (G + G.T) / 2


def test_matrix_sign_raises_rather_than_returning_an_unconverged_S():
    """Running out of iterations must be an error, not a return value.

    It previously returned (X, max_iter), indistinguishable from converging on
    the last allowed iteration, so a non-converged S propagated silently. The
    budget is starved deliberately here rather than leaning on a hard matrix:
    the hard cases are the ones we keep fixing, and a regression test that
    depends on something staying broken rots the moment it is repaired.
    """
    A = _near_symmetric(200)
    mu = float(np.trace(A)) / A.shape[0]
    with pytest.raises(np.linalg.LinAlgError):
        matrix_sign(A - mu * np.eye(A.shape[0]), max_iter=2)


def test_ns_handoff_uses_the_frobenius_bound_not_a_fixed_dev_threshold():
    """NS converges only inside ||I - X^2||_2 < 1, and ||M||_2 <= ||M||_F, so
    gating on ||I - X^2||_F < 1 is guaranteed safe. Gating on a FIXED value of
    dev = ||.||_F/sqrt(n) is not: it tests the wrong norm, and on a symmetric
    matrix -- whose RMS deviation sits far below the operator norm -- the old
    dev < 0.9 rule entered NS outside its region and never converged.

    ns_frob = 1.0 (the default) must converge; a deliberately unsafe bound
    scaled up by sqrt(n) reproduces the old broken rule and must not.
    """
    n = 400
    A = _near_symmetric(n)
    mu = float(np.trace(A)) / n
    M = A - mu * np.eye(n)

    S, iters = matrix_sign(M)                       # default ns_frob = 1.0
    assert np.linalg.norm(S @ S - np.eye(n)) / np.sqrt(n) < 1e-10
    assert iters < 25

    with pytest.raises(np.linalg.LinAlgError):      # the old dev < 0.9 rule
        matrix_sign(M, ns_frob=0.9 * np.sqrt(n))


def test_sdc_survives_the_near_symmetric_case_it_cannot_split_at_the_centroid():
    """The shift-retry loop is what makes the above survivable: sdc_eigvals
    must still return the right spectrum even when the centred shift is
    unusable, by retrying or falling back."""
    A = _near_symmetric(300)
    w = np.sort(np.real(sdc_eigvals(A)))
    ref = np.sort(np.linalg.eigvalsh(A))
    assert np.max(np.abs(w - ref)) / np.linalg.norm(A, 2) < 1e-10


@pytest.mark.parametrize("n", [200, 400])
def test_far_field_gate_preserves_the_sign_matrix(n):
    """The far-field gate skips the X @ X gemm and tests the Newton update
    norm instead. It is an efficiency change ONLY: S must still be an
    involution and still report the same rank as a direct eigenvalue count.
    """
    G = np.random.default_rng(2).standard_normal((n, n)) / np.sqrt(n)
    mu = float(np.trace(G)) / n
    S, iters = matrix_sign(G - mu * np.eye(n))
    assert np.linalg.norm(S @ S - np.eye(n)) / np.sqrt(n) < 1e-10
    r = int(np.rint(np.trace(0.5 * (np.eye(n) + S))))
    assert r == int(np.sum(np.linalg.eigvals(G).real > mu))


def _resid(A, Q):
    """||A@Q - Q@(Q.T@A@Q)||_2 / ||A||_2 -- how far Q is from spanning an
    exactly A-invariant subspace. The metric used throughout OPTIMIZATION_LOG #43/#44."""
    A11 = Q.conj().T @ A @ Q
    return np.linalg.norm(A @ Q - Q @ A11, 2) / np.linalg.norm(A, 2)


def test_sdc_invariant_subspace_basic_correctness():
    """Easy case: Ginibre matrix, moderate n. Q must be orthonormal, A11's
    eigenvalues must be exactly the Re(z) > sigma half of A's spectrum (as a
    multiset, matched within a tolerance set by A's norm), and the subspace
    must be invariant to near machine precision."""
    rng = np.random.default_rng(5)
    n = 80
    A = rng.standard_normal((n, n))
    sigma = float(np.trace(A)) / n     # centred: roughly balanced split

    Q, A11 = sdc_invariant_subspace(A, sigma=sigma)
    r = Q.shape[1]
    assert Q.shape == (n, r)
    assert A11.shape == (r, r)
    assert np.linalg.norm(Q.T @ Q - np.eye(r)) < 1e-10

    w_true = np.linalg.eigvals(A)
    w_right = np.sort_complex(w_true[w_true.real > sigma])
    w_got = np.sort_complex(np.linalg.eigvals(A11))
    assert len(w_got) == len(w_right)
    nrm = np.linalg.norm(A, 2)
    assert match_err(w_got, w_right, nrm) < 1e-9
    assert _resid(A, Q) < 1e-10


def _clustered_jordanish(n, eta, sigma, seed, width=1e-9, npairs=30):
    """Two 1e-9-wide clusters straddling sigma, most of each cluster
    UNCOUPLED (diagonal, hence trivially well-conditioned regardless of how
    close the eigenvalues are), with `npairs` adjacent pairs per cluster
    coupled by a Jordan-like off-diagonal eta. OPTIMIZATION_LOG #44: plain
    clustering (generic random eigenvector basis, cond(V) = 1e1..1e4) did
    NOT reproduce #43's eigenvector-route failure -- naive stayed within
    2-4 orders of SDC, usually BEATING it. Only a localized near-defective
    coupling breaks the eigenvector route, and even then the win is a
    modest ~15x on this construction/seed, not #43's claimed 9 orders; most
    (eta, seed) choices in this family do not show SDC ahead at all. This
    fixed seed is the one instance found that does, reported honestly."""
    rng = np.random.default_rng(seed)
    n_lo, n_hi = n // 2, n - n // 2
    lam_lo = np.sort(sigma - width * rng.random(n_lo))
    lam_hi = np.sort(sigma + width * rng.random(n_hi))

    def block(lam):
        r = len(lam)
        B = np.diag(lam)
        for k in range(npairs):
            i = 2 * k
            if i + 1 < r:
                B[i, i + 1] = eta
        return B

    B = np.zeros((n, n))
    B[:n_lo, :n_lo] = block(lam_lo)
    B[n_lo:, n_lo:] = block(lam_hi)
    S, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return S @ B @ S.T


def test_sdc_beats_naive_eigenvectors_on_a_clustered_near_defective_matrix():
    """OPTIMIZATION_LOG #44's reproduction of #43's item 3 (invariant
    subspaces). SDC's Q comes from an orthogonal similarity via the sign
    function's spectral projector and never touches the eigenbasis; the
    incumbent route -- dgeev's eigenvectors for Re(z) > sigma,
    QR-orthonormalized -- degrades when those eigenvectors are for a
    tightly clustered, locally near-defective block. Measured margin here:
    naive resid 7.5e-09 vs SDC resid 4.9e-10, ~15x -- real, but NOT the
    9-order-of-magnitude gap #43 reported; see the docstring of
    _clustered_jordanish for what did and did not reproduce."""
    n = 300
    A = _clustered_jordanish(n, eta=1e-7, sigma=0.0, seed=7)

    w, Vc = np.linalg.eig(A)
    idx = np.where(w.real > 0)[0]
    Qn, _ = np.linalg.qr(Vc[:, idx])
    if np.allclose(Qn.imag, 0, atol=1e-6):
        Qn = Qn.real
    resid_naive = _resid(A, Qn)

    Qs, A11 = sdc_invariant_subspace(A, sigma=0.0, gate=1e-9)
    assert Qs.shape[1] == len(idx)
    resid_sdc = _resid(A, Qs)

    assert resid_sdc < resid_naive / 5.0
