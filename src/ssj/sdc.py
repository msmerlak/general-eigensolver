"""Spectral divide and conquer for the general eigenproblem, via the matrix
sign function.

Motivation -- the measured inefficiency of the incumbent. On this CPU stack at
N=1000, with one gemm as the unit:

    gemm 1.00 | inverse 3.90 | QR 8.45 | pivoted QR 11.04 | dgeev 82.7

(That table was RE-MEASURED in OPTIMIZATION_LOG #41 and the campaign's previous one --
inverse 5.35, QR 7.74, dgeev 93.9 -- was stale. The inverse is 27% cheaper
relative to gemm than every cost model here assumed, which is why two
inverse-for-gemm trades that looked like 13% wins measured as noise.)

A nonsymmetric eigendecomposition is only ~25 N^3 flops, i.e. ~12 gemms' worth
of arithmetic, yet dgeev costs 94 -- Hessenberg reduction and the QR iteration
are bandwidth- and latency-bound and run at roughly an eighth of gemm
efficiency. So a method that performs several times more *arithmetic* still
wins, provided the arithmetic is gemms. That is the opening this module aims
at, and it is a different bet from the rest of the repository: SSJ, IPT and the
shears all descend some invariant by small local updates, and GENERAL.md shows
each of them either stalls or has a bounded basin on non-normal input. Spectral
divide and conquer has no basin at all.

The method (Bai-Demmel-Gu style; the family is classical, nothing here claims
novelty):

  1. sign(A - sigma I) splits the spectrum by which side of the vertical line
     Re(z) = sigma each eigenvalue lies on. P = (I + S)/2 is the spectral
     projector onto the right half, and r = trace(P) is its rank.
  2. An orthonormal basis Q for range(P) (randomized range-finder, one
     unpivoted QR -- see _range_finder) block-triangularizes:
     Q^T A Q = [[A11, A12], [~0, A22]], with spec(A11) and spec(A22) the two
     halves. This is an ORTHOGONAL similarity, so it is unconditionally
     stable -- unlike the shears of normal.py, nothing here needs a
     well-conditioned eigenbasis.
  3. Recurse on A11 and A22 until blocks are 1x1, or 2x2 holding a complex
     conjugate pair.

The sign iteration itself reuses the repository's own pattern -- an expensive
globally convergent step while far away, a cheap gemm-only step once close:

    scaled Newton   X <- (mu X + mu^-1 X^-1)/2,  mu = |det X|^(-1/n)
    Newton-Schulz   X <- X(3I - X^2)/2                     (2 gemms, no inverse)

Newton is used while ||X^2 - I|| is large (it converges from anywhere with no
eigenvalues on the splitting line) and Newton-Schulz takes over once inside its
region, exactly as QR hands off to Newton-Schulz in ssj.core. Each avoided
inverse saves 3.90 gemm-equivalents and costs 2 -- a thinner margin than the
5.35 this module used to quote, and thin enough that two separate
inverse-for-gemm trades measured as noise (OPTIMIZATION_LOG #41).
"""
from __future__ import annotations

import numpy as np

__all__ = ["sdc_eigvals", "matrix_sign", "sdc_count",
           "sdc_invariant_subspace", "sdc_eigvals_right"]


def matrix_sign(A, tol=1e-12, max_iter=60, ns_frob=1.0, stagnation_tol=1e-6,
                count=None):
    """Matrix sign function by scaled Newton with a Newton-Schulz endgame.

    Returns (S, iters). `count` optionally accumulates a cost model in
    gemm-equivalents (inverse = 3.90, gemm = 1.0, re-measured in OPTIMIZATION_LOG #41)
    so the benchmark can report where the time goes.

    Requires A to have no eigenvalues on the imaginary axis; the caller
    guarantees that by choosing (and if necessary perturbing) the shift. When
    one sits close enough that the iteration cannot converge within max_iter,
    this raises LinAlgError rather than returning an unconverged S -- see the
    note at the end of the loop.

    ns_frob : bound on ||I - X^2||_F for handing off to Newton-Schulz. 1.0 is
        GUARANTEED safe (||M||_2 <= ||M||_F, and NS converges inside
        ||I - X^2||_2 < 1) and is the default. Note this is a bound on the
        UN-normalized Frobenius norm, so in the loop's dev = ||.||_F/sqrt(n)
        units the threshold is 1/sqrt(n) -- a scaling law, not a constant.
        A fixed threshold on dev tests the wrong norm and breaks on spectra
        whose RMS deviation sits far below the operator norm: at dev < 0.9 a
        symmetric n=400 matrix enters NS outside its convergence region and
        never converges (OPTIMIZATION_LOG #31).
    stagnation_tol : accept a stagnated iterate whose dev has fallen below
        this. `tol` is absolute, but the accuracy the iteration can REACH is
        set by cond(V) and is 2.5e-09 by cond(V) = 1e3 -- so an absolute 1e-12
        is unreachable on ordinary non-normal input and the iteration would
        spin to max_iter and raise on a perfectly usable answer. See the
        stagnation test in the loop.
    """
    n = A.shape[0]
    eye = np.eye(n)
    X = np.asarray(A, dtype=np.float64).copy()
    # Scale into range: the iteration is invariant to positive scaling, and
    # starting near unit norm keeps the first Newton steps well conditioned.
    # The scaling has to be BOTH cheap and tight. np.linalg.norm(X, 2) is an
    # SVD and costs more than several Newton steps; but the cheap bound
    # sqrt(||X||_1 ||X||_inf) overestimates a random matrix badly, which
    # over-scales X, pushes its eigenvalues toward 0 and *adds* Newton steps
    # (measured: 0.23x -> 0.08x of dgeev). Power iteration is both: O(N^2)
    # per step and tight within a few percent.
    nrm = _spectral_norm(X)
    if nrm == 0.0:
        return X, 0
    X /= nrm

    # THE FAR-FIELD GEMM IS OPTIONAL. A far-field Newton step costs X @ X
    # (2n^3) plus the LU and inverse (2n^3), and half of it is a gemm whose
    # only job is to evaluate ||X^2 - I||. But Newton already builds the whole
    # update, and
    #
    #     Delta = (X^-1 - X)/2 = X^-1 (I - X^2)/2,
    #
    # so the update norm is a convergence signal costing O(n^2) instead.
    #
    # Measured (Ginibre and near-symmetric, n=400 and 800): Delta tracks dev/2
    # to two digits through the endgame, and Delta is never small while dev is
    # large -- so gating on `delta_prev < ns_switch` reproduces the SAME
    # Newton-Schulz entry point, with the same iteration counts, while forming
    # X^2 once or twice instead of 8-11 times. X^2 is still built whenever the
    # gate opens, because the NS step consumes it and the handoff wants the
    # exact value rather than the proxy. `since_check` forces a real test every
    # 8 iterations so a pathological Delta sequence cannot ride to max_iter
    # without ever looking. (OPTIMIZATION_LOG #30.)
    delta_prev = np.inf
    since_check = 0
    # ns_frob bounds ||I - X^2||_F; the loop carries dev = ||.||_F/sqrt(n).
    ns_switch = ns_frob / np.sqrt(n)
    # Best dev seen inside the endgame, for the stagnation test below.
    dev_endgame = np.inf

    for it in range(1, max_iter + 1):
        if delta_prev < ns_switch or since_check >= 8:
            since_check = 0
            X2 = X @ X
            if count is not None:
                count["gemm"] += count["_w"]
            dev = np.linalg.norm(X2 - eye, "fro") / np.sqrt(n)
            if dev < tol:
                return X, it
            if dev < ns_switch:
                # STAGNATION IS SUCCESS, NOT FAILURE (OPTIMIZATION_LOG #43). `tol` is
                # absolute, but the accuracy the iteration can REACH is set by
                # the conditioning of A's eigenvector basis: the floor measured
                # on planted spectra runs 6e-13 at cond(V)=1, 1.2e-12 at 1e2,
                # 2.5e-09 at 1e3 and 4.0e-06 at 1e4. So for cond(V) >~ 100 the
                # iteration converges in 5-6 steps, sits on its floor, and then
                # -- before this test existed -- ran out the remaining ~54
                # iterations and raised. `sdc_eigvals` caught that, tried 12
                # more shifts that all hit the SAME floor, and fell back to
                # eigvals: measured 10x SLOWER than simply calling dgeev, for a
                # bit-identical answer.
                #
                # Once NS stops reducing dev by even a factor of 2 the floor is
                # reached and further steps only burn gemms. Accepting there is
                # safe because the split's backward-error gate (1e-11 since
                # #39) is the real quality control and rejects a bad S anyway;
                # what is NOT safe is accepting a wildly unconverged S, which
                # is the failure #30 added the raise for. So stagnation is
                # accepted only once dev is genuinely small; stagnation while
                # still far out is a real failure and says so immediately
                # instead of spinning to max_iter.
                if dev > 0.5 * dev_endgame:
                    if dev < stagnation_tol:
                        return X, it
                    raise np.linalg.LinAlgError(
                        f"sign iteration stagnated at ||X^2-I||_F/sqrt(n) = "
                        f"{dev:.2e} after {it} iterations, far from "
                        f"convergence; the shift is probably too close to an "
                        f"eigenvalue")
                dev_endgame = dev
                # Newton-Schulz: 2 gemms, no factorization, quadratic.
                X = X @ (1.5 * eye - 0.5 * X2)
                if count is not None:
                    count["gemm"] += count["_w"]
                delta_prev = 0.0        # stay in the endgame: NS needs X^2
                continue
        else:
            since_check += 1

        # Scaled Newton with determinantal scaling, both through numpy's
        # LAPACK -- see _inv_and_logdet for why sharing one LU via scipy was a
        # 1.57x-2.07x LOSS rather than the saving it looked like.
        Xi, logabsdet = _inv_and_logdet(X)
        if not np.isfinite(logabsdet):
            raise np.linalg.LinAlgError("singular iterate in sign function")
        mu = np.exp(-logabsdet / n)
        if count is not None:
            count["inv"] += count["_w"]
        Xnew = 0.5 * (mu * X + Xi / mu)
        delta_prev = np.linalg.norm(Xnew - X, "fro") / np.sqrt(n)
        X = Xnew
        if not np.isfinite(delta_prev):
            raise np.linalg.LinAlgError("divergent iterate in sign function")

    # Running out of iterations is a FAILURE and must say so. It used to
    # return (X, max_iter), which is indistinguishable from succeeding on the
    # last allowed iteration, so a non-converged S propagated silently -- and
    # it does happen: a near-symmetric n=800 matrix exits here with
    # ||S^2 - I||/sqrt(n) = 3.4e-01 and a spectral count wrong by three
    # (OPTIMIZATION_LOG #30). `sdc_eigvals` already catches LinAlgError and retries
    # with a different shift, which is exactly the right response, so raising
    # routes this into the existing recovery path instead of downstream.
    raise np.linalg.LinAlgError(
        f"sign iteration did not converge in {max_iter} iterations "
        f"(last update norm {delta_prev:.2e}); the shift is probably too "
        f"close to an eigenvalue")


def _spectral_norm(X, iters=20):
    """Tight O(N^2) estimate of ||X||_2 by power iteration on X^T X."""
    n = X.shape[0]
    v = np.ones(n) + 0.01 * np.arange(n)
    v /= np.linalg.norm(v)
    est = 0.0
    for _ in range(iters):
        w = X.T @ (X @ v)
        est = float(np.linalg.norm(w))
        if est == 0.0:
            return 0.0
        v = w / est
    return float(np.sqrt(est))


def _inv_and_logdet(X):
    """Inverse and log|det|, both through NUMPY's LAPACK.

    THIS USED TO CALL scipy.linalg.lu_factor / lu_solve, AND THAT WAS THE
    SINGLE LARGEST COST IN THE MODULE (OPTIMIZATION_LOG #41). numpy and scipy ship
    SEPARATE OpenBLAS shared objects, each with its own thread pool. On a
    4-core box, alternating numpy gemms with scipy factorizations every
    iteration keeps both pools hot and they fight: measured 3.48x at n=512 and
    2.05x at n=1024 in a controlled same-arithmetic test, and scipy's
    lu_factor went from 3.6 ms in isolation to 70 ms inside this solver --
    19x, same routine, same size. End to end the boundary crossing cost this
    module 1.57x-2.07x.

    Sharing one LU between the determinant and the inverse was the reason for
    the scipy route, and it buys less than it looks: lu_factor + lu_solve
    against a full identity is 2n^3/3 + 2n^3 = 2.67n^3, and slogdet + inv is
    2n^3/3 + 2n^3 = 2.67n^3. Identical. So the "two factorizations" objection
    was never a flop argument, and the BLAS penalty makes it a clear loss.

    A zero pivot gives a non-finite logabsdet, which the caller turns into a
    retry with a different shift; that path is preserved.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        sgn, logabsdet = np.linalg.slogdet(X)
    if sgn == 0:
        return X, np.inf              # singular: caller retries another shift
    try:
        Xi = np.linalg.inv(X)
    except np.linalg.LinAlgError:     # pragma: no cover - defensive
        return X, np.inf
    return Xi, float(logabsdet)


def _split(A, shift, tol=1e-12, count=None, gate=1e-11):
    """One spectral split at Re(z) = shift.

    Returns (Q, A11, A22, r, resid) or None when the split is degenerate
    (everything on one side), which tells the caller to try another shift. Q
    is the FULL n x n orthogonal basis from _range_finder -- Q[:, :r] spans
    range(P) and Q.T @ A @ Q == [[A11, A12], [~0, A22]] (OPTIMIZATION_LOG #44
    added Q to the return so sdc_invariant_subspace can hand it to the
    caller instead of only consuming it internally; sdc_eigvals discards it).
    """
    n = A.shape[0]
    if count is not None:
        count["_w"] = (n / count["_N"]) ** 3   # price sub-blocks by size^3
    S, _ = matrix_sign(A - shift * np.eye(n), tol=tol, count=count)
    P = 0.5 * (np.eye(n) + S)
    r = int(np.rint(np.trace(P)))
    if r <= 0 or r >= n:
        return None

    # Orthonormal basis for range(P) by a RANDOMIZED RANGE-FINDER:
    # QR([P G1, (I-P) G2]) with ONE unpivoted QR. This replaced
    # scipy.linalg.qr(pivoting=True) for two measured reasons (OPTIMIZATION_LOG #41):
    # the pivoted QR ran at 6.0% of gemm rate -- 11.04 gemm-equivalents, the
    # worst-performing kernel in the whole method, worse than dgeev itself --
    # and it was a scipy call inside a numpy gemm loop, paying the separate-
    # OpenBLAS penalty documented at _inv_and_logdet.
    #
    # Column ORDER is load-bearing: the first r columns must come from P and
    # the rest from I - P. OPTIMIZATION_LOG #24 records building the basis from a
    # pivoted QR of [P, I-P] instead, whose column reordering destroys the
    # range separation and reported a bogus ||A21||/||A|| = 2.6e-01 on a
    # symmetric matrix. P is idempotent to `tol`, so this split is exact.
    Q = _range_finder(P, r)
    if count is not None:
        count["qr"] += count["_w"]
    B = Q.T @ (A @ Q)
    if count is not None:
        count["gemm"] += 2 * count["_w"]

    # The (2,1) block is zero in exact arithmetic; how far it misses is the
    # split's backward error and is worth surfacing rather than assuming.
    resid = np.linalg.norm(B[r:, :r], "fro") / max(np.linalg.norm(A, "fro"), 1e-300)
    return Q, B[:r, :r], B[r:, r:], r, resid


_G_CACHE = {}


def _range_finder(P, r, seed=0x5D1):
    """Orthonormal basis whose FIRST r columns span range(P), by one unpivoted
    QR of [P G1, (I - P) G2]. Deterministic: G is cached per size."""
    n = P.shape[0]
    if n not in _G_CACHE:
        _G_CACHE[n] = np.random.default_rng(seed).standard_normal((n, n))
    G = _G_CACHE[n]
    Y = np.empty((n, n))
    Y[:, :r] = P @ G[:, :r]
    Y[:, r:] = G[:, r:] - P @ G[:, r:]
    return np.linalg.qr(Y)[0]


def _base_eigvals(A):
    """Eigenvalues of a 1x1 or 2x2 block, in closed form."""
    if A.shape[0] == 1:
        return np.array([complex(A[0, 0])])
    a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    tr, det = a + d, a * d - b * c
    disc = tr * tr / 4.0 - det
    root = np.sqrt(complex(disc))
    return np.array([tr / 2.0 + root, tr / 2.0 - root])


def sdc_eigvals(A, tol=1e-12, min_block=None, max_depth=64, count=None,
                gate=1e-11, _depth=0, _rng=None):
    """Eigenvalues of a general real matrix by spectral divide and conquer.

    Globally convergent and free of any near-diagonal or normality
    requirement: every transformation applied is an orthogonal similarity.

    min_block : recurse until blocks are this small; default max(2, 3n//5),
        i.e. ONE split, both halves to dgeev. TWO measured constraints pin
        this, and they bracket it from opposite sides.

        From below: recursing to 2x2 (the original default) measured 4x
        slower on Ginibre n=400 -- 21.1x dgeev against 5.3x -- and no more
        accurate. Each level's split costs a full-size sign iteration while a
        dense solve of the block is milliseconds, so deep recursion pays
        splits to avoid work that was never expensive (OPTIMIZATION_LOG #17, #25).

        From above: n//2 is too SMALL, which is the non-obvious half. The
        centred split returns r = trace(P), which lands near n/2 but
        essentially never on it, so one half comes back a few rows too big
        and triggers a whole second sign iteration -- and sign is ~2/3 of the
        run. Measured on Ginibre: 412 ms -> 207 ms at n=200 and 1315 ms ->
        748 ms at n=400 moving the leaf from 0.5n to 0.6n, accuracy
        unchanged at 4.4e-14 / 5.8e-14 (OPTIMIZATION_LOG #28). The C port shows the
        same effect at 1.10x-1.16x, and it is flat from 0.55n to 0.9n, so the
        constant is not delicate -- what matters is being strictly above n/2
        while staying well below n, so a genuinely LOPSIDED split still
        leaves a big block that recurses.

    `count` optionally accumulates {"gemm", "inv", "qr"} operation counts.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    if min_block is None:
        min_block = max(2, 3 * n // 5)
    if _rng is None:
        _rng = np.random.default_rng(0)
    if count is not None and "_N" not in count:
        count["_N"], count["_w"] = n, 1.0
    if n <= min_block or _depth >= max_depth:
        if n <= 2:
            return _base_eigvals(A)
        return np.linalg.eigvals(A).astype(complex)

    # Shift candidates: the mean eigenvalue (= trace/n) splits a spectrum
    # centred anywhere, then progressively perturbed shifts break ties when
    # the spectrum is clustered or symmetric about the first choice.
    centre = float(np.trace(A)) / n
    spread = float(np.linalg.norm(A, "fro")) / np.sqrt(n)
    for attempt in range(12):
        if attempt == 0:
            shift = centre
        else:
            shift = centre + spread * float(_rng.standard_normal()) * 0.5 ** (
                attempt // 4)
        try:
            out = _split(A, shift, tol=tol, count=count, gate=gate)
        except np.linalg.LinAlgError:
            continue
        if out is None:
            continue
        _Q, A11, A22, r, resid = out
        if resid > gate:
            # The gate WAS 1e-6, which never fired: measured headroom against
            # what the split actually achieves ran 25892x at n=1024 and 17
            # million x at n=256 (OPTIMIZATION_LOG #39). A genuinely bad split -- an
            # eigenvalue 1.83e-04 from the splitting line, where the sign
            # function is ill-conditioned -- sailed through at ||A21|| =
            # 3.86e-11 while other shifts on the same matrix reached 1.6e-13.
            # At 1e-11 it is rejected, two retries find a good shift, and the
            # error improves 99x. The retry loop was always the right
            # machinery; only the threshold was wrong.
            continue  # split too inaccurate to trust; try another shift
        left = sdc_eigvals(A11, tol, min_block, max_depth, count, gate,
                           _depth + 1, _rng)
        right = sdc_eigvals(A22, tol, min_block, max_depth, count, gate,
                            _depth + 1, _rng)
        return np.concatenate([left, right])

    # No usable split found (e.g. a genuine multiple eigenvalue filling the
    # block): fall back rather than loop or return something wrong.
    return np.linalg.eigvals(A).astype(complex)


def sdc_invariant_subspace(A, sigma=0.0, tol=1e-12, gate=1e-11):
    """Orthonormal basis for the A-invariant subspace of Re(z) > sigma.

    Returns (Q, A11): Q is n x r, orthonormal (Q.T @ Q = I), and A11 =
    Q.T @ A @ Q is the r x r block whose spectrum is EXACTLY the eigenvalues
    of A with Re(z) > sigma (up to the split's backward error, gated below).
    One call to _split -- no recursion, no eigendecomposition of A.

    THE INTENDED VALUE IS THE CLUSTERED SPECTRUM, NOT SPEED (OPTIMIZATION_LOG
    #43). Building an invariant subspace from dgeev's eigenvectors CAN fail
    when the target eigenvalues sit in a tight cluster AND are locally
    non-normal (near-defective): individual eigenvectors become nearly
    parallel even though the subspace they span is not. SDC's Q never
    touches the eigenbasis -- it comes from ONE orthogonal similarity via the
    sign function's spectral projector (_range_finder).

    #44's re-measurement is more qualified than #43's headline: plain
    clustering (a generically-conditioned eigenvector basis, cond(V) = 1e1 or
    1e3, eigenvalues merely close together) does NOT reproduce a naive-route
    failure -- dgeev's eigenvectors stayed within 2-4 orders of SDC's own
    resid, usually MORE accurate. A naive-route failure needs the cluster to
    also be locally near-defective (a small Jordan-like coupling between
    adjacent close eigenvalues); on the one such construction that produced
    a clean, reproducible gap (tests/test_sdc.py,
    test_sdc_beats_naive_eigenvectors_on_a_clustered_near_defective_matrix)
    the margin measured is ~15x, not #43's reported 9 orders of magnitude --
    most (coupling, seed) choices in that same family show no SDC advantage
    at all, or SDC's own split failing outright once the defect is strong
    enough. On a well-separated spectrum the eigenvector route wins as #43
    reported (resid near machine epsilon vs SDC's ~1e-12 to 1e-13).

    sigma : the eigenvalues wanted are those with Re(z) > sigma.

    THE RETRY NUDGE MUST STAY TINY, AND THAT IS NOT THE RULE sdc_eigvals USES
    (OPTIMIZATION_LOG #44). sdc_eigvals retries a failed split at
    sigma + spread*randn, an O(||A||) jump, and that is correct THERE: it
    recurses into both halves and concatenates, so where the spectrum gets cut
    never changes the answer. Here the cut IS the answer -- "Re(z) > sigma" --
    so a shift that moves far enough to carry eigenvalues across the line
    returns a different subspace than the one asked for, silently. (Measured
    on the same family this function is for: an O(spread) retry moves r by
    tens of eigenvalues.) So the nudge is spread*1e-8, geometrically grown,
    the same bound sdc_count uses: large enough to break the ill-conditioning
    that made the split fail, small enough that only an eigenvalue already
    within ~1e-8 of the line -- where "Re(z) > sigma" is not a well-posed
    question at double precision -- can change sides.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    rng = np.random.default_rng(0)
    spread = float(np.linalg.norm(A, "fro")) / np.sqrt(n)
    shift = float(sigma)
    for attempt in range(12):
        try:
            out = _split(A, shift, tol=tol, gate=gate)
        except np.linalg.LinAlgError:
            out = None
        if out is not None:
            Q, A11, _A22, r, resid = out
            if resid <= gate:
                return Q[:, :r], A11
        # Degenerate split, non-convergent sign iteration, or a backward
        # error above the gate -- all recoverable by nudging off the bad
        # shift, none by giving up after one try.
        eps = spread * 1e-8 * (2.0 ** attempt)
        shift = float(sigma) + eps * float(rng.standard_normal())

    raise np.linalg.LinAlgError(
        f"no usable spectral split at sigma={sigma} after 12 shift attempts "
        f"(n={n}); the shift is probably close to an eigenvalue or the "
        f"spectrum has a genuine multiplicity straddling it")
def sdc_count(A, sigma=0.0, tol=1e-12, max_iter=60):
    """Count eigenvalues of real A with Re(z) > sigma, via ONE sign matrix.

    r = round(trace((I+S)/2)), S = matrix_sign(A - sigma I). No recursion, no
    split, no eigendecomposition -- one call to matrix_sign and an O(n) trace.
    Measured speedup vs a full np.linalg.eigvals call (planted spectra and
    Ginibre, best of 3, macOS/Accelerate BLAS): 0.8x-1.9x at n=200, 0.8x-1.4x
    at n=400, and a LOSS -- 0.6x-0.9x -- at n=800 (OPTIMIZATION_LOG #44). This is softer
    and size-dependent compared to #43's clean 1.80x/1.32x, measured on a
    different machine/BLAS backend (the module's own OpenBLAS cost table in
    the module docstring does not apply here) -- one sign iteration's fixed
    cost (repeated inv + slogdet calls) does not scale down with n as
    favorably against dgeev on this stack as it did on #43's. The count's
    CORRECTNESS below does not depend on any of this and was reconfirmed on
    both machines.

    The count is exact across the WHOLE cond(V) sweep #43 measured for the
    sign matrix itself: r is an integer, so it only needs trace(S) within
    1.0, not within `tol` -- accuracy slack the eigenvalues themselves do not
    have. Measured (planted spectra, n=200-800): individual trace error stays
    5-11 orders of magnitude BELOW that 0.5 rounding margin even when dev
    (matrix_sign's own ||X^2-I||_F/sqrt(n)) sits at its cond(V)-set floor --
    e.g. dev=1.3e-05 at cond(V)=1e4 still gives |trace error|~1.8e-08, and
    the count was exact in 162/162 runs over cond(V) <= 1e4 and Ginibre.
    THE TESTED ENVELOPE STOPS AT cond(V)=1e4 and the reason is availability,
    not accuracy: at cond(V)=1e5 the retry loop below exhausts and this
    RAISES in 15 of 20 seeds (measured). It never counted wrong in the 5 that
    returned -- the failure mode past the envelope is refusing to answer, not
    answering wrongly (OPTIMIZATION_LOG #44).

    Because of that headroom this passes matrix_sign a much
    looser `stagnation_tol=1e-3` than sdc_eigvals's 1e-6 default: at
    cond(V)=1e4 the reachable floor (dev ~1.3e-05, measured here) sits ABOVE
    matrix_sign's own default stagnation_tol, so the default would raise
    "stagnated" on a perfectly usable trace -- the same shape of bug #43
    fixed for sdc_eigvals, now specific to what counting actually needs
    (OPTIMIZATION_LOG #44).

    sigma landing within an eigenvalue's separation from the line makes the
    sign iteration ill-conditioned or non-convergent (matrix_sign raises
    LinAlgError); retried with a small perturbation of sigma, growing
    geometrically over attempts. Unlike sdc_eigvals's shift search, this
    needs only ONE usable sign matrix, not a clean, well-separated split, so
    the retry loop is a straight nudge-and-retry rather than a search.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    eye = np.eye(n)
    spread = float(np.linalg.norm(A, "fro")) / np.sqrt(n)
    rng = np.random.default_rng(0)
    shift = float(sigma)
    for attempt in range(10):
        try:
            S, _ = matrix_sign(A - shift * eye, tol=tol, max_iter=max_iter,
                                stagnation_tol=1e-3)
        except np.linalg.LinAlgError:
            # Small relative to `spread`: the count must not silently change
            # because the shift moved. If sigma sat exactly on an eigenvalue
            # that eigenvalue's side is decided arbitrarily by the nudge --
            # unavoidable, since Re(z) = sigma is not a well-posed count.
            eps = spread * 1e-8 * (2.0 ** attempt)
            shift = float(sigma) + eps * float(rng.standard_normal())
            continue
        return int(round(0.5 * (n + np.trace(S))))
    raise np.linalg.LinAlgError(
        f"sdc_count: no usable shift found near sigma={sigma} after "
        f"{attempt + 1} attempts")

def sdc_eigvals_right(A, sigma, tol=1e-12, min_block=None, max_depth=64,
                       count=None, gate=1e-11):
    """Eigenvalues of A with Re(z) > sigma: one split at sigma, recursing
    only into the wanted half (the other half is discarded, unlike
    `sdc_eigvals` which recurses into both).

    THE NAIVE RECIPE -- `_split(A, sigma)` then `sdc_eigvals(A11)` -- COSTS
    AN EXTRA SPLIT IT DOES NOT NEED (OPTIMIZATION_LOG #44). `sdc_eigvals`'s
    `min_block=None` default resolves to `max(2, 3*n//5)` using WHATEVER n IT
    IS CALLED WITH. Called fresh on A11 (size r), that is `0.6*r` -- and since
    r > 0.6*r for every r > 0, A11 never satisfies its own leaf test and pays
    a second, unwanted sign iteration before its own two ~r/2 halves finally
    go to dgeev. `sdc_eigvals`'s documented "one split, both halves to dgeev"
    default only holds at the CALLER's own top-level n; a fresh recursion
    into a sub-block does not inherit it.

    This function anchors min_block to A's OWN size (`max(2, 3*n//5)`, the
    SAME formula, evaluated at the SAME n `sdc_eigvals` would use for a
    full-spectrum call on A) rather than to the wanted half's smaller size --
    reproducing one split, not two, whenever r sits in the range a
    full-spectrum call would also have stopped at (which is most of the
    time: r ~= n/2 is the common case, and n/2 < 0.6n always).

    The qr count is deterministic and confirms the mechanism directly: 1.00
    gemm-equivalent (one split) here against 1.12+ for the naive recipe on
    the SAME matrix (r/n ~= 0.5, so the unwanted second split costs
    (0.5)^3 ~= 0.125 of a full-size split) -- see
    test_sdc_eigvals_right_avoids_the_extra_split.

    Wall-clock, best of 3, sigma = trace(A)/n, median over 3 seeds at n=200
    and 400 and 2 seeds at n=800 (shared 4-core container -- see BENCHMARKS.md
    -- so treat these as noisy; two independent runs are shown):

        family                n    naive/fixed (run 1)   naive/fixed (run 2)
        ginibre               200        1.23x                  1.42x
        ginibre               400        1.15x                  1.25x
        ginibre               800        1.13x                  0.99x
        planted cond=1e2      200        1.28x                  1.16x
        planted cond=1e2      400        1.21x                  1.00x
        planted cond=1e2      800        0.97x                  1.23x

    (OPTIMIZATION_LOG #44.) The wall-clock win clusters around 1.0x-1.4x, with
    the n=800 rows sometimes landing at parity -- the unwanted split's cost is
    fixed in gemm-equivalents but is a shrinking FRACTION of a growing total,
    so the win is real but does not compound with n. A min_block sweep at
    n=800 (0.40n, 0.55n, 0.70n, 1.00n) found every value >= r indistinguishable
    (all "no further split"), and only values < r pay the extra split -- so
    there is no intermediate min_block that beats "stop as soon as A's own
    default would have stopped", and this function does not search for one.

    NO SHIFT RETRY: this tries `sigma` exactly, once, and falls back to the
    exact spectrum (dgeev, filtered) on any failure -- unlike sdc_eigvals's
    own 12-attempt centre-perturbation loop. Two reasons, one measured and
    one a correctness bug the first version of this function had.

    Measured: `_split(A, sigma)` at sigma = trace(A)/n and at five quantiles
    spanning the spectrum (0.2n, 0.35n, 0.5n, 0.65n, 0.8n through the true
    eigenvalues) hit 0 raises and 0 gate-rejects across 120 trials (Ginibre
    and planted cond(V)=1e2, n=400) -- a retry loop earns its keep nowhere in
    this workload's typical operating range.

    Correctness: a retry that perturbs the shift AWAY from sigma and then
    returns A11's spectrum unfiltered is WRONG -- A11 is the split at the
    PERTURBED shift, not at sigma, so its spectrum is "Re(z) > shift", not
    "Re(z) > sigma" as this function promises. An earlier version of this
    function did exactly that (mirroring sdc_eigvals's own retry, which is
    safe there only because sdc_eigvals never promises a specific split
    point). Consequence, measured: test_sdc_eigvals_right_matches_filtered_
    full_spectrum passed every time run alone, but running the whole 40-run
    `python3.10 -m pytest tests/test_sdc.py` loop under that version failed
    it on 1 run with a wrong eigenvalue SET (not just accuracy) -- traced to
    attempt 0 occasionally landing a hair over `gate` under this box's
    thread-count-dependent OpenBLAS reduction order, falling through to a
    perturbed retry, and returning that retry's spectrum as if it were
    sigma's. Given the 0/120 measurement above, the fix is to not retry at
    all rather than to filter the retry's output.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    if min_block is None:
        min_block = max(2, 3 * n // 5)
    if count is not None and "_N" not in count:
        count["_N"], count["_w"] = n, 1.0
    try:
        out = _split(A, sigma, tol=tol, count=count, gate=gate)
    except np.linalg.LinAlgError:
        out = None
    if out is not None:
        _Q, A11, _A22, _r, resid = out
        if resid <= gate:
            return sdc_eigvals(A11, tol, min_block, max_depth, count, gate)

    # sigma landed degenerate, too close to an eigenvalue to split cleanly,
    # or failed the backward-error gate: fall back to the exact spectrum,
    # filtered. Correct in every case, including "nothing is on the right".
    w = np.linalg.eigvals(A).astype(complex)
    return w[w.real > sigma]
