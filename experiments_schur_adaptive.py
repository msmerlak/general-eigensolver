"""Study for OPTIMIZATION_LOG idea 1: adaptive sweep count + trust region on K
for the fp32->fp64 Schur refiner. Load-immune (no wall clock): sweeps, final
residual, nearest-match eigenvalue error, per-sweep ||K||_2 and ||K||/||L||.

    PYTHONPATH=<worktree>/src python3 experiments_schur_adaptive.py [quick]
"""
from __future__ import annotations

import sys
import numpy as np
import scipy.linalg as sla

from ssj.schur_refine import eig32_refined, block_bounds, _lower_mask, HAVE_C
from ssj.schur_refine_adaptive import (eig32_refined_adaptive,
                                       refine_schur_adaptive, norm2_est)


# ---------------------------------------------------------------- matrices
def ginibre(n, s=2):
    return np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)


def near_sym(n, s=2, k=0.05):
    W = np.random.default_rng(s).standard_normal((n, n)) / np.sqrt(n)
    return (W + W.T) / 2 + k * (W - W.T) / 2


def planted(n, cond, s=2):
    """A = V diag(d) V^-1, cond(V) = cond exactly (V = U diag(sigma) W^T with
    Haar U, W and geometric sigma), real spectrum with a gap (-1.5,-0.5) u
    (0.5,1.5)."""
    rng = np.random.default_rng(s)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    W, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sig = np.geomspace(1.0, cond, n)
    V = (U * sig) @ W.T
    d = np.concatenate([rng.uniform(-1.5, -0.5, n // 2),
                        rng.uniform(0.5, 1.5, n - n // 2)])
    rng.shuffle(d)
    A = np.linalg.solve(V.T, (V * d).T).T          # V diag(d) V^-1
    return A


def match_err(w, v, nrm):
    """Greedy nearest-match max |w_i - v_j| / nrm. NEVER sort."""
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


# ---------------------------------------------------------------- runners
def run_baseline(A, wref, nrm2):
    w, Q, T, hist = eig32_refined(A, sweeps=2)
    return dict(sweeps=2, resid=hist[-1], err=match_err(w, wref, nrm2),
                hist=hist, reason="fixed")


def run_adaptive(A, wref, nrm2, **kw):
    w, Q, T, hist, info = eig32_refined_adaptive(A, **kw)
    return dict(sweeps=info["sweeps"], resid=hist[-1],
                err=match_err(w, wref, nrm2), hist=hist,
                reason=info["reason"], info=info)


def fmt_row(label, r):
    return (f"{label:>16} {r['sweeps']:>3d}  {r['resid']:9.1e}  {r['err']:9.1e}"
            f"  {r['reason']:>12}  " +
            " ".join(f"{h:.1e}" for h in r["hist"]))


def study(cases, variants, title):
    print(f"\n## {title}")
    print(f"{'variant':>16} {'sw':>3}  {'resid':>9}  {'eigerr':>9}  {'exit':>12}  hist")
    out = {}
    for name, A in cases:
        wref = np.linalg.eigvals(A)
        nrm2 = np.linalg.norm(A, 2)
        print(f"-- {name}  (||A||_2={nrm2:.2f})")
        rows = {}
        rows["baseline 2sw"] = run_baseline(A, wref, nrm2)
        print(fmt_row("baseline 2sw", rows["baseline 2sw"]))
        for vname, kw in variants:
            r = run_adaptive(A, wref, nrm2, **kw)
            rows[vname] = r
            print(fmt_row(vname, r))
        out[name] = rows
    return out


def mechanism(A, label):
    """Per-sweep ||K||_2, ||K||_F/||L||_F, and where K concentrates."""
    n = A.shape[0]
    T32, Q32 = sla.schur(A.astype(np.float32))
    bounds = block_bounds(T32)
    Q = Q32.astype(float)
    eye = np.eye(n)
    Q = Q @ (1.5 * eye - 0.5 * (Q.T @ Q))
    mask = _lower_mask(n, bounds)
    nrmF = np.linalg.norm(A, "fro")
    # distance of fp32 Q from the fp64 Schur basis with the SAME ordering:
    # T64 from dgees, reorder not attempted; instead measure the residual and
    # the sep-like amplification directly.
    print(f"\n### mechanism: {label}  n={n}  blocks={len(bounds)-1}  "
          f"2x2 blocks={sum(1 for a,b in zip(bounds[:-1],bounds[1:]) if b-a==2)}")
    from ssj.schur_refine import _sylv_lower_c, sylv_lower
    for sweep in range(4):
        T = Q.T @ (A @ Q)
        L = np.where(mask, T, 0.0)
        h = np.linalg.norm(L) / nrmF
        K = _sylv_lower_c(T - L, L, bounds) if HAVE_C else sylv_lower(T - L, L, bounds)
        if not np.all(np.isfinite(K)):
            print(f"  sweep {sweep}: ||L||/||A||={h:.2e}  K non-finite -- stop")
            break
        k2 = np.linalg.norm(K, 2)
        kF = np.linalg.norm(K)
        # where does K live? largest entries and the diagonal gap there
        idx = np.unravel_index(np.argsort(-np.abs(K), axis=None)[:5], K.shape)
        diag = np.diag(T)
        big = ", ".join(f"K[{i},{j}]={K[i,j]:+.2e} (t_i-t_j={diag[i]-diag[j]:+.1e})"
                        for i, j in zip(*idx))
        # fraction of ||K||_F^2 in the worst 1% of rows / columns
        rown = np.linalg.norm(K, axis=1) ** 2
        coln = np.linalg.norm(K, axis=0) ** 2
        top = max(1, n // 100)
        frac_r = np.sort(rown)[::-1][:top].sum() / rown.sum()
        frac_c = np.sort(coln)[::-1][:top].sum() / coln.sum()
        print(f"  sweep {sweep}: ||L||/||A||={h:.2e}  ||K||_2={k2:.2e}  "
              f"||K||_F/||L||_F={kF/np.linalg.norm(L):.2e}  "
              f"(||K||_2 est={norm2_est(K):.2e})  top1%rows={frac_r:.2f} "
              f"top1%cols={frac_c:.2f}")
        print(f"           {big}")
        Q = Q @ (eye + (K - K.T))
        Q = Q @ (1.5 * eye - 0.5 * (Q.T @ Q))
    # the Newton basin estimate: need ||K|| < ||L||/(||K|| ||A||)-ish
    return


if __name__ == "__main__":
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    print("HAVE_C =", HAVE_C)
    sizes = [250, 500, 1000] if not quick else [130, 250]
    psizes = [300, 600] if not quick else [150, 300]

    variants = [("adaptive", dict()),
                ("damp 0.05", dict(tau=0.05, mode="damp")),
                ("damp 0.2", dict(tau=0.2, mode="damp")),
                ("damp 1.0", dict(tau=1.0, mode="damp")),
                ("cap 0.05", dict(tau=0.05, mode="cap")),
                ("cap 0.2", dict(tau=0.2, mode="cap")),
                ("cap 1.0", dict(tau=1.0, mode="cap"))]
    # trust-region variants only matter when K is large; run them everywhere
    # but WITHOUT the divergence stop so the damping is observed in full.
    variants_full = [(v, dict(kw, grow_max=None)) for v, kw in variants]

    gin = [(f"ginibre n={n}", ginibre(n)) for n in sizes]
    nsy = [(f"near-sym n={n}", near_sym(n)) for n in sizes]
    study(gin, variants, "Ginibre")
    study(nsy, variants, "Near-symmetric")

    pl = [(f"planted cond={c:.0e} n={n}", planted(n, c))
          for n in psizes for c in (1e2, 1e3)]
    study(pl, variants_full, "Planted non-normal (no divergence stop)")
    study(pl, [("adaptive+fallback", dict(fallback=True))],
          "Planted: divergence detection + dgees fallback")

    for name, A in pl:
        mechanism(A, name)
