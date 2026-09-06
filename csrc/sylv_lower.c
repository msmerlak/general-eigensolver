/*
 * sylv_lower.c -- the restricted triangular Sylvester solve behind
 * ssj.schur_refine, in C.
 *
 * Given a real quasi-upper-triangular T (n x n, column-major, clean zeros
 * below its diagonal blocks) and K holding -L in its block-strictly-lower
 * part, overwrite that part of K with the block-strictly-lower solution of
 *
 *     (T K - K T)_lower = -L .
 *
 * Same recursion as the Python version: split at a block boundary, the (2,1)
 * block is a standard Sylvester equation T22 X - X T11 = C (itself recursive,
 * dtrsyl at the leaves), and the two diagonal blocks recurse with right-hand
 * sides updated by one gemm each. Every operation above the leaves is a gemm.
 *
 * Why C. The Python recursion is correct (verified against a dense solve to
 * 3e-18) but call-bound: 13-17 gemm-equivalents at n=1000 for n^3/3 flops,
 * and leaf size does not move it (48..400 tested). LAPACK's own level-3
 * dtrsyl3 in this OpenBLAS measured WORSE, 26 gemm-eq. The flops are ~7 ms.
 *
 * Linkage follows sdc_eig.c: NumPy's OpenBLAS with its scipy_*_64_ symbols
 * and 64-bit integers, so this shares the one BLAS thread pool the rest of
 * the process uses (OPTIMIZATION_LOG #41).
 */
#include <stdint.h>

typedef int64_t bi;

extern void scipy_dgemm_64_(const char *, const char *, const bi *, const bi *,
                            const bi *, const double *, const double *,
                            const bi *, const double *, const bi *,
                            const double *, double *, const bi *);
extern void scipy_dtrsyl_64_(const char *, const char *, const bi *, const bi *,
                             const bi *, const double *, const bi *,
                             const double *, const bi *, double *, const bi *,
                             double *, bi *);

static bi g_err = 0;

/* Aii X - X Bll = C for a 1x1 or 2x2 Aii and Bll, X (mr x kc) in place of C.
 * The (mr*kc)-dimensional system (I (x) Aii - Bll^T (x) I) vec X = vec C is
 * at most 4x4: Gaussian elimination with partial pivoting. */
static void solve_small(bi mr, bi kc, const double *Aii, bi lda,
                        const double *Bll, bi ldb, double *C, bi ldc)
{
    if (mr == 1 && kc == 1) {
        const double d = Aii[0] - Bll[0];
        if (d == 0.0) { g_err = -99; return; }
        C[0] /= d;
        return;
    }
    const bi N = mr * kc;
    double M[16], rhs[4];
    for (bi i = 0; i < N * N; i++) M[i] = 0.0;
    for (bi j = 0; j < kc; j++)
        for (bi i = 0; i < mr; i++) {
            const bi row = i + j * mr;
            rhs[row] = C[i + j * ldc];
            for (bi q = 0; q < mr; q++) M[row + (q + j * mr) * N] += Aii[i + q * lda];
            for (bi q = 0; q < kc; q++) M[row + (i + q * mr) * N] -= Bll[q + j * ldb];
        }
    for (bi c = 0; c < N; c++) {                       /* pivot */
        bi piv = c;
        double best = M[c + c * N] < 0 ? -M[c + c * N] : M[c + c * N];
        for (bi r = c + 1; r < N; r++) {
            const double v = M[r + c * N] < 0 ? -M[r + c * N] : M[r + c * N];
            if (v > best) { best = v; piv = r; }
        }
        if (best == 0.0) { g_err = -99; return; }
        if (piv != c) {
            for (bi q = 0; q < N; q++) {
                const double t = M[c + q * N]; M[c + q * N] = M[piv + q * N]; M[piv + q * N] = t;
            }
            const double t = rhs[c]; rhs[c] = rhs[piv]; rhs[piv] = t;
        }
        for (bi r = c + 1; r < N; r++) {
            const double f = M[r + c * N] / M[c + c * N];
            if (f == 0.0) continue;
            for (bi q = c; q < N; q++) M[r + q * N] -= f * M[c + q * N];
            rhs[r] -= f * rhs[c];
        }
    }
    for (bi c = N - 1; c >= 0; c--) {                  /* back-substitute */
        double s = rhs[c];
        for (bi q = c + 1; q < N; q++) s -= M[c + q * N] * rhs[q];
        rhs[c] = s / M[c + c * N];
    }
    for (bi j = 0; j < kc; j++)
        for (bi i = 0; i < mr; i++) C[i + j * ldc] = rhs[i + j * mr];
}

/* Leaf: A X - X B = C by block back-substitution with tight loops -- what
 * dtrsyl does, without dtrsyl's per-element dlaln2 machinery (measured at
 * ~0.16 GFLOP/s, which made the leaf work n^2 * leaf dominate at EVERY leaf
 * size from 4 to 192). Block columns of B left to right, block rows of A
 * bottom to top, updating the remaining right-hand side as each X_il lands. */
static void sylv_leaf(bi n, const double *T, const bi *bd, bi ia0, bi ia1,
                      bi jb0, bi jb1, double *K)
{
    const bi ra0 = bd[ia0], cb1 = bd[jb1];
    for (bi jl = jb0; jl < jb1; jl++) {
        const bi c0 = bd[jl], c1 = bd[jl + 1], kc = c1 - c0;
        for (bi ii = ia1 - 1; ii >= ia0; ii--) {
            const bi r0 = bd[ii], r1 = bd[ii + 1], mr = r1 - r0;
            double *Cij = K + r0 + c0 * n;
            solve_small(mr, kc, T + r0 + r0 * n, n, T + c0 + c0 * n, n, Cij, n);
            if (g_err) return;
            /* rows above in this block column: C[ra0:r0, c0:c1] -= A[ra0:r0, r0:r1] X */
            for (bi j = 0; j < kc; j++) {
                double *ccol = K + ra0 + (c0 + j) * n;
                for (bi q = 0; q < mr; q++) {
                    const double x = Cij[q + j * n];
                    const double *acol = T + ra0 + (r0 + q) * n;
                    for (bi i = 0; i < r0 - ra0; i++) ccol[i] -= acol[i] * x;
                }
            }
            /* block columns to the right: C[r0:r1, c1:cb1] += X B[c0:c1, c1:cb1] */
            for (bi j = c1; j < cb1; j++) {
                double *ccol = K + r0 + j * n;
                for (bi q = 0; q < kc; q++) {
                    const double bq = T[(c0 + q) + j * n];
                    const double *xcol = Cij + q * n;
                    for (bi i = 0; i < mr; i++) ccol[i] += xcol[i] * bq;
                }
            }
        }
    }
}

/* A X - X B = C in place. A = T[bd[ia0]:bd[ia1]]^2, B = T[bd[jb0]:bd[jb1]]^2,
 * C = K[rows of A, cols of B]. All addressed inside the full n x n arrays. */
static void sylv_rec(bi n, const double *T, const bi *bd, bi ia0, bi ia1,
                     bi jb0, bi jb1, double *K, bi leaf)
{
    const bi ra0 = bd[ia0], ra1 = bd[ia1], rb0 = bd[jb0], rb1 = bd[jb1];
    const bi m = ra1 - ra0, k = rb1 - rb0;
    const bi nba = ia1 - ia0, nbb = jb1 - jb0;
    if (m <= 0 || k <= 0 || g_err) return;

    if ((m <= leaf && k <= leaf) || (nba <= 1 && nbb <= 1)) {
        if (leaf < 0) {                       /* reference path: LAPACK */
            const bi isgn = -1;
            double scale = 1.0;
            bi info = 0;
            double *C = K + ra0 + rb0 * n;
            scipy_dtrsyl_64_("N", "N", &isgn, &m, &k, T + ra0 + ra0 * n, &n,
                             T + rb0 + rb0 * n, &n, C, &n, &scale, &info);
            if (info < 0) { g_err = info; return; }
            if (scale != 1.0 && scale != 0.0) {
                const double s = 1.0 / scale;
                for (bi j = 0; j < k; j++)
                    for (bi i = 0; i < m; i++) C[i + j * n] *= s;
            }
        } else {
            sylv_leaf(n, T, bd, ia0, ia1, jb0, jb1, K);
        }
        return;
    }

    if (nba > 1 && (m >= k || nbb <= 1)) {
        /* split A: rows [ra0,p) and [p,ra1). Solve the lower rows first. */
        const bi ip = ia0 + nba / 2, p = bd[ip];
        sylv_rec(n, T, bd, ip, ia1, jb0, jb1, K, leaf);
        /* C1 -= R X2,  R = T[ra0:p, p:ra1],  X2 = K[p:ra1, rb0:rb1] */
        const bi mm = p - ra0, kk = ra1 - p;
        const double alpha = -1.0, beta = 1.0;
        scipy_dgemm_64_("N", "N", &mm, &k, &kk, &alpha, T + ra0 + p * n, &n,
                        K + p + rb0 * n, &n, &beta, K + ra0 + rb0 * n, &n);
        sylv_rec(n, T, bd, ia0, ip, jb0, jb1, K, leaf);
    } else {
        /* split B: cols [rb0,q) and [q,rb1). Solve the left columns first. */
        const bi jq = jb0 + nbb / 2, q = bd[jq];
        sylv_rec(n, T, bd, ia0, ia1, jb0, jq, K, leaf);
        /* C2 += X1 V,  X1 = K[ra0:ra1, rb0:q],  V = T[rb0:q, q:rb1] */
        const bi qq = q - rb0, kk = rb1 - q;
        const double alpha = 1.0, beta = 1.0;
        scipy_dgemm_64_("N", "N", &m, &kk, &qq, &alpha, K + ra0 + rb0 * n, &n,
                        T + rb0 + q * n, &n, &beta, K + ra0 + q * n, &n);
        sylv_rec(n, T, bd, ia0, ia1, jq, jb1, K, leaf);
    }
}

/* Kblk[i,j] += sign * W[i,j] for (i,j) strictly below the diagonal blocks of
 * the block range [ib0, ib1), origin bd[ib0]. Kblk has leading dim ldk, W ldw. */
static void add_blocklower(double *Kblk, bi ldk, const double *W, bi ldw,
                           const bi *bd, bi ib0, bi ib1, double sign)
{
    const bi org = bd[ib0], end = bd[ib1] - org;
    for (bi jb = ib0; jb < ib1; jb++) {
        const bi c0 = bd[jb] - org, c1 = bd[jb + 1] - org;
        for (bi j = c0; j < c1; j++)
            for (bi i = c1; i < end; i++)
                Kblk[i + j * ldk] += sign * W[i + j * ldw];
    }
}

static void restricted_rec(bi n, const double *T, const bi *bd, bi i0, bi i1,
                           double *K, bi leaf, double *W)
{
    if (i1 - i0 <= 1 || g_err) return;
    const bi im = i0 + (i1 - i0) / 2;
    const bi a = bd[i0], m = bd[im], b = bd[i1];
    const bi p = m - a, r = b - m;
    const double one = 1.0, zero = 0.0;

    /* K21 = K[m:b, a:m]:  T22 K21 - K21 T11 = -L21 (already stored in K) */
    sylv_rec(n, T, bd, im, i1, i0, im, K, leaf);

    /* -L11' = -L11 - lower(T12 K21),  T12 = T[a:m, m:b] */
    scipy_dgemm_64_("N", "N", &p, &p, &r, &one, T + a + m * n, &n,
                    K + m + a * n, &n, &zero, W, &p);
    add_blocklower(K + a + a * n, n, W, p, bd, i0, im, -1.0);

    /* -L22' = -L22 + lower(K21 T12) */
    scipy_dgemm_64_("N", "N", &r, &r, &p, &one, K + m + a * n, &n,
                    T + a + m * n, &n, &zero, W, &r);
    add_blocklower(K + m + m * n, n, W, r, bd, im, i1, +1.0);

    restricted_rec(n, T, bd, i0, im, K, leaf, W);
    restricted_rec(n, T, bd, im, i1, K, leaf, W);
}

/* Entry point for ctypes. T, K, W: n x n column-major. bd: nb+1 boundaries,
 * bd[0] = 0, bd[nb] = n. K holds -L in its block-strictly-lower part on entry
 * and the solution there on exit. Returns 0, or dtrsyl's negative info. */
bi sylv_lower_c(bi n, const double *T, const bi *bd, bi nb, double *K,
                bi leaf, double *W)
{
    g_err = 0;
    restricted_rec(n, T, bd, 0, nb, K, leaf, W);
    return g_err;
}
