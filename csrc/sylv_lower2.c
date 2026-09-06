/*
 * sylv_lower2.c -- candidate replacement for sylv_lower.c (OPTIMIZATION_LOG
 * idea 2, the Sylvester kernel). Same contract as sylv_lower_c: T (n x n,
 * column-major, quasi-upper-triangular with clean zeros below its diagonal
 * blocks), K holding -L in its block-strictly-lower part, overwritten there by
 * the block-strictly-lower solution of (T K - K T)_lower = -L. W is an n x n
 * workspace. Kept as a SEPARATE entry point (sylv_lower_c2) so the shipped
 * kernel stays callable side by side.
 *
 * Profile of the shipped kernel (n=1000, leaf=8, Ginibre): leaf solves 20 ms
 * of 35 at 0.4 GFLOP/s, recursion gemms 7.5 ms at 43 GF/s, the two restricted
 * gemms 5.8 ms at 115 GF/s with half their flops discarded, wrapper copies
 * 3.7 ms. Ginibre has ~sqrt(2n/pi) real eigenvalues, so 95% of the diagonal
 * blocks are 2x2 and the leaf is the generic 4x4 Gaussian elimination in
 * solve_small, ~150 ns per block pair, 132k pairs.
 *
 * Two changes, each behind a flag bit so it can be attributed:
 *   bit 0  LEAF2: a left-looking column sweep with specialised solves --
 *          1x1 scalar, 2x1 / 1x2 pivoted 2x2, and a fixed-size unrolled
 *          pivoted 4x4 for the 2x2-vs-2x2 pairs. Every update is a contiguous
 *          axpy of length up to the leaf size (the shipped leaf's
 *          "columns to the right" update had an inner loop of length 1..2).
 *   bit 1  LOWER-ONLY: the restricted updates -lower(T12 K21) and
 *          +lower(K21 T12) computed by recursion on the block structure --
 *          the off-diagonal quarter is a gemm straight into K (no W, no
 *          add_blocklower), the diagonal quarters recurse until <= LOWCUT
 *          rows, where the full product into W is cheap. Halves the flops of
 *          the 667 Mflop that were the largest single gemm share at n=1000.
 *
 * Linkage: NumPy's OpenBLAS (scipy_*_64_, 64-bit ints), as sylv_lower.c.
 */
#include <stdint.h>
#include <math.h>

typedef int64_t bi;

extern void scipy_dgemm_64_(const char *, const char *, const bi *, const bi *,
                            const bi *, const double *, const double *,
                            const bi *, const double *, const bi *,
                            const double *, double *, const bi *);

static bi g_err = 0;
static bi g_flags = 3;
#define LOWCUT 64

void sylv2_set_flags(bi f) { g_flags = f; }
bi sylv2_get_flags(void) { return g_flags; }

/* ------------------------------------------------------------------ leaves */

/* generic (shipped) small solve, kept for flags without bit 0 */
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
    for (bi c = 0; c < N; c++) {
        bi piv = c;
        double best = fabs(M[c + c * N]);
        for (bi r = c + 1; r < N; r++) {
            const double v = fabs(M[r + c * N]);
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
    for (bi c = N - 1; c >= 0; c--) {
        double s = rhs[c];
        for (bi q = c + 1; q < N; q++) s -= M[c + q * N] * rhs[q];
        rhs[c] = s / M[c + c * N];
    }
    for (bi j = 0; j < kc; j++)
        for (bi i = 0; i < mr; i++) C[i + j * ldc] = rhs[i + j * mr];
}

/* [m00 m01; m10 m11] x = r, partial pivoting, x returned in r0/r1 */
static inline void solve2(double m00, double m01, double m10, double m11,
                          double *r0, double *r1)
{
    double a = *r0, b = *r1;
    if (fabs(m10) > fabs(m00)) {
        double t;
        t = m00; m00 = m10; m10 = t;
        t = m01; m01 = m11; m11 = t;
        t = a; a = b; b = t;
    }
    if (m00 == 0.0) { g_err = -99; return; }
    const double f = m10 / m00;
    m11 -= f * m01;
    b -= f * a;
    if (m11 == 0.0) { g_err = -99; return; }
    const double x1 = b / m11;
    *r1 = x1;
    *r0 = (a - m01 * x1) / m00;
}

/* A X - X B = C with A, B 2x2: the 4x4 Kronecker system, fixed size so the
 * compiler unrolls it. Unknown order (x00, x10, x01, x11). */
static inline void solve4(const double *A, bi lda, const double *B, bi ldb,
                          double *C, bi ldc)
{
    double M[4][4], r[4];
    const double a00 = A[0], a10 = A[1], a01 = A[lda], a11 = A[1 + lda];
    const double b00 = B[0], b10 = B[1], b01 = B[ldb], b11 = B[1 + ldb];
    /* row (i + 2j): sum_q a_iq x_qj - sum_q x_iq b_qj */
    M[0][0] = a00 - b00; M[0][1] = a01;       M[0][2] = -b10;      M[0][3] = 0.0;
    M[1][0] = a10;       M[1][1] = a11 - b00; M[1][2] = 0.0;       M[1][3] = -b10;
    M[2][0] = -b01;      M[2][1] = 0.0;       M[2][2] = a00 - b11; M[2][3] = a01;
    M[3][0] = 0.0;       M[3][1] = -b01;      M[3][2] = a10;       M[3][3] = a11 - b11;
    r[0] = C[0]; r[1] = C[1]; r[2] = C[ldc]; r[3] = C[1 + ldc];
    for (int c = 0; c < 4; c++) {
        int piv = c;
        double best = fabs(M[c][c]);
        for (int k = c + 1; k < 4; k++)
            if (fabs(M[k][c]) > best) { best = fabs(M[k][c]); piv = k; }
        if (best == 0.0) { g_err = -99; return; }
        if (piv != c) {
            for (int q = 0; q < 4; q++) { const double t = M[c][q]; M[c][q] = M[piv][q]; M[piv][q] = t; }
            const double t = r[c]; r[c] = r[piv]; r[piv] = t;
        }
        const double d = 1.0 / M[c][c];
        for (int k = c + 1; k < 4; k++) {
            const double f = M[k][c] * d;
            for (int q = c + 1; q < 4; q++) M[k][q] -= f * M[c][q];
            r[k] -= f * r[c];
        }
    }
    r[3] = r[3] / M[3][3];
    r[2] = (r[2] - M[2][3] * r[3]) / M[2][2];
    r[1] = (r[1] - M[1][2] * r[2] - M[1][3] * r[3]) / M[1][1];
    r[0] = (r[0] - M[0][1] * r[1] - M[0][2] * r[2] - M[0][3] * r[3]) / M[0][0];
    C[0] = r[0]; C[1] = r[1]; C[ldc] = r[2]; C[1 + ldc] = r[3];
}

static inline void solve_blk(bi mr, bi kc, const double *A, bi lda,
                             const double *B, bi ldb, double *C, bi ldc)
{
    if (mr == 1) {
        if (kc == 1) {
            const double d = A[0] - B[0];
            if (d == 0.0) { g_err = -99; return; }
            C[0] /= d;
        } else {            /* x (aI - B) = c */
            solve2(A[0] - B[0], -B[1], -B[ldb], A[0] - B[1 + ldb], C, C + ldc);
        }
    } else if (kc == 1) {   /* (A - bI) x = c */
        solve2(A[0] - B[0], A[lda], A[1], A[1 + lda] - B[0], C, C + 1);
    } else {
        solve4(A, lda, B, ldb, C, ldc);
    }
}

/* shipped leaf (right-looking), kept for attribution */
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
            for (bi j = 0; j < kc; j++) {
                double *ccol = K + ra0 + (c0 + j) * n;
                for (bi q = 0; q < mr; q++) {
                    const double x = Cij[q + j * n];
                    const double *acol = T + ra0 + (r0 + q) * n;
                    for (bi i = 0; i < r0 - ra0; i++) ccol[i] -= acol[i] * x;
                }
            }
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

/* candidate leaf: left-looking column sweep. Block columns of B left to
 * right; each first receives the contribution of the solved columns to its
 * left (axpys of length m), then its block rows are solved bottom to top
 * with the rows above updated (axpys of length r0 - ra0). */
static void sylv_leaf2(bi n, const double *T, const bi *bd, bi ia0, bi ia1,
                       bi jb0, bi jb1, double *K)
{
    const bi ra0 = bd[ia0], ra1 = bd[ia1], m = ra1 - ra0, cb0 = bd[jb0];
    for (bi jl = jb0; jl < jb1; jl++) {
        const bi c0 = bd[jl], c1 = bd[jl + 1], kc = c1 - c0;
        for (bi j = c0; j < c1; j++) {
            double *ccol = K + ra0 + j * n;
            for (bi q = cb0; q < c0; q++) {
                const double bq = T[q + j * n];
                const double *xcol = K + ra0 + q * n;
                for (bi i = 0; i < m; i++) ccol[i] += xcol[i] * bq;
            }
        }
        for (bi ii = ia1 - 1; ii >= ia0; ii--) {
            const bi r0 = bd[ii], r1 = bd[ii + 1], mr = r1 - r0, len = r0 - ra0;
            double *Cij = K + r0 + c0 * n;
            solve_blk(mr, kc, T + r0 + r0 * n, n, T + c0 + c0 * n, n, Cij, n);
            if (g_err) return;
            for (bi j = 0; j < kc; j++) {
                double *ccol = K + ra0 + (c0 + j) * n;
                for (bi q = 0; q < mr; q++) {
                    const double x = Cij[q + j * n];
                    const double *acol = T + ra0 + (r0 + q) * n;
                    for (bi i = 0; i < len; i++) ccol[i] -= acol[i] * x;
                }
            }
        }
    }
}

/* -------------------------------------------------------------- recursion */

static void sylv_rec(bi n, const double *T, const bi *bd, bi ia0, bi ia1,
                     bi jb0, bi jb1, double *K, bi leaf)
{
    const bi ra0 = bd[ia0], ra1 = bd[ia1], rb0 = bd[jb0], rb1 = bd[jb1];
    const bi m = ra1 - ra0, k = rb1 - rb0;
    const bi nba = ia1 - ia0, nbb = jb1 - jb0;
    if (m <= 0 || k <= 0 || g_err) return;

    if ((m <= leaf && k <= leaf) || (nba <= 1 && nbb <= 1)) {
        if (g_flags & 1) sylv_leaf2(n, T, bd, ia0, ia1, jb0, jb1, K);
        else             sylv_leaf(n, T, bd, ia0, ia1, jb0, jb1, K);
        return;
    }
    if (nba > 1 && (m >= k || nbb <= 1)) {
        const bi ip = ia0 + nba / 2, p = bd[ip];
        sylv_rec(n, T, bd, ip, ia1, jb0, jb1, K, leaf);
        const bi mm = p - ra0, kk = ra1 - p;
        const double alpha = -1.0, beta = 1.0;
        scipy_dgemm_64_("N", "N", &mm, &k, &kk, &alpha, T + ra0 + p * n, &n,
                        K + p + rb0 * n, &n, &beta, K + ra0 + rb0 * n, &n);
        sylv_rec(n, T, bd, ia0, ip, jb0, jb1, K, leaf);
    } else {
        const bi jq = jb0 + nbb / 2, q = bd[jq];
        sylv_rec(n, T, bd, ia0, ia1, jb0, jq, K, leaf);
        const bi qq = q - rb0, kk = rb1 - q;
        const double alpha = 1.0, beta = 1.0;
        scipy_dgemm_64_("N", "N", &m, &kk, &qq, &alpha, K + ra0 + rb0 * n, &n,
                        T + rb0 + q * n, &n, &beta, K + ra0 + q * n, &n);
        sylv_rec(n, T, bd, ia0, ia1, jq, jb1, K, leaf);
    }
}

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

/* K[blocks i0:i1, same] += sign * blocklower(X Y) where X = K21-or-T12 rows
 * (ld n) and Y its partner; X has `inner` columns. Rows/cols of the product
 * are the block range [i0, i1). Xrow0/Ycol0: pointer arithmetic bases so that
 * X row t = X + t, Y column t = Y + t*n, both relative to the range origin. */
static void update_lower(bi n, const bi *bd, bi i0, bi i1, const double *X,
                         const double *Y, bi inner, double *K, double sign,
                         double *W)
{
    if (i1 - i0 <= 1 || g_err) return;
    const bi org = bd[i0], s = bd[i1] - org;
    const double one = 1.0, zero = 0.0;
    if (!(g_flags & 2) || s <= LOWCUT) {
        scipy_dgemm_64_("N", "N", &s, &s, &inner, &one, X, &n, Y, &n, &zero, W, &s);
        add_blocklower(K + org + org * n, n, W, s, bd, i0, i1, sign);
        return;
    }
    const bi ih = i0 + (i1 - i0) / 2, h = bd[ih] - org;
    const bi rows = s - h;
    /* off-diagonal quarter: rows [h, s), cols [0, h): whole thing is below
     * the diagonal blocks -> gemm straight into K */
    scipy_dgemm_64_("N", "N", &rows, &h, &inner, &sign, X + h, &n, Y, &n, &one,
                    K + (org + h) + org * n, &n);
    update_lower(n, bd, i0, ih, X, Y, inner, K, sign, W);
    update_lower(n, bd, ih, i1, X + h, Y + h * n, inner, K, sign, W);
}

static void restricted_rec(bi n, const double *T, const bi *bd, bi i0, bi i1,
                           double *K, bi leaf, double *W)
{
    if (i1 - i0 <= 1 || g_err) return;
    const bi im = i0 + (i1 - i0) / 2;
    const bi a = bd[i0], m = bd[im], b = bd[i1];
    const bi p = m - a, r = b - m;

    /* K21 = K[m:b, a:m]:  T22 K21 - K21 T11 = -L21 (already stored in K) */
    sylv_rec(n, T, bd, im, i1, i0, im, K, leaf);
    /* -L11' = -L11 - lower(T12 K21),  T12 = T[a:m, m:b] (p x r) */
    update_lower(n, bd, i0, im, T + a + m * n, K + m + a * n, r, K, -1.0, W);
    /* -L22' = -L22 + lower(K21 T12) */
    update_lower(n, bd, im, i1, K + m + a * n, T + a + m * n, p, K, +1.0, W);

    restricted_rec(n, T, bd, i0, im, K, leaf, W);
    restricted_rec(n, T, bd, im, i1, K, leaf, W);
}

bi sylv_lower_c2(bi n, const double *T, const bi *bd, bi nb, double *K,
                 bi leaf, double *W)
{
    g_err = 0;
    restricted_rec(n, T, bd, 0, nb, K, leaf, W);
    return g_err;
}
