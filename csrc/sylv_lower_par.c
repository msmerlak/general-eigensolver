/*
 * sylv_lower_par.c -- OPTIMIZATION_LOG idea 4: task parallelism in the
 * restricted Sylvester recursion of sylv_lower.c, with OpenMP tasks.
 *
 * Built as a SEPARATE shared object (`make -C csrc sylv_lower_par.so`,
 * -fopenmp) so the serial sylv_lower.so stays callable and comparable in the
 * same process. Same linkage: NumPy's pthread OpenBLAS, scipy_*_64_ symbols,
 * int64.
 *
 * Where the work is. With the block-lower solve split at the middle block,
 *   K21 (2,1) Sylvester        n^3/4 flops   (the slow, call-bound part)
 *   T12 K21 and K21 T12 gemms  n^3/2 flops   (gemm rate: cheap in time)
 *   two diagonal sub-problems  2 x (n/2)^3   (recursive)
 * so ~75% of the slow work is the (2,1) block at each level, whose serial
 * recursion has a strict data dependence (halves of A: bottom then top).
 * Forking only K11/K22 therefore cannot give 2x. This file does two things:
 *
 *   1. restricted_rec forks the two diagonal sub-problems (and the two
 *      right-hand-side gemms) as OpenMP tasks, with disjoint workspace
 *      slices carved from W.
 *   2. sylv_rec splits BOTH A and B (a 2x2 grid) when it is allowed to
 *      spawn: X21 first, then X11 and X22 in parallel tasks, then X12. Same
 *      gemm flops as the 1-D split (reordered), and a diamond-shaped DAG
 *      whose span is 3/4 of its work per level.
 *
 * Nested parallelism. OpenBLAS's own pool inside OpenMP tasks is the trap.
 * Two modes are exposed and both are measured from Python:
 *   blas_mode = 0  leave OpenBLAS multithreaded, spawn tasks only down to
 *                  par_depth (top levels, large sub-problems);
 *   blas_mode = 1  openblas_set_num_threads(1) for the duration of the call
 *                  (restored on exit), so every gemm runs in its calling
 *                  task's thread and tasks parallelize freely to any depth.
 * Below par_depth the code is exactly the serial recursion of sylv_lower.c.
 */
#include <stdint.h>
#include <omp.h>

typedef int64_t bi;

extern void scipy_dgemm_64_(const char *, const char *, const bi *, const bi *,
                            const bi *, const double *, const double *,
                            const bi *, const double *, const bi *,
                            const double *, double *, const bi *);
extern void scipy_openblas_set_num_threads64_(int);
extern int scipy_openblas_get_num_threads64_(void);
extern int scipy_openblas_get_parallel64_(void);

typedef struct {
    bi err;          /* first nonzero error, atomically stored */
    bi tasks;        /* number of OpenMP tasks spawned */
    bi par_depth;    /* spawn tasks only while depth < par_depth */
} ctx_t;

static inline bi ctx_err(const ctx_t *c) { return __atomic_load_n(&c->err, __ATOMIC_RELAXED); }
static inline void ctx_fail(ctx_t *c, bi e) { __atomic_store_n(&c->err, e, __ATOMIC_RELAXED); }
static inline void ctx_task(ctx_t *c) { __atomic_fetch_add(&c->tasks, 1, __ATOMIC_RELAXED); }

/* ---- leaf: verbatim from sylv_lower.c, with the error through ctx ---- */
static void solve_small(bi mr, bi kc, const double *Aii, bi lda,
                        const double *Bll, bi ldb, double *C, bi ldc, ctx_t *ctx)
{
    if (mr == 1 && kc == 1) {
        const double d = Aii[0] - Bll[0];
        if (d == 0.0) { ctx_fail(ctx, -99); return; }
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
        double best = M[c + c * N] < 0 ? -M[c + c * N] : M[c + c * N];
        for (bi r = c + 1; r < N; r++) {
            const double v = M[r + c * N] < 0 ? -M[r + c * N] : M[r + c * N];
            if (v > best) { best = v; piv = r; }
        }
        if (best == 0.0) { ctx_fail(ctx, -99); return; }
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

static void sylv_leaf(bi n, const double *T, const bi *bd, bi ia0, bi ia1,
                      bi jb0, bi jb1, double *K, ctx_t *ctx)
{
    const bi ra0 = bd[ia0], cb1 = bd[jb1];
    for (bi jl = jb0; jl < jb1; jl++) {
        const bi c0 = bd[jl], c1 = bd[jl + 1], kc = c1 - c0;
        for (bi ii = ia1 - 1; ii >= ia0; ii--) {
            const bi r0 = bd[ii], r1 = bd[ii + 1], mr = r1 - r0;
            double *Cij = K + r0 + c0 * n;
            solve_small(mr, kc, T + r0 + r0 * n, n, T + c0 + c0 * n, n, Cij, n, ctx);
            if (ctx_err(ctx)) return;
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

/* ---- the (2,1) Sylvester A X - X B = C, in place ---- */
static void sylv_rec(bi n, const double *T, const bi *bd, bi ia0, bi ia1,
                     bi jb0, bi jb1, double *K, bi leaf, bi depth, ctx_t *ctx)
{
    const bi ra0 = bd[ia0], ra1 = bd[ia1], rb0 = bd[jb0], rb1 = bd[jb1];
    const bi m = ra1 - ra0, k = rb1 - rb0;
    const bi nba = ia1 - ia0, nbb = jb1 - jb0;
    if (m <= 0 || k <= 0 || ctx_err(ctx)) return;

    if ((m <= leaf && k <= leaf) || (nba <= 1 && nbb <= 1)) {
        sylv_leaf(n, T, bd, ia0, ia1, jb0, jb1, K, ctx);
        return;
    }

    if (depth < ctx->par_depth && nba > 1 && nbb > 1) {
        /* 2x2 grid. A = [A11 A12; 0 A22] split at p, B = [B11 B12; 0 B22] at q.
         *   A22 X21 - X21 B11 = C21
         *   A11 X11 - X11 B11 = C11 - A12 X21      } independent
         *   A22 X22 - X22 B22 = C22 + X21 B12      }
         *   A11 X12 - X12 B22 = C12 - A12 X22 + X11 B12                  */
        const bi ip = ia0 + nba / 2, p = bd[ip];
        const bi jq = jb0 + nbb / 2, q = bd[jq];
        const bi m1 = p - ra0, m2 = ra1 - p, k1 = q - rb0, k2 = rb1 - q;
        const double neg = -1.0, pos = 1.0, one = 1.0;
        const double *A12 = T + ra0 + p * n;     /* m1 x m2 */
        const double *B12 = T + rb0 + q * n;     /* k1 x k2 */
        double *X11 = K + ra0 + rb0 * n, *X21 = K + p + rb0 * n;
        double *X12 = K + ra0 + q * n,   *X22 = K + p + q * n;

        sylv_rec(n, T, bd, ip, ia1, jb0, jq, K, leaf, depth + 1, ctx);
        if (ctx_err(ctx)) return;

        ctx_task(ctx);
        #pragma omp task default(none) firstprivate(n, T, bd, ia0, ip, jb0, jq, K, leaf, depth, ctx, m1, m2, k1, neg, one, A12, X11, X21)
        {
            scipy_dgemm_64_("N", "N", &m1, &k1, &m2, &neg, A12, &n, X21, &n, &one, X11, &n);
            sylv_rec(n, T, bd, ia0, ip, jb0, jq, K, leaf, depth + 1, ctx);
        }
        ctx_task(ctx);
        #pragma omp task default(none) firstprivate(n, T, bd, ip, ia1, jq, jb1, K, leaf, depth, ctx, m2, k1, k2, pos, one, B12, X21, X22)
        {
            scipy_dgemm_64_("N", "N", &m2, &k2, &k1, &pos, X21, &n, B12, &n, &one, X22, &n);
            sylv_rec(n, T, bd, ip, ia1, jq, jb1, K, leaf, depth + 1, ctx);
        }
        #pragma omp taskwait
        if (ctx_err(ctx)) return;

        scipy_dgemm_64_("N", "N", &m1, &k2, &m2, &neg, A12, &n, X22, &n, &one, X12, &n);
        scipy_dgemm_64_("N", "N", &m1, &k2, &k1, &pos, X11, &n, B12, &n, &one, X12, &n);
        sylv_rec(n, T, bd, ia0, ip, jq, jb1, K, leaf, depth + 1, ctx);
        return;
    }

    /* serial 1-D split, as in sylv_lower.c */
    if (nba > 1 && (m >= k || nbb <= 1)) {
        const bi ip = ia0 + nba / 2, p = bd[ip];
        sylv_rec(n, T, bd, ip, ia1, jb0, jb1, K, leaf, depth + 1, ctx);
        const bi mm = p - ra0, kk = ra1 - p;
        const double alpha = -1.0, beta = 1.0;
        scipy_dgemm_64_("N", "N", &mm, &k, &kk, &alpha, T + ra0 + p * n, &n,
                        K + p + rb0 * n, &n, &beta, K + ra0 + rb0 * n, &n);
        sylv_rec(n, T, bd, ia0, ip, jb0, jb1, K, leaf, depth + 1, ctx);
    } else {
        const bi jq = jb0 + nbb / 2, q = bd[jq];
        sylv_rec(n, T, bd, ia0, ia1, jb0, jq, K, leaf, depth + 1, ctx);
        const bi qq = q - rb0, kk = rb1 - q;
        const double alpha = 1.0, beta = 1.0;
        scipy_dgemm_64_("N", "N", &m, &kk, &qq, &alpha, K + ra0 + rb0 * n, &n,
                        T + rb0 + q * n, &n, &beta, K + ra0 + q * n, &n);
        sylv_rec(n, T, bd, ia0, ia1, jq, jb1, K, leaf, depth + 1, ctx);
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

/* Workspace: the sub-problem on block range [i0, i1) with rows [a, b) owns
 * W + a*n, i.e. (b-a)*n doubles: enough for its p*p + r*r gemm outputs
 * side by side, and disjoint from its sibling's slice. */
static void restricted_rec(bi n, const double *T, const bi *bd, bi i0, bi i1,
                           double *K, bi leaf, double *W, bi depth, ctx_t *ctx)
{
    if (i1 - i0 <= 1 || ctx_err(ctx)) return;
    const bi im = i0 + (i1 - i0) / 2;
    const bi a = bd[i0], m = bd[im], b = bd[i1];
    const bi p = m - a, r = b - m;
    const double one = 1.0, zero = 0.0;
    double *W1 = W + a * n, *W2 = W1 + p * p;
    const int par = depth < ctx->par_depth;

    sylv_rec(n, T, bd, im, i1, i0, im, K, leaf, depth, ctx);
    if (ctx_err(ctx)) return;

    if (par) {
        ctx_task(ctx);
        #pragma omp task default(none) firstprivate(n, T, bd, i0, im, K, a, m, p, r, one, zero, W1)
        {
            scipy_dgemm_64_("N", "N", &p, &p, &r, &one, T + a + m * n, &n,
                            K + m + a * n, &n, &zero, W1, &p);
            add_blocklower(K + a + a * n, n, W1, p, bd, i0, im, -1.0);
        }
        ctx_task(ctx);
        #pragma omp task default(none) firstprivate(n, T, bd, im, i1, K, a, m, p, r, one, zero, W2)
        {
            scipy_dgemm_64_("N", "N", &r, &r, &p, &one, K + m + a * n, &n,
                            T + a + m * n, &n, &zero, W2, &r);
            add_blocklower(K + m + m * n, n, W2, r, bd, im, i1, +1.0);
        }
        #pragma omp taskwait

        ctx_task(ctx);
        #pragma omp task default(none) firstprivate(n, T, bd, i0, im, K, leaf, W, depth, ctx)
        restricted_rec(n, T, bd, i0, im, K, leaf, W, depth + 1, ctx);
        ctx_task(ctx);
        #pragma omp task default(none) firstprivate(n, T, bd, im, i1, K, leaf, W, depth, ctx)
        restricted_rec(n, T, bd, im, i1, K, leaf, W, depth + 1, ctx);
        #pragma omp taskwait
    } else {
        scipy_dgemm_64_("N", "N", &p, &p, &r, &one, T + a + m * n, &n,
                        K + m + a * n, &n, &zero, W1, &p);
        add_blocklower(K + a + a * n, n, W1, p, bd, i0, im, -1.0);
        scipy_dgemm_64_("N", "N", &r, &r, &p, &one, K + m + a * n, &n,
                        T + a + m * n, &n, &zero, W2, &r);
        add_blocklower(K + m + m * n, n, W2, r, bd, im, i1, +1.0);
        restricted_rec(n, T, bd, i0, im, K, leaf, W, depth + 1, ctx);
        restricted_rec(n, T, bd, im, i1, K, leaf, W, depth + 1, ctx);
    }
}

/* Entry point for ctypes. Same contract as sylv_lower_c, plus:
 *   par_depth  spawn OpenMP tasks while recursion depth < par_depth (0 = serial)
 *   blas_mode  0: leave OpenBLAS's thread count alone; 1: set it to 1 for the
 *              duration of the call and restore it on exit
 *   nthreads   OpenMP team size (0 = the OpenMP default)
 *   stats[0..3] out: tasks spawned, OpenMP team size, OpenBLAS threads seen
 *              inside the call, OpenBLAS parallel model (1 pthread, 2 OpenMP)
 * Returns 0, or the first nonzero error. */
bi sylv_lower_c_par(bi n, const double *T, const bi *bd, bi nb, double *K,
                    bi leaf, double *W, bi par_depth, bi blas_mode,
                    bi nthreads, bi *stats)
{
    ctx_t ctx = { 0, 0, par_depth };
    const int old_blas = scipy_openblas_get_num_threads64_();
    if (blas_mode == 1) scipy_openblas_set_num_threads64_(1);
    bi team = 1, blas_in = 0;
    if (par_depth > 0) {
        #pragma omp parallel num_threads(nthreads > 0 ? (int)nthreads : omp_get_max_threads()) default(none) shared(n, T, bd, nb, K, leaf, W, ctx, team, blas_in)
        {
            #pragma omp single
            {
                team = omp_get_num_threads();
                blas_in = scipy_openblas_get_num_threads64_();
                restricted_rec(n, T, bd, 0, nb, K, leaf, W, 0, &ctx);
            }
        }
    } else {
        blas_in = scipy_openblas_get_num_threads64_();
        restricted_rec(n, T, bd, 0, nb, K, leaf, W, 0, &ctx);
    }
    if (blas_mode == 1) scipy_openblas_set_num_threads64_(old_blas);
    if (stats) {
        stats[0] = ctx.tasks;
        stats[1] = team;
        stats[2] = blas_in;
        stats[3] = scipy_openblas_get_parallel64_();
    }
    return ctx.err;
}
