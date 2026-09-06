# Optimization log

A dedicated track, separate from `MAP_LEDGER.md`. That ledger hunts for *new
maps*; this one improves the maps the repository already ships — SSJ first
(#1–15), then extending to purification, IPT refinement, SDC (CPU, C, and
GPU), and the packaging/substrate issues found along the way (#16–43).
**Append here before anything else**, one line per attempt, negative results
included.

## What this is teaching us about the eigenvalue problem

*(rewritten each tick; as of attempt #41)*

**The canonical structure, arrived at and then validated by refutation
(#20): every solver here is a COARSE SUPPLIER plus the REFINEMENT LADDER.**
The ladder (consult-A IPT step ⟂ Newton–Schulz step, alternating — skip
either and you floor, #19) squares the error per ~5-gemm pair. Its basin was
*measured, and it is small*: convergence from coarse error ≲ 1e-3..1e-4,
proportional stall beyond (0.2× the corruption from 1e-2). So refinement
buys the last 7–11 digits and never the first four. The first four are the
actual eigenvalue problem — and they are precision-free, which is where all
the substrate leverage lives.

**Everything measured this campaign slots into that frame.** SSJ = a coarse
supplier with a global-rotation mechanism (its own endgame was already the
ladder's ancestor). Purification = a coarse supplier with a global basin and
pure-gemm flops (fp32-split champion #19 IS coarse+ladder). LAPACK dsyevd =
a coarse supplier that happens to go all the way. Tracking = a coarse
supplier from history. `refine_eigh` now ships the ladder as a public API:
upgrade ANY ≳1e-4 basis — a GPU fp16/fp32 eigensolve, a tracked basis,
either family's split — to fp64 at ~5 gemms per squared digit, no
factorization.

**Optimization is component profiling plus mechanism-driven guards (#21).**
The batch: Gershgorin was 12.5× loose on GOE and the SP2 seed slope is
inversely proportional to the enclosure width — tight power-on-A² bounds
(inflated 25%, Gershgorin-clipped) cut the linear phase; SP2's loop ran in
preallocated ping-pong buffers (the P←P² branch is a pointer swap); the
polish went in-place (|gap| < 10³|W| ⟺ |C| > 10⁻³, one mask absorbing
inf and NaN); the trailing NS step was dropped (final defect = err² ≈
1e-16); G is cached. Two robustness mechanisms surfaced and shipped: a
power-estimate is NOT an enclosure — under-enclosed eigenvalues survive the
McWeeny warmup (its attractor basin reaches ~1.37) and explode only later
under SP2's squaring branch, so the divergence guard lives in the periodic
check and retries from the exact Gershgorin enclosure; and the fp32 route
can cut *through* a 1e-9 cluster it cannot see, caught by a free post-hoc
boundary audit (the boundary gap is known after recursion) with an `eigh`
fallback. **Champion now 4.4×/5.3×/6.7× LAPACK at n=400/800/1600, residuals
1.3e-15–2.0e-13.**

**The champion has no unnecessary steps on this substrate (#22).** Four
existence-level cuts tried, three refuted with mechanisms: the all-fp32
split pipeline (sgeqrf runs at dgeqrf speed — ambush #7 — so fp32 QR saves
nothing and the casts cost, while accuracy drops); inertia-exact rank via
sytrf replacing the McWeeny warmup (ssytrf costs as much as the warmup it
replaces); a conditional second polish (its cheap signal — orthogonality
defect — is NOT a residual estimate; skipping by it broke the battery). One
survived at noise level (bounds 15 → 7 power iterations). The crisp law
underneath: **on this stack, reduced precision pays only through gemm** —
sgemm is 2× dgemm, but ssyevd, sgeqrf and ssytrf all run at fp64 speed —
which is exactly why the SP2 phase (pure gemm) is the only place mixed
precision ever bought anything here, and why tensor-core substrates change
every one of these verdicts at once.

**The compiled port confirms the substrate thesis, partially (#23).** A C
implementation linking the SAME OpenBLAS lands **3.3×/4.3×/5.2× dsyevd**
against Python's 4.2×/5.3×/6.7× — a 1.3× implementation gain from `dsymm`
(half-flop symmetric products NumPy's `@` cannot express), `dsyrk`, one
fused pass where NumPy needs six, and no allocation in any loop. But it does
NOT reach #13's flop-model prediction of 2–3×, and the reason is now visible:
the ratio *grows with n* (3.3 → 5.2 over a 4× size range) because dsyevd's
own leaves and the O(n³) split both scale the same, while dsyevd's constant
improves with size. The algorithm's flop deficit is real, not an artifact —
#13 was right that ~1.3× was substrate and wrong that all of it was.

**The non-symmetric case: the architecture transfers, the splitter does not
(#24).** Purification is a REAL-LINE method — its seed maps lambda to
0.5 + c(mu - lambda) and the map's attracting basins are bounded regions of
C, so it diverges on complex pairs (real Ginibre, |Im|/|lambda| = 0.98) and
on real spectra once eigenvectors are ill-conditioned. The matrix SIGN
function is the correct substitute in the same architectural slot (gemm-only,
global basin, splits on the line Re(z) = sigma) and is already in the repo.
The split then becomes block-TRIANGULAR rather than block-diagonal, and its
backward error is governed by ||P||, the OBLIQUE projector norm: measured
||P|| 3.2 -> 1.5e5 and ||A21||/||A|| 1.5e-14 -> 1.6e-9 as cond(X) runs
10 -> 1e6. **For symmetric A that norm is identically 1** — which is exactly
why the symmetric method is unconditionally stable and the general one is
not. The ladder loses its Newton-Schulz half (non-symmetric eigenvectors are
not orthonormal) but the consult-A half works: 1e-8 -> 2.8e-16 in 4 IPT
iterations. And the prize is ~7x larger: dgeev costs 131-181 gemm-equivalents
here against dsyevd's 17-25.

**The non-symmetric race, run (#25): parity in operations, 5.3x loss in
wall.** SDC-by-sign against dgeev on Ginibre n=400: **88 gemm-equivalents
counted against dgeev's 89 — parity** — but 407 ms against 76 ms measured.
The architecture is not the problem; this implementation of it is, and the
cost is localized: **one `matrix_sign` call is 6.3x the entire dgeev solve**,
and sign + leaves are 90% of the run. Where inside `matrix_sign` remains
unattributed (denormals refuted; my per-iteration decomposition was
single-shot and cache-cold, so it was discarded rather than reported). So
`sdc.py`'s founding claim — a method doing several times more arithmetic
still wins if the arithmetic is gemms — is **true in the ledger and false at
the wall**, pending that one function. The leaf lesson of #17 did transfer:
one split (leaf = n/2) beats recursing to 2x2 by **4x** with equal accuracy,
now the shipped default.

**A gate that is a MAX is a statistic, not a property of the matrix (#26).**
IPT's admission test is `rho = max` over ALL pairs, so one tight k-cluster
disqualifies a whole matrix whose other n − k columns sit at `rho_j ~ 1e-3`.
Because the IPT map is column-separable, restricting it to the admissible
columns is not deflation or locking — it is the same iteration on fewer
columns, exact by construction — and the resonant remainder goes to a dense
solve on a deflated |C|-dimensional basis. Measured 1.3e-15–8.6e-15 where
plain `ipt_eigh` fails at 7e-07–1e-04. But the speed is **parity** (0.97–1.08×
dsyevd), and structurally so: dropping k of n columns saves k/n of IPT's cost.
**The column split buys ADMISSION, not throughput.** That generalizes past IPT
— every basin-limited method here is gated by an aggregate, and the aggregate
is almost always a max over pairs.

**And separability cuts both ways, which is the sharper half.** The property
that makes the restriction exact is the same one that lets two columns
converge to the SAME eigenpair, since nothing couples them: measured at
n=1600, 1582 columns flagged *converged* with rank 1581, two of them returning
the identical eigenvector to |⟨v_j,v_p⟩| = 1.000000. The flags are honest —
each vector really is a fixed point of its own column's map. **Per-column
convergence is a statement about one column's residual and certifies nothing
about the basis being complete**, so the cheap `rho_j` screen is not an
optimization that could be replaced by the solver's own convergence flag; it
is the only thing standing between a column-separable method and a silently
rank-deficient answer. Same shape as #15's verdict that off(B) in a skewed
frame certifies nothing: *a local residual is not a global certificate.*

**The compiled SDC settles #25's paradox: the ledger was right, NumPy was
the gap (#27).** A C port on the same OpenBLAS takes SDC from 7.7–14× slower
than dgeev to **1.6–1.8× slower** (0.56×/0.61×/0.61× at n=200/400/800) — a
**5–8× implementation gain**, against the symmetric port's 1.3× (#23). So
`sdc.py`'s founding claim — a method doing several times more arithmetic
still wins when the arithmetic is gemms — was true in the operation ledger
and false at the wall *only because of the implementation*, and the wall has
now moved most of the way to meet the ledger. The non-symmetric side was far
more substrate-bound than the symmetric one, which is itself the lesson: the
more a method leans on kernels NumPy cannot express (here `dgetri`, and
fused passes over n² that NumPy pays as separate temporaries **every**
iteration), the larger the compiled gain. Phase attribution, now stable
across three sizes: sign 66–71%, leaves 15–19%, pivoted QR 13–14%, gemms
2.6%. **The named remainder, now fixed (#28): two sign evaluations per solve
where one was needed** — not a rejected shift, as #27 guessed, but a leaf of
exactly n/2 sitting just under `r = trace(P)`. Leaf 3n/5 takes the C solver
to **0.60×/0.67×/0.65× dgeev** and the Python one from 412 to 207 ms at
n=200. What remains is the sign function itself: one evaluation costs
0.77–1.02× an entire dgeev solve. The Newton/Newton–Schulz switch looked like
the opening — both steps cost 4n³ but only NS is pure gemm — and **#29
refuted it**: quadratic convergence crosses the whole disputed band in 1–2 of
16 steps, so no threshold can reassign work that is not there. The cost is
the 8–11 steps spent FAR from convergence, whose count is set by how close
eigenvalues sit to the splitting line.

**Substrate ambushes, now six of a kind:** ssyevd runs at dsyevd speed on
this box (1.01×/0.96× — the fp32-LAPACK-coarse idea dies HERE and is the
natural headline on tensor-core substrates). The campaign's portable output
is mechanisms and structure; every ×-number is a claim about one substrate.

**Where this leaves the competition on this CPU:** dsyevd is its own coarse
supplier at 1×, so nothing beats it locally except by supplying coarse more
cheaply than LAPACK — purification-mixed at 4.9–6.7× is the best
LAPACK-free answer. The open decisive question is unchanged and now sharper:
**on substrates where low-precision is genuinely cheap (GPU), coarse+ladder
is the design, and the notebook should race it** — fp16/fp32 cuSOLVER or
fp32-SP2 as coarse, ladder to fp64. Then the SSJ convergence proof.

## What SSJ is, and where the cost sits

```
X ← I
repeat
    B ← XᵀA X ;  d ← diag(B)
    K_ij ← ½·atan( 2B_ij / (d_j − d_i) )      (±π/4 at zero gap; antisymmetric)
    X ← orth( X(I + K) )
```

Per sweep, *by flop count*: 2 gemms (form B) + 1 orthogonalization (QR ≈ 0.67
gemm-equivalents, or an adaptive Newton–Schulz endgame) ≈ 2.67
gemm-equivalents.

> **That model is wrong by 6.6×, and much of this log was calibrated on it.**
> Attempt #5 profiled a sweep: at n=800 it is **17.7 gemm-equivalents**, not
> 2.67. `_orth_qr` alone costs 8.73 (LAPACK QR runs far below gemm efficiency)
> and `_angles` costs 4.82 (a dozen n² elementwise passes, one of them a
> transcendental). Only `form B` (2.04) and `Y = X(I+K)` (1.29) match the
> model. Use the flop model for *asymptotics*; use measured gemm-equivalents
> for anything that decides a design.

Baseline measured for this log (GOE, sequential, min-of-3, `np.linalg.eigh` as
the LAPACK reference):

| n | sweeps | gemm-equiv | residual | wall vs `eigh` |
|---|---|---|---|---|
| 200 | 20 | 53.4 | 1.3e-15 | 13.5× |
| 400 | 24 | 64.1 | 1.2e-15 | 30.9× |
| 800 | 29 | 77.4 | 1.3e-15 | 18.1× |

Wall ratios on this container are noisy (~30%; the n=200 row is a clear
outlier) — **use sweeps and gemm-equivalents as the hardware-free measure**.

Two facts the docs understate and that matter for choosing a direction:

* **The sweep count GROWS with n** — 20 → 24 → 29 over a 4× size range, not the
  "13–20" quoted elsewhere. So SSJ is not merely a constant factor off
  `dsyevd`; the constant itself is drifting upward. Anything that flattens that
  growth is worth more than a fixed-factor saving.
* LAPACK `dsyevd` costs **8.3–18 gemm-equivalents** at N=1000, so even at n=200
  SSJ is ~3–6× off in the hardware-free unit before implementation quality is
  considered. The ~30× wall gap is that, times BLAS tuning.

## The mechanism, established by measurement this session

Do not propose changes that break these — each was probed independently and
found load-bearing:

* **The divide-by-gap generator is where the speed lives.** Replacing it with a
  gradient (Brockett double bracket) costs ~800× even after momentum
  acceleration; the QR and Cholesky-LR flows cost 7–10×.
* **The arctan saturation is not a safety decoration, it is the price of the
  fast generator.** Continuation (homotopy) keeps denominators small but cannot
  make them nonzero, and dies on exact degeneracy where SSJ's saturation
  survives it natively.
* **The polar retraction's saturation is load-bearing too**, not just the
  arctan on the angles. Swapping the polar factor for Cayley — which rotates
  each K-plane by 2·arctan(σ/2) instead of arctan(σ), saturating at π rather
  than π/2 — costs 20→53 sweeps at n=200, 24→266 at n=400, and fails to
  converge at all at n=800. Both saturations are needed, and the weaker one
  degrades *with n*.
* **The symmetric pairing gives the descent property.** A one-sided variant
  aimed at the Schur form loses it and stalls on ~1 instance in 12.
* **ρ(J) is a diagonal-similarity invariant**, so no coordinate reconditioning
  can change any locator's basin.

## Known accelerations (already shipped)

| lever | effect |
|---|---|
| `prologue=k` (unshifted QR steps first) | graded/decaying spectra 45 → 5 sweeps; nothing on flat spectra |
| `precision="mixed"` | ~1.3–1.4× on CPU; more on tensor-core GPUs |
| `X0=` warm start | 1–5 sweeps on a perturbed matrix — but on CPU this never beats a LAPACK re-solve (#14); the tracking case is GPU-only |
| `method="gemm"` | factorization-free; ~2× flops at equal sweeps, all gemm |
| adaptive Newton–Schulz endgame | replaces QR once ‖K‖_F < ½ |

## Measured dead ends — do not retry

| attempt | result |
|---|---|
| over-relaxation γ·K, γ > 1 | slows or diverges for **every** γ tried |
| generator-space momentum | slows for every β tried (the saturation is what it breaks) |
| Anderson acceleration | diverges (RESULTS_JULIA.md, independently reproduced) |
| second-order retraction | no gain |
| deferred orthonormalization | **actively harmful** (#15, re-measured at 8-sweep economics): every skip rule costs sweeps, and it can terminate "converged" with 1e-7 eigenvalue error — off(B) in a skewed frame certifies nothing |
| CholeskyQR2 retraction | slower than QR on this CPU BLAS (18.4 gemm-equiv vs 9.2 at n=800) |
| Cayley retraction (I−K/2)⁻¹(I+K/2) | **does not converge** — n=800 hits the 1000-sweep cap at Δλ 4.8e-2 |

## Open targets, roughly by expected value

1. **Cut the sweep count** (13–20 today). This is the dominant term and the
   most valuable direction. Shifts, deflation of converged columns, a better
   first sweep, anything that reduces iterations without breaking the mechanism.
2. **Cheapen the retraction.** Now the single largest term by a wide margin:
   measured at **8.73 of a sweep's 17.70 gemm-equivalents (49%)** at n=800, not
   the 0.67 the flop model claimed. **No cheaper retraction has been found.**
   Newton–Schulz appeared to cost 4.29 but that measurement was invalid (see
   attempt #7); verified, it costs 19–27 — *more* than QR — on the early
   sweeps where ‖K‖₂ is large. Cayley does not converge. Anything that makes
   the retraction genuinely cheaper remains the highest-value target here, and
   nothing tried so far does.
3. **Exploit structure** — banded/sparse input, where forming XᵀAX densely is
   wasteful.
4. **Deepen mixed precision** beyond the current 1.3–1.4×.
5. **A convergence proof.** None is known. Genuinely valuable and the one item
   here that is a theory contribution rather than an engineering one.

## The GPU question, and how to answer it

`ssj_gpu_colab.ipynb` (repo root) is a standalone Colab notebook that measures
the one thing this repo cannot measure on its own hardware: **whether the
SSJ-to-incumbent ratio shrinks on a GPU.** The argument for expecting it to is
structural — with `method="gemm"` every SSJ flop is a matmul, while `syevd`
spends much of its time in memory-bound `symv` inside the tridiagonal
reduction, which GPUs execute badly.

It reports a **difference of ratios** (SSJ/LAPACK on CPU vs SSJ/cuSOLVER on
GPU), measured in one session, so the answer cannot be confounded by which
machine Colab hands out. It also prints cuSOLVER's cost in gemm-equivalents,
which alone decides the outcome: SSJ needs 55–80, so unless cuSOLVER rises
above that on the incumbent side, SSJ cannot win the cold solve.

Three things worth knowing before reading its output:

* **Consumer GPUs are fp64-crippled** (T4/P100 run fp64 at 1/32 of fp32;
  A100/V100 at 1/2). Cell 1 *measures* the ratio rather than assuming it and
  says which rows are meaningful. A null result on a T4 is not a null result.
* **The cold solve is SSJ's worst case.** The notebook also measures
  warm-started tracking, where SSJ takes 1–5 sweeps and `syevd` has no way to
  accept a warm start at all. That is the only regime where a ratio below 1 is
  plausible, and it is the claim most likely to survive.
* The notebook carries a **standalone copy** of the solver (the repo is
  private, so Colab cannot clone it). Two deliberate GPU-specific deviations,
  both marked in its source: the power iterations drop their per-iteration host
  syncs (~125 per sweep), and the block pass is batched.

**Validated before shipping, on the NumPy path** (the code is
backend-agnostic, so NumPy exercises what CuPy would): all 30
config × spectrum combinations converge with residual ≤1e-14 and
orthogonality ≤1e-12; the batched block pass reproduces the CPU SSJ-BC sweep
counts *exactly* (exact 5-fold degeneracy 69→25, clustered-1e-9 33→9, GOE
n=400 24→10); and the block pass is strictly monotone in off(B) — measured
increase exactly 0.0 — including at n=300, where m=32 does not divide n and
the tail-exclusion path fires.

## Attempts

| # | attempt | verdict |
|---|---|---|
| 1 | **SSJ-BC**: block-cluster preconditioner (block-Jacobi pass on sorted-diagonal blocks) + mass-capped angle gate + Newton–Schulz target floor | **real, verified independently — the first genuine improvement.** See below. |
| 2 | **Integrate SSJ-BC into `src/ssj/core.py`** behind `block_m`, default off; batched block pass; test the `block_until` gate | **shipped.** Sweep gains reproduce exactly. Two inherited claims did *not* survive re-measurement — see below. |
| 3 | **Wall time for SSJ-BC**, the measurement owed by #2 — and the dense-`Qfull` defect it exposed | **fixed and measured.** 1.27–2.11× wall. The block application was costing `n/m`× the flops it needed to. |
| 4 | **Attack the block pass's memory-bound overhead** — config grid, then a component-level breakdown | **mostly negative.** The hoped-for 1.35× is not there. Config tuning is a flat optimum; one real fix found (n=800 1.38× → **1.47×**). |
| 5 | **Profile the sweep body**; test whether the cheaper retraction wins | **cost model corrected (6.6× off); one hypothesis refuted, one real 1.60× win.** `method="gemm"` + BC is now the fastest configuration. |
| 6 | **Rebuild `_angles` in place**; O(n log n) tie detection instead of O(n²) | **shipped, bit-identical.** 2.0–2.9× on the map itself, **1.04–1.09× end to end** — diluted by Amdahl. |
| 7 | **Cheapen the retraction** (target #2, 49% of a sweep): Cayley transform; re-verify the Newton–Schulz comparison | **negative, and it invalidates a number in #5.** Cayley does not converge at n=800. QR is the cheapest verified retraction. |
| 8 | **Compose the globalizer with the manifold-free endgame** (`ssj_ipt_eigh` + BC), and instrument where the basin opens | **shipped, with a real bug found by the output assert.** The basin opens as a *cliff*; hybrid+BC = 12 sweeps + 6 gemms at n=800. |
| 9 | **Anatomy of the pre-cliff phase, then a block-size SCHEDULE** (big blocks early, small late) | **the campaign's best result.** GOE n=800: 15 → 8 sweeps; wall 1.90× over plain, 2.13× with the hybrid — 13.5–15.9× LAPACK, from 28–34×. |
| 10 | **Is the merge local?** K/B mass vs sorted distance; block-passes-only solver; banded-K map | **decisively no — with the campaign's sharpest mechanism finding.** Angles are local, couplings are not; rotation mass ≠ annihilation work. |
| 11 | **The full composition: mixed × schedule × hybrid**, plus the fp64-phase block policy it needed | **champion config, 2.33× over plain (16–18× LAPACK) — and gains compose by Amdahl, not multiplication.** |
| 12 | **Bring the GPU notebook up to the composed solver** (schedule, predictive NS, IPT hybrid, mixed segments) | **shipped and validated** — 50 config × spectrum rows pass on the NumPy path; hybrid runs GOE n=200 in 4 sweeps + 8 gemms. |
| 13 | **Audit the floor claim**: decompose measured-vs-modelled per component; test symmetric BLAS (syrk/syr2k, BLAS-level CholeskyQR2) | **floor claim corrected — algorithm is ~2–3× LAPACK in flop units; substrate ~6×, not reclaimable from Python on this stack.** scipy/numpy BLAS mismatch caught by control. |
| 14 | **Tracking**: warm-start crossover chart; schedule-head and entry-QR defects | **the CPU tracking niche is dead — warm never beats LAPACK here** (2.6× at best). Two warm-path fixes shipped; niche relocated to GPU, where the notebook tests it. |
| 15 | **Re-measure the era-stale dead end**: deferred orthonormalization at 8-sweep economics | **dead end confirmed and upgraded** — it breaks the convergence certificate, not just the speed. The retraction is also the stopping test's meaning. |
| 16 | **Is IPT the only pure-gemm endgame?** (user steer) — map the families; prove ρ(p(B)) invariance; measure the purification recursion end to end | **basin invariance proven + verified; purification loses 1.3× on CPU at full accuracy — the strong second family, GPU-shaped.** |
| 17 | **Close purification's gap**: randomized extraction, leaf tuning, mixed purify | **NEW CPU CHAMPION — 8.3×/9.9× LAPACK** (vs composed SSJ 12×/16×), shipped as `purify_eigh` + tests. Mixed purify refuted with mechanism: the map freezes subspace error. |
| 18 | **Compose the families**: one IPT step polishes the purified basis; SP2 replaces McWeeny; split-verification fallback | **champion at full accuracy: 6.0–9.3× LAPACK, resid 3e-15.** Suite caught SP2×degeneracy; safety net free on the happy path. |
| 19 | **fp32 splits + the refinement ladder** (consult-A polish ⟂ NS re-orth, alternating) | **champion again: 4.9×/6.7× LAPACK shipped as `precision="mixed"`.** The polish alone floors at err² — the interleaved NS step restores quadratic refinement. |
| 20 | **Rethink the structure**: is the ladder the whole algorithm? Measure its basin; test fp32-LAPACK coarse | **structure settled: coarse (≲1e-4, precision-free) + ladder (last digits). Basin is SMALL (stalls from 1e-2), ssyevd = dsyevd here (ambush #6). `refine_eigh` shipped as the reusable half.** |
| 21 | **Optimize the champion**: profile-driven batch (tight bounds, in-place SP2, in-place polish, drop trailing NS, cached G) + two new guards | **4.4×/5.3×/6.7× LAPACK at n=400/800/1600 (from 4.9×/6.7×), all clean runs, full accuracy.** |
| 22 | **Cut unnecessary steps**: all-fp32 pipeline, inertia rank, conditional polish, bounds trim | **minimality verdict — three cuts refuted with mechanisms, one at noise level. Every surviving step earns its place; CPU optimization is converged.** |
| 23 | **Compiled implementation** (C + the same OpenBLAS): `csrc/purify_eigh.c` | **3.3×/4.3×/5.2× dsyevd at n=400/800/1600**, from Python's 4.2/5.3/6.7 — 1.3× is implementation, and the flop deficit is confirmed real. |
| 24 | **Does the method transfer to non-symmetric A?** (user question) — splitter, split quality, ladder, economics | **architecture yes, splitter no.** Purification is real-line-only; sign replaces it. Split error scales with the oblique ||P||. Incumbent is 7x weaker — the bigger prize. |
| 25 | **Race SDC-by-sign against dgeev** end to end; leaf sweep | **parity in op counts (88 vs 89 ge), 5.3x loss in wall.** Leaf lesson transfers (4x, shipped as default). The gap is one function: `matrix_sign`. |
| 46 | **"Fan out 5 ideas to improve the algo"** (user request; 5 explorers in worktrees, serial load-checked races, adversarial verifiers) | **Landed, opt-in: adaptive sweeps** (fixes near-sym n=1000, 8.2e-11→1.4e-14 for 1.13×; verifier found its exit test did not imply the eigenvalue spec → `tol=1e-14`), **faster Sylvester kernel** (1.36×/1.20×/1.14×, agreement 1e-15), **non-orthogonal eigenvalues path** (3.83 vs 9 gemm-eq, 1.14×/1.19× at n=500/1000, accuracy equal on every class), **task-parallel Sylvester** (1.58×/1.56×/1.34× on the kernel once OpenBLAS's 100 ms post-gemm spin-wait is disabled; end to end 0.87–0.99×). **Refuted**: trust region on K (K sits at adjacent near-degenerate pairs, no step length helps; merging those pairs into 2×2 blocks rescues cond=1e2 n=600, not cond=1e3); Hessenberg inverse iteration as a solver (coarse phase 0.91× dgeev — but the verifier overturned its "memory floor": a storage-free Hyman recurrence does 2 steps in 2 gemm-eq; ceiling 1.15–1.3×, one measurement away). **Two of my own race results were contaminated** and caught by verifiers. |
| 45 | **"Look for breakthrough optimizations"** (user request) | Four candidates measured, none a breakthrough on this hardware, and the reasons are now quantitative. **Global Schur sweeps**: refuted — from identity, random, fp32-Hessenberg or 5 RQ steps, a trust-region sweep makes no progress in 60 sweeps (0.70→0.69); the sweep is a refiner with a ~1e-1 basin that needs the eigenvalue pairing fixed. **One sweep + O(n²) diagonal correction** `(UK−KU)_II`: shipped as `eigvals32_refined`, equals two sweeps (4.5e-15 vs 4.7e-15) at 5 fewer gemms; dropping the `(KU)_II` term leaves 1.7e-10. **The CPU floor**: fp32 `sgees` is 0.75–0.85× of `dgeev` by itself, so eigenvalues-only can never win (measured 0.55–0.84×). **The T4 ceiling**: fp64 gemm at 223 GFLOPS means one refinement ladder pair (4 fp64 gemms) costs 0.75× of `syevd` at n=2048 — no coarse solve, however cheap, can beat cuSOLVER by more than ~1.2× at fp64 accuracy. The remaining opening is non-symmetric on GPU (`xgeev` at 48–197 gemm-eq), needing a device real-Schur coarse and a device Sylvester. |
| 44 | **"Crack this: make a better eigensolver"** (user request) | Three levers: two refuted with mechanisms, one **built, measured, and a narrow first**. Deflating the sign iteration promised 1.3–1.8× and is capped at ~20% by the roundoff floor of X²−I; with #42 that is an **impossibility bound for sign-SDC** (8 Halley steps > 75% of `xgeev` at n=1024). fp32 `sgees` IS 1.7–2× faster than fp64 (`refine_eig`'s docstring said otherwise — the #41 bug). **Orthogonal Schur refinement with an exact Sylvester solve is quadratic on Ginibre** (1.4e-6 → 1.8e-11 → 9e-16); the IPT/SSJ "coupling over gap" step diverges. The Sylvester had to go to C — `dtrsyl` runs at 0.16 GFLOP/s and OpenBLAS's `dtrsyl3` is slower still — with a hand-written leaf. **Measured: fp32 `sgees` + 2 sweeps beats `dgeev`-with-vectors 1.0–1.3× and `dgees` up to 1.2× on Ginibre n=250–1500 at fp64 accuracy — the campaign's first non-symmetric CPU win.** Loses to eigenvalues-only `dgeev` (0.6–0.8×); near-sym above n≈500 needs a third sweep. |
| 43 | **Does SDC have non-speed value?** (user question) — measured, and found a defect while measuring | **`matrix_sign` had no stagnation test: `tol` is absolute but the reachable floor is set by cond(V)** (6e-13 at cond 1, 2.5e-9 at 1e3). On cond(V)≥100 it converged in 5–6 steps, spun 54 more, raised; `sdc_eigvals` then tried 12 more shifts into the same floor and fell back to `eigvals` — **10× slower than just calling dgeev, for a bit-identical answer.** Fixed. Then: **counting is 1.3–1.8× dgeev, partial spectra 1.0–1.3×, and the invariant subspace is 9 ORDERS better than the eigenvector route on a clustered spectrum (3.7e-14 vs 1.2e-02).** |
| 42 | **The bracketed T4 run** (user ran it) | **the power-of-two worry is CLOSED on the incumbent: `xgeev` is flat** (5.7/5.4/5.2 and 1.9/1.9/1.8 ns/n³ across 250/256/264 and 500/512/520), so #36/#38's wins were real. **Halley confirmed exactly as predicted** — wins Ginibre 1.11×/1.25×/1.12×/1.11× at n=250–512 where Newton loses 0.70× at n=500; back-solved `inv/gemm` = 5.7 at n=512 against the stated 4.9 threshold. Two NEW size traps found: the **host** baseline carries dgeev's n=512 penalty (1.62–1.74×), and **cuBLAS gemm is 1.6–2.5× WORSE at n=1000 than at n=1024** — the mirror image of the CPU. SDC still loses at n≥1000. |
| 41 | **Full optimize SDC** (user request, 14-agent workflow) | **the biggest win was a PACKAGING bug: numpy and scipy ship separate OpenBLAS pools and fight on 4 cores — 2.0×–6.1× end to end**, accuracy unchanged. My cost table was stale (inverse 5.35→3.90) and mis-sized two levers. **Protocol sizes were powers of two: dgeev takes an 88% cache penalty at n=512**, so SDC's "win" there was an artifact — off the trap it loses 1.35–1.54×. All five levers refuted or noise. |
| 40 | **Correction** (user supplied the source) | **cuSOLVER DOES have `xgeev`**; `cupy.linalg.eig` → `_geev` → `cusolver.xgeev`, device-resident. My "no geev" claim was stale across #34–#36. **This strengthens #36: the 1.39×/1.13× wins are over a genuine vendor DEVICE kernel.** Also explains xgeev's un-cubic scaling as a young kernel with large fixed cost. |
| 39 | **Instrument the split accuracy** (user request) | **cause found: an eigenvalue 1.83e-04 from the splitting line at n=1024.** Moving the shift fixes it 25–250×. The retry machinery already existed; the gate was **1e-6, with 25892× to 17-MILLION× headroom — it had never fired.** Shipped `gate=1e-11`: 99× better accuracy at n=1024, 2.5× sign cost there only, nothing changes at n≤512. |
| 38 | **Device-leaf run** (user ran it) | prediction held in DIRECTION (loses at 1024), off 8–15% in magnitude. Best SDC: **1.39× / 1.15× / 0.79×** vs `cupy.linalg.eig`. **The win is confirmed CPU-bound** — at n=256 a 128×128 device eig costs 54.1 ms against a host round trip's 15.1. Crossover measured at 384–512 (`LEAF_DEVICE_MIN` 384→450). Accuracy loss localized to the SPLIT: all four leaf strategies give identical 4.2e-11. |
| 37 | **Solve leaves on the device** (user request) | `leaf_solver` gains `device`/`auto`; SDC becomes a PRECONDITIONER for `cupy.linalg.eig`. Crossover measured between 256 and 512, and 3n/5 puts leaves right on it. **Prediction recorded: preconditioning loses narrowly at n=1024** (~868 vs 790 ms) because `eig` scales 3.07× not 8× from 512→1024. |
| 36 | **The SDC GPU run** (user ran it) | **first win over a vendor eigensolver in the whole campaign: 1.13× cupy.linalg.eig at n=512** (1.08× at 256, 0.62× at 1024). Three predictions falsified: cupy HAS `eig`; `leaf=deep` is 4.4–16.4× SLOWER not faster; and my gemm-eq column was mixed-device. `scale=none` wins 1.1–2.1× and is now default. |
| 35 | **A standalone SDC notebook** (user request) — `sdc_gpu_colab.ipynb` | probe measures SDC's OWN operations (gemm/inverse/QR in gemm-equivalents), not the fp32:fp64 ratio. Found a 2-factorizations-per-step regression in #34's port; **first race of determinantal scaling: unscaled costs +1..+2 steps of 10-15 to save 33% per far-field step.** |
| 34 | **Port SDC into the GPU notebook** (user request) | cells 10–11 added, validated on the NumPy path (7.9e-15..1.0e-11 across Ginibre/planted/near-sym/companion). Two forced changes: randomized range-finder for the split basis (no pivoted QR on device), and a leaf choice — host round trip vs recurse-to-2×2 — because **cuSOLVER appears to have no `geev` at all**. |
| 33 | **The GPU run, on a T4** (user ran it) | **the all-gemm thesis FAILS here: cuSOLVER costs 15.3→6.9→5.4 gemm-equivalents, FEWER than CPU dsyevd's 8-18 and falling with n.** The ladder's premise held (fp32 eigh 3.3-3.9× cheaper) and it still lost: at n=2048 the whole fp64 solve is 5.4 gemms, so not one 5-gemm pair fits. Caveat: a crippled-fp64 die deflates every gemm-eq count. |
| 32 | **Can the coarse supplier run at 16 or 8 bits?** (user question) | **fp16 and bf16 both reach 1.1e-15 — once the polish guard is loosened; fp8 cannot (beyond the ladder's hard wall).** The shipped guard is a constant fitted to fp32 and is the only thing blocking 16-bit. But no constant works for fp16 across GOE *and* clusters, so it must become adaptive. |
| 31 | **Work on SDC** (user) — shift probe, which found a catastrophe instead | **#29's `ns_switch=0.9`, swept on Ginibre alone, made SYMMETRIC input 54× slower than dgeev** (665 iters, 12 failed shifts, fallback). NS's region is in the operator norm; dev is Frobenius/√n. Correct test is ‖I−X²‖_F < 1 = a 1/√n scaling law. **symmetric n=800: 13448 → 422 ms.** |
| 30 | **Work on SDC** (user) — scaling sweep, then the far-field convergence test | **scaling refuted too (unscaled ≈ determinantal; pre-scale worth 0 iterations), but half a far-field step was a gemm that only tested convergence.** Gate on the Newton update norm: **0.67×/0.73×/0.73× dgeev**, identical iteration counts; Python 207→124 / 748→587 ms. Surfaced a pre-existing silent non-convergence. |
| 29 | **Cheapen the sign iteration** via the Newton→Newton-Schulz threshold (#28's named target) | **refuted, with the trajectory.** Quadratic convergence crosses the whole disputed band in 1–2 of 16 steps, so there is nothing to reassign; past 1.0 it degrades. 0.9 shipped at noise level (3–5%). Real cost is the 8–11 far-field steps. |
| 28 | **Improve the C SDC** — instrument the shift guards, then the leaf | **the #27 diagnosis was a guess and was wrong: ZERO shifts are ever rejected.** The second sign call is a second split, caused by leaf = n/2 landing just under r = trace(P). Leaf 3n/5: **0.60×/0.67×/0.65× dgeev** (C), 412→207 / 1315→748 ms (Python). |
| 27 | **SDC in a compiled language** (user request) — `csrc/sdc_eig.c`, same OpenBLAS | **0.56×/0.61×/0.61× dgeev at n=200/400/800, from Python's 0.07×/0.13× — a 5–8× implementation gain.** #25's ledger was right; NumPy was the whole gap. Sign is 66–71%, and one wasted shift retry is ~1/3 of the run. |
| 26 | **Can IPT run on the separated eigenvalues while another algorithm takes the rest?** (user question) — column split, shipped as `ipt_hybrid_eigh` | **yes, and exactly: 1.3e-15–8.6e-15 where plain IPT fails at 7e-07–1e-04.** Speed is parity (0.97–1.08×) — the split buys ADMISSION, not throughput. Screen is a SAFETY property: unscreened, two columns converge to the *same* eigenpair. `ipt_rate_columns` vectorized, bit-identical, 2.4–4.6×. |

### 1. SSJ-BC — verified

The agent first instrumented *why* the sweep count grows: `diag(B)` must climb
from spread ‖A‖/√n to the true spectral spread, costing ≈½·log n sweeps, and
while the spread is small nearly every gap is comparable to every coupling —
7697 pairs saturate at ±π/4 at n=400 and the contraction rate sits at 0.99.
The block pass hands the iteration ~√m of that spread for free.

**Reproduced independently against the shipped `ssj_eigh`** (sweeps are
load-independent; wall measured with the box quiet):

| case | shipped | BC m=32 | BC m=n/8 |
|---|---|---|---|
| GOE n=200 | 20 | **9** | 9 |
| GOE n=400 | 24 | **11** | 10 |
| GOE n=800 | 29 | **14** | 10 |
| exact 5-fold degeneracy n=200 | 69 | 25 | 26 |
| clustered 1e-9 n=200 | 33 | **9** | 9 |

Wall, quiet machine, min-of-3: **1.21× / 1.38× / 1.46×** at m=32 and
**1.27× / 1.44× / 1.75×** at m ∝ n, for n = 200/400/800 — the margin *grows*
with n. Residuals 1.2e-15…1.9e-14, orthogonality ≤2.8e-14 throughout.

**The growth flattening is the real result.** Shipped sweeps go 20 → 24 → 29
over n=200→800; with m ∝ n they go **9 → 10 → 10**. That is the term the
baseline section flags as mattering most.

**Two corrections to the proposing agent's report**, both found by re-measuring:

* **The degeneracy claim does not reproduce at its stated size.** It reported
  70 → 8 sweeps (8.75×) on exact 5-fold degeneracy; on my construction I get
  69 → 25 (2.8×). Still a real gain, and still the largest of any spectrum
  tested — but a third of the claim. Constructions differ, which is exactly why
  the number needs restating rather than inheriting.
* **The shipped defaults are the configuration the agent discarded.**
  `ssj_bc` defaults to `block_m=16, block_passes=1, part="gap"`, but every
  measured result used `m=32, passes=2` with *equal-chunk* partitioning — and
  the report explicitly finds gap-partitioning **worse**. With the defaults the
  wall gain vanishes entirely (1.02×, 1.00×), which is how I first mismeasured
  this. Any integration must ship the tested configuration as the default.

**Not yet integrated**, deliberately. It is not a strict win — a tight `X0`
warm start regresses 2 → 3 sweeps, because the block pass fires on an iterate
that is already nearly converged. So it belongs behind an option, default off,
until that case is handled. It also required a companion fix (Newton–Schulz
target floored at `0.1·tol`); without it the faster convergence outruns a
tolerance calibrated for the old rate and silently loses 2–3 digits — a good
reminder that an acceleration can break a downstream tolerance.

**What it is, stated honestly:** a *preconditioner around* SSJ, not a change to
the map. The generator, the arctan saturation and the symmetric pairing are
imported unmodified. With m ∝ n it is "SSJ preconditioned by one level of
block-Jacobi", which the agent says plainly and which should not be described
as "SSJ got faster". And SSJ remains 24–29× LAPACK even with it.

### 2. SSJ-BC integrated — and two inherited claims that did not survive

Shipped in `ssj_eigh` as `block_m` (0 = off, unchanged default), with
`block_passes=2` and `block_until=0.0`. `test_default_is_unchanged` asserts
`block_m=0` reproduces the untouched iteration bit for bit. 131 tests pass
(19 new, in `tests/test_block_cluster.py`).

**The block pass was rewritten, not ported.** The prototype loops over blocks
in Python, issuing `n/m` small eigensolves and `2n/m` small gemms — latency-
bound, and badly so on GPU. The shipped version rolls the sorted diagonal
cyclically by `offset` instead of cutting a ragged head and tail, so every
block has size exactly `m`, **one batched `eigh`** handles all of them, and
the block-diagonal factor is assembled once so applying it is two gemms.
Because it is a rewrite, none of attempt #1's numbers were inheritable; all
were re-measured.

Sweep counts (`method="auto"`, GOE seed 1), against attempt #1's independently
verified column:

| case | shipped default | integrated BC m=32 | attempt #1 verified |
|---|---|---|---|
| GOE n=200 | 20 | **9** | 9 |
| GOE n=400 | 24 | **11** | 11 |
| GOE n=800 | 29 | **14** | 14 |
| exact 5-fold deg n=200 | 69 | **25** | 25 |
| exact 5-fold deg n=500 | 74 | **31** | — |
| clustered 1e-9 n=200 | 33 | **9** | 9 |
| zero diagonal n=200 | 21 | **9** | — |

An exact match on every case attempt #1 covered. Accuracy holds throughout:
|Δλ|/‖A‖ ≤ 6e-15, residual ≤ 4.5e-14, orthogonality ≤ 2.9e-14. Also verified
on `gemm` (25 → 10), `cholqr2`, `mixed` precision, and complex Hermitian.

**Claim that did not reproduce — the warm-start regression.** Attempt #1
records "a tight `X0` warm start regresses 2 → 3 sweeps", and that single fact
is why it was left unintegrated. It does not happen here. Measured, with
`X0` = the exact eigenbasis of a nearby matrix:

| perturbation | default | BC gated | BC ungated |
|---|---|---|---|
| ε=1e-6, n=200 | 2 | 2 | 2 |
| ε=1e-4, n=200 | 3 | **2** | **2** |
| ε=1e-6, n=400 | 2 | 2 | 2 |
| ε=1e-2, n=400 | 5 | **3** | **3** |

BC does not regress the warm start — it *improves* it, and gating changes
nothing. Whether the difference is the batched partitioning or the prototype's
`part="gap"` default is not established; what is established is that the
blocker is absent from the shipped implementation.

**Consequence: `block_until` defaults to 0.0, not the 1e-3 I first wrote.**
I added the gate to protect against the regression above, then measured what
it costs. It is a pure loss:

| case | gate 0.0 | gate 1e-6 | gate 1e-3 |
|---|---|---|---|
| exact 5-fold deg n=200 | **25** | 25 | 38 |
| exact 5-fold deg n=500 | **31** | 38 | 51 |
| clustered 1e-9 n=200 | **9** | 9 | 12 |
| GOE n=400 | **11** | 11 | 12 |

The gate switches the preconditioner off precisely on the spectra it exists
for — tight clusters are still being resolved well below rel_off 1e-3. Kept as
a knob, defaulted off. **Had I shipped the default I reasoned my way to rather
than the one I measured, degenerate spectra would have lost a third of the
gain silently** — the same shape of error as attempt #1's untested defaults.

**Wall time: measured in attempt #3**, which also found and fixed a defect in
what this attempt shipped. The sweep ratio is *not* a wall ratio — a BC sweep
buys a batched `eigh` and the cost of applying it.

### 3. Wall time — and the defect measuring it exposed

Attempt #2 shipped sweep counts and owed a wall figure. Measuring it found
that **most of the sweep gain was being handed straight back.**

**The defect.** #2 assembled the block-diagonal factor into a dense
`(keep, keep)` matrix so that applying it was "two gemms rather than 2·nb
small ones". That is a flop *pessimization*: a dense gemm against a
block-diagonal operator does `n/m` times the necessary work. Modelled, in
n³-gemm units, per pass:

| n | batched eigh | dense `Qfull` | block-diagonal | waste |
|---|---|---|---|---|
| 200 | 0.319 | 2.765 | 0.461 | 6.0× |
| 400 | 0.080 | 2.765 | 0.230 | 12.0× |
| 800 | 0.021 | 3.000 | 0.120 | 25.0× |

A sweep is ~2.67 gemm-equivalents and `block_passes=2`, so the dense form was
adding ~6.0 — **more than doubling the cost of every sweep**. This is
load-immune arithmetic and needs no quiet box to trust.

**The fix.** Apply Q batched over the `(nb, m, m)` stack via reshape and
transpose, with no Python loop and no dense factor. Wall, before → after:

| case | before fix | after fix |
|---|---|---|
| GOE n=200 | 1.10× | **1.27×** |
| GOE n=400 | 1.12× | **1.39×** |
| GOE n=800 | 1.15× | **1.38×** |
| 5-fold deg n=200 | 1.46× | **1.67×** |
| clustered 1e-9 n=200 | 1.91× | **2.11×** |

131 tests still pass, including block-pass monotonicity and orthogonal
similarity, so the batched application is exactly equivalent.

**Measurement method**, since the box is shared and was not reliably quiet:
the script blocks until the 1-minute load average is under 0.40, interleaves
default / BC / LAPACK *within each repetition* so drift lands on all three
equally, takes min-of-7, and re-times LAPACK at the end as a contamination
check. That check reported 16–17% drift — **downward** (LAPACK 21.6 → 18.0 ms
at n=400), i.e. the box got quieter as the run progressed, so the absolute
`BC/LAPACK` column carries ±15% but the interleaved speedup column does not.
For calibration, LAPACK here runs 1.15–1.25× the quiet-box reference recorded
at the top of this log.

**Still unexplained, and the next target.** At n=800 the flop model predicts
1.87× (77.4 gemm-equivalents against 41.3) but wall delivers 1.38×. The gap is
that a block pass is **memory-bound, not flop-bound**: it does two full n²
gathers (`B[p][:, p]`) plus the reshape/transpose copies, none of which the
flop model counts. Removing or fusing those gathers is the concrete next
improvement, and would be worth ~1.35× on top of what is measured here.

**Where this leaves SSJ-BC:** 17–31× LAPACK on GOE, against 20–46× for the
shipped default. A real improvement, and still not competitive on a cold dense
solve — which is what the GPU notebook exists to re-ask on hardware where the
incumbent is weaker.

### 4. The memory-bound overhead — mostly a negative result

Attempt #3 logged the gap between the flop model (1.87× at n=800) and measured
wall (1.38×) as memory traffic, and estimated ~1.35× available from removing
it. **That estimate was wrong.** Two lines of attack, one small win.

**Config tuning is a flat optimum — do not retry.** A block pass costs
arithmetic that grows with `m` while the sweep saving also grows with `m`, and
the two cancel almost exactly. Modelled total gemm-equivalents over the grid:

| config | GOE n=400 | GOE n=800 | 5-fold deg n=200 | clustered n=200 |
|---|---|---|---|---|
| default | 64.1 | 77.4 | 184.2 | 88.1 |
| m=32 p=1 | 41.7 | 47.8 | **93.2** | 41.4 |
| m=32 p=2 | **36.2** | 41.3 | 105.8 | **38.1** |
| m=64 p=1 | 41.4 | 44.7 | 126.6 | 43.8 |
| m=64 p=2 | 38.1 | 39.5 | 176.7 | 49.5 |
| m=128 p=2 | 49.5 | **38.1** | 267.7 | 60.9 |

The best config differs per case and the optimum is shallow (36–41 across most
of the grid at n≥400). The hypothesis that `(m=64, p=1)` would beat
`(m=32, p=2)` by halving the permutations is **false** — it is worse at three
of four cases. `m=32, passes=2` is a fine default; there is no tuning win here.

**The flop model understates a block pass by ~21×.** Measured components, one
pass at n=800, m=32, in units of one n³ gemm (quiet box, min-of-7):

| component | cost | note |
|---|---|---|
| permute B (two-sided) | 0.68 | pure memory traffic |
| permute X | 0.43 | pure memory traffic |
| extract blocks | 0.00 | free |
| batched `eigh` | 0.71 | ~130 µs per 32×32 block — call overhead, not flops |
| apply ×3 | 1.14 | |
| **total** | **2.96** | **model said 0.141** |

So the overhead is not one removable copy; it is spread across permutation,
LAPACK call overhead, and the applies. Two levers tested against it:

* **Batched `eigh` vs a Python loop of `eigh` calls: a wash** (within noise at
  every size). The ~130 µs per 32×32 block is LAPACK entry cost and is not
  recoverable by restructuring.
* **The apply: a real but small win.** Attempt #3 chose the batched
  reshape/transpose form on the assumption that a Python loop is bad. On
  *NumPy* that assumption is wrong — each column block is a contiguous slice,
  so a loop of `nb` gemms writes the target in place with no temporary at all,
  and `nb` is only ~25. Measured 1.15–1.69× on the apply alone.

**Shipped:** the apply is now looped on NumPy and batched on CuPy, chosen by
backend, since a GPU genuinely does prefer the batched form (`nb` kernel
launches are latency-bound there). A test pins the two implementations against
each other on NumPy so the GPU branch cannot drift untested.

**Wall, quiet box, interleaved min-of-7** (contamination check 4.9–5.8% drift,
the cleanest run in this log; LAPACK calibrates at 1.07–1.13× the reference):

| case | attempt #3 | now |
|---|---|---|
| GOE n=200 | 1.27× | 1.27× |
| GOE n=400 | 1.39× | **1.41×** |
| GOE n=800 | 1.38× | **1.47×** |
| 5-fold deg n=200 | 1.67× | 1.65× |
| clustered 1e-9 n=200 | 2.11× | **2.19×** |

+6.5% at n=800, ~1–4% elsewhere, and nothing at n=200. A real gain, an order
of magnitude short of the 1.35× attempt #3 predicted. **The prediction was
wrong because it assumed the overhead was one identifiable copy; it is
distributed, and most of it is irreducible LAPACK and permutation cost.**

Sweep counts are unchanged except exact 5-fold degeneracy, which moved 25 → 26
— gemm blocking differs between the two applies, which shifts a borderline
convergence test by one sweep. Benign, and worth knowing when comparing runs.

**What is actually left at n=800:** the sweep body itself is ~110 ms while the
two block passes add ~55 ms. Halving the sweep count is therefore bought at
50% overhead per sweep, which is the whole story of the 1.47×. Further gains
have to come from the *sweep body*, not the block pass.

### 5. The sweep body — a corrected cost model, and a 1.60×

Attempt #4 concluded that further gains must come from the sweep body. Two
things came out of profiling it: the log's cost model is wrong, and the
Newton–Schulz floor added in #2 was quietly costing 1.6×.

**The cost model was understated 6.6×.** One sweep at n=800, measured against
a same-size gemm on a quiet box (min-of-7):

| component | measured | flop model |
|---|---|---|
| `_orth_qr` | **8.73** | 0.67 |
| `_angles` | **4.82** | ~0 |
| form B (2 gemms) | 2.04 | 2.0 ✓ |
| `Y = X(I+K)` (1 gemm) | 1.29 | 1.0 ✓ |
| symmetrize + off_frob | 0.68 | ~0 |
| **sweep total** | **17.70** | **2.67** |

The two gemm terms are accurate; everything else is not. QR runs far below
gemm efficiency, and `_angles` is a dozen n² elementwise passes. For reference
`_orth_cholqr2` measures 18.36 — on its own more than a whole sweep, which
independently confirms this log's existing dead-end entry for it.

**Refuted: "the cheaper retraction wins."** The profile shows
`_orth_ns_adaptive` at 4.29 against QR's 8.73, suggesting `method="gemm"`
(which uses Newton–Schulz every sweep, safe because its spectral cap keeps
σ(I+K) ≤ √2 < √3) should be ~2× faster. **End to end it is 1.05×.** The
profile timed NS at a *fixed* target of 1e-9; the real path uses an adaptive
target that tightens toward 1e-15, and adds a power iteration each sweep.
Generalizing from one unrepresentative operating point — the same error shape
as attempt #3's flop model.

**Found instead: the `_ns_target` floor fires from the first sweep.** With BC
active, #2 set the target to `min(base, 0.1·tol)` unconditionally. For `gemm`,
`base = 0.05·rel_off`, so at rel_off ≈ 1 the very first sweep was being asked
for 1e-14 orthogonality — several Newton–Schulz iterations nobody needs, every
sweep. The defect only has to be small on the *last* sweep, because the
product-form retraction re-measures and corrects it each time.

Now it tightens only when the contraction just observed predicts convergence
within `_NS_TIGHTEN_MARGIN · tol`. **Cold GOE, quiet box, interleaved
min-of-5** (contamination 7.4–8.8%):

| margin | n=800 gemm+BC | n=1200 gemm+BC | warm start ε=1e-6 |
|---|---|---|---|
| always-on (#2) | 2812 ms (1.00×) | 8061 ms (1.00×) | 2 sweeps |
| 1e12 | 1917 ms (1.47×) | 5419 ms (1.49×) | 2 sweeps |
| **1e9 (shipped)** | **1755 ms (1.60×)** | **4958 ms (1.63×)** | **2 sweeps** |
| 1e6 | 1805 ms (1.56×) | 5159 ms (1.56×) | 3 — **regression** |

1e9 is best on both axes. Too thin and a warm start beginning at rel_off ≈
3.6e-6 never tightens at all and loses a whole sweep; too wide and cold solves
tighten from sweep one and give the saving back. **Tightening a sweep early
costs a few NS iterations; tightening a sweep late costs an entire sweep** —
so the optimum sits wide.

**Accuracy is not paid for this.** The sensitive combination is a 1e-9 cluster
under `method="gemm"`, which without *any* tightening loses 2–3 digits
(|Δλ|/‖A‖ 4.5e-13, orthogonality 4.8e-12 — #2's claim, verified). At margin
1e9 it finishes at **2.5e-15 and 7.0e-15**, matching the always-on floor's
2.9e-15 and 9.5e-15. Across GOE, degenerate and clustered spectra at both
methods, |Δλ|/‖A‖ ≤ 6.6e-15 and orthogonality ≤ 1.5e-14.

Also verified, since #2 measured the floor for both paths: **the floor buys
`method="auto"` nothing** — identical sweeps and error with and without, on
all four spectra — because `auto` only reaches Newton–Schulz once ‖K‖_F < 0.5,
by which point its `rel_off²` target is already tight.

**`gemm` + BC is now the fastest configuration**, having been the slowest:
28.9–29.7× LAPACK against `auto` + BC's 30.1–36.5×, and 47× before this fix.
134 tests pass, 3 new — including one pinning `_ns_target` directly so the
early-loose/late-tight behaviour cannot silently regress.

### 6. `_angles` rebuilt in place — bit-identical, and Amdahl-limited

Attempt #5's profile made `_angles` the second-largest term in a sweep (4.82
gemm-equivalents at n=800, 9.29 at n=400 — a third of the sweep there). It had
never been optimized. Two structural observations, both testable:

* **Tie detection was O(n²) and needn't be.** Off the diagonal, `gap_ij = 0`
  exactly when `d_i == d_j`, so the entire question is answered by sorting the
  diagonal and checking adjacent pairs — **O(n log n)** — instead of building
  an n² mask with two comparisons, an AND and a reduction.
* **`nan_to_num` scanned all n² for nothing.** With no tied diagonal entries
  the only non-finite entries are ON the diagonal (`gap_ii = 0`), and
  `fill_diagonal` clears those regardless.

Plus the arithmetic is now built in place (`out=`, `/=`, `*=`) rather than
through four temporaries.

**`_angles` alone**, quiet box, min-of-9, in gemm-equivalents:

| n | shipped | rebuilt | speedup |
|---|---|---|---|
| 400 | 9.29 | **2.30** | 4.04× |
| 800 | 5.13 | **2.48** | 2.07× |
| 1200 | 3.49 | **1.23** | 2.85× |

On an exactly-degenerate spectrum — where the tie branch *does* fire, so only
the in-place arithmetic helps — it is still 2.0–3.9×. That was the surprise:
most of the win is the temporaries, not the skipped scans.

**Bit-identical output**, verified against a naive transcription of the formula
on ten cases: GOE, complex Hermitian, exact degeneracy, zero diagonal (every
pair tied), zero-diagonal complex, identity, all-zeros, pure diagonal, a single
zero coupling, and a single tied pair. Not "close" — `array_equal`. The
19 new tests in `tests/test_angles.py` assert that against the oracle, plus
exact anti-Hermiticity, the π/4 saturation bound, and that the input is not
mutated.

**End to end, however, 1.04–1.09×** (quiet box, interleaved min-of-5,
contamination 3.8% and 7.9%):

| config | n=800 | n=1200 |
|---|---|---|
| `auto` | 1.04× | 1.07× |
| `auto` + BC32 | 1.09× | 1.05× |
| `gemm` + BC32 | 1.06× | 1.08× |

(An n=400 run showed 1.10–1.19× but drifted 20.7% and is discarded.)

**This is Amdahl, and it was predictable from #5's profile**: `_angles` is 27%
of a sweep at n=800, so halving it caps the gain at ~1.16×. Worth having —
it is free, exact, and largest at the small-to-mid sizes where SSJ is most
competitive — but it does not move the standing. **The retraction is 49% of a
sweep and is where the remaining headroom is.**

One caution for reading this log: the `×LAPACK` column is not comparable
across attempts. LAPACK `eigh` at n=1200 measured 171.7 ms in attempt #5 and
214.1 ms here on the same box. Only the interleaved old/new ratios within a
single run are trustworthy.

### 7. The retraction — nothing cheaper exists, and #5 had a bad number

Target #2 is now the largest term in a sweep (49%), so this went after it.
Both results are negative, and one of them retracts a measurement from #5.

**Attempt #5's Newton–Schulz figure was invalid.** It reported
`_orth_ns_adaptive` at 4.29 gemm-equivalents against QR's 8.73, and this log
then re-ranked target #2 around "Newton–Schulz is the only cheaper
orthogonalization found". That measurement never checked its output. Re-run
with a verification step:

| retraction (n=800) | cost | ‖QᵀQ − I‖ |
|---|---|---|
| `_orth_qr` | 9.24 | 3.3e-14 ✓ |
| NS, target 1e-3 | 4.45 | **4.7e+08** ✗ |
| NS, target 1e-14 | 4.47 | **4.7e+08** ✗ |
| NS, capped + prescaled | **22.19** | 8.0e-15 ✓ |
| Cayley + `X @ Q` | 11.08 | 1.6e-13 ✓ |

Newton–Schulz **diverged**. On a first sweep ‖K‖₂ is 18–33, so
σ(I+K) = √(1+σ²) is far above the √3 convergence radius; the iteration blew
up, `_orth_ns_adaptive`'s stagnation guard (`dev > 0.9·prev`) tripped
immediately, and it returned fast. Fast because it failed. Done properly —
spectrally capped and prescaled, as `method="gemm"` actually does it — it
costs **19–27, i.e. 2–3× *more* than QR**, not less.

That also explains what #5 could not: why `method="gemm"` measured only 1.05×
end to end despite an apparently 2× cheaper retraction. There was no cheaper
retraction. (Why gemm is not *slower*: NS cost tracks ‖K‖₂, which is huge on
the first sweeps and small later, so a single-sweep number cannot settle it
either way. The 1.05× end-to-end figure stands as the trustworthy one.)

**Cayley: a clean dead end.** For anti-Hermitian K, `(I − K/2)⁻¹(I + K/2)` is
exactly orthogonal, replacing a QR with one linear solve — per-sweep, 1.14×
cheaper than QR at n=1200 (and *dearer* below). It is unusable anyway:

| case | `auto` | Cayley |
|---|---|---|
| GOE n=200 | 20 | 53 |
| GOE n=400 | 24 | **266** |
| GOE n=800 | 29 | **1000 — did not converge**, Δλ/‖A‖ 4.8e-2 |
| 5-fold deg n=200 | 69 | 73 |
| clustered 1e-9 n=200 | 33 | 67 |

The polar factor rotates each K-invariant plane by arctan(σ); Cayley by
2·arctan(σ/2), saturating at π instead of π/2. **That weaker saturation is
fatal, and gets worse with n** — the loss runs 2.7× at n=200, 11× at n=400,
divergent at n=800. Recorded above as a mechanism fact: this log already noted
the arctan on the *angles* as load-bearing; the saturation in the *retraction*
is a second, independent one. Reverted; no code shipped.

Factor-form drift showed up too, as this module's docstring predicts:
orthogonality ran 1.5e-13 → 3.4e-12 across n=200→800, against QR's ~1e-14,
because `X @ Q` never re-measures X's accumulated defect.

**Where target #2 now stands:** QR at 8.7–11.2 gemm-equivalents is the
cheapest *verified* retraction available. CholeskyQR2 (18.4), capped
Newton–Schulz (19–27) and Cayley (divergent) are all worse. The 49% remains
open, with three of the obvious candidates now closed off.

**Method note.** Two invalid measurements in this log have now had the same
cause: timing a numerical routine without checking it produced a right answer
(#5's Newton–Schulz here; #3's flop model was a different error). A timing
harness for anything iterative should assert on its output — a routine that
fails fast looks exactly like a routine that is fast.

### 8. The basin opens as a cliff — and the hybrid now composes with BC

First tick under the reflection mandate. The seed hint (IPT is pure gemm
because it has no manifold) points straight at the two-phase decomposition,
and the repo already shipped both halves — `ssj_ipt_eigh` (hand off to IPT
once ρ = max|W|/gap < 0.5) and SSJ-BC (a globalizer) — but they predate each
other: the hybrid's `ssj_kw` could not pass `block_m`, so the two
accelerations of this campaign had never met.

**Instrumented first: where does the basin actually open?** ρ per sweep on
the shipped code path:

| case | ρ<1 at sweep | total sweeps | post-gate share |
|---|---|---|---|
| GOE n=400 plain | 18 | 23 | 17% |
| GOE n=400 BC32 | 9 | 11 | 18% |
| GOE n=800 plain | 24 | 29 | 17% |
| GOE n=800 BC32 | 12 | 15 | 20% |

Two findings. **The basin opens as a cliff, not a ramp**: ρ sits above 99 for
most of the solve and collapses through 1 in a single sweep (BC at n=400:
18.1 → 0.04 in one sweep). So the gate threshold barely matters — 0.5 and 1.0
open on the same sweep — and there is no "partially open" regime to exploit.
**And BC does not enlarge the post-gate share** (~17–20% with or without): it
compresses both phases proportionally. The manifold-free endgame can only ever
replace that last ~20% of sweeps; the pre-cliff globalization is where 80% of
the cost lives, with the manifold genuinely load-bearing there (attempt #7).

**The composition shipped, and the output assert caught a real bug.** With
`block_m` threaded through, hybrid+BC first returned **1e-8 eigenvalue error**
on GOE — the coarse globalizing blocks run at `tol=1e-2`, the Newton–Schulz
floor keys off that coarse tol, and with BC the error falls through the gate
in one sweep, so the frame arrives at the hand-off orthonormal only to ~1e-7.
IPT inherits the frame verbatim and bakes the defect into the answer as a
similarity error. Without BC this never fired (K is still large at the gate,
so the last retraction was an exact QR) — a latent bug in the shipped hybrid,
exposed by the composition. **The lesson, stated as mechanism: leaving the
manifold is fine; leaving it uncleanly is not.** One exact QR at the hand-off
(once per solve) fixes it: hybrid+BC now lands at 4.3e-15 / 5.8e-15.

**End to end, load-immune** (accuracy asserted on every row):

| case | ssj | ssj+BC | hybrid | hybrid+BC |
|---|---|---|---|---|
| GOE n=400 | 24 sw | 11 sw | 20 sw + 18 it | **9 sw + 6 it** |
| GOE n=800 | 29 sw | 14 sw | 25 sw + 14 it | **12 sw + 6 it** |
| clustered 1e-9 n=200 | 33 sw | 9 sw | 32 sw + 8 it | **8 sw + 5 it** |
| 5-fold deg n=200 | 69 sw | 26 sw | 66 sw (fallback) | 23 sw (fallback) |

An IPT iteration is one gemm against a sweep's measured ~17.7 gemm-equivalents,
so trading 2 sweeps for 6 iterations plus one hand-off QR is a real saving.
Degeneracy correctly never opens the gate (ρ = ∞ on exact ties) and falls back
to pure SSJ+BC unharmed. Caveat kept honest: IPT eigenvectors are only
implicitly orthogonal — on the 1e-9 cluster the hybrid's ortho is 6.5e-12
(vs SSJ's 4.2e-15), with residual and eigenvalues at full precision.

**Wall: inconclusive this tick.** Both runs contaminated (14–24% drift; the
box would not stay quiet). Interleaved ratios *suggest* hybrid+BC ≈ ssj+BC at
n=400 and ~3% ahead at n=800 (1.49× vs 1.44× over plain ssj) — the plain
hybrid's sweep saving is visibly eaten by its per-block overheads (re-forming
B, re-estimating the norm each outer block). A quiet-box wall run is owed.

**What this sharpens for next ticks:** the question is no longer "when can
the manifold be left" (answer: at the cliff, worth ~20%) but **"what makes the
pre-cliff phase long, and can anything cheaper than manifold sweeps shorten
it"**. BC shortens it 2× by handing the iterate diagonal spread. The next
lever on the same axis: the cliff fires when the *sorted diagonal ordering
stabilizes* — worth instrumenting whether the pre-cliff sweeps are spent
sorting eigenvalue positions rather than resolving couplings.

153 + 2 tests pass (`test_hybrid_composes_with_block_preconditioner`,
`test_hybrid_falls_back_to_ssj_on_exact_ties`).

### 9. Anatomy of the pre-cliff phase — and the block-size schedule it implies

Attempt #8 left the question "what makes the pre-cliff phase long?" This tick
instrumented it per sweep (all load-immune, shipped one-sweep code path):
rel_off, contraction factor, ρ and the sorted-position distance of the pair
attaining it, diagonal accuracy vs true eigenvalues, spread ratio, and the
count of diagonal entries not yet within half a local gap of their eigenvalue.

**The anatomy (GOE n=400 plain, 23 sweeps):**

* **The binding pair is always adjacent** — sorted-position distance 1, every
  sweep, every case measured. The constraint is always a local resonance.
* **Assignment completes exactly at the cliff**: unassigned 378 → 13 → 0
  precisely as ρ crosses 1. The cliff *is* the last level crossing resolving.
* **No slow middle**: contraction improves monotonically 0.99 → 0.92 → 0.83 →
  0.66 → 0.38 → 0.09. One self-accelerating loop — couplings feed the
  diagonal, spread widens gaps, wider gaps shrink the saturated angles.
* **Cost concentrates at small spread**: sweeps 0–8 move rel_off 9.9 → 4.5
  (one decade); sweeps 15–23 move it thirteen decades. BC's mechanism is
  visible directly: one BC sweep takes spread 0.105 → 0.637 vs 0.260 plain.

**The lever: a per-sweep block-size schedule.** Attempt #4's grid only tested
*fixed* m (flat optimum, a recorded dead end). The anatomy says m should be
big exactly while spread is the bottleneck and small after. Measured, chained
first, then shipped in-solver (`block_m` now accepts a sequence, last entry
repeating; scalar path bit-identical):

| case | fixed m=32 | schedule [n/2, n/4, 32] |
|---|---|---|
| GOE n=400 | 11 | **7** |
| GOE n=800 | 15 | **8** |
| clustered 1e-9 n=200 | 9 | **7** (as [100,50,32]) |
| 5-fold deg n=200 | 25 | 27 — **no help, as the mechanism predicts** |

Degeneracy is bottlenecked on tie-resolution, not spread; the schedule is not
for it. Accuracy asserted on every configuration (≤6e-15 / ≤4e-14 residual).

**Wall — both runs CLEAN (3.2% / 4.1% contamination), the first fully clean
wall session of this log:**

| n=800 | ms | ×LAPACK | vs plain |
|---|---|---|---|
| plain ssj | 2600 | 33.9× | 1.00× |
| BC32 fixed | 1800 | 23.5× | 1.44× |
| BC schedule | 1368 | 17.8× | 1.90× |
| hybrid + BC schedule | **1219** | **15.9×** | **2.13×** |

(n=400: 1.95× and 2.06×, 13.5× LAPACK.) This also delivers the wall number
owed by #8: the IPT hand-off is worth a further ~11% on top of the schedule,
clean-measured. **The campaign's aggregate on a cold GOE solve now stands at
2.1×, taking SSJ from 28–34× LAPACK to 13.5–15.9×.**

**What the schedule is, said honestly:** [n/2, …] is one level of
divide-and-conquer with an SSJ merge — diagonalize two halves by batched
`eigh`, then let saturated sweeps merge them. The remaining cost IS the merge.
That reframing sets the next question (now in the reflection section): after
the halves are diagonalized, is the coupling effectively banded in sorted
order? If the binding pairs are only the ~n interleaving adjacencies, merge
sweeps could act on a band at O(n²·b), which is exactly the line that decides
whether an SSJ-style merge can ever compete with LAPACK's O(n²) secular merge.

159 tests pass (4 new: schedule wins on GOE, scalar/singleton bit-equivalence,
degeneracy guard, entry capping).

### 10. The merge is irreducibly global — locality is a red herring

Attempt #9 queued the decisive question for the divide-and-conquer reading:
after the halves are diagonalized, is the coupling banded in sorted order, so
merge sweeps could act on a band at O(n²·b)? Answer: **no, twice over**, and
the reason is the campaign's sharpest mechanism finding.

**The localization law is real — for the wrong quantity.** After the [n/2]
pass at n=400, cumulative squared-mass within sorted-position distance d:

| | d≤8 | d≤32 | d≤64 | d≤128 |
|---|---|---|---|---|
| angles K | 0.45 | 0.80 | **0.91** | 0.97 |
| couplings B | 0.04 | 0.15 | 0.30 | 0.54 |

K localizes (~1/d², summable — gaps grow linearly with sorted distance) but
**B does not**, and off(B) is what must die.

**Refutation 1 — block passes only.** A sorted-block pass is an exact
orthogonal similarity: B and X update incrementally, no B re-form, no angle
map, no retraction — the manifold is free. If rotation were local this would
be the whole merge. It stalls at rel_off 4.1–5.9 on *every* spectrum (GOE,
degenerate, clustered), at exactly the long-range B-mass the local passes can
never reach. (Side-finding worth keeping: after 160 incremental exact-
similarity passes, X's orthogonality drift is only 3e-13 — no-reform
bookkeeping is numerically sound.)

**Refutation 2 — banding the map itself.** Mask K to |i−j| ≤ b in sorted
order, keep everything else (full B re-form each sweep, dense QR), so dropped
pairs return every sweep. Even **b=128 — 97% of K-mass — does not converge**
(dlam 1e-1 at 120 sweeps, vs 24 sweeps full). b=8…64 all likewise.

**The mechanism:** annihilating a pair removes its *entire* coupling
regardless of the angle's size — work done scales with coupling mass, not
rotation mass. The O(n²) tiny far-pair rotations ARE most of the B-mass
removal. So the map's global reach joins the two saturations as load-bearing,
the dense retraction is the price of global annihilation (closing the
"cheapen QR via structure" line for good), and the elegant-looking banded
merge is dead with a clean cause of death.

No code shipped (scratchpad prototypes only; negative result). Where this
leaves the campaign is rewritten in the reflection section: sweep count near
floor, per-sweep cost floored — the unexploited axes are precision (the
memoryless map makes the expensive globalization phase noise-tolerant) and
hardware (everything shipped is GPU-shaped). Next tick: the full
mixed × schedule × hybrid composition, never measured together.

### 11. Mixed × schedule × hybrid — the composition, and why gains don't multiply

Queued by #10. Verify-before-believing found the predicted defect first: the
mixed branch forwarded the whole schedule to the fp64 phase, whose sweep
counter restarts — so it re-fired the n/2 and n/4 blocks as *fp64* batched
eigensolves on an already-warm iterate. Measured: identical sweep counts with
or without them — pure waste (~12 modelled gemm-equivalents at n=800).

**The policy that shipped: phases own schedule segments.** The fp32 phase
gets the full schedule (the spread problem is its job); the fp64 phase gets
only the schedule's small tail entry. The tail is not optional — structure
below fp32's ~1e-7 resolution is invisible to the low phase and arrives at
the fp64 phase unresolved, where small blocks are exactly what resolves it:

| case | fp64 phase w/ tail blocks | w/o |
|---|---|---|
| clustered 1e-9 n=400 | **2 sweeps** | 5 |
| 5-fold deg n=200 | **18** | 32 |

**Wall.** n=1200 CLEAN (1.0% contamination); n=800 at 11.8% (suggestive);
n=400 at 40.6% (discarded):

| n=1200 | ms | ×LAPACK | vs plain |
|---|---|---|---|
| plain ssj | 7068 | 41.6× | 1.00× |
| sched fp64 (#9) | 3398 | 20.0× | 2.08× |
| sched mixed | 3571 | 21.0× | 1.98× |
| hybrid sched fp64 | 3297 | 19.4× | 2.14× |
| **hybrid sched mixed** | **3038** | **17.9×** | **2.33×** |

(n=800 suggestive: 2.35×, 16.3× LAPACK.) Load-immune: 7 fp32 + 2 fp64 sweeps
replace 9 fp64 at n=800; accuracy ≤ 8.2e-15 everywhere, asserted.

**The finding worth keeping: composition is Amdahl, not multiplication.**
Schedule 1.90×, hybrid 1.44× alone (#8-era), mixed 1.35× alone (historical) —
"expected" product 3.7×; measured 2.33×. All three shorten the *same*
expensive globalization phase, so each one shrinks what the next can save.
Note also `sched mixed` *alone* loses to `sched fp64` at n=1200: fp32 batched
`eigh` is only ~1.3× faster than fp64 (unlike sgemm's 2×), and once big-block
eighs are a large share of the remaining cost, mixed's margin dies — it only
pays (~8%) inside the hybrid, which replaces the fp64 tail with IPT and
leaves proportionally more of the solve in sgemm-land.

**Aggregate standing:** cold GOE CPU solve 16–18× LAPACK, from 28–42× at
campaign start. This axis is near its floor; the reflection now points the
next ticks at the GPU notebook (predates schedule/hybrid/mixed-policy) and
the tracking niche.

160 tests pass (1 new, pinning the fp64-phase tail-block policy on the
fp32-invisible cluster).

### 12. The GPU notebook now carries the composed solver

The reflection has called the GPU run the highest-value open experiment since
#10, but `ssj_gpu_colab.ipynb` predated everything the campaign shipped: it
still had the #2-era unconditional Newton–Schulz floor (measured in #5 as a
1.60× penalty), the old temporaries-heavy `_angles`, no schedule, no IPT, no
hybrid. A GPU run of that notebook would have measured a solver two-and-a-half
generations stale.

Ported into the notebook's standalone solver, faithful to core through #11:
per-sweep block schedules; the predictive NS tightening (margin 1e9, with the
comment explaining why the always-on floor was a 1.60× loss); the in-place
`_angles` arithmetic (keeping the notebook's documented GPU deviation — the
tie branch runs unconditionally rather than paying a host sync); the mixed
phases-own-schedule-segments policy; and a new cell with `ipt_rate`,
`ipt_iterate` (pure gemm, in-place elementwise) and the `ssj_ipt` hybrid
including the clean-hand-off QR from #8. Benchmark cells now run six configs
(plain, BC32, schedule, mixed+schedule, hybrid, hybrid+mixed) against
cuSOLVER, with the CPU control and the ratio-shift verdict joined on shared
labels, and the framing text updated to the campaign's measured standing.

**Validated the way the original was — by running the notebook's own cells on
the NumPy path** (the solver is backend-agnostic): 50 config × spectrum rows
all pass with accuracy asserted. Notable rows: hybrid+sched solves GOE n=200
in **4 sweeps + 8 IPT gemms** (plain: 21 sweeps) and zero-diagonal in 4 + 6;
exact degeneracy correctly never opens the gate and falls back to SSJ+blocks.
The one honest caveat surfaced again: on the 1e-9 cluster the mixed hybrid's
eigenvector orthogonality is 4.5e-10 (IPT vectors are only implicitly
orthogonal; eigenvalues and residuals at full precision) — the validation
bar encodes that documented trade rather than hiding it. Driver cells run
end-to-end under a NumPy alias with the verdict join matching 6/6 rows.

No solver-repo code changed; this tick ships measurement infrastructure. The
GPU question is now fully instrumented and waits only for a card.

### 13. The floor audit — what "floor" actually meant

Prompted by a direct challenge to #11's "near its floor" claim. The claim
conflated an *algorithm* gap with a *substrate* gap, and this tick measured
the decomposition.

**The corrected accounting.** In flop units (one n³-flop-pair gemm = 1.0) the
composed solver costs ~30–40 gemm-equivalents against LAPACK `dsyevd`'s 8–18:
**the algorithm is within ~2–3× of LAPACK.** The wall ratio of 16–18× carries
an additional ~6× of substrate, decomposed per component (n=800, quiet start;
the n=1200 rows of this run are load-suspect and excluded):

| component | flops | measured | overhead |
|---|---|---|---|
| gram `X.T @ X` (numpy) | 1.00 | 0.98 | **1.0×** |
| B-form (2 gemms + symmetrize) | 2.00 | 3.88 | 1.9× |
| `_orth_qr` (LAPACK dgeqrf/dorgqr) | 2.67 | 8.94 | **3.3×** |
| shipped `_orth_cholqr2` | 6.00 | 26.69 | 4.4× |
| cholqr2 rebuilt on BLAS (syrk+potrf+trtri) | ~3.7 | 17.95 | 4.9× |

numpy's gemm and Gram are AT the flop floor — nothing to reclaim there. The
big overheads are LAPACK QR's panel serial fraction (unreachable from Python)
and the B-form's symmetrize+temporaries (~1 ge/sweep, fused-C territory).

**The symmetric-BLAS hypothesis failed, and the failure was diagnostic.**
dsyrk "should" cost half a gemm; measured, it cost 1.7× numpy's full gemm.
The control that explained it: **scipy's `dgemm` itself runs 2.57× slower
than numpy's `@` on this box** — the two link differently-configured BLAS.
Within scipy's own library, dsyrk is 0.58× dgemm, i.e. the half-flops promise
is real — but this stack's only fast BLAS entry point (numpy's `@`) exposes
no symmetric kernels, so the saving is unreachable from Python here. Without
that control, the table above would have "refuted" syrk as a kernel; it
actually measured a packaging accident. Third instance of the same method
lesson: an unexamined identity assumption (scipy BLAS = numpy BLAS) invisibly
contaminating a comparison.

**What this settles and un-settles:**

* Settled: on this box, in numpy, the shipped implementation is close to what
  the substrate permits; further CPU wall gains are not sitting in kernel
  choice. #11's claim survives *as scoped*: the floor of this algorithm, in
  this substrate.
* Un-settled (and now stated in the reflection): the 6× substrate is mostly
  an artifact of this stack. On a gemm-dominant substrate the flop-unit
  picture governs — the algorithm at 2–3× LAPACK, CholeskyQR2's #7 verdict
  plausibly flipping (its flop content is 6.0 all-gemm vs QR's 2.67
  factorization-shaped) — which is precisely the notebook's question.
* Also un-settled: "deferred orthonormalization: no gain" dates from the
  25-cheap-sweeps era. At 8 sweeps with QR at ~50% of each, the economics may
  invert. Queued as an era-stale dead-end worth one re-measurement.

No solver code changed; scratchpad only. The headline correction — the
campaign's honest standing is *2–3× LAPACK in flop units*, with the rest
substrate — is now in the reflection where it can steer.

### 14. Tracking — the niche dies on CPU, and two warm-path defects die with it

Queued since #11. Three results: two shipped fixes, one standing claim killed.

**Defect 1 — the schedule fired its head on warm starts.** The schedule
indexes by sweep count, so a tight `X0` paid an n/2 + n/4 batched eigh per
early sweep for spread it already had: same sweep counts, 1.19× wall (same
defect shape as #11's mixed-phase fix). At ε=1e-2 the head did save one sweep
(4 vs 5) — but the eigh it costs per sweep exceeds the sweep it saves, so
skipping is right even there. **Fix: state-based, not X0-based** — the
schedule jumps to its tail entry whenever rel_off < 0.3 (`_SCHED_HEAD_GATE`),
using a quantity the loop already computes. A junk X0 still fires the head;
cold solves are bit-identical with and without the gate (verified: histories
equal at gate 0.3 vs 0.0).

**Defect 2 — the entry QR re-orthonormalized an orthonormal basis.**
`_orth_qr(X0)` ran unconditionally: 12 gemm-equivalents (47 ms at n=800), the
single largest item in a warm solve, spent un-rotating a previous eigenbasis
that is orthonormal to 1e-14. Now a 1-ge Gram check decides; any defect below
the threshold is corrected at the first retraction anyway (the product form
re-measures X's defect — the module's own load-bearing property). The mixed
path is unaffected: its fp32→fp64 hand-off has a ~1e-7 defect and still fires
the QR, as it must.

**The crossover chart — clean box, 1.7% contamination, accuracy asserted:**

| ε (n=800) | warm ms | sweeps | LAPACK ms | warm/LAPACK |
|---|---|---|---|---|
| 1e-8 | 126.5* | 1 | 48.3 | **2.6×** |
| 1e-4 | 291.2* | 3 | 48.9 | **6.0×** |
| 1e-2 | 486.3 | 5 | 48.0 | 10.1× |
| 1e-1 | 502.2 | 5 | 47.9 | 10.5× |

(*after both fixes; pre-fix 1e-8 was 161.9.) **Warm never beats LAPACK at any
ε.** The mechanism is arithmetic, not implementation: one SSJ sweep measures
~14.5 gemm-equivalents while LAPACK's entire `dsyevd` is ~13.8 on this box —
when a single sweep costs more than the incumbent's full solve, no warm start
can win, however perfect the basis. The long-standing "warm start: 1–5 sweeps
beats re-solving" claim compared SSJ-warm against SSJ-cold and never against
the incumbent. **The tracking niche is a property of the substrate**: it
exists exactly where the incumbent is expensive relative to a gemm — cuSOLVER
at 30–40 gemm-equivalents — which the GPU notebook's warm-tracking cell now
decides. (The two warm fixes belong in the notebook at its next sync.)

**Also caught: a phantom regression from cross-era numbers.** The head-gate
check "expected 8 sweeps at n=800, got 9" — the 8 was from #9's *chained*
prototype (which re-orthonormalizes between one-sweep calls), never the
in-solver path. Gate on/off A-B showed bit-identical behaviour. Fourth
instance of the measurement-lesson family: never compare against a number
from a different code era without re-measuring it.

162 tests pass (2 new: entry-QR guard accuracy both branches; head-gate
bit-equivalence with tail-only on warm starts).

### 15. Deferred orthonormalization — the economics did not invert

The dead-end entry "deferred orthonormalization: no gain" dated from the
25-cheap-sweeps era; with QR now ~50% of each of ~8 sweeps, skipping two
retractions would be worth ~18 gemm-equivalents, so the entry was re-measured
rather than trusted (the era-stale concern raised in #13).

Harness: the shipped auto path (schedule + head gate + NS floor + endgame)
with a pluggable skip rule, and — the #14 lesson — an internal baseline in the
same harness, which reproduces shipped `ssj_eigh` sweep counts exactly
(7/9/7). Skipped sweeps run `X ← X(I+K)` unretracted; the run ends with one
exact QR. All load-immune; accuracy asserted.

| rule (GOE n=400) | sweeps | dlam | resid | verdict |
|---|---|---|---|---|
| none (baseline) | 7 | 4.0e-15 | 3.3e-15 | — |
| skip when ‖K‖_F < 0.5 | 14 | **8.3e-07** | 6.8e-05 | FAIL |
| skip when ‖K‖_F < 0.1 | 8 | 3.9e-14 | **2.7e-08** | FAIL |
| skip alternate QRs (big-K phase) | 80 (cap) | 2.3e-02 | — | diverges |

(n=800 and the 1e-9 cluster: same shape; the cluster stays accurate but still
pays 7 → 12 sweeps.)

**Two mechanisms, one of them new to this log:**

1. *The skewed frame slows the map* — every rule cost sweeps even where
   accuracy survived. The angles computed from a congruence B are
   systematically poorer than similarity angles.
2. **The retraction is also the certificate.** The failing runs *terminated
   on the convergence test*: orthogonality was fine after the final QR
   (2.4e-14) but eigenvalues were wrong by 1e-7, because `off(B) ≤ tol` was
   evaluated in a skewed frame where off(B) is a congruence residual and
   bounds nothing about the similarity. The final QR restores the manifold
   but cannot retroactively restore the meaning of the test that already
   fired. Any future skip-the-retraction idea must supply a frame-independent
   stopping criterion first.

Dead-end entry upgraded from "no gain" to "actively harmful", with numbers
and the certificate mechanism. No code shipped; the retraction stands as the
price of three things at once — the manifold, the saturation geometry, and
the termination test's meaning. With this, every engineering item measurable
on this box is closed or shipped; the open list is the GPU run (one small
notebook sync pending) and the convergence proof.

### 16. The other pure-gemm family — and a small invariance theorem

Steered by a direct question: is IPT really the only gemm-only iteration
whose fixed points are eigenvectors? Answer: no — there are exactly two
families in play, plus a bridge between them that a short argument closes.

**The map of the space.** (1) *Divide-by-gap fixed points on the basis*:
IPT and Brillouin–Wigner (both shipped) — one gemm per iteration, linear at
rate ρ, basin ρ < 1, column-separable. (2) *Polynomial flows on the matrix*:
McWeeny purification P ← 3P² − 2P³ / matrix sign (both shipped, ledger
#20–21, but only ever measured against `dgeev` on the nonsymmetric side) —
two gemms per iteration, **quadratic, global basin** (the initial scaling
traps the spectrum in [0,1]), delivering an invariant-subspace split per run,
recursed to a full decomposition. (3) A structural relative, LU-normalized
subspace iteration (treppeniteration): pins a triangle instead of pinning
v_jj or keeping a manifold — but converges at eigenvalue-modulus ratios,
hopeless for GOE-like spectra, and its LU is a factorization anyway. Not
pursued.

**The bridge is closed by an invariance.** Running IPT on p(B) (any
polynomial — gemm-only, eigenvector-preserving) looks like a free basin
widener. It is not: for B = D + W, Daleckii–Krein gives
(p(B))_ij ≈ p[d_i,d_j]·W_ij, and the gap moves by exactly the same divided
difference, |p(d_j) − p(d_i)| = |p[d_i,d_j]|·gap_ij. **The factor that
transports the coupling is the factor that transports the gap**, so
ρ(p(B)) = ρ(B) + O(W²) for every analytic p. Verified on real SSJ-trajectory
frames: ratios exactly 1.000 at small W for shifted-square, shifted-cube and
Chebyshev T₃; erratic (0.19–300, frame-dependent, unusable) at large W; and
the predicted failure mode appears on cue — pairs with p′ ≈ 0 between them
(d_i + d_j ≈ 2c under squaring) lose gap and coupling together and O(W²)
blows ρ up 179×. This joins "ρ(J) is a diagonal-similarity invariant" in the
mechanism list: **the basin can be bought by rotation (SSJ sweeps), never by
spectral surgery.**

**The purification recursion, end to end** (prototype: split at trace/n,
recurse to leaf 64, leaf = `eigh`, vectors by two column-block gemms per
level; accuracy asserted):

| | purify-recursion | composed SSJ | LAPACK |
|---|---|---|---|
| n=800 wall | 1498 ms (21.7×) | **1139 ms (16.5×)** | 69 ms |
| accuracy | 5.4e-15 / ortho 7.9e-14 | 5.8e-15 | — |

Degeneracy and 1e-9 clusters come out clean (leaves absorb them). **The
composed SSJ keeps the CPU crown by 1.3×** — but the margin is small for a
first prototype, and the loser's fat is identifiable: 15 pivoted QRs (dgeqp3;
replaceable by a randomized range-finder, i.e. two more gemms) and per-call
overhead at small recursion levels. A model-vs-measure correction for the
record: my per-split extrapolation ("~79 gemm-equivalents") conflated gemm
*count* with size-weighted cost — the recursion issues 798 gemm calls whose
small members are overhead-bound; size-weighted the model was right, wall is
what decides.

**Why this matters beyond the scoreboard:** purification is the one solver
family here whose every flop is a full-rate gemm with a *global* basin — no
manifold, no retraction, no gate, no certificate subtlety (the projector IS
the certificate: trace and idempotency are frame-independent). On the GPU it
is the natural competitor to both cuSOLVER and composed SSJ, and it is now a
candidate cell for the notebook. No core code shipped this tick; prototype
in scratchpad.

### 17. Purification takes the CPU crown

Attempt #16 left purification 1.3× behind with "identifiable fat". Three
levers tested; two delivered, one refuted with a mechanism worth more than
the speedup it denied.

**Randomized extraction replaces the pivoted QR.** P is idempotent to tol,
so `QR([P·G₁, (I−P)·G₂])` (one unpivoted QR + two gemms, ~11.2 measured ge)
yields the exact split basis dgeqp3 was providing at 15.7–23.4 ge. Split
residual 3.2e-14.

**The leaf sweep: recursion depth was the overhead.** Levels below ~200 are
call-bound while `eigh(200)` costs 4.6 ms. leaf = n/2 — one bisection, two
LAPACK leaves — wins at both sizes. (This is the same LAPACK reliance the SSJ
schedule has: its block passes are batched `eigh`. Fair race.)

**Mixed purification is impossible, and the reason is structural.** The
diagnostic: mixed converges to a *perfect* projector (‖P²−P‖ = 2.3e-14) that
commutes with A only to 9.5e-6 — an exact projector onto the wrong subspace.
The map P ← 3P²−2P³ never consults A after the seed; **every projector is a
fixed point, so subspace error introduced at fp32 is frozen forever.**
Contrast the reflection's standing fact about SSJ: memoryless in A, so any
frame noise is re-measured away. Purification is memoryless in everything
except P. A cure would have to consult A again (one subspace-iteration step
+ Rayleigh–Ritz polish) — noted as the residual-polish lever, not attempted.

**The race — both runs clean (1.5% / 5.5% contamination), accuracy asserted:**

| | n=400 | n=800 |
|---|---|---|
| purify leaf=n/2 | **153.7 ms = 8.3×** | **690.0 ms = 9.9×** |
| purify leaf=200 | 153.7 ms | 813.7 ms |
| composed SSJ (16-attempt champion) | 220.8 ms = 12.0× | 1116.6 ms = 16.0× |
| LAPACK | 18.5 ms | 69.9 ms |

**First single-digit ×LAPACK of the campaign, by 1.44×/1.62× over the
incumbent.** Eigenvalues 5.9e-15; residuals ~3e-11 (split-boundary mixing,
documented); degeneracy and 1e-9 clusters clean via the leaves.

Shipped as `ssj.purify_eigh` (deterministic by default, LAPACK fallback when
the spectrum refuses to split at the mean), 165 tests pass (3 new). The
notebook sync — #14's warm fixes plus a `purify_eigh` cell — is now the last
engineering item before the GPU run decides all three contenders at once.

### 18. The families compose: IPT polishes purification, SP2 cuts its cost

#17 left two open flanks: residuals at ~1e-11 and the McWeeny split cost.
Both closed, and the closure is the campaign's thesis in miniature — each
family's weakness is exactly the other's strength.

**The IPT polish.** Purification's structural flaw (#17): the map never
consults A after the seed, so split-boundary subspace mixing survives to the
answer. IPT is *nothing but* consulting A — and in the purified basis
ρ ≈ 1e-11 ≪ 1, deep inside its basin. One step, 3 gemms + elementwise, with
a guard zeroing corrections whose denominator is under 1e3× the coupling
(inside clusters the subspace is already invariant):

| spectrum | resid before | after |
|---|---|---|
| GOE n=800 | 2.4e-13 | **3.1e-15** |
| clustered 1e-9 n=400 | 1.5e-13 | 2.9e-15 |
| 5-fold deg n=200 | 1.4e-13 | 2.8e-15 |

Full LAPACK-grade accuracy; the #17 caveat is gone.

**SP2 replaces McWeeny.** Niklasson's trace-branched squaring (P ← P² or
2P − P²) does one gemm + a trace per iteration against McWeeny's two gemms
plus temporaries. Gemm counts barely move (55 vs 59) — **the 1.3–1.4× wall
win is substrate, not flops**, consistent with #13: fewer n² temporaries per
gemm issued.

**The suite caught what the tick script missed.** SP2 × exact degeneracy
broke (resid 0.30): eigenvalues exactly at μ sit at the purification fixed
point ½, and the trace branch mis-ranks, cutting inside a degenerate
cluster. My race script never ran that combination — `test_purify_eigh_hard_
spectra` did. Fix: a split-verification fallback, free on the happy path (B
is already formed — check ‖B₂₁‖ and fall back to `eigh` on a bad split).
Fifth member of the measurement-lesson family: a new code path needs the
full spectrum battery, not the benchmark's spectra.

**Shipped champion, verified post-ship** (n=800 clean at 1.6%; n=400 row
contaminated at 14.6% and quoted from the earlier clean run):

| | n=400 | n=800 |
|---|---|---|
| `purify_eigh` (SP2 + polish) | **87.7 ms = 6.2×** | **516–672 ms = 8.3–9.3×** |
| composed SSJ | 181.5 ms = 12.9× | 879–1246 ms = 15.4–15.8× |

Eigenvalues 4.5–5.9e-15, residuals 2.4–3.1e-15. 165 tests pass. The
campaign's CPU standing has moved 28–42× → 16–18× (SSJ line, attempts 1–15)
→ **6–9× at full accuracy** (purification line, attempts 16–18, from one
steered question). The notebook sync is the last engineering item.

### 19. fp32 splits, and the refinement ladder that makes them exact

The champion's dominant cost is the full-size SP2 projector (~55 gemms, half
the wall). #17 proved mixed purification freezes fp32 subspace error — but
that proof is about the purification loop *in isolation*, and the solver now
ends with an IPT polish that consults A. This tick tested the refutation's
own escape clause.

**First attempt: fp32 SP2 + k polish steps.** The ladder stalled at ~1e-8,
*non-monotonically* (k=1: 3e-9, k=2: 1e-7). Mechanism: the polish's
correction C ≈ antisymmetric is a first-order rotation applied WITHOUT
re-orthonormalization, so V's orthogonality defect lands at O(err²) ≈ 1e-8 —
and the next polish step works in a frame carrying exactly that congruence
error. #15's certificate lesson, resurfacing at a smaller scale: a
non-orthonormal frame poisons the next iteration at its defect².

**The fix follows from the mechanism: alternate.** One Newton–Schulz step
(2 gemms) between polishes takes a 1e-8 defect to 1e-16, restoring exact
error-squaring — measured per step at n=800: **2e-4 → 3e-8 → 2e-12 → 2e-15.**
The general shape is worth stating: *iterative refinement for the
eigenproblem is a consult-A step and a re-orthonormalization, alternating;
skip either and you floor.* (IPT alone escapes this only because its v_jj=1
normalization plays the role of the second step within its basin.)

**Shipped as `purify_eigh(precision="mixed")`** — fp32 SP2 (sgemm rate,
convergence checked every 3rd iteration; the O(n²) check was ~50 needless
passes), loosened split net (fp32 splits legitimately carry ~1e-7), two
polish steps with the NS interleave. Verified post-ship, clean runs
(5.9% / 0.4%):

| | n=400 | n=800 |
|---|---|---|
| `mixed` (new champion) | **84.4 ms = 4.9×** | **461.1 ms = 6.7×** |
| `full` (#18) | 105.2 ms = 6.1× | 591.7 ms = 8.5× |

GOE accuracy 3.7e-15 / 5.7e-14. **The documented boundary:** tight-cluster
residuals floor at ~1e-10 on the mixed route — the polish guard rightly
skips intra-cluster corrections, so fp32-induced mixing inside a cluster
stays. Eigenvalues remain 1e-15 there. `precision="full"` is the default and
keeps 3e-15 residuals everywhere; the test suite pins both routes and the
boundary. 166 tests pass.

Campaign standing on the cold CPU solve: 28–42× (start) → 16–18× (SSJ line)
→ 6–9× (#17–18) → **4.9–6.7×** — inside 5× of LAPACK at n=400, from a
pure-gemm method with a global basin.

### 20. The structural rethink — coarse plus ladder, with a measured boundary

Steered: rethink the algorithm structure in depth. The audit: the champion
spends ~55 gemms per single bit of spectral partition; the deep justification
is that matrix-matrix iteration reaches polynomial degree 3^k in 2k gemms —
exponentially more filter per gemm than any thin/Krylov evaluation, which is
*why* iterating on the matrix beats applying filters to blocks. Against that,
#19's ladder squares error per ~5-gemm pair. Hypothesis: if the ladder's
basin were ~mean-gap/‖A‖ ~ 1/n, the coarse stage could be nearly free and
the ladder would BE the algorithm.

**E1 refuted the hypothesis and produced the boundary.** Corrupting an exact
eigenbasis by an exact rotation of scale ε: the ladder converges from
fp32-quality error and stalls proportionally (≈0.2·ε after six pairs) from
ε = 1e-2, at every n tested — no 1/n scaling. **The ladder buys the last
7–11 digits, never the first four.** The first four digits are the actual
eigenvalue problem; they are also precision-free, which is where substrate
leverage lives.

**E2, substrate ambush #6: ssyevd runs at dsyevd speed on this box**
(17.2 vs 17.3 ms at n=400; 72.6 vs 69.8 at n=800). The natural "fp32 LAPACK
as coarse" instantiation is pointless HERE — and is the obvious headline on
any substrate where low precision is actually cheap (tensor-core GPUs).

**E3, the refiner validated across the battery** (from fp32 bases at ~3e-8):
two pairs land 1.7e-14 (GOE 400), 1.4e-13 (GOE 800), 6.2e-12 (5-fold ties),
1.0e-14 (zero diagonal); the known 1e-10 intra-cluster floor persists. As a
standalone CPU solver, fp32-LAPACK + ladder = 2.2× dsyevd — pointless when
dsyevd is present, decisive when only a low-precision solver is (the GPU
case, the tracking case).

**Shipped: `ssj.refine_eigh(A, w, V, pairs=2)`** — the ladder as a public
API that upgrades ANY ≳1e-4-accurate basis to fp64 at ~5 gemms per squared
digit, with the basin boundary documented and *pinned by a test that
requires the ladder to fail* from 3e-2 corruption (a future "global refiner"
claim must face it). 168 tests pass.

**The settled architecture, stated once:** eigensolving here = a coarse
supplier (SSJ, purification, LAPACK, a tracked basis — interchangeable,
precision-free, must deliver ≲1e-3..1e-4) composed with the refinement
ladder. #19's champion was already its instantiation; this tick named it,
measured its load-bearing boundary, and shipped its reusable half.

### 21. Profile-driven optimization, and the two guards it forced

Component profile of the shipped mixed champion at n=800 (sums 382 of the
461 ms measured): SP2 177, polish×2 92, extraction 68, leaves 26, B-form 11,
G 7.5. The batch, in profile order:

* **Tight bounds.** Gershgorin measured **12.5× loose** on GOE n=800, and
  the SP2 seed slope ∝ 1/enclosure-width, so looseness costs ~log₂(12.5) ≈ 4
  doubling iterations per split. Power iteration on A² (robust to the ±λ
  near-ties of flat spectra), inflated 25%, clipped to Gershgorin.
* **In-place SP2**: preallocated ping-pong buffers; the P ← P² branch is a
  pointer swap; the loop's temporaries had measured ~1 ms/iteration.
* **In-place polish**: the guard `|gap| < 10³|W|` is exactly `|C| > 10⁻³`
  on the computed correction — one mask, which also absorbs the inf (gap→0)
  and NaN (0/0) cases; C reuses the gap buffer.
* **Trailing NS dropped**: the final polish leaves defect (input err)² ≈
  1e-16; the closing NS step was 2 wasted gemms.
* **Cached G** (deterministic anyway; ~8 ms at n=800).

**The batch broke two spectra, and both breaks bought permanent guards:**

1. A power estimate is NOT an enclosure. On a clustered spectrum the
   under-enclosed edge eigenvalue **survived the McWeeny warmup** (its
   attractor basin extends to ~1.37) and exploded only later under SP2's
   squaring branch — fp32 NaN with a finite-looking warmup. The divergence
   guard now lives inside the periodic convergence check (non-finite or
   1e3×-growing error → retry the whole run from the exact Gershgorin
   enclosure, which provably cannot spill).
2. The retuned bounds moved a split point **into a 1e-9 cluster** — the
   fp32 route cannot see structure below ~1e-7 to avoid the cut, and no
   polish can reunite a cluster split across two blocks. Caught by a free
   post-hoc **boundary audit**: after recursion the boundary gap is known;
   below 1e-7·scale → `eigh` fallback. (The suite caught both breaks —
   sixth and seventh saves for the spectrum battery.)

**Result, all runs clean (0.4–3.6% contamination), accuracy asserted:**

| n | mixed (was) | now | full | LAPACK |
|---|---|---|---|---|
| 400 | 84.4 ms / 4.9× | **53.2 ms / 4.4×** | 71.2 / 5.9× | 12.1 ms |
| 800 | 461.1 ms / 6.7× | **283.1 ms / 5.3×** | 395.8 / 7.4× | 53.8 ms |
| 1600 | — | **1761 ms / 6.7×** | 2532 / 9.6× | 264 ms |

Residuals 1.3e-15 / 1.7e-15 / 2.0e-13. First n=1600 measurement of the
campaign. 168 tests pass. Cold-CPU arc: 28–42× → 16–18× → 6–9× → 4.9–6.7× →
**4.4–6.7× across a 4× size range.**

### 22. The minimality audit — every remaining step earns its place

Steered: cut unnecessary steps. Four candidates where a step's *existence*
was questionable. Three died with mechanisms, one survived at noise level.

**Cut 1 — run the whole split pipeline in fp32** (Y-fill, extraction QR,
B-form; the ladder digests 1e-7-class error, so fp64 exactness there looks
wasted). Refuted twice over: it measured *slower* (113 vs 53 ms at n=400)
and less accurate. The speed: **sgeqrf runs at dgeqrf speed on this box
(1.00×) — substrate ambush #7**, extending #6's ssyevd finding; fp32 QR
saves nothing and the casts cost. The accuracy: the fp64 QR of
[P·G₁, (I−P)·G₂] is *load-bearing exactness* — it manufactures an exactly
orthogonal split basis out of an inexact projector, hiding P's fp32 defect
from everything downstream. Make it fp32 and the defect leaks through.

**Cut 2 — replace the McWeeny warmup with an exact rank from Sylvester
inertia** (one ssytrf; the warmup's only job is making round(trace)
trustworthy). The inertia count is exact on every spectrum tested — and
useless here: ssytrf costs as much as the 12 sgemms it replaces (32 vs
~30 ms at n=800; more at n=400). Correct idea, wrong substrate.

**Cut 3 — conditional second polish pair.** The free signal available after
pair 1 (orthogonality defect of V) measures the wrong thing: it sits at
(input err)² ≈ 1e-14 even when the *residual* still needs the second pair.
Skipping on it broke three of five battery rows. A residual-aware skip would
need the polish to export its own correction norm — possible, not free, not
worth it against a ~30 ms step.

**Cut 4 — bounds at 7 power iterations instead of 15**: survived (the 25%
inflation and the divergence guard already bracket the estimate), measured
within noise. Kept.

**The law underneath, stated once: on this stack, reduced precision pays
only through gemm.** sgemm is 2× dgemm, but ssyevd (#20), sgeqrf (#22) and
ssytrf (#22) all run at fp64 speed. Every place the campaign's mixed
precision ever won — SSJ's fp32 sweeps, SP2's fp32 projector — is a place
where the flops were pure gemm. Every place it lost is a factorization.
Tensor-core substrates invert all of these verdicts simultaneously, which
is what the notebook exists to measure.

**Verdict: CPU optimization of the champion is converged.** The pipeline —
7-iteration bounds, fp32 SP2 with guards, fp64 randomized extraction, fp64
B-form, LAPACK leaves, two-pair ladder with mid NS, three safety nets — has
no removable step and no substitutable kernel left on this substrate.
53.7 / 300.4 ms (4.2× / 5.3× LAPACK) at n=400/800, full accuracy, clean
runs. 168 tests pass. What remains is the GPU notebook and the proof.

### 23. The compiled implementation — and what it settles

Attempt #13 claimed the algorithm sits ~2–3× LAPACK in *flop* units and the
rest of its wall gap is NumPy substrate. That is a falsifiable prediction and
`csrc/purify_eigh.c` tests it: the same algorithm in C, linking the **same**
OpenBLAS NumPy uses (`scipy_openblas64`, 64-bit int, `scipy_*_64_` symbols),
with dsyevd benchmarked through the same binary — so nothing about the
comparison is cross-library. That mattered: #13's near-miss verdict on
symmetric BLAS came from SciPy's *wrapper* being 2.6× slower than NumPy's
`@`, not from the kernels.

**What C buys, in the profile's order:** `dsymm` for A·X (A is symmetric —
half the flops, and NumPy's `@` cannot express it) in both the B-form and
every polish step; `dsyrk` for VᵀV in the Newton–Schulz step; the polish's
correction built in **one fused pass** over n² where NumPy needs ~6
(subtract, divide, abs, compare, mask-assign, fill-diagonal); zero allocation
in any loop; SP2 ping-ponging two preallocated fp32 buffers.

**Result — quiet box, interleaved min-of-5, contamination 0.2–0.7%, every
configuration accuracy-checked before timing:**

| n | C | Python (#22) | dsyevd |
|---|---|---|---|
| 400 | **57.8 ms = 3.3×** | 4.2× | 17.6 ms |
| 800 | **315.0 ms = 4.3×** | 5.3× | 73.9 ms |
| 1600 | **1880.7 ms = 5.2×** | 6.7× | 361.7 ms |

Accuracy is *better* than the Python route (|Δλ|/‖A‖ 9.0e-16–1.3e-15,
residual 1.5e-15–1.8e-15) — the fused polish avoids intermediate rounding.
The full battery passes: GOE, exact 5-fold ties, zero diagonal, and the 1e-9
cluster at its documented fp32-route floor (2.3e-10), which the harness
carries as a *per-case documented bar* rather than silently tightening.

**The verdict on #13, stated honestly: half right.** ~1.3× of the gap was
implementation and is now recovered. The rest is not — and the shape of the
remainder says why: **the ratio grows with n (3.3 → 4.3 → 5.2)**, so this is not a
constant implementation tax but the algorithm's own asymptotics losing to
dsyevd's improving constant. The purification recursion does O(n³) work per
split with a large constant (~55 sgemms) plus two O(n³) LAPACK leaves;
dsyevd does one O(n³) pass whose efficiency *rises* with n. #13's flop model
under-counted because it priced the split's gemms at gemm rate but ignored
that a *bisection* pays them at every level while dsyevd pays once.

Build: `cd csrc && make run` (auto-detects NumPy's OpenBLAS; override with
`make BLAS=...`). Zero warnings under `-Wall -Wextra`. The C port is also the
natural GPU starting point: every kernel it calls has a cuBLAS twin, and the
one place it spends fp32 (SP2) is exactly where tensor cores pay 8–16×.

### 24. Non-symmetric: what transfers, what breaks, and why the prize is bigger

Asked directly whether the method works on non-symmetric input. It decomposes
into three independent questions, and they have three different answers.

**The splitter does NOT transfer.** Purification's seed maps eigenvalue
lambda to z = 0.5 + c(mu - lambda); for complex lambda that z is complex, and
`z <- 3z^2 - 2z^3` has attracting basins around 0 and 1 that are *bounded*
regions of C with a Julia boundary through 1/2. Measured:

| spectrum | purification | matrix sign |
|---|---|---|
| non-sym, real spectrum, cond(X)=10 | converges, 31 it | converges, 22 it |
| non-sym, real spectrum, cond(X)=1e4 | **diverges** | converges (degraded) |
| real Ginibre, \|Im\|/\|lambda\| = 0.98 | **diverges** | converges, 18 it |

So purification is a real-line instrument. **The matrix sign function is the
correct substitute in the same architectural slot** — gemm-only, globally
convergent, splitting on the line Re(z) = sigma instead of a point on R — and
`ssj.sdc` already implements it with the same Newton -> Newton-Schulz handoff
pattern the rest of the repo uses.

**The split degrades gracefully, and the mechanism is exactly ||P||.** For
symmetric A the spectral projector is orthogonal, so ||P|| = 1 identically and
`Q^T A Q` is block *diagonal*. For non-symmetric A the projector is oblique:
range(P) is invariant, so the similarity is block *triangular*, and the
backward error scales with ||P|| = the eigenvector conditioning:

| cond(X) | sign iters | \|\|P\|\|_2 | \|\|P^2-P\|\| | \|\|A21\|\|/\|\|A\|\| |
|---|---|---|---|---|
| 1e1 | 22 | 3.2e0 | 1.7e-14 | 1.5e-14 |
| 1e3 | 60 | 2.0e2 | 1.4e-08 | 1.9e-13 |
| 1e4 | 60 | 1.8e3 | 4.9e-05 | 4.6e-12 |
| 1e6 | 60 | 1.5e5 | 3.1e-04 | 1.6e-09 |

It never *fails*; it loses digits in proportion to ||P||. **That single number
is the whole difference between the symmetric and general problems here**, and
it is why the symmetric solver's split needs no conditioning caveat at all.

**The ladder half-transfers.** The consult-A IPT step is basis-general and
works: an fp32 `dgeev` presolve at residual 1.0e-8 refines to **2.8e-16 in 4
iterations** (measured rate 5.6e-3). The Newton-Schulz half does not transfer
— non-symmetric eigenvectors are not orthonormal, so re-orthonormalizing
would destroy the answer. The ladder degenerates to plain IPT, which is what
`ssj.refine_eig` already is.

**And the prize is ~7x larger.** Measured on this box:

| n | dgeev | dsyevd | ratio |
|---|---|---|---|
| 200 | 181 gemm-equiv | 25 | **7.3x** |
| 400 | 131 gemm-equiv | 17 | **7.8x** |

The whole campaign's thesis is that a gemm-only method wins where the
incumbent runs far below gemm efficiency. On the symmetric side dsyevd is only
17-25 gemms and the best this repo achieved is 3.3x *slower* than it. On the
non-symmetric side the incumbent is 131-181 gemms — the same structural
argument has seven times more room, and `sdc.py` was already aimed there.

**Two harness bugs caught before any of this was believed**, both mine: I fed
`matrix_sign`'s `(S, iters)` tuple into arithmetic inside a bare `except`,
which silently reported "sign FAILS everywhere"; and I built the split basis
with a pivoted QR of `[P, I-P]`, whose column reordering destroys the range
separation, reporting ||A21|| = 2.6e-01 for the *symmetric* case where it must
be ~1e-15. Both were caught by asking why a number contradicted theory rather
than by the numbers looking bad. Eighth entry in the measurement-lessons
family: a bare `except` around a numerical call converts a type error into a
scientific claim.

### 25. The non-symmetric race — the opening is real, the implementation is not

#24 established the non-symmetric incumbent is ~7x weaker relative to gemm
(dgeev 131–181 gemm-equivalents against dsyevd's 17–25) and that the sign
function is the right splitter there. This tick ran the race.

**The leaf lesson transferred, and is shipped.** `sdc_eigvals` defaulted to
`min_block=2` — recursing to 2x2 blocks, the exact choice #17 identified as
the symmetric solver's biggest single loss. Measured on Ginibre n=400:

| leaf | wall | vs dgeev | eigenvalue error |
|---|---|---|---|
| 2 (old default) | 1610 ms | 21.1× | 1.6e-13 |
| 32 | 1902 ms | 25.0× | — |
| 100 | 1140 ms | 15.0× | — |
| **n/2 (new default)** | **407 ms** | **5.3×** | **5.8e-14** |

**4x faster and no less accurate** (on the planted real-spectrum case, 3.0e-13
→ 4.6e-15). Each level pays a full-size sign iteration to avoid a dense solve
that costs milliseconds — deep recursion buys splits nobody needed. Default
changed to `max(2, n//2)`, pinned by a test; 168 tests pass.

**And then the real finding, which is a contradiction.** Operation counts,
load-immune, for the whole solve at n=400 (leaf=n/2):

| | gemm | inv | qr | total gemm-equiv |
|---|---|---|---|---|
| SDC | 25 | 10 | 1 | **88** |
| dgeev (measured) | — | — | — | **89** |

**Parity in the ledger. 5.3x loss at the wall.** The kernel weights are not
the problem — an inverse measured 5.02 gemm-equivalents against the model's
5.35. The cost is localized instead: timed min-of-3 with warmup in one run,
**a single `matrix_sign` call at n=400 costs 418 ms against dgeev's entire
65.9 ms solve — 6.3x the incumbent for one split** — and sign plus the two
leaves account for 90% of the 496 ms total.

**Where inside `matrix_sign`, I could not establish this tick, and say so
rather than guess.** A denormal-arithmetic hypothesis was specific and
testable and is **refuted** (zero subnormal entries across all 15 iterations;
|X| stays in [1e-7, 1.03]). My per-iteration decomposition attributed ~990
gemm-equivalents to 9 inverses, which contradicts the 5.02 measured in
isolation — but that harness timed each piece single-shot, cache-cold and
un-warmed inside the loop, which is not a measurement, so it is discarded
rather than reported. Ninth measurement lesson, and a new shape: *a
decomposition whose parts contradict an isolated measurement of the same
kernel is measuring the harness.*

**Verdict.** `sdc.py`'s founding claim — that a method doing several times
more arithmetic still wins when the arithmetic is gemms — is **true in the
operation ledger and false at the wall**, and the entire discrepancy sits in
one function. That makes the non-symmetric side the campaign's best-defined
remaining target: not a search, a single profiling job on `matrix_sign` with
the discipline the symmetric side already paid for (#21's component profile,
#23's compiled port). If it recovers even half, SDC reaches parity with dgeev
in wall as it already has in operations.

### 26. Column-splitting IPT — the gate is a MAX, and the fix is exact

**The question (user).** *Can IPT work on the well-separated eigenvalues while
other algorithms handle the remaining dimensions?* Yes — and the interesting
part is that the composition is exact rather than approximate, and that the
screen it needs turns out to be a safety property rather than an optimization.

**The obstruction is a statistic, not a matrix.** IPT's admission test is a
global rate, `rho = max` over ALL pairs of `|W_ij| / |d_i - d_j|`. That MAX is
brittle: one tight cluster of k eigenvalues sends `rho` to infinity and
disqualifies the entire matrix, while n − k columns sit at `rho_j ~ 1e-3` and
would converge in three iterations. Nothing is wrong with those columns.

**Why the restriction is exact.** The IPT map is column-separable — column j
reads A and column j, never any other column — so restricting to a subset S is
not deflation, locking, or projection onto an approximate invariant subspace.
It is the same iteration, unchanged, on fewer columns. The repo already had
the pieces (`ipt_rate_columns`, `ipt_eig_partial`); what was missing was the
composition. Shipped as `ipt_hybrid_eigh`: screen per column, IPT on
`{rho_j < gate}`, deflate |C| random vectors against the converged
eigenvectors, solve the |C|×|C| projected block densely, concatenate.

**Correctness result — decisive.** Well-separated diagonal plus one tight
k-cluster, global `rho` from 0.87 to 130:

```
   n   k  rho_glob  |C|   hybrid dlam   plain ipt_eigh
 400   5   8.3e+00    5        2.3e-15   FAIL 7e-07
 400  20   1.1e+02   20        2.1e-15   FAIL 1e-04
 800   5   8.7e-01    5        1.3e-15   FAIL 2e-07
 800  20   1.3e+02   20        2.3e-15   FAIL 1e-06
1600   5   6.1e+00    5        6.2e-15   FAIL 2e-06
1600  20   1.0e+02   20        8.6e-15   FAIL 1e-05
```

**Speed result — parity, and the reason is structural.** 0.97×–1.08× dsyevd
(contamination 0.2–3.8%, accuracy asserted before every timing). Removing k of
n columns from IPT saves k/n of IPT's cost, so the composition inherits IPT's
economics and cannot improve them. **The column split buys ADMISSION, not
throughput** — it converts a hard global gate into a soft per-column one, and
the throughput still comes from `rho_j` on the columns that pass.

**The finding that matters most, and it is a hazard.** My first instinct was
to delete the screen: `rho_j` is a one-hop optimistic heuristic predicting
something `ipt_eig_partial` measures exactly and reports in `info['failed']`,
so why not run IPT on every column and let it flag its own casualties? Measured
at n=1600 with a 20-cluster, the unscreened path is 2–3× slower (divergent
columns burn max_iter) **and wrong**: eigenvalue error 3.7e-07, orthogonality
defect 2.35. Chased it down rather than backing off, with a stated prediction
and a stated refutation condition. Confirmed exactly: **1582 columns flagged
converged, rank 1581 — columns 800 and 801 returned the identical eigenvector
to |⟨v_j,v_p⟩| = 1.000000 and the identical eigenvalue to 12 digits.**

That is not a bug in the flag. Both vectors genuinely ARE fixed points of their
own column's map, so both step norms genuinely are tiny. **Column separability
— the property that makes the partial solve exact — is the same property that
removes any mechanism preventing two columns from landing on the same
eigenpair.** Per-column convergence is a statement about one column's residual
and can say nothing about the basis being complete. Both offenders had
`rho_j` = 1.30 and 3.67 and are rejected by the screen. Pinned as a test that
asserts the collapse still happens, so the screen's rationale cannot quietly
rot.

**A shipped speedup fell out of the profiling.** The component breakdown found
the overhead was not where I assumed — `ipt_eig_partial` costs only 1.04–1.07×
the full path, and deflation + QR + projection total under 7 ms at n=1600 —
but `ipt_rate_columns` was 22–47% of the run. It was a Python loop over
columns building seven O(n) temporaries and forcing a scalar sync each time;
its cost was never its flops. Blocked vectorization (blk = 64, chosen over a
grid; peak memory stays O(n·blk)), **bit-identical to the loop on every case
tested, 2.4×–4.6× faster**, now the shipped NumPy path. The GPU keeps the loop
— untested kernels do not ship here (#7).

**Tenth measurement lesson, and this one cost a real bug.** The vectorized
form leans on IEEE (`w/gap` already yields `+inf` for the divergent case)
instead of branching, and `np.nan_to_num`'s DEFAULT collapses `+inf` to
1.8e308. That would silently turn an exactly degenerate coupled pair — the
divergent case this screen exists to catch — into a large finite rate that
passes any gate. My four bit-identity checks all passed, because no test
matrix had an exact degeneracy. **A bit-identity check certifies only the
inputs it was given; the case a function exists to catch is the one to feed it
first.** Caught by writing the degeneracy test, not by the benchmark.

179 tests pass.

### 27. SDC in C — the ledger was right and NumPy was the whole gap

**The contradiction this settles.** #25 left the non-symmetric side with a
clean paradox: SDC-by-sign has *operation-count parity* with dgeev (88
gemm-equivalents against 89) yet lost 7.7–14× at the wall, with the entire
discrepancy inside one function, `matrix_sign`. Either that gap was NumPy
substrate — as the symmetric side's partly was (#13/#23) — or the operation
model was wrong. A compiled port linking the SAME OpenBLAS decides it.

**Result: the model was right.** `csrc/sdc_eig.c` + `csrc/sdc_bench.c`,
Ginibre, interleaved min-of-5, contamination 0.0–1.3%, accuracy asserted
first:

```
   n   sdc_c      dgeev    ratio    dlam      Python was
 200   30.1 ms    17.0 ms  0.56x    3.8e-14   0.07x
 400  112.9 ms    68.8 ms  0.61x    4.0e-14   0.13x
 800  559.6 ms   341.4 ms  0.61x    6.1e-13   —
```

**From 7.7–14× slower to 1.6–1.8× slower — a 5–8× implementation gain**,
against the symmetric port's 1.3× (#23). The non-symmetric side was far more
NumPy-bound than the symmetric one, and now nearly all of it is recovered.

What did it, in the order the flop model ranks it: `dgetri` for the inverse
instead of `lu_solve` against a materialized n×n identity (4n³/3 against
2n³/3 + 2n³, and no identity ever formed); `‖X²−I‖_F` computed in one pass
over X² without materializing the difference, on *every* iteration; the
Newton combination `(μX + X⁻¹/μ)/2` as one fused pass instead of four; the
Newton–Schulz target `1.5I − 0.5X²` built in place over X²; and no allocation
anywhere in the iteration, which ping-pongs two preallocated buffers.

**The phase attribution, now trustworthy.** Accumulated wall across whole
timed runs rather than #25's single-shot cache-cold decomposition, and stable
across three sizes: **sign 66–71%**, leaves 15–19%, pivoted QR 13–14%, the
two `QᵀAQ` gemms 2.6%. One *isolated* sign evaluation costs 0.79–1.04× the
entire dgeev solve — down from 6.3× in Python, which is exactly the term that
moved.

**And the remaining gap has a name: 2 sign calls per solve where 1 would
do.** Since sign is ~2/3 of the run, the second call is ~1/3 of the total.
I guessed in this entry's first version that the centred shift `tr(A)/n` was
being *rejected* and a perturbed shift retried. **That guess was wrong, and
#28 measured it**: across 12 Ginibre configurations not one shift is ever
rejected — zero rank failures, zero singular iterates, zero backward-error
rejections, zero wasted iterations. The second call is a second *split*, and
the cause is the leaf. See #28.

**A test-matrix trap, caught by making the case validate itself.** My first
`planted_real` used strictly-upper entries of magnitude 0.3, and SDC "failed"
on it at 2.7e-03 to 6.9e-02 with all 12 shifts rejected. The decisive check
was not to debug SDC but to ask what dgeev does: **dgeev itself misses the
planted spectrum by 1.5e-01 to 2.0e-01 there.** The construction is
hyper-non-normal and its eigenvalues are simply ill-conditioned, so nothing
measured on it says anything about a solver. At 0.005 both dgeev and SDC
recover the planted values to 1.7e-14 (n=200) to 8.5e-13 (n=800), and SDC
needs a single sign call. The bench now prints the dgeev-vs-planted distance
every run so the case cannot silently rot back into meaninglessness.
**Eleventh measurement lesson: when a solver fails a synthetic case, measure
the INCUMBENT on that case before believing the failure is the solver's.**

Also carried over from the symmetric side and load-bearing here: spectra are
compared by nearest-match, never by sorting. A real matrix has exact
conjugate pairs whose real parts tie, so a lexicographic sort reports errors
of order 2|Im λ| that do not exist — that bug cost a full re-measurement
earlier in this session and is now commented at the comparison site.

### 28. The leaf was off by three — and my #27 diagnosis was a guess

**Two findings, and the first one is about method.** #27 closed by naming the
remaining gap: 2 sign calls per solve where 1 would do, worth ~1/3 of the run.
It also *explained* that gap — the centred shift `tr(A)/n` is rejected and a
perturbed shift retried — and the explanation was a guess, reasoned from the
fact that Ginibre's spectrum is a disk about the origin so a split at
Re(z) = 0 puts eigenvalues near the splitting line. It reads like a finding.
It was wrong.

Counters on every guard (degenerate rank, singular iterate, backward-error
rejection, iteration limit) plus the iterations burned inside rejected
attempts, across 12 Ginibre configurations at n = 200/400/800:

```
   n   seed  sign calls  rank  singular  resid  maxiter  wasted iters
 200    1-4      2         0       0       0       0          0
 400    1-4      2         0       0       0       0          0
 800    1-4      2         0       0       0       0          0
```

**Not one shift is ever rejected.** The second sign call is a second *split*.

**The actual cause: the leaf.** The default was `max(2, n//2)`, chosen in #25
to mean "one split, both halves to dgeev". It does not mean that. The split
returns `r = trace(P)`, which lands NEAR n/2 but essentially never ON it, so
one half comes back a few rows too big, fails the leaf test, and buys a whole
second full-size sign iteration to shave a dgeev that was already cheap.

**The fix and its measurement.** Leaf sweep on Ginibre, accuracy asserted
before timing — 2 sign calls at 0.50n, 1 at every fraction from 0.55n to
0.90n:

```
   n    leaf 0.50n      leaf 0.60n     dgeev     ratio
 200      28.9 ms         27.5 ms     15.2 ms   0.53x -> 0.55x
 400     110.4 ms         94.8 ms     64.0 ms   0.58x -> 0.68x
 800     581.0 ms        522.8 ms    339.6 ms   0.58x -> 0.65x
```

Confirmed end to end at the new default (3n/5), 1 sign call at every size:
**0.60×/0.67×/0.65× dgeev**, dlam 3.4e-14 / 3.9e-14 / 6.1e-13, contamination
0.4–3.0%. The Python solver had the identical defect and gains more, being
iteration-bound rather than kernel-bound: **412 → 207 ms at n=200 and
1315 → 748 ms at n=400.** Both defaults are now 3n/5.

The gain is FLAT from 0.55n to 0.90n, so the constant is not delicate; what
matters is being strictly above n/2 while staying well below n, so a genuinely
LOPSIDED split still leaves a big block that recurses. **Third appearance of
the leaf lesson (#17, #25)** — and the first two were both "the leaf is too
deep", which is exactly why this one was invisible: it is the same mistake
wearing the opposite sign.

**A cross-check that now closes.** #27 reported the isolated `matrix_sign`
call and the in-solve attribution disagreeing (49.2 vs 74.8 ms at n=400) and
declined to interpret it. With one sign call per solve they agree exactly —
15.7 vs 15.7, 49.2 vs 50.8, 321.6 vs 314.2 — so the discrepancy was entirely
the second call, not a harness artifact. Declining to explain it at the time
was the right call.

**Twelfth measurement lesson, and it is about writing, not measuring.** The
counters cost twenty minutes; the wrong explanation would have sent the next
reader hunting a retry that does not exist. *An explanation adjacent to a
measurement inherits none of its credibility.* #27's number (2 sign calls)
was solid and its cause was invented, and nothing in the prose marked the
seam. The entry has been corrected in place rather than left standing with a
footnote.

**Where sign now sits, and the next target.** Phase split at the new default:
sign 54–61%, leaves 22–30%, pivoted QR 11–13%, the `QᵀAQ` gemms 2.4%. One
sign evaluation costs 0.77–1.02× the *entire* dgeev solve, so sign must get
cheaper for SDC to reach parity. The specific opening, from the flop model:
a Newton step (gemm + `dgetrf` + `dgetri` ≈ 4n³) and a Newton–Schulz step
(two gemms ≈ 4n³) cost the SAME arithmetic, but NS is pure gemm while Newton
is two factorizations that do not run at gemm rate — so at equal flops NS
should be wall-cheaper, and the switch threshold `ns_switch = 0.6` is
probably conservative. At n=800 the run spends 10 Newton steps against 6 NS.
Sweeping that threshold is the next tick and it is a one-parameter job.

### 29. The Newton/Newton-Schulz threshold is not a lever — refuted with the trajectory

**The prediction, from #28's flop model.** A scaled-Newton step costs one gemm
(X², needed for the convergence test anyway) plus `dgetrf` + `dgetri`
(2n³/3 + 4n³/3); a Newton–Schulz step costs that same gemm plus one more.
Both ≈ 4n³. But only NS is pure gemm, while Newton is two factorizations that
do not run at gemm rate — so at equal arithmetic NS should be wall-cheaper,
and the shipped handoff at `dev = 0.6` should be leaving gemms on the table.
Sign is 54–61% of the run, so this looked like the best-value single knob.

**Swept, and the prediction is essentially wrong.** Eight thresholds
{0.6, 0.8, 0.9, 0.95, 1.0, 1.1, 1.3, 1.6} × three sizes, accuracy asserted
before every timing:

```
        n=200            n=400            n=800
 0.60   0.55x  11N/4NS   0.67x  8N/4NS    0.66x  10N/6NS
 0.90   0.58x  10N/5NS   0.70x  7N/6NS    0.66x  10N/6NS
 0.95   0.58x  10N/5NS   0.70x  7N/6NS    0.68x  10N/6NS
 1.10   0.56x  10N/6NS   0.68x  7N/7NS    0.65x  10N/8NS
 1.60   0.55x  10N/7NS   0.66x  7N/8NS    0.60x  10N/12NS
```

At n=800 the Newton count **does not move at all** across the entire sweep,
and past 1.0 everything gets monotonically worse.

**Why, shown directly rather than inferred.** The tell was that raising the
threshold added NS steps without removing Newton steps, so I printed the
`dev = ‖X²−I‖_F/√n` trajectory of a pure-Newton run:

```
n=400:  1.03 72.1 37.3 10.3 8.05 3.21 2.51 0.767
        0.121 3.82e-3 5.96e-6 1.52e-11 8.41e-14      13 steps, 2 in [0.6,1.6]
n=800:  1.03 764  565  139  36.8 10.0 3.26 1.57
        6.14 1.76 0.560 0.214 1.19e-2 4.52e-5 6.41e-10 1.84e-13
                                                      16 steps, 2 in [0.6,1.6]
```

**The iteration converges quadratically, so it crosses the entire disputed
band in one or two steps.** Of 16 steps at n=800, exactly 2 land in
[0.6, 1.6] — there is nothing there to reassign, wherever the threshold sits.
Past 1.0, NS entered outside its convergence region converges slowly and the
step count grows 6 → 12, which is the monotone degradation above.

**What the trajectory shows instead, and it is the real target.** The cost is
the **8–11 steps spent FAR from convergence**, where dev runs 10¹–10², only
Newton works, and the sequence is not even monotone (n=800 goes
1.57 → 6.14 → 1.76). Two things stand out and neither is the threshold:
the first Newton step *blows dev up* from 1.03 to 764, because shifting by
the centroid leaves the iterate near-singular and X⁻¹ dominates the average;
and the far-field step count is governed by how close eigenvalues sit to the
splitting line. For a Ginibre spectrum — a disk about the origin — **every**
vertical line cuts through the bulk, so this is not a tuning problem. The
levers are the scaling/shift strategy or a higher-order far-field map
(Halley, Padé), not the handoff point.

**Shipped anyway, labelled honestly: 0.9.** It measured best at n=200 and
n=400, within noise of best at n=800, and is never worse than 0.6 anywhere in
the sweep. But the win is 3–5%, which overlaps this box's 0.4–3.0%
contamination band. **Recorded as noise-level, exactly as #22's
bounds-iteration cut was, not as a result.** The comment at the parameter
says so, so nobody later reads 0.9 as load-bearing.

**Thirteenth measurement lesson.** The flop model was right that the two step
types cost the same arithmetic and right that NS is the better-shaped one. It
was silent on the only thing that mattered — *how many iterations are
available to reassign* — and that is a property of the convergence
trajectory, not of the step cost. **A cost model over step types predicts
nothing until it is weighted by the step DISTRIBUTION**, and the distribution
here is set by quadratic convergence, which concentrates the iterations
exactly where the choice does not exist.

### 30. The far-field convergence test was half the far-field step

**Where #29 left it.** Sign is ~60% of the run; its cost is the 8–11 steps
spent far from convergence; and neither the Newton/NS threshold (#29) nor the
scaling is a lever. The scaling arm was closed first, this tick:

```
iterations to ||X^2-I||_F/sqrt(n) < 1e-12      det   fro  1-inf  none
  Ginibre  n=200/400/800                    16/14/17  17/16/18  21/19/FAIL  17/14/17
  near-sym n=200/400/800                    23/22/25  identical across all four
```

Determinantal scaling is already the best of Byers' options; 1-inf is worse
and fails outright at n=800; and **unscaled Newton matches determinantal
almost exactly**, so the scaling is not doing the work anyone assumes. The
pre-scale by ‖X‖₂ — 20 power iterations — changes the count by **zero** at
every size. Two more arms closed.

**But the sweep made the real target visible, and it was in the loop the whole
time.** A far-field Newton step costs

```
    X^2 via dgemm     2n^3      <-- ONLY to evaluate ||X^2 - I||
    dgetrf            2n^3/3
    dgetri            4n^3/3
                      -----
                      4n^3
```

**Half of a far-field step is a gemm that computes nothing the algorithm
uses** — it exists solely to test convergence. And Newton already builds the
entire update, whose norm is the same signal for O(n²):

    Delta = (X⁻¹ − X)/2 = X⁻¹(I − X²)/2.

**Calibrated before implementing.** Printing dev and Delta side by side on
Ginibre and near-symmetric at n=400 and 800: Delta tracks **dev/2 to two
digits** through the whole endgame (ratio 0.50, 0.50, 0.50, …), and Delta is
never small while dev is large. So gating on `delta_prev < ns_switch`
reproduces the *identical* Newton–Schulz entry point while forming X² once or
twice instead of 8–11 times. X² is still built whenever the gate opens, since
the NS step consumes it and the handoff deserves the exact value, not a proxy;
a forced check every 8 iterations stops a pathological Delta sequence riding
to max_iter unexamined.

**Measured — iteration counts identical, wall down:**

```
   n   before   after    sign phase        dlam
 200   0.58x    0.67x    —                 4.3e-14
 400   0.70x    0.73x    49.3 -> 44.0 ms   3.9e-14
 800   0.66x    0.73x   316.5 -> 265.9 ms  6.1e-13
```

10 Newton + 6 NS at n=800 before and after, so the gate is exactly
behaviour-preserving. Python gains more, being the more allocation-bound of
the two: **207 → 124 ms at n=200 and 748 → 587 ms at n=400.**

**The flop model over-predicted, and the reason is the campaign's usual law
running backwards.** Removing 10 gemms of 2n³ from a 64n³ sign phase should
be ~31%; measured 16% at n=800. The operation removed was the *fastest* one —
a gemm at peak rate — while what remains, `dgetrf` + `dgetri`, runs below
peak. **Deleting gemms from a factorization-bound kernel pays less than the
flop count says**, which is the exact mirror of #13/#23's "the arithmetic is
gemms, so it is cheap". Same law, opposite sign, and it caught me predicting
twice the delivered gain.

**A pre-existing bug, surfaced by the verification rather than the change.**
Checking the gate against the old code on a near-symmetric matrix showed both
producing bit-identical output — and both **wrong**: at n=800 `matrix_sign`
runs to max_iter with ‖S²−I‖/√n = **3.4e-01** and a spectral count wrong by
three. It then returned `(X, max_iter)`, which is indistinguishable from
succeeding on the last allowed iteration, so an unconverged S propagated
silently. Now raises `LinAlgError`, which `sdc_eigvals`'s shift-retry loop
already catches — the recovery path existed, nothing was routing into it.

**And it corrects which case is hard.** The whole non-symmetric campaign has
benchmarked Ginibre, whose spectrum fills a *disk*, so a vertical split at the
centroid cuts a two-dimensional cloud and few eigenvalues land near the line.
A **near-symmetric** matrix has a real spectrum dense *on* a line, so a
centred split ALWAYS has eigenvalues arbitrarily close to it — here 3.8e-04
relative to ‖A‖ — and proximity to the splitting line is precisely what sets
the sign iteration's cost and, past a point, its convergence. Ginibre is the
easy case. Both are now pinned by tests.

183 tests pass.

### 31. The handoff threshold was tested in the wrong norm — and #29 was tuned on one spectrum

**Chasing the shift led somewhere else.** #30 named the near-symmetric case as
SDC's weak point, so this tick set out to choose the split shift by measuring
it: `sigma_min(A - sigma I)` is the distance from sigma to the spectrum, one
LU plus a few inverse-power steps returns it for ~1/3 of a gemm, and a wasted
sign call costs ~32. The probe works exactly as intended on real spectra —
`sigmin est` matched the true `min |Re(lambda) - sigma|` to 3–4 digits at
every candidate. It was never needed.

**Because the shipped solver turned out to be catastrophically broken on
symmetric input, at every shift.** Running the public entry point rather than
a reimplementation:

```
  case          n     sdc ms   dgeev ms   ratio   N+NS  calls  fallback
  symmetric   400     2712.7       48.5   0.02x    665     12         1
  symmetric   800    13447.6      239.1   0.02x    665     12         1
```

**665 sign iterations across 12 shift retries, all failing, then a fallback**
— 54x slower than dgeev, saved from being *wrong* only by the fallback. 665/12
≈ 55 ≈ max_iter, so the iteration was not converging. Yet pure Newton converges
on the same matrix in 12 steps. That isolated it to the Newton–Schulz handoff.

**The cause, and it was written in the code's own comment.** NS converges only
inside ‖I − X²‖₂ < 1. The loop's progress measure is
dev = ‖I − X²‖_F/√n — an RMS quantity that can sit far BELOW the operator
norm. A fixed threshold on dev therefore tests the wrong norm, and how wrong
depends on the spectrum. #29's comment said exactly this ("this measure is
normalized by sqrt(n) and is therefore not that norm, which is exactly why the
useful value is measured rather than derived") — and then #29 measured it on
**Ginibre alone** and shipped 0.9 as "never worse than 0.6 anywhere".

```
  symmetric n=400   ns 0.90 -> 2712 ms, 665 iters, 12 calls, fallback
                    ns 0.60 ->  105 ms,  20 iters,  1 call
                    ns 0.10 ->   82 ms,  13 iters,  1 call
                    ns 0.05 ->   81 ms,  12 iters,  1 call
```

**The fix is a scaling law, not a constant.** Since ‖M‖₂ ≤ ‖M‖_F always,
requiring **‖I − X²‖_F < 1** *guarantees* NS converges. In the loop's
normalized units that is dev < 1/√n — and the empirically best fixed value,
0.05 at n=400, is exactly 1/√400. The magic constant was a scaling law wearing
a disguise, which is why every attempt to tune it on one size and one spectrum
produced a number that did not travel.

**Measured after the fix** (`ns_frob = 1.0`, guaranteed-safe, both languages):

```
  case             n    before      after      calls  fallback
  symmetric      400   2712 ms      76.0 ms      1        0
  symmetric      800  13448 ms     421.9 ms      1        0
  near-sym 1e-2  800        —      426.6 ms      1        0
  Ginibre    200/400/800   0.67/0.73/0.73x   0.60/0.69/0.72x
```

**32–36× on the broken cases, for 2–5% on Ginibre** — the price of testing a
bound instead of a tuned threshold, and obviously worth paying. Accuracy
2.1e-14 to 6.0e-13 throughout. `matrix_sign`'s parameter is now `ns_frob`, a
bound on the un-normalized Frobenius norm, defaulting to the safe value and
exposed for sweeping rather than tuning.

**Fourteenth measurement lesson, and it indicts a process, not a number.**
#29's sweep was competent: eight thresholds, three sizes, accuracy asserted,
contamination checked, and an honest "this is noise-level" label. It was still
wrong, because every row came from **one matrix class**. A parameter swept on
a single spectrum is not measured, it is fitted — and this one was fitted to
the *easy* case, which #30 had already shown Ginibre to be. The tell was
available in advance: the code comment named the norm mismatch as the reason
the value had to be empirical, which is precisely the reason it could not be
empirical from one distribution. **When you know a parameter's correct value
depends on a property of the input, sweeping over inputs that share that
property measures nothing.**

A regression test now pins both directions: the default converges on a
symmetric n=400 in under 25 iterations, and the old dev < 0.9 rule
(`ns_frob = 0.9·√n`) must raise. The unconverged-S test no longer leans on a
hard matrix — it starves `max_iter` instead, since a regression test that
depends on something staying broken rots the moment it is fixed.

184 tests pass.

### 32. How low can the coarse supplier go? fp16 and bf16 yes, fp8 no — and a constant is the only thing blocking them

**The question (user):** can the coarse supplier run at 16 or even 8 bits?
Feasibility is an ACCURACY question, so the CPU can settle it even though only
a GPU can settle the speed. The binding constraint is the refinement ladder's
basin, not the gemm.

**First: the recorded basin was measured at a fixed pair count, and it is
wider than the log has been saying.** Corrupting an exact basis and sweeping
both corruption and pair count:

```
 corruption   in resid    2 pairs    3 pairs    6 pairs   12 pairs
      1e-04    5.9e-05    4.2e-08    1.4e-12    1.0e-15    1.2e-15
      1e-03    5.9e-04    1.9e-05    1.9e-08    1.3e-15    1.1e-15
      1e-02    5.9e-03    5.2e-04    5.5e-07    1.0e-15    8.8e-16
      3e-02    1.8e-02    1.6e-03    6.9e-04    6.9e-04    6.9e-04   <- wall
```

**More pairs DO extend the basin, up to a hard wall at ~1e-2 corruption.**
The recorded "converges from ≲1e-3..1e-4, stalls proportionally beyond" was
true of *two* pairs and read as a property of the ladder. Beyond 3e-2 no
number of pairs helps — that part is a genuine wall.

**Second, the real finding.** Modelling each format's best possible coarse
solve as an exact eigendecomposition rounded to that format (no real
low-precision eigensolver can beat this), the ladder as shipped stalls:

```
 format   in resid   after ladder (shipped guard 1e-3)
   fp32    4.5e-08              1.1e-15   works
   fp16    3.1e-04              6.2e-06   STUCK, and more pairs never help
   bf16    2.6e-03              2.2e-04   STUCK
    fp8    4.1e-02              1.9e-02   STUCK
```

fp16 stalls from an input residual of 3.1e-04 while the sweep above converges
to 1e-15 from 5.9e-03 — **twenty times larger**. A smaller error that cannot
be fixed means the obstruction is structural, not magnitude.

**It is `_ipt_polish`'s guard, and the guard is a constant.** The polish zeroes
its correction wherever |C| = |W/gap| > 1e-3, to protect near-degenerate
pairs. For GOE n=400 the typical gap is ~1e-2·‖A‖, so fp16 quantization noise
W ~ 3e-4·‖A‖ gives C ~ 3e-2 — **the guard discards exactly the corrections it
needs.** fp32 noise gives C ~ 6e-6, comfortably underneath, which is why the
constant has never been questioned. Sweeping it:

```
 format   in resid     g=1e-3     g=1e-2     g=1e-1        g=1
   fp32    4.5e-08    1.1e-15    1.1e-15    1.1e-15    1.1e-15   insensitive
   fp16    3.1e-04    6.2e-06    1.1e-15    1.0e-15    1.0e-15
   bf16    2.6e-03    2.2e-04    7.4e-05    1.1e-15    1.1e-15
    fp8    4.1e-02    1.9e-02    3.0e-03    6.0e-04    3.6e+06   diverges
```

**fp16 and bf16 both reach full fp64 accuracy — 1.1e-15 — once the guard is
loosened.** fp32 is completely insensitive to it, which is why this was
invisible. The threshold needed scales with the coarse error at roughly
30–40× the input residual (fp32 4.5e-8 / 1e-3; fp16 3.1e-4 / 1e-2; bf16
2.6e-3 / 1e-1). **Same shape as #31: a magic constant that is really a
scaling law, fitted to the one regime anyone had tested.**

**fp8 is out, and not because of the guard.** Its best-case coarse residual
(4.1e-02) sits beyond the ladder's hard wall (~1.8e-02 input), so no guard and
no pair count reaches fp64 — best observed 6.0e-04, and at guard 1.0 it
diverges outright. That is a basin limit, not a tuning limit.

**But the guard cannot simply be loosened, and this is why it is not a
one-line change.** On a spectrum with a 1e-9 cluster the guard is load-bearing
exactly as designed:

```
 format    guard   in resid    after x6       dlam
   fp16    1e-03    3.4e-04     1.0e-15    1.0e-15   tight guard WORKS
   fp16    1e-01    3.4e-04     2.0e-07    2.0e-07
   fp16      inf    3.4e-04     1.5e-03    2.2e-03   loose guard BREAKS
```

So fp16 needs a LOOSE guard on GOE and a TIGHT one on clusters: **no constant
works for fp16 across both**, which is the real content of the finding. The
guard is separating noise-induced coupling from genuine near-degeneracy, and
that boundary moves with the noise floor — so it has to be adaptive on
something the polish can see. Designing that is the next tick, not this one.

**A non-finding, recorded because I nearly reported it as one.** SP2's rank
disagrees with #{λ < μ} in 5 of 9 GOE cases, by ±1, with the nearest
eigenvalue sitting 1e-3..9e-3 from μ — far from roundoff, so not a tie-break
artifact. It is nevertheless harmless: SP2 converges to whatever integer rank
the warmup trace rounds to, and a projector of ANY rank onto the lowest-r
eigenvalues is a valid invariant subspace. The split stays exact; only the
bisection balance shifts. "Rank wrong" was my comparison being wrong about
what SP2 promises, for the third time this session that a harness assumption
masqueraded as a result.

### 33. The GPU run: the all-gemm thesis fails on a T4, and the reason is measurable

**The notebook's founding premise, stated at #12 and never tested until now:**
`syevd` spends much of its time in memory-bound `symv` inside the tridiagonal
reduction, which GPUs execute badly, so the incumbent's cost *in gemm-
equivalents* should RISE on a GPU and open room for an all-gemm method.

**Measured on a Tesla T4 (fp32:fp64 = 14.6:1), it falls instead.**

```
    n   fp64 gemm   cuSOLVER fp64 eigh   in gemm-equivalents   CPU dsyevd was
  512     1.45 ms             22.14 ms                 15.3          8-18
 1024    10.86 ms             75.38 ms                  6.9
 2048    72.02 ms            386.74 ms                  5.4
```

cuSOLVER is *more* gemm-efficient than dsyevd, not less, and it improves with
size. By cell 11's own criterion — "cuSOLVER still under ~15: the all-gemm
argument does not pay off here, and that is a real finding" — this is that
finding. Purification confirms it from the other side: 82 → 64 → 60
gemm-equivalents (full) and 42 → 24 → 20 (mixed), against an incumbent at
5.4. Its ratio to cuSOLVER gets WORSE with n (2.7 → 3.4 → 3.7).

**The ladder's premise held and the ladder still lost, which is the sharper
result.** fp32 `eigh` measured **3.3–3.9× cheaper** than fp64 `eigh` — exactly
the cheap coarse supplier the CPU lacked (where the ratio was 1.0, substrate
ambush #6). So the design got its substrate. The arithmetic that killed it:

```
    n   eigh gemm-eq   fp32 eigh gemm-eq   budget for ladder   pairs affordable
  512           15.3                3.98                11.3               2.26
 1024            6.9                1.77                 5.2               1.03
 2048            5.4                1.61                 3.8               0.75
```

A ladder pair is ~5 gemms. **At n=2048 the entire fp64 solve costs 5.4 gemms,
so not even ONE pair fits underneath it.** Confirmed at the wall where the
answer was accurate: n=512 with 3 pairs gave 1.3e-15 in 28.3 ms against
cuSOLVER's 21.9 ms — 0.78×, and 28.3 ≈ 5.77 (coarse) + 3 × 5 × 1.45 (ladder)
to within a millisecond.

**And at n ≥ 1024 the ladder did not even reach fp64: it stalled at 5.3e-08
(n=1024) and 1.0e-07 (n=2048), identically at 2 and 3 pairs.** That is #32's
mechanism arriving on real hardware — the polish guard discarding the
corrections it needs — one tick after the CPU predicted it. Whether the
trigger is the guard or a cuSOLVER fp32 residual worse than #32's
exact-eigh-rounded model is not established here and is not claimed. The
harness refused to time those rows, which is the accuracy-before-timing rule
doing its job.

**The load-bearing caveat, which my own cell failed to state.** The
gemm-equivalent unit is t_method / t_fp64_gemm, so an fp64-crippled card
inflates the denominator and **deflates every gemm-equivalent count on the
page, cuSOLVER's included**. The T4 ran fp64 gemm at 239 GFLOP/s; an A100 is
~80× that. The same cuSOLVER solve would then cost the same seconds but many
more gemm-equivalents — plausibly back in the 20–40 range where a 5-gemm pair
fits comfortably. **So this is a verdict about this card, not about the
design.** Cell 1 has always warned that a null fp64 result on a T4 is not a
null result; cell 10 did not carry the same warning, and now does.

**Two harness faults of mine, both now fixed.** The `cuSOLVER fp64 (ref)` row
was marked "BEATS cuSOLVER" at 1.01× — it was the reference timed against its
own stored time, winning by noise. And cell 10 shipped without the deflation
caveat above, which is the single most important thing needed to read its own
table.

**Verdict.** On a T4 the all-gemm thesis fails and coarse+ladder loses, both
for the same measurable reason: the incumbent is too cheap in gemm units on
this die.

**CORRECTION, from arithmetic on the same run.** The paragraph above
originally recommended rerunning on an A100 and implied the verdict would
likely flip. That was too generous, and the T4's own numbers say so.
cuSOLVER's efficiency against gemm RISES with n — 0.15, 0.34, 0.44 of gemm
rate at n=512/1024/2048 — so its gemm-equivalent count is falling **toward**
the flop-ratio floor (~2.35 at 4.7n³, or ~4.5 on the higher 9n³ count), not
away from it. That is an implementation-quality fact, not a T4 artifact.

And a uniform fp64 speedup CANCELS: both `t_eigh64` and `t_gemm64` are fp64
work, so an 82×-faster A100 leaves the ratio unchanged. Only a differential
helps, and the one that exists — cuBLAS `dgemm` on fp64 tensor cores (19.5 TF)
against syevd's non-gemm panels (9.7 TF) — buys at most 2×:

```
    n   gemm-eq now   if gemm 2x faster   ladder pairs affordable
  512          15.3                30.5                      4.52
 1024           6.9                13.9                      2.07
 2048           5.4                10.7                      1.50
```

The ladder needs **3 pairs** (2 gave 1.1e-10 at n=512, failing the bar). So
even the most favourable A100 differential gives a win at n=512, a coin flip
at 1024, and a **loss at 2048**. The deeper problem is a trend, not a
substrate: the ladder costs a FIXED ~5 gemms per pair while the incumbent's
cost in gemm units falls with n. That is a losing race asymptotically on any
hardware. What would change it is a much cheaper coarse supplier (fp16/bf16
tensor cores are a 16× differential, and #32 showed both reach 1.1e-15 once
the polish guard is fixed) or a cheaper pair (the correction is O(err), so its
gemms could run in fp32 — untested).

### 34. SDC ported to the notebook — and the nonsymmetric side may have no incumbent at all

**Why this is a different contest, in one number.** The symmetric race was lost
to cuSOLVER's `syevd` at 5.4 gemm-equivalents. On CPU, `dgeev` costs **131–181
gemm-equivalents against `dsyevd`'s 17–25** — the nonsymmetric incumbent is
~7× weaker in exactly the unit that decided the symmetric race, and SDC has
op-count *parity* with it (88 vs 89). I also expected cuSOLVER to provide no
general nonsymmetric eigensolver at all — `syevd`/`syevj`/`sygvd` and the
SVDs, but no `geev`. **The notebook tests that rather than assuming it**, and
that was the right call: the claim is STALE and #40 records the correction —
cuSOLVER has gained `xgeev`, and `cupy.linalg.eig` calls it on the device.
The host round trip is retained as a reference (it bounds what you pay by
keeping the problem on the CPU), but it is not the incumbent.

**Two port changes, both forced by the substrate and both interesting.**

*The split basis.* CuPy's `qr` has no pivoting, so the pivoted-QR extraction
of range(P) is replaced by the randomized range-finder already validated in
the purification family: `QR([P G1, (I−P) G2])`, one unpivoted QR. Column
ORDER is load-bearing — #24 records building the basis from a pivoted QR of
`[P, I−P]`, whose reordering destroys the range separation and reported a
bogus ‖A21‖ = 2.6e-01 on a symmetric matrix.

*The leaf, which is the real question.* With no device `geev` the CPU default
(one split, halves to dgeev) is not available unmodified, so the port offers
both and the cell measures them: `leaf_solver="host"` (one split, leaves
copied to the CPU) against `leaf_solver="deep"` (recurse to 2×2, closed form,
never leave the device). **#25 measured deep recursion 4× SLOWER on CPU — but
that verdict assumed a cheap leaf solver existed, which is precisely what this
substrate removes.** Deep recursion is also cheaper than it looks: level k
holds 2^k blocks of size n/2^k, so the sign work sums to ~4/3 of the top-level
split. What it really costs is kernel launches on small blocks, which is #17's
leaf lesson in GPU form.

**Validated on the NumPy path** against the repository's `sdc_eigvals`, across
Ginibre, planted-real, near-symmetric and companion matrices at n = 128 and
256. Both strategies are accurate; "deep" costs 63–145 splits against "host"'s
1, which is exactly the trade the device is expected to invert:

```
case                  n   port host   port deep       repo   splits h/d
Ginibre             256     3.7e-14     1.4e-12    4.4e-14      1/133
planted real        256     3.8e-14     9.9e-14    1.4e-14      1/127
near-symmetric      256     1.6e-14     9.1e-14    1.4e-14      1/145
companion           256     3.4e-12     1.0e-11    1.9e-13      1/108
```

The sign iteration carries both CPU findings forward: the Frobenius handoff
bound of #31 (a 1/√n scaling law, not a constant — the fixed threshold made
symmetric input 54× slower than dgeev) and the far-field gate of #30 (the
convergence-test gemm is skipped while the update norm says we are far).

Not yet run on a card. The cell prints the host round trip's cost in
gemm-equivalents first, because that single number decides the race: SDC needs
~88, so it wins only if the round trip costs more than that.

### 35. A standalone SDC notebook — and the first race of the determinantal scaling

**Deliverable:** `sdc_gpu_colab.ipynb`, 5 cells, self-contained. Split out from
the symmetric notebook because the two ask different questions and need
different probes.

**The probe is the interesting difference.** The symmetric notebook measures
the fp32:fp64 ratio, because that family trades on mixed precision. SDC trades
on something else: its far-field step is one gemm plus one matrix INVERSE, and
its split needs one QR. So cell 1 measures gemm, inverse, slogdet and QR *in
gemm-equivalents*, which predicts SDC's cost before any solver runs — against
the CPU reference point of gemm 1.00 | inverse 5.35 | QR 7.74 | dgeev 93.9.

**A regression in the earlier port, found while writing this and fixed here.**
The SDC cells spliced into the symmetric notebook (#34) call `slogdet` AND
`inv` — **two LU factorizations per Newton step**, where the CPU code
deliberately shares one. Worth noting what sharing actually buys, because it
is less than it looks: `lu_factor` + `lu_solve` against a full identity is
2n³/3 + 2n³ = 2.67n³, and `slogdet` + `inv` is 2n³/3 + 2n³ = 2.67n³. **The
same.** The genuinely cheaper option is to drop the determinant entirely —
`inv` alone is 2n³, a 25% cut.

**So `scaling` became a measured option rather than an assumption, and this is
its first race anywhere.** Iteration counts (load-immune) at n=256:

```
case                det N/NS   none N/NS   extra steps
Ginibre                 12/2        13/2            +1
planted real             7/3         8/4            +2
near-symmetric           8/4         9/5            +2
companion                8/4        11/2            +1
```

Unscaled Newton costs **+1 to +2 steps out of 10–15 (7–20%) to save 33% per
far-field step**. On CPU that is roughly break-even; on a GPU it turns on how
expensive the inverse is, which cell 1 now measures directly. Accuracy is
unaffected and in several cases marginally better (Ginibre n=128: 5.4e-13
unscaled against 6.9e-13 scaled).

This also softens an earlier reading. The scaling sweep behind #30 found
determinantal scaling "already best" and unscaled Newton essentially tied —
true on iteration counts, which is what that sweep measured. It did not price
the extra factorization, so "best" was a statement about steps, not cost.

**Validated on the NumPy path** against the repository's `sdc_eigvals` across
Ginibre, planted-real, near-symmetric and companion at n = 128 and 256, in all
four (leaf × scaling) combinations: 7.2e-15 to 1.0e-11 against the reference's
8.7e-15 to 1.9e-13.

**Note the duplication.** SDC now exists in two notebooks. The standalone one
supersedes the cells added to the symmetric notebook in #34 — it has the
scaling option, the SDC-specific probe, and the shared-LU discussion. The
#34 cells are correct but older; prefer this one for SDC work.

### 36. The SDC GPU run — the campaign's first win over a vendor eigensolver, and three of my predictions falsified

**The win, and it is narrow and real.** Against `cupy.linalg.eig`, with
`leaf=host, scale=none`:

```
    n   cupy.linalg.eig        SDC
  256           86.9 ms    80.3 ms    1.08x
  512          257.0 ms   226.5 ms    1.13x   <- win
 1024          790.3 ms  1271.5 ms    0.62x   <- loss
```

**This is the first time anything in this campaign has beaten a vendor
eigensolver on any substrate.** It is size-limited, modest, and on the
nonsymmetric side — exactly where #24 predicted the opening would be when it
measured `dgeev` at 131–181 gemm-equivalents against `dsyevd`'s 17–25. Against
the host round trip the margin is larger (2.02x at n=512, 1.22x at n=1024),
but the round trip is not the right opponent where a device solver exists.

**Falsified prediction 1: cuSOLVER has no `geev`.** I stated this repeatedly
and hedged it once. **`cupy.linalg.eig` exists** on CuPy 14 and beats the host
round trip by 1.8–2.0x at n ≥ 512. The cell tested it instead of assuming it,
which is the only reason the race had the right baseline. The notebook's
framing has been corrected in place.

**Falsified prediction 2: no device solver would flip #25's leaf verdict.**
The opposite, emphatically — `leaf=deep` measured **4.4x to 16.4x SLOWER** than
`leaf=host`:

```
    n   leaf=host   leaf=deep    splits at deep
  256      80.3 ms   1317.5 ms       133
  512     226.5 ms   2325.7 ms       266
 1024    1271.5 ms   5554.3 ms       526
```

The premise was wrong twice: a device solver exists, and the bottom levels
issue hundreds of tiny kernels (526 splits, 6156 Newton steps at n=1024).
#25's leaf lesson does not flip on this substrate — it gets *stronger*.
`leaf=deep` is demoted to a control in the notebook.

**Confirmed prediction: unscaled Newton wins, and by more than predicted.**
`scale=none` beats `scale=det` **2.14x/1.11x/1.26x** (leaf=host) and
**1.25x/1.51x/1.55x** (leaf=deep), at unchanged accuracy. The flop model
predicted 33% (2n³ against 2.67n³); the n=256 gain is 2.14x. The excess has a
mechanism: the scaled branch reads log|det| back to the **host every Newton
step**, so it pays a sync per iteration, and at small n that dominates the
arithmetic. **`scale="none"` is now the default.**

**A unit error of mine, worth recording.** This cell's "gemm-equivalents"
column is **mixed-device** — the host baseline's numerator is CPU `dgeev`
while the denominator is GPU gemm, and `leaf=host` puts a CPU solve inside
SDC's own numerator too. The campaign's "SDC needs ~88" was measured
CPU-over-CPU. So the cell's headline instruction ("SDC needs ~88, so this line
decides the race") was comparing two different units, and the ms/ratio columns
are the ones to read. Annotated in the notebook rather than silently dropped.

**An open item that should not be buried.** SDC's accuracy degrades with n —
3.8e-14 → 2.9e-13 → 3.4e-11 — against `cupy.linalg.eig`'s flat 5.2e-15 →
9.2e-15 → 1.3e-14. Still inside the 1e-8 bar, but the trend is the wrong way
and it is unexplained. Candidates: the oblique projector norm ‖P‖ growing with
n (#24's mechanism), or the 1e-6 backward-error gate on the split being too
loose to catch a marginal split. Not established; next tick.

**Where this leaves the nonsymmetric side.** A real but narrow win at
n ≤ 512, a loss by 1.6x at n=1024, and the incumbent's advantage growing with
size — the same shape the symmetric side showed, one notch later. Whether the
crossover moves with a fp32 sign iteration (untested, and #24 notes the ladder
loses its Newton–Schulz half on non-symmetric input) is the obvious next
question.

### 37. Leaves on the device — SDC as a preconditioner for the vendor solver

**Follow-up to #36, and the obvious move once `cupy.linalg.eig` turned out to
exist:** solve the leaves with it instead of shipping them to the host. SDC
then stops being a replacement for the vendor solver and becomes a
**preconditioner** for it — one orthogonal split on the device, then two
half-size device eigs.

**But the leaf solver is not uniformly better, and #36's own numbers say so:**

```
  leaf size   host round trip   cupy.linalg.eig   winner
        256           70.4 ms           86.9 ms   host
        512          458.6 ms          257.0 ms   device
       1024         1546.8 ms          790.3 ms   device
```

The crossover sits between 256 and 512 — and the shipped leaf of 3n/5 puts
leaves at ~n/2, i.e. **right on top of it** for the sizes being raced. So a
fixed leaf solver is wrong at one end or the other. Shipped four strategies:
`device`, `host`, `auto` (device at or above `LEAF_DEVICE_MIN = 384`, host
below), and `deep` retained only as a control.

**The arithmetic that decides whether preconditioning pays, worked out in
advance so the run can refute it.** SDC-with-device-leaves wins when the split
costs less than one full solve minus two half solves. That margin is much
thinner than a cubic suggests: `cupy.linalg.eig` measured only **3.07× between
n=512 and n=1024**, not the 8× an n³ routine would give, so halving n saves
~1.54× per solve rather than 4×. Estimating from #36's run at n=1024 — split
≈ 354 ms, two device leaves ≈ 2 × 257 = 514 ms, total ≈ 868 ms against
`cupy.linalg.eig`'s 790 ms — **preconditioning is predicted to lose narrowly
at n=1024**. At n=512 it is predicted to be a wash (≈ 259 ms against 257 ms).
Prediction recorded before the measurement, and the cell now measures the
crossover directly rather than trusting `LEAF_DEVICE_MIN`.

If that prediction holds, the interesting consequence is that SDC's n=512 win
in #36 came from the *host* leaves being cheap at n=256, not from the split
being cheap — which would make the win a property of this machine's CPU/GPU
balance rather than of the algorithm. That is worth knowing before anyone
reports it as a GPU result.

**Validation caveat, stated plainly.** On the NumPy path `device` and `auto`
degenerate to the host branch (`xp is np`), so the battery confirms they do
not crash or change the answer, but it does **not** exercise
`cupy.linalg.eig`. Only a card can validate that path.

Also added: opt-in phase profiling (`profile=True`) accumulating split and
leaf time separately, off by default so a sync per phase never perturbs the
race it is meant to explain.

### 38. Device leaves measured — the prediction held in direction, and the win is confirmed CPU-bound

**#37 recorded a prediction before the run: preconditioning loses narrowly at
n=1024 (~868 ms against 790) and is a wash at n=512 (~259 against 257).
Measured: 999.7 and 278.5.** Direction right at both sizes, magnitude off by
15% and 8%. The estimate was built from #36's phase decomposition, so it was a
model of an implementation rather than a guess — and it under-predicted the
split cost, not the leaf cost.

**SDC's standing against the real incumbent, best configuration at each size:**

```
    n   cupy.linalg.eig          SDC        ratio
  256           87.3 ms   63.0 (host)        1.39x   win
  512          259.2 ms  224.7 (auto)        1.15x   win
 1024          786.3 ms  997.8 (auto)        0.79x   loss
```

Device leaves are a real gain where they apply — n=1024 went from 1271.5 ms
(#36, host leaves) to 997.8, a **1.27× improvement** — but not enough to
overturn the size trend.

**The uncomfortable implication from #37 is CONFIRMED: the win is a property
of this machine's CPU/GPU balance, not of the algorithm.** At n=256 the leaves
are ~128, and `leaf=host` (63.0 ms) beats `leaf=device` (116.1 ms) by 1.84×
— because a 128×128 `cupy.linalg.eig` costs **54.1 ms against a host round
trip's 15.1 ms**. SDC wins at n=256 by handing work to a CPU that is simply
better at small blocks. Reporting that as a GPU result would be wrong.

**The crossover, measured directly:**

```
  leaf size    host    device    winner
        128    15.1      54.1    host
        256    70.1      94.2    host
        384   154.8     166.6    host
        512   433.3     246.2    device
        768   830.6     455.7    device
```

Host wins **through 384**; device takes over by 512. `LEAF_DEVICE_MIN` was set
to 384 in #37 and that was too low — host still won there. Corrected to 450.

**And `cupy.linalg.eig` is nowhere near cubic at these sizes:** 128 → 768 is 6×
in size but only **8.4× in time** (a cubic would be 216×). It is fixed-cost
dominated, which is exactly why it loses to a host round trip below ~450 and
wins comfortably above. That also explains #37's thin margin analysis: halving
n saves ~1.5× rather than 4×, so splitting to feed it smaller problems buys
much less than the flop count suggests.

**A free diagnostic on the accuracy problem.** #36 left SDC's accuracy
degrading with n (3.8e-14 → 2.9e-13 → 3.4e-11) unexplained. This run localizes
it: at n=1024 **all four leaf strategies report the identical 4.2e-11**, and
they differ only in how leaves are solved. The error therefore comes from the
single split, not the leaves — consistent with #24's mechanism, the oblique
projector norm ‖P‖ growing with n. That narrows the next tick to one place:
instrument ‖P‖ and the split's ‖A21‖/‖A‖ against n, and check whether the
1e-6 backward-error gate is simply too loose at scale.

### 39. The split's accuracy, instrumented — an eigenvalue on the splitting line, and a gate five orders too loose

**The instrument.** Split once, then solve BOTH diagonal blocks with dgeev.
Any difference from dgeev on the whole matrix is the split's contribution and
nothing else — no leaf error, no recursion.

```
   n   ||P||_2  rank  ||A21||/||A||  split dlam  full dlam  kappa max  A21*kmax
 128     18.92    64       6.63e-13    5.37e-13   5.37e-13    3.6e+01   2.41e-11
 256     12.42   127       5.83e-14    3.89e-14   3.89e-14    6.7e+01   3.90e-12
 512     19.88   255       5.51e-13    2.99e-13   2.99e-13    8.5e+01   4.70e-11
1024     32.52   506       3.86e-11    1.04e-10   1.04e-10    2.0e+02   7.82e-09
```

**`split dlam` equals `full dlam` exactly at every size** — #38's inference
from the four leaf strategies agreeing was right, and this makes it exact.
`||A21||` jumps **70× from n=512 to n=1024**, so the split genuinely degrades;
the forward error tracks it ~1:1 (0.8–2.7×), NOT `||A21||·kappa`, which
over-predicts by 40–75×. Conditioning is not the driver.

**First hypothesis, refuted.** The sign iteration stops on
`||X²−I||_F/√n < tol`, an RMS measure, so the absolute defect it accepts grows
like √n — the same shape as #31. Prediction: tighten tol by 1/√n. **Wrong.**
The defect FLOORS at 2.7e-13 / 1.9e-12 / 4.3e-12 (n=256/512/1024) and tighter
tolerances merely drive the iteration into `max_iter`, after which the split is
rejected outright. The stopping rule is not the cause. It also cannot be the
whole story numerically: `||A21||/defect` is 0.22 and 0.28 at n=256 and 512 but
**8.0** at n=1024 — 30× out of line.

**Second hypothesis, confirmed causally.** An eigenvalue sitting close to the
splitting line, where the sign function is ill-conditioned. At n=1024,
`min|Re λ − μ| = 1.83e-04`, the smallest of any size. Moving the shift on the
SAME matrix:

```
   sigma-mu   min|Re-sig|  rank  ||A21||/||A||  split dlam  balance
  3.500e-01      5.06e-03   292       9.71e-13    1.71e-12     0.29
  9.999e-02      4.12e-03   450       7.33e-13    1.57e-12     0.44
  0.000e+00      1.83e-04   506       3.86e-11    1.04e-10     0.49  <- centred
```

**25–250× better backward error, 60–250× better forward error, balance
intact.** Same matrix, same n, same code — only the shift.

**The fix needs no new machinery, and that is the embarrassing part.** The
split ALREADY retries up to 12 shifts and ALREADY rejects on
`||A21||/||A|| > gate`. The gate was **1e-6**, with measured headroom of
25,892× at n=1024 and **17 million×** at n=256 against what the split actually
achieves. It never fired. Sweeping it:

```
   n    gate   retries  sign steps  balance   split dlam
1024   1e-06         0          17     0.49     1.04e-10
1024   1e-10         0          17     0.49     1.04e-10
1024   1e-11         2          43     0.30     1.05e-12   <- 99x better
 512   1e-11         0          15     0.50     2.99e-13   <- unchanged
 256   1e-11         0          15     0.50     3.89e-14   <- unchanged
 128   1e-11         0          10     0.50     5.37e-13   <- unchanged
```

**Shipped: `gate=1e-11`, exposed as a parameter in both `ssj.sdc` and the
notebook.** The cost is honest and stated rather than buried: **2.5× the sign
work at n=1024 only** (43 steps against 17), and since sign is ~2/3 of the
runtime that is roughly 2× overall at that size. n ≤ 512 rejects nothing and
pays nothing. Given SDC already loses to `cupy.linalg.eig` at n=1024 (0.79×),
this trades a losing-but-fast configuration for a losing-and-slower one with
100× better accuracy — defensible, because a fast answer that quietly sheds
three digits as n grows is not the product.

**Fifteenth measurement lesson.** A guard whose threshold is five orders
looser than the quantity it guards is not a guard, it is a comment. The 1e-6
gate had been in place since #24 and was described in three write-ups as the
split's safety net; it had never once fired. **Any tolerance should be
measured against what the code actually achieves, not against what would
obviously be catastrophic** — otherwise it only catches the failures that were
never going to be subtle.

**Follow-up, named and not done:** `csrc/sdc_eig.c` carries the same 1e-6 gate.
Changing it would invalidate #27/#28/#31's timing numbers, so it is flagged
rather than changed blind — the C port needs its own accuracy instrument first.

### 40. Correction: cuSOLVER *does* have a general eigensolver, and it strengthens #36

**Source, supplied by the user and read directly:**
`cupy/linalg/_eigenvalue.py` — `cupy.linalg.eig` delegates to `_geev`, which
calls **`cusolver.xgeev`** on the device. No host transfer, no NumPy fallback.

**So my claim was stale, not merely unverified.** I asserted across #34, #35
and #36 that cuSOLVER provides `syevd`/`syevj`/`sygvd` and the SVDs but no
`geev`. That was true of older CUDA; `cusolverDnXgeev` exists now and CuPy 14
exposes it. Corrected in place at the source in #34 and in the notebook's
framing.

**This makes #36's headline stronger, not weaker.** SDC's **1.39× at n=256 and
1.13× at n=512** are wins over a genuine vendor DEVICE kernel, not over a
wrapped CPU solve. That was the reading I flagged as needing verification
before anyone relied on it, and it is the one that survived.

**It also resolves an anomaly rather than leaving it dangling.** `xgeev`'s very
un-cubic scaling — 128 → 768 is 6× in size but only 8.4× in time, with a 54 ms
floor on a 128×128 problem — is now explained as a young device kernel with
large fixed cost, not as transfer overhead. That is consistent with it LOSING
to a host round trip below m ≈ 450 and winning comfortably above, which is
exactly the crossover #38 measured and `LEAF_DEVICE_MIN = 450` encodes.

**What does NOT change.** #38's finding that the n=256 win is CPU-bound stands
independently: `leaf=host` (63.0 ms) beats `leaf=device` (116.1 ms) there
because a 128×128 `xgeev` costs 54.1 ms against a host round trip's 15.1 ms.
A real device kernel that is slow at small sizes is still slow at small sizes.

**Sixteenth measurement lesson, and it is about knowledge rather than
instruments.** I stated this three times, hedged it once, and was only saved
by having written the check into the cell instead of the prose. **A claim about
what a fast-moving library does not provide has a shelf life**, and mine had
expired. The habit that worked was making the notebook test it at runtime;
the habit that failed was repeating it in write-ups as though it were settled.

### 41. Full SDC optimization — the biggest win was a packaging bug, and three of my own numbers were wrong

Ran a 14-agent workflow: five levers analysed in parallel, the promising ones
implemented and accuracy-validated, each adversarially verified, then **one
serial agent alone on the box** for all timing (parallel agents benchmarking
would have contaminated everything). I then re-verified the headline myself.

**THE HEADLINE IS NOT AN ALGORITHM CHANGE.** `ssj.sdc` called scipy's
`lu_factor` / `lu_solve` / pivoted `qr` inside a numpy-gemm loop. **numpy and
scipy ship SEPARATE OpenBLAS shared objects** — I confirmed two distinct ones
mapped into the process — each with its own 4-thread pool. On a 4-core box they
fight. Controlled same-arithmetic test: **3.48× at n=512, 2.05× at n=1024.**
scipy's `lu_factor` measured 3.6 ms in isolation and **70 ms inside the solver
— 19×, same routine, same size.**

Fixed by routing both through numpy (`slogdet` + `inv`) and replacing scipy's
pivoted QR with the randomized range-finder. My own interleaved verification,
old vs new in one process, accuracy asserted first:

```
case              n    old ms    new ms  speedup   numpy ms  new/numpy  contam
ginibre         256     319.1      52.4    6.08x      28.5      0.54x    0.5%
ginibre         500     757.9     194.9    3.89x     102.0      0.52x    2.4%
ginibre        1000    1910.6     949.0    2.01x     462.0      0.49x    2.4%
near-sym        256      83.8      71.4    1.17x      20.1      0.28x    6.0%
near-sym        500     234.3     133.7    1.75x      70.4      0.53x    1.4%
near-sym       1000    1768.6     740.0    2.39x     313.7      0.42x    3.9%
```

**2.0×–6.1×, accuracy unchanged** (3.6e-14 vs 4.4e-14 at n=256; slightly better
throughout). And it does **not** change the verdict: SDC still loses to
`numpy.linalg.eigvals` by ~2× at every size.

**Sharing one LU was never a flop argument.** `lu_factor` + `lu_solve` against a
full identity is 2n³/3 + 2n³ = 2.67n³; `slogdet` + `inv` is 2n³/3 + 2n³ =
2.67n³. Identical. The scipy route bought nothing and cost a BLAS boundary
crossing every iteration.

**MY COST TABLE WAS STALE, and it mis-sized two levers.** Re-measured against a
gemm on this box:

```
                       carried   measured
  inverse                 5.35       3.90     27% cheaper than assumed
  QR (full)               7.74       8.45
  pivoted QR (SHIPPED)       —      11.04     6.0% of gemm rate — WORSE than dgeev
  dgeev                   93.9       82.65
```

The shipped pivoted QR was **the worst-performing kernel in the entire method**.
And the inverse being 3.90 rather than 5.35 moves the break-even for swapping
inverses for gemms from ~13% to ~4–6%, i.e. into the noise — which is exactly
why Halley measured as noise. **A cost table quoted in a module docstring for
twenty attempts is a claim, and it had expired.**

**THE PROTOCOL SIZES WERE POWERS OF TWO AND THAT FLATTERED SDC.** `dgeev` takes
an **88% cache-aliasing penalty at exactly n=512** and 19% at n=1024:

```
  n=496 1412 | n=504 2037 | n=512 2409 | n=520 1887 | n=528 1812   (ms/n^3)
  n=1000  796 | n=1024 1057 | n=1040  850
```

Off the trap, the best SDC variant loses **1.35× at n=500, 1.54× at n=1000,
1.51× on near-symmetric n=500**. At n=512 it appears to *win* 1.31× — entirely
dgeev's penalty. **This campaign's ledger said SDC loses 1.27× at n=1024;
measured, 1.38× at 1024 and 1.54× at 1000. The gap is wider than I believed.**
Every n=512 result in #36–#40 needs re-reading in this light; whether cuSOLVER's
`xgeev` has the same power-of-two penalty is NOT established and is not claimed.

**LEVER VERDICTS.**

*Inverse-free SDC (Bai–Demmel–Gu)* — **refuted analytically, unconditionally.**
One IRS step is 13.33n³ against Newton's 2n³; 15 steps is 200n³, which at
*perfect gemm efficiency* already exceeds dgeev's entire 93.9 gemm-equivalents.
No tuning can rescue it. It trades the second-worst-efficiency primitive for
6.7× more of the worst. But the agent also *confirmed* the classical stability
claim rather than assuming it: on cond(V)=1e6 the shipped sign iteration
**stalls and never converges in 80 iterations**, while IRS converges in 29–30
steps to ‖A21‖/‖A‖ = 1.3e-15. Worth knowing as a fallback, not as a default.

*Halley (Padé[1,1])* — **partially refuted.** Claimed 1.11× at n=1024;
measured 0.920×/1.010× there, 1.005× at 512, 0.995× at 500. **Neutral on
Ginibre at every size ≥ 500.** Real where the step count drops most:
near-symmetric **1.13× at n=512 and 1.11× at n=500**, small-n Ginibre 1.13× at
256. Traced directly to the stale table.

*Halley with `linsolve="solve"`* — **refuted as shipped, and the crossover
INVERTS in situ.** In isolation it is correct: 4.47 gemm-equivalents against
inv's 5.90, comfortably under the threshold, "ship solve". End to end it is a
**1.4×–2.4× LOSS** with identical iteration counts — because the solve path is
the one calling scipy, so it pays the BLAS penalty. A per-kernel measurement
that is right in isolation and wrong in place is the sharpest possible
illustration of why this campaign measures end to end.

*Thin range-finder* — **noise.** 0.97×–1.05×. The 4.8–8.7% flop saving is real
on paper and does not convert: it removes full-rate gemms and adds a thin
`dgeqrf` at 19.7% of gemm rate.

*Implicit `dormqr`* — **refuted outright.** 0.75×–0.97%, two measured causes:
`dormqr` runs at 19.6–21.8% of gemm rate, below its own break-even, *and* it is
a scipy call paying the boundary penalty.

*Shift screen + small nudge* — **confirmed neutral, which is what it claimed.**
Bit-identical iteration counts, never fires on Ginibre or near-symmetric, costs
nothing measurable, buys tail insurance.

**Seventeenth measurement lesson, and it is the largest of the campaign.**
Every algorithmic lever here was sized in flops and gemm-equivalents, and the
dominant cost was **neither** — it was two thread pools from two packaging
choices contending for four cores. The flop model was internally consistent,
reproduced the 1.27× loss to three digits, and pointed at the wrong thing
entirely, because it modelled arithmetic and the bottleneck was *linkage*.
**Profile before modelling.** I built the cost model in #24 and spent
seventeen attempts refining levers against it without once checking which
shared object each call landed in.

184 tests pass.

---

### Addendum to #41 — do these levers transfer to C or GPU?

#41 refuted five algorithmic levers on this CPU and found the real win in
linkage. The obvious follow-up is whether the refutations are *substrate*
verdicts or *arithmetic* verdicts. They are not the same, and the answer
differs by target.

**C: no — and the reason is that the C port never had the bug.**

Checked rather than assumed:

```
$ ldd csrc/sdc_bench | grep -i blas
  libscipy_openblas64_-32a4b2a6.so  =>  .../numpy.libs/...     (one, only)
```

Exactly one OpenBLAS, numpy's, by construction since #23 — `csrc` links the
`scipy_*_64_` symbols out of numpy's shared object and never touches scipy's
copy. **The C port never had the packaging bug**, which is why it already sat
at 0.60×–0.73× dgeev while Python sat at 0.34×–0.50×. #41's headline fix has
nothing to hand it.

Of the five levers only one is structurally applicable to C at all (the others
were scipy-boundary or Python-overhead effects). `csrc` uses `dgeqp3` for the
split basis where the fixed Python now uses the randomized range-finder:

| basis | gemm-equivalents |
|---|---|
| `dgeqp3` (what `csrc` does) | 11.04 |
| range-finder = 1 gemm + `dgeqrf` | 9.45 |
| **saving** | **1.6 of ~127 → 1.3%** |

Negligible, and it trades a deterministic pivot for a randomized one. Not worth
porting.

Consistency check, which is the useful part: fixed Python is 0.49×–0.54× numpy,
C is 0.60×–0.73× dgeev. **C retains ~1.3× over fixed Python — exactly the
"1.3× is pure implementation" figure #23 measured independently on the
symmetric side.** Two unrelated measurements landing on the same constant is
the strongest evidence yet that the C port's advantage is call overhead and
allocation, not anything algorithmic, and therefore that it is *bounded*.

**GPU: yes — specifically the inverse→gemm trades.**

Halley and the higher-order sign iterations died on CPU by arithmetic that is
entirely substrate-dependent. Halley replaces one inverse per step with extra
gemms; it wins exactly when `inv/gemm` exceeds ~3.5, and **this box measures
3.90** — a 4–6% margin, inside noise, which is why it read as "refuted" rather
than "close". That ratio is a property of the hardware and the library, not of
the algorithm. On a GPU, gemm runs at or near peak while `getrf`/`getri` are
panel-bound and latency-exposed, so `inv/gemm` should be *substantially* larger
— and every gemm-only higher-order member that lost on CPU becomes attractive
again at the same iteration count.

**The deciding number is cell 1 of `sdc_gpu_colab.ipynb`**, which measures
gemm / inverse / slogdet / QR in gemm-equivalents on the device. It has been
written twice and **has not been run**. Until it is, "Halley on GPU" is a
prediction with a stated threshold (3.5) and no measurement — exactly the shape
of claim this log exists to stop me from asserting.

**One flag on the existing GPU results, raised by #41's cache finding.**

#41 measured `dgeev` taking an **88% cache-aliasing penalty at exactly n=512**,
which is why power-of-two comparisons are untrustworthy on this box. #36/#38's
headline results — SDC beating `cupy.linalg.eig` by 1.39× and 1.13×–1.15× — are
at **n=256 and n=512, both powers of two**. Whether cuSOLVER's `xgeev` carries
an analogous stride penalty is unknown. If it does, those wins shrink or vanish;
the honest re-test is n=250/500 alongside n=256/512, and it has not been done.

---

## #42 — the bracketed T4 run: the power-of-two worry is closed, and Halley transfers

The user ran the revised notebook on a T4. Three things settle, and two new size
traps appear that nobody was looking for.

**1. `xgeev` HAS NO POWER-OF-TWO PENALTY. The worry is closed.**

```
     n   xgeev ms   ns/n^3
   250       88.7      5.7
   256       91.1      5.4     <- no spike
   264       96.3      5.2
   500      235.5      1.9
   512      259.5      1.9     <- no spike
   520      255.3      1.8
  1000      762.0      0.8
  1024      792.9      0.7
```

Monotone through both brackets. So the flag raised in #41's addendum — that
#36/#38's headline wins sat at n=256 and n=512, both powers of two, and might
be artefacts of the *incumbent's* cache behaviour the way the CPU's were — is
**resolved in SDC's favour. Those wins were real.** This is the first time in
the campaign that a "your protocol flattered you" worry checked out clean, and
it is worth noting that it cost eight lines of measurement to close a doubt
that would otherwise have hung over every GPU number in the log.

**2. HALLEY TRANSFERRED, AND THE THRESHOLD MODEL PREDICTED IT.**

Ginibre, `vs incumbent`:

```
     n      Newton    Halley
   250       1.05x     1.11x
   256       1.10x     1.25x
   500       0.70x     1.12x     <- Newton LOSES here, Halley wins
   512       1.08x     1.11x
  1000       0.80x     0.74x
  1024       0.43x     0.67x
```

The model said Halley wins when `inv/gemm > 3ρ/(1−ρ)`, ρ = 0.62 on Ginibre, so
threshold 4.9; CPU measures 3.90 and Halley was neutral there. Back-solving the
T4 numbers from the paired step counts at n=512 (Newton 13 far-field steps at
237.5 ms, Halley 8 at 231.2 ms, gemm 1.41 ms):

```
  L + 13 I = 237.5        L + 8 I + 24 g = 231.2
  -> 5 I = 40.1  ->  I = 8.02 ms  ->  inv/gemm = 5.7   (threshold 4.9)
```

and at n=256 the same algebra gives **12.1**. Both above threshold, and Halley
wins at both. **A prediction with a number attached, made before the run, and
confirmed by a second independent route through the same data.** That is the
first time in this log a performance claim has been stated as a threshold in
advance and then landed.

**3. TWO NEW SIZE TRAPS, both the opposite of what #41 found.**

*The host baseline carries the CPU penalty.* Host round trip at n=500 is 305.0
ms and at n=512 is 492.7 (1.62×); near-symmetric 207.5 → 360.1 (1.74×). #41's
dgeev cache penalty is alive on this box too — it simply does not touch the
device incumbent. It **does** contaminate the leaf-crossover table, where the
n=512 row shows "device wins 2×" (host 486.1 vs device 247.9) while the honest
n=500 row is a tie (271.9 vs 277.9). **The crossover is ~500, and the n=512
row overstates the device by the CPU's own artefact.** `LEAF_DEVICE_MIN = 450`
survives, but for a different reason than the one recorded in #38.

*cuBLAS gemm is WORSE at n=1000 than at n=1024*, by 1.6–2.5× per unit work
(28.25 and 26.18 ms at n=1000 against 16.64 and 10.66 at n=1024, on a larger
matrix). The CPU penalises the power of two; the GPU rewards it. **Any
protocol that brackets powers of two to be safe on one substrate is
mis-bracketed on the other**, and the only defensible rule is to measure the
kernel's size sensitivity on the machine in front of you — which is what cell 1
now does and what nobody had done for cuBLAS.

**4. An unplanned interaction: `ns_order=5` rescued a rejected split.** At
n=500 near-symmetric, Halley with the order-3 endgame took 20 far-field and 11
NS steps across **2 splits** (440 ms) — the first split failed the 1e-11 gate
and retried. With the order-5 endgame: 9/2, **1 split**, 218 ms. **2.0× from
changing only the endgame polynomial.** The higher-order endgame reaches a
cleaner sign matrix, which passes the gate first time. Not predicted, not
sought, and it means the endgame order is not the 5%-scale knob the work-per-
digit arithmetic said it was — it can change *how many splits happen*.

**Standing after this run.** SDC beats `cupy.linalg.eig` at **n = 250, 256, 500
and 512** — off the powers of two as well as on — by 1.04×–1.25×, and loses at
n ≥ 1000 by 0.66×–0.80×. `far=halley, ns_order=5` is the configuration to use
below 512. `leaf=deep` remains 7–9× slower and is still a control.

---

## #43 — does SDC have value that is not speed? And a defect found while asking

The user asked what SDC is worth if it does not beat cuSOLVER. Answering it
honestly required non-normal test matrices, and the first one broke the solver.

**THE DEFECT: `tol` IS ABSOLUTE, BUT THE REACHABLE ACCURACY IS NOT.**

`matrix_sign` tested `dev < tol` with `tol = 1e-12` and raised `LinAlgError`
after `max_iter`. But the accuracy the sign iteration can *reach* is set by the
conditioning of A's eigenvector basis. Measured on planted spectra:

```
  cond(V)     dev floor    floor/eps    count at floor
      1e0       6.0e-13        2.7e3      correct
      1e1       8.0e-15        3.6e1      correct
      1e2       1.2e-12        5.4e3      correct
      1e3       2.5e-09        1.2e7      correct
      1e4       4.0e-06        1.8e10     correct
```

So for cond(V) ≳ 100 the floor sits **above** `tol` and the test can never pass.
Traced on an n=100 case: the iteration converges beautifully — dev
9.9e-01 → 1.9e0 → 1.0e-01 → 7.8e-04 → 2.6e-07 → **1.3e-12 at iteration 6** —
and then sits at 1.3e-12 for **fifty-four more iterations** before raising. And
`sdc_eigvals` catches that, tries **twelve more shifts that all hit the same
floor**, and falls back to `eigvals`.

End to end, on planted spectra:

```
     n   cond(V)   sdc ms   dgeev ms   ratio   dlam
   200      1e+3    123.0       12.4   0.10x   0.0e+00   <- bit-identical
   400      1e+3    607.9       52.9   0.09x   0.0e+00   <- to numpy's answer
```

**`dlam` of exactly 0.0 is the signature of a total fallback.** SDC was doing
720 wasted sign iterations to return LAPACK's answer at **10× LAPACK's cost**,
on ordinary moderately non-normal input, and nothing in the campaign had
noticed because every test matrix was Ginibre, symmetric, or planted with an
orthogonal eigenbasis.

**THE FIX.** Accept stagnation as convergence: once the Newton–Schulz endgame
stops reducing `dev` by even a factor of 2, the floor is reached and further
steps only burn gemms. Guarded by `stagnation_tol=1e-6` so that stagnating
*far* from convergence — the failure #30 added the raise for — still raises, and
now raises **immediately** with a diagnostic instead of spinning to `max_iter`.
This is safe because the split's own backward-error gate (1e-11 since #39) is
the real quality control and rejects a bad S regardless. 184 tests pass.

**Eighteenth measurement lesson.** An absolute tolerance on an iterate is a
claim about attainable accuracy, and attainable accuracy is a property of the
*problem*, not of the algorithm. The number 1e-12 had been in this file since
#24 and was never wrong on any matrix the campaign tested — because the
campaign only tested matrices where it happened to be reachable. **A constant
that is only ever exercised inside its valid range looks like a constant, not
like an assumption.**

**NOW THE ACTUAL QUESTION.** With the solver working on non-normal input:

*1. Counting, without forming a single eigenvalue.* `r = round(trace((I+S)/2))`
is the number of eigenvalues right of the line. One sign iteration, no
eigendecomposition:

```
                       true k   sdc k   sign ms   dgeev ms   speedup
   planted cond=1e2       180     180     100.1      180.5     1.80x
   ginibre                304     304     230.4      305.3     1.32x
```

And from the floor table above: **the count is correct at every conditioning
tested, including cond(V)=1e4 where the sign matrix itself is only good to
4e-06.** The rank is an integer — it needs the trace within 0.5, not within
1e-12 — so it survives four orders of accuracy loss that would destroy the
eigenvalues. This is the most robust thing SDC computes, and `dgeev` has no way
to answer the question without computing the whole spectrum first.

*2. Partial spectra.* Eigenvalues in a half-plane = one split, one block solved:
**1.29× dgeev on planted, 1.00× on Ginibre.** Modest, and the reason is
structural: one split costs about what it saves, so the win is roughly the leaf
asymmetry. Real but small.

*3. Invariant subspaces — and here the answer is a factor of 10^10.* The
comparison is against building the same subspace from `dgeev`'s eigenvectors.
On well-separated spectra the eigenvector route is *better* (3e-16 against
SDC's 1e-12). But on a **clustered** spectrum — both halves collapsed into
1e-9-wide clusters, where individual eigenvectors are ill-conditioned but the
invariant subspace is not:

```
   spectrum    cond(V)   resid sdc   resid eig
   separated      1e+01    1.14e-12    1.37e-15     eig
   separated      1e+03    2.13e-13    3.14e-16     eig
   CLUSTERED      1e+01    3.59e-14    1.26e-15     eig
   CLUSTERED      1e+03    3.66e-14    1.20e-02     <- SDC, by 9 orders
```

`resid = ‖AQ − Q(QᵀAQ)‖₂/‖A‖₂`. The eigenvector route **fails outright** —
1.2e-02 is no invariant subspace at all — while SDC is unmoved at 3.7e-14,
because its Q comes from an orthogonal similarity and never touches the
ill-conditioned eigenbasis. **This is SDC's real claim, and it is not a speed
claim.** It is also the only result in this log where the margin is measured in
orders of magnitude rather than percent.

**What this does NOT establish.** SDC's advantage on separated spectra is
nothing (it loses 3 orders on residual there). The partial-spectrum win is
1.0–1.3×, inside the range where implementation noise lives. And every number
here is single-threaded CPU Python; the C port and the GPU port were not
re-measured for these three capabilities.


---

## #44 — "Crack this: make a better eigensolver"

The request was open-ended, so the first job was to find the one lever the
campaign had not pulled, and to measure whether it exists before building on
it. Three candidates, in the order they were tried.

### 1. Deflating the sign iteration — refuted, with the mechanism

The shipped sign iteration pays a full inverse per step until *every*
eigenvalue of X reaches ±1, and the count is set by the few eigenvalues nearest
the splitting line. Simulated exactly on the eigenvalues (X_k = f_k(A), so the
scalar map reproduces the matrix spectrum):

```
  ginibre n=400 (scaled Newton, shipped)
    k   #unconverged   median |x²−1|   worst
    8        400          2.7e-05      1.4e+00
    9        400          4.5e-07      4.0e-01
   10        400          1.3e-06      6.3e-02     <- median went UP
   11        400          1.2e-08      9.3e-04
   12          2          5.8e-15      2.2e-07
   13          0          1.0e-39      1.2e-14
```

Two findings. **The determinantal scaling couples the bulk to the stragglers**:
μ = |det X|^(−1/n) is dragged by the escaping eigenvalues and re-kicks the
converged ones off ±1, which is why the median stalls at 1e-5..1e-8 for four
steps instead of squaring. And stopping the scaling alone does nothing (13/15/
12/13 steps either way): it only *enables* deflation, by letting the bulk reach
1e-12 while the stragglers are still far. Scalar simulation of "scale 3 steps,
then plain Newton, deflate the ≤ n/20 stragglers" promised **1.34×/1.56×
(Ginibre 400/1000), 1.84×/1.72× (near-sym)** on the sign function.

The matrix version killed it. The slow subspace is range(X²−I), found by a
randomized probe, and its singular values at the promised deflation point are a
*continuum*, not a gap:

```
  ginibre n=400, k=9:  s = 2.9e+01, 5.0e-06, 4.4e-08, 1.1e-12, 4.3e-13 ...
                                                       ^ roundoff floor of X²−I
```

A deflated direction's subspace is known only to (floor × cond²)/(its weight),
so anything below ~1e3 in weight cannot be split off to the 1e-11 gate — and
those are exactly the directions that would converge in two more steps anyway.
The one legal deflation point is k=10 with r=4: **three steps saved of
thirteen**, ~20% of the sign function, not 1.3–1.8×. A prototype confirmed it
(accurate everywhere, retries exhausted on every case where the thresholds
tried to deflate the continuum). The same floor argument bounds any deflation
scheme for this iteration.

### 2. The impossibility bound for sign-function SDC

Combining #42's T4 numbers with the deflation ceiling: at n=1024 the 8 Halley
steps alone cost ~600 ms, which is over 75% of `xgeev`'s 796 ms, before the
QR, the gemms and two half-size leaves. On CPU the sign iteration is ~47 of a
split's ~57 gemm-equivalents and `dgeev` is ~83; with the leaves at ~21 the
model sits at parity and the implementation at 0.5–0.7×. **No sign-iteration
SDC beats `xgeev` above n≈512 on a T4, or `dgeev` on this CPU.** This closes
the question #25–#43 circled.

### 3. The lever that works: fp32 LAPACK + fp64 orthogonal Schur refinement

The symmetric champion is "cheap coarse solve + refinement ladder". #24 found
the ladder loses its Newton–Schulz half on non-symmetric input because it
re-orthonormalizes eigenvectors, which are not orthogonal. **The Schur form is
orthogonal by definition.** So refine that:

```
  T = Qᵀ A Q,  L = part of T below its diagonal blocks
  block-strictly-lower K with (T_up K − K T_up)_lower = −L
  Q ← polar( Q (I + K − Kᵀ) )
```

Three prerequisites, each measured rather than assumed:

*Is fp32 LAPACK actually faster here?* #20 found `ssyevd` = `dsyevd` (ambush
#6), and `refine_eig`'s docstring recorded `sgeev` 0.905 s vs `dgeev` 0.848 s.
Re-measured after the #41 packaging fix:

```
     n   zgees   cgees  ratio   dgees   sgees  ratio   dgeev  sgeev  ratio
   300    92.6    55.5   1.67    38.0    19.1   2.00    44.8   28.8   1.56
   600   465.8   273.8   1.70   208.5   125.4   1.66   231.5  131.0   1.77
  1000  1116.6   665.4   1.68   478.7   259.9   1.84   528.3  316.4   1.67
```

**Yes.** The docstring's number was the packaging bug — scipy's `sgeev` in the
second OpenBLAS pool. The non-symmetric ambush does not repeat. Corrected in
place.

*Does the refinement converge on non-normal input?* Two ways to solve for K:

```
  ginibre n=300, ||L||_F/||A||_F per sweep, from a perturbed exact Schur form
     eps    mode | sweep 0  ->  1  ->  2  ->  3
   1e-04   diag  | 1.6e-03 -> 1.6e-03 -> 2.1e-03 -> 2.3e-03   DIVERGES
   1e-04   sylv  | 1.6e-03 -> 1.8e-06 -> 3.0e-10 -> 2.6e-15   quadratic
   1e-06   sylv  | 1.6e-05 -> 1.8e-10 -> 2.8e-15
```

`diag` is K_ij = −L_ij/(t_i − t_j) — the IPT/SSJ "coupling over gap" step. It
drops the (U K − K U) terms, U = strict-upper(T), which are O(‖U‖‖K‖); for
Ginibre ‖U‖_F ≈ ‖A‖_F/√2 against gaps ~1/n, and it **diverges**. `sylv` is the
exact triangular Sylvester solve and is **quadratic**: two sweeps from fp32
accuracy reach fp64. This is the non-symmetric counterpart of #43's finding —
the perturbative step is the ρ→0 limit, and non-normality is what puts ρ ≫ 1.

*Does `refine_eig` (the existing eigenvector refiner) already do it?* No:
0.42×/0.55×/0.66× of `dgeev` at n=300/600/1000. Everything in it is complex128
(4× real) plus a solve, ~76 gemm-equivalents against a budget of ~33.

**Built and validated** (`ssj.schur_refine`, real arithmetic, 2×2 blocks kept
atomic, recursive level-3 Sylvester with `dtrsyl` leaves, verified against a
dense solve to 3e-18). Three bugs on the way, all now documented at the point
of use: `dtrsyl` detects 2×2 blocks by a nonzero subdiagonal so the operator
must be built from T_up, not T (‖K‖ = 1.3e3 for ‖L‖ = 5e-3 otherwise); the
fp32 Q is orthogonal only to 1.1e-5 and must be polished before the residual
means anything (a reported 8.5e-16 was really 1.1e-6); and the polar must be
applied every sweep, because a deferred one is a symmetric correction, not a
rotation.

```
  sweeps=2, from fp32 sgees
     matrix    n       h0       h1    final  ||QᵀQ−I||      dlam
    ginibre  300  1.4e-06  1.8e-11  9.1e-16    1.4e-15   4.7e-15
    ginibre  600  2.1e-06  1.1e-10  9.8e-16    1.5e-15   6.1e-15
   near-sym  300  1.6e-06  5.2e-10  4.4e-14    2.4e-15   2.0e-13
   near-sym  600  2.2e-06  4.4e-07  1.4e-07    1.9e-06   4.3e-05   not to spec
    planted  600  4.7e-07  1.6e-02  3.4e+00    5.5e+07   1.6e+06   diverged
```

**Works to spec on Ginibre and moderately non-normal input; not yet on
cond(V) = 100.** Schur vectors are 1/sep-sensitive, and there the fp32 vectors
sit 0.1 away from the fp64 ones despite a 1e-7 residual (‖K‖/‖L‖ = 2.8e5). The
linearization breaks. A trust region on K — SSJ's saturation, needed here for
SSJ's reason — is the obvious fix and is untested.

**The race, Ginibre, and where it stands:**

```
     n   dgeev   dgees  dgeev+V   sgees   fp32+2sw   vs dgeev  vs dgees  vs dgeev+V
   300    29.9    36.7     40.6    19.7      85.2      0.35x     0.43x     0.48x
   600   189.7   214.1    237.4   131.0     337.9      0.56x     0.63x     0.70x
  1000   395.3   468.0    491.5   256.9     661.0      0.60x     0.71x     0.74x
```

It **loses**, and the reason is one kernel: the Python Sylvester costs 13–17
gemm-equivalents at n=1000 and leaf size does not move it (48 → 400 tested).
The flops are n³/3 ≈ 7 ms; the rest is hundreds of small gemm calls and
copies. In C at gemm rate the model reads: sgees 257 + 2×(Sylvester ~10 + 5
gemms) + polish ≈ 353 ms → **1.12× dgeev (eigenvalues), 1.33× dgees, 1.39×
dgeev with vectors.** That would be the campaign's first non-symmetric win on
CPU. It is a model, not a measurement, and the two things that separate it
from one are a ~100-line C Sylvester and a trust region.

**Nineteenth measurement lesson.** Every negative result in this attempt came
from a scalar or per-kernel model that was internally consistent and wrong in
place: the eigenvalue simulation was exact and missed the roundoff floor; the
per-kernel Sylvester flop count was right and missed the call overhead; the
docstring's sgeev number was a real measurement of the wrong configuration.
**The unit of truth is the end-to-end race on the real matrix class, and
nothing smaller has predicted one correctly yet.**

191 tests pass.


### #44 addendum — the Sylvester in C, and the first measured non-symmetric CPU win

The Python race above lost 0.35–0.60× because the Sylvester solve was
call-bound. Three attempts to fix it, in order:

*OpenBLAS's `dtrsyl3`* (LAPACK 3.10's level-3 blocked Sylvester, reached via
ctypes on the `scipy_dtrsyl3_64_` symbol): correct once the workspace query
and a Fortran-order output buffer were right — `np.asfortranarray(C).copy()`
returns a C-ordered array, which silently solved the transposed system with
`info=0` — but **slower than the Python recursion: 26 gemm-equivalents at
n=1000.** Not the answer.

*The recursion in C with `dtrsyl` leaves* (`csrc/sylv_lower.c`, same
`scipy_*_64_` linkage as the rest of `csrc`): agreement with Python to 6e-16,
but **11.7 gemm-eq at n=1000 and flat from leaf 4 to 192.** Leaf size not
mattering is the signature: `dtrsyl` calls `dlaln2` per element pair and runs
at ~0.16 GFLOP/s, so the leaf work n²·leaf costs ~50 ms whether it is 4e6
flops in 15,000 calls or 5e7 flops in 100.

*A hand-written leaf* — block back-substitution with tight loops and ≤4×4
direct solves, which is what `dtrsyl` does without its machinery: cost now
falls with leaf size (2.8 gemm-eq at n=600 with leaf=8), agreement 1e-15.

**The race, min of 3 interleaved, fp64 accuracy asserted on every row:**

```
    class     n   dgeev   dgees  dgeev+V   sgees    ours   resid    dlam  vs dgeev  vs dgees  vs dgeev+V
  ginibre   250      44      61       92      35      75   8e-16   3e-15     0.58x     0.81x       1.22x
  ginibre   500     184     300      331     202     248   9e-16   7e-15     0.74x     1.21x       1.34x
  ginibre  1000     818    1063     1161     616    1050   1e-15   8e-15     0.78x     1.01x       1.11x
  ginibre  1500    1625    2252     2603    1231    2545   1e-15   8e-15     0.64x     0.88x       1.02x
 near-sym   250      31      44      102      32      56   1e-15   1e-14     0.55x     0.78x       1.82x
 near-sym   500     132     247      263     189     228   6e-14   6e-12     0.58x     1.08x       1.16x
 near-sym  1000     648     874      968     599     978   8e-11   2e-08     0.66x     0.89x       0.99x   not to spec
 near-sym  1500    1432    1922     2690    1448    2631   8e-12   2e-10     0.54x     0.73x       1.02x   not to spec
```

**What is established.** For the problem `dgeev`-with-vectors and `dgees`
solve — a full eigendecomposition or a Schur form — fp32 `sgees` plus two fp64
orthogonal sweeps is **faster at every Ginibre size from 250 to 1500 (1.02×–
1.34× vs `dgeev`+V) and at 500–1000 vs `dgees`**, with residual 1e-15 and
eigenvalues within 8e-15. That is the first non-symmetric CPU win in this
repository. For eigenvalues only, `dgeev` skips the Schur vectors and wins
0.55×–0.78×: a Schur-form method is structurally the wrong tool there.

**What is not.** Two sweeps are not enough for near-symmetric input above
n≈500 (residual 8e-11, eigenvalues 2e-8) — the sweep count, or a trust region
on K, has to adapt to non-normality, and #44's cond(V)=100 divergence is the
same problem further along. The box ran at load 0.9 during the final race, so
absolute times are ~1.5–2× what earlier quiet runs gave; the interleaved ratios
are the honest numbers and the win is narrow enough that a quiet re-run would
be worth having.

**Twentieth measurement lesson.** Three "faster kernels" in a row measured
worse than the slow reference — `dtrsyl3`, then the C port with LAPACK
leaves — because each was faster *per call* and the cost was *per flop* at a
rate no one had measured. The winning change was writing the innermost 40
lines by hand. The unit that mattered was GFLOP/s of the leaf, and it was
0.16.

192 tests pass.


---

## #45 — "Look for breakthrough optimizations"

Four candidates, each carried to a measurement. None is a breakthrough on
this hardware, and each failure now has a number attached that says why.

**1. Make the Schur sweep globally convergent — refuted.** If the trust-region
sweep converged from far away, the fp32 `sgees` coarse solve would be
unnecessary and the solver would be gemms plus one Sylvester per sweep. From
four starting points, three saturation rules, 60 sweeps, Ginibre n=120/240:

```
             start   resid0 |   none   cap 0.3   cap 1.0   tanh 0.3   tanh 1.0
          identity     0.70 |    nan   7.0e-01   6.9e-01        nan        inf
          random Q     0.70 |    inf   7.0e-01   6.9e-01        nan        nan
   fp32 hessenberg     0.51 |    inf   5.0e-01   4.7e-01        nan        nan
        5 RQ steps     0.51 |    inf   5.0e-01   4.9e-01        nan        inf
```

Unsaturated it diverges; saturated it does not move. The linearized direction
is meaningless far from a Schur form because the *pairing and ordering* of
eigenvalues along the diagonal is what the Sylvester operator is built from,
and from identity those are undefined. **The sweep is a refiner with a ~1e-1
basin, not a solver.** A coarse solve that fixes the block structure is
structural, not optional.

**2. One sweep plus an O(n²) correction — shipped.** The second sweep exists
to move the diagonal blocks by a first-order term the Sylvester already
computes. With `U = T − L` (the block-upper part) and `K` the second Sylvester
solution, the corrected blocks `T_II + (UK − KU)_II` carry A's eigenvalues to
O(K²):

```
      class     n   1 sweep   1 sweep + corr   2 sweeps
    ginibre   300   1.7e-10          4.5e-15    4.7e-15
    ginibre  1000   4.0e-10          8.4e-15    7.9e-15
```

The first attempt dropped `(KU)_II` on the belief that `U_JI` vanishes for
`J < I`; it is the upper part and does not. Left at 1.7e-10 until both
commutator terms were in. Five gemms saved per solve; measured equal to two
sweeps in wall time below n=1500 (the correction's own O(n²) work and Python
overhead absorb it) and 1.13–1.33× at the ends. Vectorized over the 1×1 and
2×2 blocks with two einsums; the per-block loop was ~700 tiny matmuls.

**3. The CPU floor.** Eigenvalues-only, min of 3 interleaved (load ~1.4 from
another tenant throughout; ratios only):

```
      n   dgeev   sgees   2-sweep   1sw+corr   vs dgeev
    250      38      30        82         62      0.61x
    500     175     190       261        318      0.55x
   1000     800     630       943        953      0.84x
   1500    1620    1263      2433       2149      0.75x
```

`sgees` alone is 0.75–0.85× of `dgeev`. Nothing built on top of it wins
eigenvalues-only; the win in #44 is for the Schur form and the full
eigendecomposition, where the incumbents (`dgees`, `dgeev`+V) are slower than
`dgeev`. **On this CPU the non-symmetric design space is bounded by the fp32
coarse solve, and no cheaper coarse fixes the block structure.**

**4. The T4 ceiling, quantified.** The one lever with a 260:1 ratio behind it
is fp16 tensor cores for the symmetric coarse solve (#32). It cannot pay at
fp64 accuracy on a T4: fp64 gemm runs at 223 GFLOPS, so at n=2048 one gemm is
77 ms, one refinement-ladder pair (4 gemms) is 308 ms, and `syevd` is 416 ms.
**One fp64 ladder pair costs 0.75× of the incumbent before any coarse work,
and the ladder needs two pairs from any coarse start (#32's basin table).**
At fp32 accuracy against `ssyevd` the same arithmetic gives parity. #34's
"the all-gemm thesis fails on GPU for symmetric" is not a tuning verdict; it
is the fp64 throughput of a consumer card. On an A100-class part (fp64 at
half fp32) the ladder is ~15× cheaper relative to gemm and the question
reopens.

**Where a breakthrough could still live.** Non-symmetric on GPU: `xgeev`
measured 48–197 gemm-eq on the T4 (#42), so there is room a Schur-refinement
solver could fill — one fp64 sweep at n=1024 is ~7 gemms ≈ 120 ms against
`xgeev`'s 796. It needs two things that do not exist yet: a device REAL Schur
coarse (cupy has no `gees`; fp32 `eig` gives complex eigenvectors, and a
complex refiner is 4× the flops) and a device Sylvester (the C recursion is
launch-bound on a GPU). Both are builds, not measurements, and the T4's
1.5–2× run-to-run gemm variance (#42) means any win under ~1.5× would not be
distinguishable from noise there.

**Twenty-first measurement lesson.** Every "breakthrough" candidate in this
attempt was killed by a *ratio*, not a flop count: `sgees/dgeev`, fp64-gemm/
`syevd`, refiner-basin/starting-residual. The flop counts all favoured the
candidates. The unit that decides is always the incumbent's cost in the
candidate's own primitives on the hardware in front of you.

194 tests pass.


### #45 follow-up, idea 3 — eigenvalues-only in a NON-ORTHOGONAL chart (candidate, not raced)

`ssj.schur_refine_nonorth.eigvals32_nonorth`: same fp32 `sgees`, same two
Sylvesters and the same (UK−KU)_II correction as `eigvals32_refined`, but the
one sweep is the exact non-orthogonal similarity T ← (I+K)⁻¹(T + TK) — one gemm
plus a unit-lower `dtrsm` — instead of Q(I+K−Kᵀ), polar, QᵀAQ (5 gemms). The
start is T₀ = Q32⁻¹(A Q32) by `dgetrf`/`dgetrs` (1 gemm + 4/3 gemm-eq of flops)
instead of polar + QᵀAQ (4 gemms). Both BLAS calls go through NumPy's own
OpenBLAS via ctypes: scipy's `solve_triangular` in a second pool measured
19 gemm-eq for 0.5 gemm-eq of flops (#41 again).

```
  gemm-eq per solve (gemms + solve flops at gemm rate):  shipped 9 + 2 Sylv
                                                          'lu'    3.83 + 2 Sylv
  nearest-match eigenvalue error / ||A||_2:
        class     n   shipped      'lu'   'polar2'   'polar1'  ||K1||   ||L1||
      ginibre   250   3.1e-15   3.0e-15    2.6e-15    2.2e-11  2.2e-05  1.9e-10
      ginibre   500   7.2e-15   6.3e-15    5.6e-15    3.9e-11  3.1e-05  6.6e-10
      ginibre  1000   8.3e-15   1.1e-14    8.4e-15    7.3e-11  1.2e-04  2.5e-09
     near-sym   500   7.0e-12   6.4e-12    6.3e-12    4.9e-11  1.2e-03  9.4e-09
   planted1e2   300   4.5e-16   4.7e-16    3.9e-16    8.2e-13  1.8e-04  3.2e-08
```

The chart being non-orthogonal costs nothing in accuracy on any class,
including cond(V)=1e2 (the similarity is exact; cond(I+K) = 1 + O(1e-4)). The
`polar1` column is the mechanism: a once-polished Q has orthogonality defect
~1e-10, the orthogonal sweep's own polar removes it, this chart never does, so
QᵀAQ is a similarity only to 1e-10 and the eigenvalues carry it. The start
must be exact (LU) or a two-step polar (7.5 gemm-eq).

Measured kernel rates through NumPy's pool at n=1000 (loadavg 3.2, ratios
only): dtrsm 0.78, dgetrf 0.78, dgetrs 1.4 gemm-eq — so the 3.83 paper count is
~5 gemm-eq in wall, against 9. Model at the quiet-box rates of the first probe
(gemm 9.6 ms, Sylvester 44 ms, sgees 462, dgeev 652 at n=1000): shipped
462+86+88 = 636 ms, candidate 462+48+88 = 598 ms, i.e. ~0.94× → ~1.09× of
`dgeev`. NOT RACED: the box carried three other explorers (loadavg 19.6) for
the whole session. `bench_nonorth_race.py` is the self-contained race.


---

## #46 — "Fan out 5 ideas to improve the algo"

Five explorers, each in its own worktree, each told to report load-immune
metrics and hand a race script to a referee; timing strictly one run at a
time at checked load; then one adversarial verifier per idea, told to attack
the negative results as hard as the positive ones. The verifiers earned their
keep: they found a defect in a landed candidate, overturned one refutation's
reasoning, and caught a contamination in my own referee race.

### 1. Adaptive sweep count + trust region on K — split verdict, landed in part

*Adaptive sweeps: promising, landed* (`ssj.schur_refine_adaptive`). Where two
sweeps suffice the candidate does exactly two, with Q bit-identical to the
shipped path (asserted in a test, op counts `{gemm:14, sylv:2}` both). Where
they do not:

```
  near-sym n=1000    baseline (2 sw)   8.2e-11 resid  2.4e-08 eig   OUT OF SPEC (#44)
                     adaptive (3 sw)   1.4e-14        4.1e-12       1.13x the time
  planted cond=1e2 n=300  baseline 1.8e-08  →  adaptive 4 sweeps 6.6e-16
```

**The verifier found a real defect.** The exit test was `resid < 1e-12`, but
on near-symmetric input the eigenvalue error is 100–450× the residual (first
order in L), and five n≤300 cases (k ∈ {0.02, 0.1, 0.2}) declared convergence
at two sweeps with eigenvalue errors of 1.6e-11..7.3e-11. `tol=1e-14` catches
all five (1e-13 misses two); default changed, regression test added. The
race's six rows sat either far above or far below 1e-12 and never saw it.

*Trust region: refuted, with the mechanism of the batch.* Neither damping
(τ ∈ {0.05, 0.2, 1}) nor singular-value capping rescues planted cond(V)=1e2
n=600 or cond=1e3: the best any variant reaches after 8 sweeps is the fp32
starting residual. K's largest entries sit at diagonal positions whose gap is
1e-6..1e-4 — near-degenerate real pairs of the planted spectrum itself —
with K ≈ L·‖T‖/gap = O(0.1); the neglected O(‖K‖²‖A‖) exceeds ‖L‖, so a
damped step needs s < ‖L‖/(‖K‖²‖A‖) ≈ 1e-5 to make progress, which is
stagnation. The fp32 start is 4–5 orders outside the Newton basin sep/‖A‖;
no step length fixes a basin. The verifier tested the structural cure the
mechanism points at — merge the offending *adjacent* pairs into 2×2 blocks in
`bounds` so the Sylvester never divides by that gap — and **it works on
cond=1e2 n=600** (12 merged pairs, 7 sweeps to 1.4e-15, eigenvalues 1.6e-15)
but **not on cond=1e3**, where the dominant pairs are non-adjacent and need an
`strexc`-style reorder first. Divergence detection + `dgees` fallback is
correct (exact results after one wasted sweep) and ships with the module.

### 2. The Sylvester kernel — promising, landed

`ssj.schur_refine_fast` + `csrc/sylv_lower2.c`. Profile of the shipped kernel
at n=1000: leaf solves 58% of C time at 0.4 GFLOP/s — a *per-block-pair* cost
(~150 ns of generic 4×4 elimination, 132k pairs; Ginibre is 95% 2×2 blocks),
which is why leaf size never moved it; the recursion's small gemms 43 GF/s;
half of the restricted-update gemm flops thrown away above the block-lower
part. Fixes: a left-looking leaf with specialised 1×1/2×1/4×4 pivoted solves,
and block-lower-only restricted updates. Referee race (load 1.9–2.7):

```
     n   kernel cand/base   end-to-end cand/base   agree     dlam
   250        1.36x               0.81x            1.3e-15   3.0e-15
   500        1.20x               1.05x            7.7e-16   6.9e-15
  1000        1.14x               1.08x            1.3e-15   8.0e-15
```

Verifier: agreement ~1e-15 in every flag/leaf configuration on Ginibre,
near-symmetric and pure-1×1 planted input; a sentinel test (K = 1e30 outside
the mask, W = NaN) shows nothing outside the block-lower part is written *or
read*; backward-stable on 2000 near-degenerate 2×2 pairs down to gap zero.
One fair note: the n=250 figure bundles the leaf retune (8 → 16) with the new
code. The mechanism the explorer named — the kernel is single-core-bound while
the gemm-equivalent unit is 4-threaded — is what idea 4 exploits.

### 3. Eigenvalues-only in a non-orthogonal chart — promising, landed

`ssj.schur_refine_nonorth.eigvals32_nonorth`. For eigenvalues the similarity
need not be orthogonal: with K block-strictly-lower, (I+K)⁻¹T(I+K) is exact,
its lower part is O(K²) (measured ‖L₁‖/(‖K‖²‖T‖) = 0–0.2), and I+K is
unit-lower with cond 1+O(‖K‖) (1.000024 at ‖K‖=2e-5). So one `trsm` replaces
the polar and QᵀAQ — 3.83 gemm-eq per solve instead of 9 — with an LU start
T₀ = Q₃₂⁻¹AQ₃₂ (the once-polished Q₃₂ start is out of spec on Ginibre and
near-sym: Qᵀ is a similarity only to the polar's residual defect).

```
     class     n   dgeev  shipped  nonorth   err_ship   err_non   non/ship  non/dgeev
   ginibre   250      39       89      109    3.1e-15   3.0e-15     0.81x     0.35x
   ginibre   500     174      307      269    7.2e-15   6.3e-15     1.14x     0.65x
   ginibre  1000     782     1063      895    8.3e-15   1.1e-14     1.19x     0.87x
  near-sym   250      35       44       43    6.8e-14   1.3e-14     1.02x     0.83x
  near-sym   500     140      306      304    7.0e-12   6.4e-12     1.01x     0.46x
```

Accuracy equal or better on every class including planted cond(V)=1e2 and
1e3; no LAPACK fallback (eigenvalues differ from numpy's at 1e-15). Still
0.35–0.87× of eigenvalues-only `dgeev`: the `sgees` floor of #45 is
untouched. A landing risk the verifier flagged: the ctypes path finds numpy's
OpenBLAS by hardcoded globs and silently falls back to scipy's second pool
elsewhere (19 gemm-eq for a 0.5 gemm-eq `trsm`, measured). It inherits the
#44 near-sym n=1000 defect, which idea 1's third sweep fixes — they compose.

### 4. Task-parallel Sylvester — refuted, then un-refuted by the verifier

`csrc/sylv_lower_par.c` (OpenMP tasks: K11 ∥ K22 in the restricted recursion,
X11 ∥ X22 in a 2×2-grid split of the standard Sylvester; OpenBLAS pinned to 1
thread inside the call). My referee race at load 0.03 read **slower at every
n**: par/serial4 0.17×/0.45×/0.79×, end to end 0.54–0.93×. The explorer's
claim that a 1-thread BLAS was 25× faster than 4 threads was an
oversubscription artefact (serial4 ≈ serial1 at quiet load; this OpenBLAS
does not multithread gemms below ~110³).

**The verifier showed my race was contaminated.** After any multithreaded
gemm, OpenBLAS's three worker threads busy-spin for ~100 ms (thread_timeout
= 2²⁸ cycles; `strace` shows zero `sched_yield`). The race ordered every rep
as `X@X → serial4 → serial1 → par`, so `par` always ran against three
CPU-bound spinners plus four OpenMP threads on four cores — inside the spin
window entirely at n≤500. Scheduler counters: OMP threads' run-queue wait 0 ms
settled vs 68–86 ms in race order. Re-raced with `OPENBLAS_THREAD_TIMEOUT=4`:

```
     n   gemm  serial4  serial1    par  par/ser4  par/ser1  |  e2e serial   par   ser/par
   250    0.3      2.9      3.1    1.8    1.58x     1.71x   |       57.0   65.8    0.87x
   500    1.5     11.6     12.1    7.5    1.56x     1.63x   |      241.6  252.0    0.96x
  1000   14.6     56.9     65.2   42.3    1.34x     1.54x   |     1032.3 1043.0    0.99x
```

**A real 1.3–1.6× on the kernel, and nothing end to end** — the Sylvester is
35–50% of a sweep, and in `eig32_refined` every Sylvester follows a
multithreaded gemm, so production hits the same spinners unless the timeout
ships with the code. Landed as an opt-in module with that caveat; the DAG's
ceiling as built is ~2× vs serial1 (the two top-level 500³ gemms run
single-threaded), more if they are split into panel tasks. Leaving the BLAS
pool multithreaded inside tasks is refuted outright (spinners 350–580 ms CPU
per call).

### 5. Eigenvalues without Schur vectors (Hessenberg inverse iteration) — refuted, reasoning corrected

`csrc/hess_solve.c`, `ssj.hess_eigvals`: fp32 `sgeev` values-only → fp64
`dgehrd` → two-sided inverse iteration per eigenvalue with an O(n²)
Hessenberg LU. Accuracy is not the problem: two steps reach 2.7e-15..1.5e-14
with zero duplicates on Ginibre/near-sym 250/500 (one step leaves 1e-9..8e-7;
at near-sym n=1000 four stragglers need a third). The explorer's two kills:
(1) `sgeev` values-only is only 7–20% cheaper than `sgees` — the fp32 QR
iteration is the cost, not the Schur vectors — so with `dgehrd` the coarse
phase is 0.88–0.91× of `dgeev` before any refinement; (2) the refinement is
12n³ flops (6 gemm-eq, the whole budget) and memory-bound at 0.43 flop/byte
because each shift stores and re-reads its own O(n²) factor U.

**The verifier overturned kill (2).** Storing U is an implementation choice
forced only by an arbitrary start vector. With b=e₁ (Hyman's recurrence) the
solves are single passes over H with nothing stored, 4n² flops per complex
shift-step instead of 12n², and a partial-fraction identity carries the
improved vector between steps for O(n): **2 steps in 4n³ = 2 gemm-eq, not
6**, verified to 4e-15..8e-15 with zero duplicates at n=250..1000 — and it is
a multi-shift Hessenberg solve, level-3-blockable at ~6 flop/byte. Kill (1)
stands but leaves `sgehrd` inside `sgeev` redundant with `dgehrd`; `shseqr` on
fp32(H₆₄) gives estimates of equal quality (verified) and scipy does not
expose it. Corrected ceiling: **1.15–1.3× on eigenvalues-only**, the one
problem still lost — gated on a single quiet measurement, `shseqr` on fp32(H)
vs `sgeev` at n=1000. Not shipped; the exponent bookkeeping the Krylov
recurrence needs (x reaches 1e197 at n=500) and the blocked kernel are both
unwritten.

### What landed, what did not

Landed on the branch as opt-in modules, defaults unchanged, 208 tests:
`schur_refine_adaptive` (with `tol=1e-14`), `schur_refine_fast` +
`sylv_lower2.c`, `schur_refine_nonorth`, `schur_refine_par` +
`sylv_lower_par.c`. Not landed: the trust region (refuted), the Hessenberg
solver (ceiling gated on a measurement), the adjacent-pair merge (works at
cond=1e2, incomplete at cond=1e3).

**Twenty-second measurement lesson, and it is about the referee.** Two of
this attempt's race results were wrong and both were caught only because the
negative results were verified as adversarially as the positive ones: a
1-thread "25× win" that was oversubscription, and a "slower at every n" that
was OpenBLAS's post-gemm spin-wait sitting on the cores the candidate needed.
The second one was *my* race, at load 0.03, with accuracy asserted — every
rule this log has accumulated, satisfied, and still contaminated by a 100 ms
spinner the rules did not know about. The kernel that follows a gemm inherits
the gemm's threads for a tenth of a second; interleaving does not save you.

The verifiers' three corrections — the exit-criterion defect, the storage-free
recurrence, the spin-wait — each came from an agent told that "refuted" was
the default answer. That posture found more than the five explorers did.

### #46 addendum — does the shipped solver suffer the spin-wait too? No; and the timeout is a trade-off

Two processes, alternated twice, load 1.1–2.7 (another tenant), accuracy
asserted on every row:

```
                    eig32_refined              dgeev+V               serial Sylvester
     n         default      timeout=4      default    timeout=4    after-gemm  settled
   250       80 /  62      61 /  59       54 / 48     57 /  61      2.9   /  2.5
   500      338 / 358     278 / 274      264 / 262    313 / 299     12.6  / 12.2
  1000     1007 / 1015   1071 / 1121    1064 / 1128  1368 / 1325    55.3  / 54.8
```

The shipped serial Sylvester is untouched by the spinners: it needs one core
and they occupy the other three. Only the OpenMP variant, which needs all
four, collided with them. `OPENBLAS_THREAD_TIMEOUT=4` is a trade-off, not a
fix: ~1.25× on `eig32_refined` at n=500 (gemms alternating with
single-threaded phases), 0.92× at n=1000 and **0.82× on LAPACK's own `dgeev`**
there, where every small BLAS call pays a thread wake-up. Not a default.
