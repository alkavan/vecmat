# Numerics extras

Scientific work defines `VECMAT_USE_F64` before the include. `-DVECMAT_USE_F64=ON`
does that for this build's tests and benchmarks; it does not drop `name32`.

## Strict math

By default AVX2 / AVX-512 / NEON / SVE / SVE2 kernels use FMA; scalar does not.
Last bits may differ. Set `-DVECMAT_STRICT_MATH=ON` for bit-identical
results across all backends on the fixed-size kernels (`mat2` / `mat3` /
`mat4` multiply, `mat3_mul_vec3`, `mat4_mul_vec*`, `quat_mul`, `vec4_lerp`).
The same flag also compiles the library with contraction off, so operations such as
`vec3_cross`, `vec3_dot`, and `mat4_determinant` stay unfused on AArch64. The flag is
compile-time only. Fast FMA remains the default. Larger GEMM, reductions,
and solvers stay best-effort even in strict mode: accumulation order and
blocking are harder. `vec4_normalize` / `quat_normalize` keep their
existing ISA schedules.

## GEMM

BLAS-style dense multiply `C = alpha * op(A) * op(B) + beta * C`.
Row-major and column-major layouts.

- `vm_gemm` / `vm_gemm_ref` / `vm_gemm_ex` (optional bias and/or ReLU)
- `vm_gemm_batch` / `vm_gemm_strided_batch` (shared-`B` packs once)
- `vm_im2col` unfolds an NCHW image into a GEMM-ready panel

Packed ukernel, TLS pack workspace, persistent thread pool. Default
blocking is `MC=NC=KC=128` with a 4 MiB packed-A reuse ceiling.
`vm_gemm_blocking_set` can change those four values; `(0, 0, 0, 0)`
restores the defaults. When `N` spans more than one NC panel and one KC
slice of packed A fits in the ceiling, that slice is packed once and
reused across those panels. A larger slice reuses each MC slab across
the NC panels. One NC panel packs A with that panel.
Per-CPU `MC`/`NC`/`KC` and the reuse ceiling stay a vendor backend.
The default tile is 8×8, and a registered backend keeps it. With no backend,
AVX-512 uses 16×14 and AVX2 uses 12×8 when that kernel was compiled and that
ISA is selected. `vm_gemm_tile_select` can force 8×8, the scalar 4×4 tile,
a compiled wide tile, or a registered shape. `(0, 0)` restores the
automatic choice. An unavailable shape is rejected and the previous choice
stays.
Cap threads with `vm_gemm_set_threads(n)` or
`VECMAT_GEMM_THREADS`.
fp16 and bf16 are optional widths, off by default. See [`doc/fp16.md`](fp16.md)
and [`doc/bf16.md`](bf16.md). This is not a BLAS.

Contract: `vm_gemm` matches `vm_gemm_ref` for trans / no-trans, row / col,
odd sizes, `beta ≠ 0`, and batch shared-`B`, on a size band of about 32–512.

Column-major `C = A * B` for square panels:

```c
vm_gemm(C, n, A, n, B, n, n, n, n,
        1.0f, 0.0f, false, false, VM_LAYOUT_COL_MAJOR);
```

## Contiguous arrays

Scalar loops on length-`n` buffers. `n <= 0` does not read. An elementwise result may exactly alias an input. `vm_array_add`, `vm_array_sub`, `vm_array_mul`, `vm_array_div`, `vm_array_fma`, `vm_axpy`, `vm_asum`, and the safe `vm_nrm2` path use AVX2 or NEON when the runtime CPU has it; the scalar path remains the fallback. `vm_scal` stays on a scalar loop for `n < 32`, then uses AVX2 or NEON. `vm_dot` stays on a scalar loop below one SIMD block (`n < 32` in f32, `n < 16` in f64). `vm_array_fma` is one rounding through `VECMAT_FMA` (`fma` / `fmaf`). `vm_axpy` is `y += alpha * x`, a multiply then an add (not fused). Compensated sums stay Neumaier. `vm_sum_f32f64` and `vm_dot_f32f64` are compiled once and are not width-remapped; the dot widens each factor before the multiply.

- `vm_array_add`, `vm_array_sub`, `vm_array_mul`, `vm_array_div`, `vm_array_fma`, `vm_axpy`
- `vm_scal` is `x[i] *= alpha`. `alpha == 1` still writes. `vm_copy` is `y[i] = x[i]` and stays scalar.
- `vm_iamax` is the 0-based index of the first maximum `|x[i]|`. A NaN is skipped. Empty or all-NaN returns `-1`.
- `vm_array_silu` is elementwise `y = x * sigmoid(x)`, with `sigmoid(x) = 1 / (1 + exp(-x))` through `VECMAT_EXP`. A null pointer or `n <= 0` returns false and does not write. On a finite input the result differs from the same steps in IEEE-754 double by less than `16 * VECMAT_EPSILON * (1 + |x|)` absolute. `+inf` stays `+inf`. `-inf` and a NaN yield a NaN. Scalar only: no SIMD path, fp16, bf16, or device op.
- `vm_nrm2` is the Euclidean norm. Finite values in a safe exponent band use a SIMD sum of squares. A NaN, an infinity, or a magnitude outside that band uses the scaled loop so a finite result does not overflow early.
- `vm_asum` is a compensated sum of absolute values. SIMD takes the absolute value of a block and Neumaier-combines the block sums. The scalar path stays element-wise Neumaier.
- `vm_rsqrt_array` returns `1 / sqrt(x)` for each element using a real square root then a divide (not a cheap estimate). Ordinary positive numbers are accurate to within 2 ULP; `+0` → `+inf`, `−0` → `−inf`, `+inf` → `+0`, and any negative number → `NaN`.
- `vm_dot` is the uncompensated Level-1 product. Below one SIMD block the scalar loop adds the products in order. Longer vectors may use SIMD, which may add those products in a different order. `vm_dot_compensated` stays the accurate path. Small `vec2` / `vec3` / `vec4` dots stay on those types.
- `vm_sum_compensated`, `vm_dot_compensated`, `vm_sum_f32f64`, `vm_dot_f32f64`
- `vm_array_minmax` ignores NaNs. The minimum of `±0` is `−0` and the maximum is `+0`
- `vm_periodic_delta_ortho` is the orthorhombic minimum image of `a − b` on `vector3` arrays, ties-to-even, in `[-L/2, L/2]`
- `vm_wrap_ortho` folds a `vector3` array into `[0, L)`

`VECMAT_REMAINDER` is `remainder` / `remainderf`. These are not a force field. They do not change `vm_verlet` or `vm_gemm`.

## Softmax

`include/vecmat/softmax.h`. Row-major. The last dimension is the contiguous
row. CPU only, f32 and f64. No fp16, bf16, or device op.

`vm_softmax` writes `rows` independent rows of `cols`. Each row subtracts
its max, divides by `temperature`, exponentiates with `VECMAT_EXP`, and
divides by the sum. `temperature` must be greater than 0. Callers pass 1
when they do not scale.

`vm_softmax_causal` is the square case, `rows == cols`. On row `i`, column
`j > i` is −∞ before that softmax: it does not enter the max, and it is
written as `+0`. A non-square pair returns false and does not write.

A null pointer, a non-positive size, or a temperature that is not greater
than 0 (zero, negative, or NaN) returns false and does not write. The
output may exactly alias the input. On finite inputs whose shifted
exponents and row sum stay finite, each output differs from the same steps
in IEEE-754 double by less than `32 * cols * VECMAT_EPSILON` absolute, and
the row sums to 1 within `16 * cols * VECMAT_EPSILON` absolute.

```c
vm_float_t y[6];
const vm_float_t x[6] = { 0.0f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f };
const bool ok = vm_softmax(y, x, 2, 3, 1.0f);
```

## RMSNorm

`include/vecmat/rmsnorm.h`. Row-major. The last dimension is the contiguous
row. CPU only, f32 and f64. Scalar. No fp16, bf16, SIMD path, or device op.
Forward only.

`vm_rmsnorm` normalizes each row of `cols`:

`y = (v / sqrt(mean(v^2) + epsilon)) * w`

`v` is `x`, or `x + residual` when `residual` is set. `w` has length `cols`
and is shared by every row. `w` NULL skips the scale. `epsilon` is the
caller's value and must be greater than 0. `residual` NULL skips the fused
add. When `residual` is set, that sum is written through `residual_out`
when that pointer is set. `residual_out` may exactly alias `residual`.
When `residual` is NULL, `residual_out` is not read or written. `y` may
exactly alias `x`.

A null `y` or `x`, a non-positive size, or an epsilon that is not greater
than 0 (zero, negative, or NaN) returns false and does not write. On
finite inputs whose squares, their sum, and the root stay finite, each
output differs from the same steps in IEEE-754 double by less than
`32 * cols * VECMAT_EPSILON * (1 + |y|)` absolute. A written
`residual_out` stays within that bound of `x + residual`.

```c
vm_float_t y[6];
const vm_float_t x[6] = { 1.0f, 2.0f, 3.0f, 0.0f, 1.0f, -1.0f };
const vm_float_t w[3] = { 1.0f, 0.5f, 2.0f };
const bool ok = vm_rmsnorm(y, x, w, NULL, NULL, 2, 3, 1.0e-5f);
```

## SoA geometry

`include/vecmat/soa3.h` batches independent 3-vectors held as a
structure of arrays. `vm_soa3` / `vm_csoa3` are borrowed views of three
unit-stride component pointers; they carry no size, ownership, padding, or
SIMD width, and the component arrays must not overlap. `vm_soa3_dot`,
`vm_soa3_cross`, `vm_soa3_length_squared`, and `vm_soa3_distance_squared`
take `n` vectors; `n <= 0` is a no-op. Products and sums are separate
roundings in the scalar order, never fused, so the AVX2 and NEON paths match
the scalar loop bit for bit. Cross loads every component before it stores,
so its output view may exactly equal an input view. Accuracy is an absolute
bound, 16 eps × the sum of the absolute terms, not a ULP claim. This does
not change `vector3` normalization. The same four calls are also device
queue ops, one buffer per component. See [Devices](device.md).

## Dense linear algebra

Heap `vm_mat` (M×N, column-major). LU with partial pivoting, Householder
QR, thin one-sided Jacobi SVD, Cholesky. Scale-aware cutoffs
`tol = n * VECMAT_EPSILON * max|A|`. Rank-deficient work returns `false`
(an `ok` flag), not a silent NaN. Integer `matNi_inverse` is **truncated**,
not modular inverse — the declaration says so.

`vm_lu_factor` keeps partial pivoting, the `pivot[i]` / `sign` layout, and
the scale-aware singularity cutoff. Orders below 32 stay unblocked: each
trailing rank-1 update is one column axpy per remaining column. Order 4
and below use a row-oriented update. Larger
orders use a right-looking blocked factorization with a fixed panel width
of 64. Each panel is factored, the panel row swaps are applied to the rest
of the matrix, the panel is triangular-solved, and the trailing submatrix
is updated with `vm_gemm` as `C := C - L_panel * U_panel`. `vm_lu_solve`
uses the same column updates. Segments shorter than 32 stay on an inline
loop; longer segments use `vm_axpy`. `vm_mat_det` and the AMG coarse
solve pick up the faster factor. `vm_mat_inverse` factors once, inverts
`U`, solves `Y L = U^{-1}` with a trailing `vm_gemm`, and applies the
pivot permutation.

Householder QR apply forms each reflector product with `vm_dot` and
updates the contiguous column with `vm_axpy`. `vm_qr_unpack` and the
`vm_qr_solve` reflector loop share that apply. `vm_qr_factor` uses the
same unblocked apply when `min(m, n) <= 128`. Larger factors use a
compact-WY block reflector and a trailing `vm_gemm` update. A `tau == 0`
reflector is skipped. The scale-aware QR cutoff, unpack, and solve
contracts stay. The triangular R tail of `vm_qr_solve` is unchanged.

`vm_chol_factor` keeps the left-looking kernel for orders up to 16. Larger
orders use a right-looking column update. Orders above 32 factor a panel,
solve the panel with column `vm_scal` / `vm_axpy`, and update the trailing
lower triangle with `vm_gemm`. The strict upper triangle is unread, and
the diagonal cutoff stays `VECMAT_EPSILON`.
`vm_chol_solve` copies `b` into `x`. The forward solve scales `x[j]` by
`L[j, j]`, then `vm_axpy`s the remaining lower column into `x[j+1:]`.
The backsolve keeps the left-looking contiguous lower column and replaces
the scalar inner product with `vm_dot`.

```c
vm_mat A = vm_mat_alloc(3, 3);
vm_mat_set(&A, 0, 0, 2.0);
vm_mat_set(&A, 1, 1, 2.0);
vm_mat_set(&A, 2, 2, 2.0);
vm_mat inv;
bool ok = vm_mat_inverse(&inv, &A);
vm_mat_free(&A);
vm_mat_free(&inv);
```

`vm_tridiag_solve` solves a tridiagonal system from three caller-owned
diagonals: `sub` and `super` of length `n - 1`, and `diag` of length `n`.
`n == 1` ignores `sub` and `super`. No pivoting. A tiny pivot returns
false. LU and Cholesky solves stay. The static tridiagonal eigensolve
inside Lanczos stays internal.

`vm_band_solve` solves a banded system from packed column-major storage
with leading dimension `kl + ku + 1`. Entry `A(i, j)` lives at
`ab[j * (kl + ku + 1) + (ku + i - j)]`. No pivoting. A tiny pivot
returns false. `vm_tridiag_solve` stays.

## 3×3 factorizations

`mat3_inverse_ok` returns false on a singular matrix (scale-aware cutoff).
`mat3_sym_eigen` is the analytical symmetric 3×3 eigensolve, eigenvalues
sorted ascending, eigenvectors on request. `mat3_polar` is the polar
decomposition `F = R U` (Newton on `C = Fᵀ F`). A reflection is a failure.

## Dense spectral primitives

`include/vecmat/spectral.h`:

- `vm_matvec`, `vm_symv` — dense matvec (symmetric reads the lower triangle). Column-major storage is indexed directly. No-transpose work reuses `vm_axpy`.
- `vm_gemv` — `y = alpha * op(A) * x + beta * y`, with an optional transpose. `beta == 0` does not read `y`. When the inner length is at least 16, no-transpose updates several columns at once and transpose forms several column dots at once, using AVX-512, AVX2, or NEON when available. Shorter work stays one `vm_axpy` per column, or one contiguous column `vm_dot`.
- `vm_ger` — `A += alpha * x * yᵀ`. `alpha == 0` does not read or write. One `vm_axpy` per column.
- `vm_syr` — `A += alpha * x * xᵀ`. Only the lower triangle is written. Each column tail is one `vm_axpy`.
- `vm_trsv` — solve `op(A) x = b` for a triangular `A`. `x` holds `b` on entry. No-transpose updates use a contiguous column `vm_axpy`. Transpose updates use a left-looking contiguous column `vm_dot`. The singularity cutoff, unit-diagonal path, and failure contract stay. LU and Cholesky solves stay the factored dense solves.
- `vm_syev` — Jacobi symmetric eigensolve, eigenvalues descending, `A` overwritten
- `vm_laplacian` — unnormalized graph Laplacian `L = D − A`
- `vm_syev_topk` — thin wrapper for the leading k eigenpairs

## Lattice hash, neighbors, and simplex maps

Supporting math for a caller-written noise evaluator. These names do not
evaluate Perlin, Simplex, or Worley noise.

`include/vecmat/hash.h`. Stateless splitmix64 of `(seed, cell)`. Fold
coordinates in axis order. Each fold is one splitmix64 step of
`state + (uint32_t)coord + 0x9E3779B97F4A7C15`. Negative cells use the
`int` two's-complement bits. `vm_hash_unit` maps a hash to `[0, 1)`.
`vm_hash_index` is `h % n` and is slightly biased when `n` does not divide
`2^64`. `vm_hash_grad*` is a continuous unit direction. `vm_hash_point*`
is a point in the unit cell. `vm_hash_next` draws another component from
the same cell.

`include/vecmat/lattice.h`. Neighbor offsets in `{-1, 0, 1}^n`, `x`
fastest. Index 0 is `(-1, -1, ...)`. Count is `3^dim`.

`include/vecmat/simplex.h`. A*_n skew and unskew, axis rank, and the
`n+1` simplex vertices. Not a noise sample. A caller writes the radial
kernel as `(max(0, r2 - d2))^4 * dot`.

`vm_knn_reset` / `vm_knn_insert` keep the `k` smallest finite distances.

`vm_lerp`, `vm_fade`, `vm_fade_deriv`, and `vm_smootherstep_deriv` live
in `easing.h`. `vm_fade(t)` is `vm_smootherstep(0, 1, t)`.

## Uniform, normal, and Gaussian ensembles

`include/vecmat/random.h`. CPU, f32 and f64. Scalar. No SIMD path and no
device op.

`vm_rng` is one `uint64_t` counter. `vm_rng_seed` stores the seed and advances
splitmix64 once (state becomes `seed + 0x9E3779B97F4A7C15`), so seed 0 is
valid. A null pointer is ignored. Draws use that generator. Each Box–Muller
pair consumes two splitmix64 outputs. The uniform is the top 53 bits with the
low bit set, times 2⁻⁵³, an exact value in (0, 1). The pair is evaluated in
IEEE-754 double and rounded into `vm_float_t`. `frexp`, `ldexp`, and `sqrt`
are the libm calls. The logarithm and the sine/cosine are power series.
The same seed yields the same bits on every IEEE-754 platform.

- `vm_uniform` — one open uniform, rounded to `vm_float_t`. An f32 rounding
  of a value near 1 may be 1. One splitmix64 output.
- `vm_normal` — one N(0, 1). One Box–Muller pair; the partner is discarded.
- `vm_goe` — one square matrix. Diagonal N(0, 2). Off-diagonal N(0, 1).
- `vm_gue` — two square matrices of equal order. Diagonal real N(0, 1).
  Diagonal imag 0. Off-diagonal real and imag each N(0, 1/2). Real part
  symmetric, imaginary part skew.

`vm_goe` and `vm_gue` overwrite caller-owned column-major matrices. Real and
imaginary parts of a GUE matrix are two `vm_mat` values. Entries are drawn
across the upper triangle, including the diagonal, one row at a time. The
lower triangle is written from those draws. A partner left over at the end
of a fill is discarded.

A null `rng` or a null output on a draw returns false and does not write.
A null `rng`, a null matrix, a null `data` pointer, a non-square, `rows < 1`,
or two GUE orders that differ returns false and leaves the buffers and the
generator unchanged.

```c
vm_rng rng;
vm_rng_seed(&rng, 1);
vm_float_t u;
vm_float_t z;
bool ok_u = vm_uniform(&rng, &u);
bool ok_z = vm_normal(&rng, &z);
vm_mat A = vm_mat_alloc(4, 4);
bool ok = vm_goe(&A, &rng);
vm_mat_free(&A);
```

## FFT

`include/vecmat/fft.h`. Complex transform. CPU, f32 and f64. Scalar.
In-place. Caller-owned buffers. No allocation. No device op.

Real and imaginary parts are two length-`n` buffers.

- `vm_fft` — `X[k] = sum_j x[j] exp(−2 π i j k / n)`. Unnormalized.
  Radix-2. `n` is a power of two and at least 1.
- `vm_ifft` — the inverse, with the 1/n scale after the butterflies, so a
  round trip recovers the input within rounding. Same length rule.
- `vm_fft_any` / `vm_ifft_any` — the same pair for any `n >= 1`. A
  power-of-two `n` uses the radix-2 path above and ignores the workspace.
  Any other length uses Bluestein's algorithm.
- `vm_fft_work_len` — 0 when `n` is a power of two. Otherwise `2 m`,
  where `m` is the smallest power of two at least `2 n - 1`. Each of
  `work_re` and `work_im` has that length.

`n == 1` leaves the sample unchanged. For `vm_fft` and `vm_ifft`, a null
pointer, `n < 1`, or an `n` that is not a power of two returns false and
does not write. For `vm_fft_any` and `vm_ifft_any`, a null `re` or `im`,
`n < 1`, or a missing or short workspace on a length that is not a power
of two returns false and does not write `re` or `im`.

```c
vm_float_t re[8] = {1, 0, 0, 0, 0, 0, 0, 0};
vm_float_t im[8] = {0};
bool ok = vm_fft(re, im, 8);
ok = vm_ifft(re, im, 8);

vm_float_t re6[6] = {1, 0, 0, 0, 0, 0};
vm_float_t im6[6] = {0};
vm_float_t work_re[32];
vm_float_t work_im[32];
ok = vm_fft_any(re6, im6, 6, work_re, work_im, 32);
ok = vm_ifft_any(re6, im6, 6, work_re, work_im, 32);
```

## Spectral spacing

`include/vecmat/spectral.h`. Nearest-neighbor spacing and a coarse pair
correlation on an ascending eigenvalue buffer. These functions do not sort
and do not allocate. The caller owns every buffer.

The mean spacing is the mean of `λ[i+1] − λ[i]`. Unfolding divides by that
one number, `ξ_i = λ_i / mean`. Local unfolding is not done.

- `vm_nn_spacing_mean` — that mean. A null pointer, `n < 2`, a non-finite
  value, a descent, a non-finite sum, or a zero mean returns NaN.
- `vm_nn_spacing_hist` — divide each spacing by the mean and count into a
  caller buffer of `bins` floats. Bin `i` is
  `[s_min + i w, s_min + (i+1) w)` with `w = (s_max − s_min) / bins`, and
  the last bin includes `s_max`. Counts are raw, not a density. A spacing
  outside `[s_min, s_max]` is skipped. Requires `s_min < s_max` and
  `bins > 0`. Failure returns false and does not write the buffer.
- `vm_pair_correlation` — counts unordered pairs whose unfolded distance
  lies in `[s − 0.25, s + 0.25)` and returns `count / (n * 0.5)`. The
  window is fixed. A Poisson spectrum is near 1. `s < 0` returns NaN.
  This is a coarse check, not a literature `R_2` estimator.

A zero or non-finite mean spacing makes the histogram fail and the pair
correlation return NaN. The same is true of a descent: the buffer is not
sorted into order.

```c
const vm_float_t ev[] = {0.0f, 1.0f, 3.0f, 6.0f};
const vm_float_t mean = vm_nn_spacing_mean(ev, 4);
vm_float_t hist[4];
const bool ok = vm_nn_spacing_hist(ev, 4, 0.0f, 2.0f, hist, 4);
const vm_float_t pair = vm_pair_correlation(ev, 4, 1.0f);
```

## Lanczos

`include/vecmat/lanczos.h` is a real-symmetric eigensolver. No complex
Hermitian path, no shift-invert, no block Lanczos, and no device op.

- `vm_lanczos` — implicitly restarted Lanczos, full reorthogonalization.
  `m` is the Krylov length, with `k <= m <= n`. The projected tridiagonal
  is solved with `vm_syev`. `which` is `VM_LANCZOS_LARGEST` or
  `VM_LANCZOS_SMALLEST`. Returned eigenvalues stay in `vm_syev`'s
  descending order on that end. The start vector is deterministic.
- `vm_lanczos_dense` calls `vm_symv`, so only the lower triangle is read.
- `vm_lanczos_sparse` calls `vm_spmv`. The CSR matrix is the operator as stored.
- `eigenvectors` NULL skips the vectors. Otherwise the matrix is `n × k`, columns.
  Each column is unit length and its largest-magnitude entry is positive.
- `info` may be NULL. It is a `vm_ksp_info`: `iters` is the restarts
  performed, `rel_res` is the worst residual
  `||Au − λu|| / max(|λ|, ||T||, ε)` of the returned pairs, and `ok`
  matches the bool result. `||T||` is the max absolute row sum of the
  projected tridiagonal.
- A bad `k`, `m`, or `tol` (`tol <= 0` or NaN) returns false.

## Sparse systems

- `vm_spmat` — square CSR from triplets
- `vm_cscmat` — square CSC from triplets, or from a CSR matrix.
  `vm_cscmv` is the CSC matvec. CSR `vm_spmv` stays
- `vm_spmv`, `vm_cg` (SPD), `vm_bicgstab` (nonsymmetric), restarted `vm_gmres`
- `vm_gmres` is left-preconditioned GMRES(`restart`). `max_iter` is the
  Arnoldi-step cap. `restart <= 0` defaults to `min(n, 30)`
- Left preconditioners: Jacobi, SSOR (ω = 1), IC(0), ILU(0), AMG.
  IC(0), ILU(0), and AMG fall back to Jacobi on breakdown. ILU(0) and
  AMG accept a nonsymmetric matrix. AMG is one two-level aggregation
  cycle: strength `(1/4)`, piecewise-constant prolongation, Galerkin
  coarse operator, Jacobi smoothing
- `vm_ksp_info` reports `iters`, `rel_res`, `ok`
- Relative residual is `||r|| / max(||b||, ε)`

## Time integration and grid primitives

- `vm_euler_semi`, `vm_verlet`, `vm_rk2` / `vm_rk4`, `vm_rk_adapt`, `vm_rk_implicit`, `vm_ab2`, `vm_cfl_dt`
- `vm_rigid_step` — symplectic Euler on `(x, v, q, ω)`
- MAC operators and an assembled 5-/7-point Laplacian

`vm_rk2` and `vm_rk4` take a fixed step. `vm_rk_adapt` is one Dormand–Prince
5(4) step: it accepts and writes `y`, or rejects and leaves `y` unchanged.
`dt` is the trial step on entry and the suggested next step on return.
`vm_rk_implicit` is one implicit midpoint step. The caller owns the Newton
workspace (`n * n + 3 * n` floats) and the LU pivot (`n` ints), and supplies
the Jacobian of `f`. `vm_ab2` is one Adams–Bashforth 2 step. The caller owns
the previous derivative and a length-`n` scratch buffer, and seeds that
history before the first call. Neither function allocates, and neither
advances a time loop.

Semi-implicit Euler on one particle. `x`, `v`, and `a` are length `n`.

```c
vm_float_t x[3] = {0.0f, 1.0f, 0.0f};
vm_float_t v[3] = {1.0f, 0.0f, 0.0f};
const vm_float_t a[3] = {0.0f, -9.81f, 0.0f};
vm_euler_semi(x, v, a, 3, 1.0f / 60.0f);
```

## Computer graphics (core)

### Clip-space helpers

Build projection and view matrices for different graphics APIs and depth conventions.

**Perspective projections** — camera frustum matrices (radians; `_deg` if FOV is in degrees).
The unsuffixed `mat4_perspective` / `mat4_perspective_fov` / `mat4_perspective_infinite`
helpers also take radians. Use `mat4_perspective_deg` (and friends) for degrees:

- `mat4_perspective_clip` / `mat4_perspective_clip_deg`
- `mat4_perspective_rh_no` / `mat4_perspective_rh_no_deg`
- `mat4_perspective_rh_zo` / `mat4_perspective_rh_zo_deg`
- `mat4_perspective_lh_zo` / `mat4_perspective_lh_zo_deg`
- `mat4_perspective_lh_no` / `mat4_perspective_lh_no_deg`

**Orthographic projections** — parallel projection matrices from frustum bounds:

- `mat4_ortho_clip`
- `mat4_ortho_rh_no`
- `mat4_ortho_rh_zo`
- `mat4_ortho_lh_zo`
- `mat4_ortho_lh_no`

**Look-at view matrices** — world-to-view transforms from eye, target, and up:

- `mat4_look_at_clip`
- `mat4_look_at_rh`
- `mat4_look_at_lh`

**Look-from-direction view matrices** — the same basis as look-at,
but the camera aims along a direction (FPS / fly camera, no target point):

- `mat4_look_from_dir` / `mat4_look_from_dir_clip`
- `mat4_look_from_dir_rh` / `mat4_look_from_dir_lh`
- `quat_look` / `quat_look_clip` — orientation whose local −Z (RH) or +Z (LH) aims along the direction
- `quat_from_to` — shortest rotation taking one vector onto another

**Infinite / reverse-Z projections** — infinite far plane,
optionally with reversed depth (near → 1, infinity → 0 on ZO):

- `mat4_perspective_infinite` stays historic OpenGL `RH_NO`
- `mat4_perspective_infinite_clip` — infinite and any clip convention (`*_ZO` is infinite and zero-to-one)
- `mat4_infinite_reverse_z` — modern-engine preset: infinite + RH + ZO + reversed depth
- `mat4_infinite_reverse_z_clip` — same mapping for the other clip conventions

**Viewport, world ↔ window** — NDC to a pixel box and back.
Geometric `vec3_project` (onto a direction) is unchanged:

- `mat4_viewport` / `mat4_viewport_depth`
- `vec3_world_to_window` / `vec3_window_to_world`
- `vec3_world_to_window_clip` / `vec3_window_to_world_clip`

**Frustum planes** — six planes of an existing `projection * view` matrix.
Inside each plane is `ax + by + cz + d >= 0`. Order is left, right, bottom,
top, near, far. Pass the same `vm_clip_t` the projection was built with
(`*_NO` keeps near at `z = -w`, `*_ZO` keeps near at `z = 0`). `normalize`
makes `(a, b, c)` a unit normal.

- `mat4_frustum_planes` / `mat4_frustum_planes_ptr`
- `vm_frustum_contains` — point test, boundary counts as inside
- `vm_frustum_aabb` — `VM_FRUSTUM_INSIDE`, `VM_FRUSTUM_CROSSING`, or `VM_FRUSTUM_OUTSIDE`

**Affine inverse and normal matrices** — skip the 4×4 adjugate when the
transform is `[A t; 0 1]`:

- `mat4_inverse_affine` — invert the 3×3 linear part and apply it to the translation
- `mat3_normal` / `mat4_normal` — inverse-transpose of the 3×3 for transforming normals

**Clip conventions** — handedness + depth range selectors used by the `*_clip` helpers:

- `VM_CLIP_RH_NO` — right-handed, clip z in `[-1, 1]` (OpenGL-style)
- `VM_CLIP_RH_ZO` — right-handed, clip z in `[0, 1]` (Vulkan-style)
- `VM_CLIP_LH_ZO` — left-handed, clip z in `[0, 1]` (Direct3D-style)
- `VM_CLIP_LH_NO` — left-handed, clip z in `[-1, 1]`

A Vulkan-style camera is a projection times a view. Angles are radians;
`VM_DEG` converts a degree literal.

```c
const vector3 eye = vec3(0.0f, 1.6f, 4.0f);
const vector3 at  = vec3(0.0f, 1.0f, 0.0f);
const vector3 up  = vec3(0.0f, 1.0f, 0.0f);
const matrix4 view = mat4_look_at_rh(eye, at, up);
const matrix4 proj = mat4_perspective_rh_zo(VM_DEG(60.0), 16.0f / 9.0f, 0.1f, 200.0f);
const matrix4 view_proj = mat4_mul(proj, view);
```

### Rotation helpers

Build 4×4 rotation matrices from axis angles in radians
(`mat4_rotation` / `mat4_rotation_x` / `mat4_rotation_y` / `mat4_rotation_z`).

**Use `*_deg` or `VM_DEG(...)` when the angle is in degrees:**

- `mat4_rotation_x` / `mat4_rotation_x_deg`
- `mat4_rotation_y` / `mat4_rotation_y_deg`
- `mat4_rotation_z` / `mat4_rotation_z_deg`
- `mat4_rotation` / `mat4_rotation_deg`

## Curves

`include/vecmat/curve.h`. `t` is not clamped. `0` and `1` are the segment
ends. Easing stays the 1-D remap; these functions evaluate a position.

One-segment curves, scalar and on `vector2` / `vector3`:

- `vm_bezier2` / `vec2_bezier2` / `vec3_bezier2` — quadratic Bézier
- `vm_bezier3` / `vec2_bezier3` / `vec3_bezier3` — cubic Bézier
- `vm_hermite` / `vec2_hermite` / `vec3_hermite` — cubic Hermite
- `vm_catmull_rom` / `vec2_catmull_rom` / `vec3_catmull_rom` — uniform Catmull-Rom

Polyline arc-length on caller-owned points: `vm_polyline_length`,
`vm_polyline_sample`. One cubic knot span: `vm_knot_cubic`,
`vec2_knot_cubic`, `vec3_knot_cubic`.

A multi-span path reads caller-owned points or a knot vector and does not
copy them (`vm_path`, `vm_path_kind`, `vm_path_eval`, `vm_path_length`,
`vm_path_sample`). `VM_PATH_POINTS` is a uniform Catmull-Rom through the
points. `VM_PATH_KNOTS` is a cubic B-spline on the knots and the points as
controls.
