# Numerics extras

Scientific work defines `VECMAT_USE_F64` before the include. `-DVECMAT_USE_F64=ON`
does that for this build's tests and benchmarks; it does not drop `name32`.

Heap matrices, GEMM, reductions, softmax, RMSNorm, sparse solvers,
integrators, and the scientific helpers below use that translation unit's
float width. Clip-space helpers and curves are on this page as well.

## Strict math

By default AVX2 / AVX-512 / NEON / SVE / SVE2 kernels use FMA; scalar does
not. Last bits may differ. Set `-DVECMAT_STRICT_MATH=ON` for bit-identical
results across all backends on the fixed-size kernels (`mat2` / `mat3` /
`mat4` multiply, `mat3_mul_vec3`, `mat4_mul_vec*`, `quat_mul`, `vec4_lerp`).
The same flag compiles non-MSVC builds with contraction off, so `vec3_cross`,
`vec3_dot`, and `mat4_determinant` stay unfused. The flag is compile-time
only. Fast FMA remains the default. Larger GEMM, reductions, and solvers
stay best-effort even in strict mode. `vec4_normalize` / `quat_normalize`
keep their existing ISA schedules.

## GEMM

Dense multiply `C = alpha * op(A) * op(B) + beta * C`. Row-major and
column-major layouts. Vecmat GEMM is a packed multiply for this library,
not a BLAS.

- `vm_gemm` / `vm_gemm_ref` / `vm_gemm_ex` (optional bias and/or ReLU)
- `vm_gemm_batch` / `vm_gemm_strided_batch` (a shared `B` is reused)
- `vm_im2col` unfolds an NCHW image into a GEMM-ready panel

Cap threads with `vm_gemm_set_threads(n)` or `VECMAT_GEMM_THREADS`.
`vm_gemm_tile_select` forces a packed tile; `(0, 0)` restores the automatic
choice. `vm_gemm_blocking_set` changes the panel sizes and the packed-A
reuse ceiling; `(0, 0, 0, 0)` restores the defaults. An unavailable tile
or an out-of-range block size is rejected, and the previous choice stays.
Tile shapes are in [Modules](modules.md) and [Fast path](fast-path.md).

fp16 and bf16 are optional widths, off by default. See
[IEEE binary16](fp16.md) and [bfloat16](bf16.md).

Column-major `C = A * B` for square panels:

```c
vm_gemm(C, n, A, n, B, n, n, n, n,
        1.0f, 0.0f, false, false, VM_LAYOUT_COL_MAJOR);
```

## Contiguous arrays

Length-`n` buffers. `n <= 0` does not read, except `vm_array_silu`, which
returns false. An elementwise result may exactly alias an input.

- `vm_array_add`, `vm_array_sub`, `vm_array_mul`, `vm_array_div`, `vm_array_fma`, `vm_axpy`
- `vm_scal` is `x[i] *= alpha`. `vm_copy` is `y[i] = x[i]`.
- `vm_iamax` is the 0-based index of the first maximum `|x[i]|`. A NaN is skipped. Empty or all-NaN returns `-1`.
- `vm_array_silu` is elementwise `y = x * sigmoid(x)`.
- `vm_nrm2` is the Euclidean norm, scaled so a finite result does not overflow early.
- `vm_asum` is a compensated sum of absolute values.
- `vm_rsqrt_array` is `1 / sqrt(x)` per element.
- `vm_dot` is the uncompensated product. `vm_dot_compensated` is the accurate path. Small `vec2` / `vec3` / `vec4` dots stay on those types.
- `vm_sum_compensated`, `vm_sum_f32f64`, `vm_dot_f32f64`. The mixed-width names stay unsuffixed and are not remapped with `VECMAT_USE_F64`.
- `vm_array_minmax` ignores NaNs. The minimum of `±0` is `−0` and the maximum is `+0`.
- `vm_periodic_delta_ortho` is the orthorhombic minimum image of `a − b` on `vector3` arrays, in `[-L/2, L/2]`.
- `vm_wrap_ortho` folds a `vector3` array into `[0, L)`.

## Softmax

Row-major. The last dimension is the contiguous row. CPU, f32 and f64.

`vm_softmax` writes `rows` independent rows of `cols`. Pass temperature 1
when the logits stay unscaled. `vm_softmax_causal` is the square case: on
row `i`, column `j > i` is written as `+0`.

A bad pointer, a non-positive size, or a temperature that is not greater
than 0 returns false and does not write. The output may exactly alias the
input.

```c
vm_float_t y[6];
const vm_float_t x[6] = { 0.0f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f };
const bool ok = vm_softmax(y, x, 2, 3, 1.0f);
```

## RMSNorm

Row-major. Forward only. CPU, f32 and f64.

`vm_rmsnorm` normalizes each row of `cols`:

`y = (v / sqrt(mean(v^2) + epsilon)) * w`

`v` is `x`, or `x + residual` when `residual` is set. `w` NULL skips the
scale. `residual` NULL skips the fused add. `y` may exactly alias `x`.

A bad pointer, a non-positive size, or an epsilon that is not greater
than 0 returns false and does not write.

```c
vm_float_t y[6];
const vm_float_t x[6] = { 1.0f, 2.0f, 3.0f, 0.0f, 1.0f, -1.0f };
const vm_float_t w[3] = { 1.0f, 0.5f, 2.0f };
const bool ok = vm_rmsnorm(y, x, w, NULL, NULL, 2, 3, 1.0e-5f);
```

## SoA geometry

`vm_soa3` / `vm_csoa3` are borrowed views of three unit-stride component
arrays. They carry no size or ownership. The component arrays must not
overlap.

- `vm_soa3_dot`
- `vm_soa3_cross`
- `vm_soa3_length_squared`
- `vm_soa3_distance_squared`

`n <= 0` is a no-op. The same four calls are device queue ops, one buffer
per component. See [Devices](device.md).

## Dense linear algebra

Heap `vm_mat` is M×N, column-major. LU with partial pivoting, Householder
QR, thin one-sided Jacobi SVD, and Cholesky. LU returns false on a
singular matrix. Cholesky returns false when the matrix is not SPD. QR
factorization still succeeds on a rank-deficient matrix; `vm_qr_solve`
returns false when an R diagonal is tiny. SVD returns true and writes 0
for a singular value below the cutoff. Integer `matNi_inverse` is
truncated.

`vm_tridiag_solve` solves a tridiagonal system from three caller-owned
diagonals. No pivoting. A tiny pivot returns false.

`vm_band_solve` solves a banded system from packed column-major storage
with leading dimension `kl + ku + 1`. Entry `A(i, j)` lives at
`ab[j * (kl + ku + 1) + (ku + i - j)]`. No pivoting.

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

## 3×3 factorizations

- `mat3_inverse_ok` returns false on a singular matrix.
- `mat3_sym_eigen` is the analytical symmetric 3×3 eigensolve. Eigenvalues are sorted ascending. Eigenvectors are optional.
- `mat3_polar` is `F = R U`. A reflection is a failure.

## Dense spectral primitives

| Name | Formula | Description |
| -------------- | ---------------------------------- | ----------------------------------------------------------------------- |
| `vm_matvec` | | Dense matvec. |
| `vm_symv` | | Dense symmetric matvec. Reads the lower triangle. |
| `vm_gemv` | `y = alpha * op(A) * x + beta * y` | General dense matvec. |
| `vm_ger` | `A += alpha * x * yᵀ` | Rank-1 update. |
| `vm_syr` | `A += alpha * x * xᵀ` | Symmetric rank-1 update. Lower triangle only. |
| `vm_trsv` | | Triangular solve. LU and Cholesky stay the factored dense solves. |
| `vm_syev` | | Householder tridiagonalization and implicit QL, eigenvalues descending. |
| `vm_laplacian` | `L = D − A` | Unnormalized graph Laplacian. |
| `vm_syev_topk` | | Leading k eigenpairs. |

## Uniform, normal, and Gaussian ensembles

CPU, f32 and f64. The caller owns the `vm_rng`. The same seed yields the
same bits on every IEEE-754 platform. Seed 0 is valid.

- `vm_uniform` — one open uniform
- `vm_normal` — one N(0, 1)
- `vm_goe` — square GOE matrix. Diagonal N(0, 2). Off-diagonal N(0, 1).
- `vm_gue` — real and imaginary parts of a GUE matrix. Diagonal real N(0, 1), diagonal imag 0. Off-diagonal real and imag each N(0, 1/2).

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

Complex transform. CPU, f32 and f64. In-place. Caller-owned buffers.
Real and imaginary parts are two length-`n` buffers.

- `vm_fft` / `vm_ifft` — power-of-two length. The forward transform is unnormalized. The inverse applies the 1/n scale, so a round trip recovers the input within rounding.
- `vm_fft_any` / `vm_ifft_any` — any `n >= 1`. A length that is not a power of two needs workspace from `vm_fft_work_len`.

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

Nearest-neighbor spacing on an ascending eigenvalue buffer. The caller
owns every buffer. The spectrum is used in the order given.

- `vm_nn_spacing_mean` — mean of neighboring gaps
- `vm_nn_spacing_hist` — raw counts of spacings divided by that mean
- `vm_pair_correlation` — coarse pair correlation. A Poisson spectrum is near 1.

Unfolding divides by the global mean spacing.

```c
const vm_float_t ev[] = {0.0f, 1.0f, 3.0f, 6.0f};
const vm_float_t mean = vm_nn_spacing_mean(ev, 4);
vm_float_t hist[4];
const bool ok = vm_nn_spacing_hist(ev, 4, 0.0f, 2.0f, hist, 4);
const vm_float_t pair = vm_pair_correlation(ev, 4, 1.0f);
```

## Lanczos

Real-symmetric eigensolver.

- `vm_lanczos` — caller-supplied matvec
- `vm_lanczos_dense` — reads the lower triangle
- `vm_lanczos_sparse` — CSR operator as stored

`m` is the Krylov length, with `k <= m <= n`. `which` is
`VM_LANCZOS_LARGEST` or `VM_LANCZOS_SMALLEST`. `eigenvectors` NULL skips
the vectors. `info` may be NULL.

## Sparse systems

- `vm_spmat` — square CSR from triplets
- `vm_cscmat` — square CSC from triplets, or from a CSR matrix. `vm_cscmv` is the CSC matvec.
- `vm_spmv`, `vm_cg` (SPD), `vm_bicgstab` (nonsymmetric), restarted `vm_gmres`. `restart <= 0` defaults to `min(n, 30)`.
- Left preconditioners: Jacobi, SSOR, IC(0), ILU(0), AMG. ILU(0) and AMG accept a nonsymmetric matrix. IC(0), ILU(0), and AMG fall back to Jacobi on breakdown.
- `vm_ksp_info` reports `iters`, `rel_res`, `ok`
- Relative residual is `||r|| / max(||b||, ε)`

## Time integration and grid primitives

- `vm_euler_semi`, `vm_verlet`, `vm_rk2` / `vm_rk4`, `vm_rk_adapt`, `vm_rk_implicit`, `vm_ab2`, `vm_cfl_dt`
- `vm_rigid_step` — symplectic Euler on `(x, v, q, ω)`
- `vm_grid_laplacian` — assembled 5-point (2-D) or 7-point (3-D) Laplacian. MAC operators are in [Hydrodynamics](hydro.md).

`vm_rk2` and `vm_rk4` take a fixed step. `vm_rk_adapt` is one
Dormand–Prince 5(4) step: it accepts and writes `y`, or rejects and leaves
`y` unchanged. `dt` is the trial step on entry and the suggested next step
on return. `vm_rk_implicit` is one implicit midpoint step. The caller owns
the Newton workspace and the LU pivot, and supplies the Jacobian of `f`.
`vm_ab2` is one Adams–Bashforth 2 step. The caller owns the previous
derivative and a scratch buffer, and seeds that history before the first
call.

Semi-implicit Euler on one particle. `x`, `v`, and `a` are length `n`.

```c
vm_float_t x[3] = {0.0f, 1.0f, 0.0f};
vm_float_t v[3] = {1.0f, 0.0f, 0.0f};
const vm_float_t a[3] = {0.0f, -9.81f, 0.0f};
vm_euler_semi(x, v, a, 3, 1.0f / 60.0f);
```

## Computer graphics (core)

### Clip-space helpers

Build projection and view matrices for different graphics APIs and depth
conventions. A camera example is in [Matrix usage](matrix-usage.md).

**Perspective projections** — camera frustum matrices (radians; `_deg` if
FOV is in degrees). The unsuffixed `mat4_perspective` /
`mat4_perspective_fov` / `mat4_perspective_infinite` helpers also take
radians. Use `mat4_perspective_deg` (and friends) for degrees:

- `mat4_perspective_clip` / `mat4_perspective_clip_deg`
- `mat4_perspective_rh_no` / `mat4_perspective_rh_no_deg`
- `mat4_perspective_rh_zo` / `mat4_perspective_rh_zo_deg`
- `mat4_perspective_lh_zo` / `mat4_perspective_lh_zo_deg`
- `mat4_perspective_lh_no` / `mat4_perspective_lh_no_deg`

**Orthographic projections** — parallel projection matrices from frustum
bounds:

- `mat4_ortho_clip`
- `mat4_ortho_rh_no`
- `mat4_ortho_rh_zo`
- `mat4_ortho_lh_zo`
- `mat4_ortho_lh_no`

**Look-at view matrices** — world-to-view transforms from eye, target, and
up:

- `mat4_look_at_clip`
- `mat4_look_at_rh`
- `mat4_look_at_lh`

**Look-from-direction view matrices** — the same basis as look-at, with a
direction instead of a target point:

- `mat4_look_from_dir` / `mat4_look_from_dir_clip`
- `mat4_look_from_dir_rh` / `mat4_look_from_dir_lh`
- `quat_look` / `quat_look_clip` — orientation whose local −Z (RH) or +Z (LH) aims along the direction
- `quat_from_to` — shortest rotation taking one vector onto another

**Infinite / reverse-Z projections** — infinite far plane, optionally with
reversed depth (near → 1, infinity → 0 on ZO):

- `mat4_perspective_infinite` stays historic OpenGL `RH_NO`
- `mat4_perspective_infinite_clip` — infinite and any clip convention (`*_ZO` is infinite and zero-to-one)
- `mat4_infinite_reverse_z` — modern-engine preset: infinite + RH + ZO + reversed depth
- `mat4_infinite_reverse_z_clip` — same mapping for the other clip conventions

**Viewport, world ↔ window** — NDC to a pixel box and back. Geometric
`vec3_project` (onto a direction) is unchanged:

- `mat4_viewport` / `mat4_viewport_depth`
- `vec3_world_to_window` / `vec3_window_to_world`
- `vec3_world_to_window_clip` / `vec3_window_to_world_clip`

**Frustum planes** — six planes of an existing `projection * view` matrix.
Inside each plane is `ax + by + cz + d >= 0`. Order is left, right,
bottom, top, near, far. Pass the same `vm_clip_t` the projection was built
with (`*_NO` keeps near at `z = -w`, `*_ZO` keeps near at `z = 0`).
`normalize` makes `(a, b, c)` a unit normal.

- `mat4_frustum_planes` / `mat4_frustum_planes_ptr`
- `vm_frustum_contains` — point test, boundary counts as inside
- `vm_frustum_aabb` — `VM_FRUSTUM_INSIDE`, `VM_FRUSTUM_CROSSING`, or `VM_FRUSTUM_OUTSIDE`

**Affine inverse and normal matrices** — skip the 4×4 adjugate when the
transform is `[A t; 0 1]`:

- `mat4_inverse_affine` — invert the 3×3 linear part and apply it to the translation
- `mat3_normal` / `mat4_normal` — inverse-transpose of the 3×3 for transforming normals

**Clip conventions** — handedness + depth range selectors used by the
`*_clip` helpers:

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
(`mat4_rotation` / `mat4_rotation_x` / `mat4_rotation_y` /
`mat4_rotation_z`).

**Use `*_deg` or `VM_DEG(...)` when the angle is in degrees:**

- `mat4_rotation_x` / `mat4_rotation_x_deg`
- `mat4_rotation_y` / `mat4_rotation_y_deg`
- `mat4_rotation_z` / `mat4_rotation_z_deg`
- `mat4_rotation` / `mat4_rotation_deg`

## Curves

One-segment curves leave `t` unclamped. `0` and `1` are the ends, and
values outside that range continue the curve. Easing stays the 1-D remap;
these functions evaluate a position. See [Easing](easing.md).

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
points, with `t = 0` at the first point and `t = 1` at the last.
`VM_PATH_KNOTS` is a cubic B-spline on the knots and the points as
controls; `t` is the knot-vector parameter.
