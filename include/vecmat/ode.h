// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_ODE_H
#define VECMAT_ODE_H

/**
 * @file
 * @brief Time integrators, rigid-body helpers, and the regular grid. Primitives, not a simulator.
 * @ingroup vecmat_extras
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Semi-implicit Euler: `v += a dt`, then `x += v dt`.
 *
 * @param x  Position vector (in/out); length `n`.
 * @param v  Velocity vector (in/out); length `n`.
 * @param a  Acceleration vector; length `n`.
 * @param n  State dimension.
 * @param dt Timestep.
 */
VEC_API void vm_euler_semi(vm_float_t *x, vm_float_t *v, const vm_float_t *a, int n, vm_float_t dt);

/**
 * @brief Velocity Verlet with an acceleration callback.
 *
 * Uses the incoming `a` at `x`, advances `x`, re-evaluates `acc`, then
 * completes the velocity half-kick.
 *
 * @param acc Acceleration callback `acc(x, a, ctx)`.
 * @param x   Position vector (in/out); length `n`.
 * @param v   Velocity vector (in/out); length `n`.
 * @param a   Acceleration vector (in/out); length `n`.
 * @param n   State dimension.
 * @param dt  Timestep.
 * @param ctx User context passed to `acc`.
 */
VEC_API void vm_verlet(vm_acc_fn acc, vm_float_t *x, vm_float_t *v, vm_float_t *a, int n, vm_float_t dt, void *ctx);

/**
 * @brief Explicit midpoint RK2 for `y' = f(y)`.
 *
 * @param f   ODE right-hand side `f(y, dy, ctx)`.
 * @param y   State vector (in/out); length `n`.
 * @param n   State dimension.
 * @param dt  Timestep.
 * @param ctx User context passed to `f`.
 */
VEC_API void vm_rk2(vm_ode_fn f, vm_float_t *y, int n, vm_float_t dt, void *ctx);

/**
 * @brief Classic RK4 for `y' = f(y)`.
 *
 * @param f   ODE right-hand side `f(y, dy, ctx)`.
 * @param y   State vector (in/out); length `n`.
 * @param n   State dimension.
 * @param dt  Timestep.
 * @param ctx User context passed to `f`.
 */
VEC_API void vm_rk4(vm_ode_fn f, vm_float_t *y, int n, vm_float_t dt, void *ctx);

/**
 * @brief One Dormand–Prince 5(4) step with accept or reject.
 *
 * Advances `y` with the fifth-order solution when the weighted RMS of the
 * embedded error is at most 1. The scale on component `i` is
 * `atol + rtol * max(|y_i|, |y5_i|)`. On reject, `y` is unchanged.
 * `dt` is the trial step on entry and the suggested next step on return.
 * The suggestion uses exponent `1/5`, safety `0.9`, and clamps the factor
 * to `[0.2, 5]` on accept and `[0.2, 1]` on reject. A zero error grows the
 * step by the accept cap. `atol` must be positive and `rtol` non-negative.
 *
 * @param f    ODE right-hand side `f(y, dy, ctx)`.
 * @param y    State vector (in/out); length `n`. Unchanged when rejected.
 * @param n    State dimension.
 * @param dt   Trial timestep (in/out). Suggested next step on return.
 * @param atol Absolute tolerance. Must be positive.
 * @param rtol Relative tolerance. Must be non-negative.
 * @param ctx  User context passed to `f`.
 *
 * @return `true` if the step was accepted, `false` on reject or invalid input.
 */
VEC_API bool vm_rk_adapt(vm_ode_fn f, vm_float_t *y, int n, vm_float_t *dt,
                         vm_float_t atol, vm_float_t rtol, void *ctx);

/**
 * @brief One implicit midpoint step for `y' = f(y)`.
 *
 * Solves `z = y + (dt / 2) f(z)` by Newton, then writes `y := 2z − y`.
 * This is the one-stage Gauss method, order 2. `jac` fills the
 * column-major Jacobian of `f`. `work` holds `n * n + 3 * n` floats:
 * the Jacobian, the residual, the Newton increment, and the midpoint.
 * `pivot` holds `n` ints for LU. Newton starts from the explicit
 * half-step `z = y + (dt / 2) f(y)` and takes at most 16 iterations.
 * Convergence is `max|δ_i| ≤ 64 * VECMAT_EPSILON * (1 + max|z_i|)`.
 * `dt == 0` leaves `y` unchanged. On failure `y` is unchanged. `work`
 * and `pivot` may already have been overwritten. No allocation.
 *
 * @param f     ODE right-hand side `f(y, dy, ctx)`.
 * @param jac   Jacobian `jac(y, J, ctx)`. Column-major `n × n`.
 * @param y     State vector (in/out); length `n`. Unchanged on failure.
 * @param n     State dimension.
 * @param dt    Timestep.
 * @param ctx   User context passed to `f` and `jac`.
 * @param work  Caller-owned workspace; length `n * n + 3 * n`.
 * @param pivot Caller-owned LU permutation; length `n`.
 *
 * @return `true` on success, `false` on invalid input or Newton failure.
 */
VEC_API bool vm_rk_implicit(vm_ode_fn f, vm_ode_jac_fn jac, vm_float_t *y, int n,
                            vm_float_t dt, void *ctx, vm_float_t *work, int *pivot);

/**
 * @brief One Adams–Bashforth 2 step for `y' = f(y)`.
 *
 * `y := y + dt * (3/2 f(y) − 1/2 fprev)`. `fprev` is the derivative at
 * the previous state, length `n`. On success it is overwritten with
 * `f(y)` at the incoming state, so the next call can reuse it. `work`
 * holds `n` floats for that evaluation. The caller seeds `fprev` before
 * the first call, typically after one starter step. `dt == 0` leaves
 * `y` and `fprev` unchanged. On failure `y` and `fprev` are unchanged.
 * No allocation.
 *
 * @param f     ODE right-hand side `f(y, dy, ctx)`.
 * @param y     State vector (in/out); length `n`. Unchanged on failure.
 * @param fprev Previous derivative (in/out); length `n`.
 * @param work  Caller-owned scratch; length `n`.
 * @param n     State dimension.
 * @param dt    Timestep.
 * @param ctx   User context passed to `f`.
 *
 * @return `true` on success, `false` on invalid input.
 */
VEC_API bool vm_ab2(vm_ode_fn f, vm_float_t *y, vm_float_t *fprev, vm_float_t *work,
                    int n, vm_float_t dt, void *ctx);

/**
 * @brief CFL timestep `dt = cfl * dx / (|u| + ε)`.
 *
 * @param cfl   CFL number (typically in `(0, 1]`).
 * @param dx    Characteristic cell size.
 * @param speed Characteristic speed (e.g. `|u|`).
 *
 * @return Stable timestep estimate.
 */
VEC_API vm_float_t vm_cfl_dt(vm_float_t cfl, vm_float_t dx, vm_float_t speed);

/**
 * @brief 3×3 Cholesky `A = L Lᵀ`. `L` is lower; the upper triangle is zeroed.
 *
 * @param a SPD coefficient matrix.
 * @param L Lower-triangular Cholesky factor (out); upper triangle set to 0.
 *
 * @return `true` on success, `false` if `L` is NULL or `a` is not SPD.
 */
VEC_API bool mat3_chol(matrix3 a, matrix3 *L);

/**
 * @brief Solve the 3×3 SPD system `A x = b` via Cholesky.
 *
 * @param a SPD coefficient matrix.
 * @param b Right-hand side vector.
 * @param x Solution vector (out).
 *
 * @return `true` on success, `false` if `x` is NULL or factorization fails.
 */
VEC_API bool mat3_spd_solve(matrix3 a, vector3 b, vector3 *x);

/**
 * @brief World-frame inertia `I_w = R I_b Rᵀ` from a body tensor and orientation.
 *
 * @param ib  Body-frame inertia tensor.
 * @param q   Orientation quaternion.
 *
 * @return World-frame inertia tensor.
 */
VEC_API matrix3 vm_inertia_world(matrix3 ib, quaternion q);

/**
 * @brief Recover `ω` from angular momentum `L = I ω`.
 *
 * @param I Inertia tensor (same frame as `L`).
 * @param L Angular momentum.
 *
 * @return Angular velocity, or the zero vector if the solve fails.
 */
VEC_API vector3 vm_omega_from_angmom(matrix3 I, vector3 L);

/**
 * @brief Rigid kinetic energy `½ m |v|² + ½ ω · (I ω)`.
 *
 * `I` and `ω` must share a frame.
 *
 * @param mass Mass.
 * @param v    Linear velocity.
 * @param I    Inertia tensor (same frame as `w`).
 * @param w    Angular velocity (same frame as `I`).
 *
 * @return Kinetic energy.
 */
VEC_API vm_float_t vm_rigid_energy(vm_float_t mass, vector3 v, matrix3 I, vector3 w);

/**
 * @brief One symplectic-Euler rigid step.
 *
 * `x`, `v`, `F` are world-frame. `w` and `tau` are body-frame. `I_body` is
 * the body inertia (any SPD 3×3). Orientation is advanced with
 * `quat_integrate`.
 *
 * @param x      World-frame position (in/out).
 * @param v      World-frame linear velocity (in/out).
 * @param q      Orientation quaternion (in/out).
 * @param w      Body-frame angular velocity (in/out).
 * @param F      World-frame force.
 * @param tau    Body-frame torque.
 * @param mass   Mass.
 * @param I_body Body-frame inertia tensor (SPD 3×3).
 * @param dt     Timestep.
 */
VEC_API void vm_rigid_step(vector3 *x, vector3 *v, quaternion *q, vector3 *w, vector3 F,
    vector3 tau, vm_float_t mass, matrix3 I_body, vm_float_t dt);

/**
 * @brief Single-constraint Baumgarte correction along a unit normal.
 *
 * `C` is the signed constraint value (0 at contact). Position is moved by
 * `-beta C n`; velocity by `-gamma C / dt n`.
 *
 * @param x     Position to correct (in/out).
 * @param v     Velocity to correct (in/out).
 * @param n     Unit constraint normal.
 * @param C     Signed constraint value (`0` at contact).
 * @param beta  Position Baumgarte coefficient.
 * @param gamma Velocity Baumgarte coefficient.
 * @param dt    Timestep used for the velocity correction scale.
 */
VEC_API void vm_baumgarte_correct(vector3 *x, vector3 *v, vector3 n, vm_float_t C,
    vm_float_t beta, vm_float_t gamma, vm_float_t dt);

/*******************************************************************************
 * Regular grid (assembled Laplacian)
 ******************************************************************************/

/**
 * @brief Build a 3-D grid descriptor.
 *
 * @param nx Number of cells in x.
 * @param ny Number of cells in y.
 * @param nz Number of cells in z; values `<= 0` are treated as `1`.
 * @param dx Cell spacing in x.
 * @param dy Cell spacing in y.
 * @param dz Cell spacing in z.
 *
 * @return Grid descriptor with the given dimensions and spacing.
 */
VEC_API vm_grid3 vm_grid3_make(int nx, int ny, int nz, vm_float_t dx, vm_float_t dy, vm_float_t dz);

/**
 * @brief Returns the total number of cells in the grid.
 * @param g 3D grid descriptor.
 * @return Total cell count (`nx * ny * nz`), or `0` if `nx` or `ny` is
 *         non-positive or the product does not fit in `int`.
 */
VEC_API int vm_grid_ncells(vm_grid3 g);

/**
 * @brief Compute linear index of a cell in a 3-D grid stored in row-major order.
 *
 * @param g grid dimensions and spacing
 * @param i cell index along x
 * @param j cell index along y
 * @param k cell index along z
 *
 * @return flattened 1-D index of the cell
 */
VEC_API int vm_grid_cell(vm_grid3 g, int i, int j, int k);

/**
 * @brief Assemble the SPD operator `-∇²` on a cell-centered grid.
 *
 * 5-point in 2-D (`nz == 1`), 7-point in 3-D. Dirichlet boundary cells become
 * identity rows. Homogeneous Neumann drops the missing neighbour (singular
 * constant nullspace).
 *
 * @param A  Output sparse matrix; size `vm_grid_ncells(g)`.
 * @param g  Grid dimensions and spacing.
 * @param bc Boundary condition (`VM_BC_DIRICHLET` or `VM_BC_NEUMANN`).
 *
 * @return `true` on success, `false` on invalid input, allocation failure, or
 *         a triplet capacity that does not fit in `int`.
 */
VEC_API bool vm_grid_laplacian(vm_spmat *A, vm_grid3 g, vm_bc_t bc);

/**
 * @brief Lumped acceleration scale \f$a = f / m\f$.
 *
 * Force and acceleration are interleaved, `n` nodes by `dim` components.
 * Mass is per node. `m[i] > 0` is required.
 *
 * @param a Output acceleration; length `n * dim`.
 * @param f Force; length `n * dim`.
 * @param m Mass; length `n`.
 * @param n Number of nodes.
 * @param dim Components per node, 1, 2, or 3.
 *
 * @return false if a pointer is NULL or any mass is non-positive.
 */
VEC_API bool vm_lumped_accel(vm_float_t *a, const vm_float_t *f,
                             const vm_float_t *m, int n, int dim);

/**
 * @brief Rayleigh damping saxpy, \f$f -= \alpha m v + \beta f_{int}\f$.
 *
 * Component-wise over interleaved arrays. `f_int` can be NULL.
 *
 * @param f Force, updated in place; length `n * dim`.
 * @param m Mass; length `n`.
 * @param v Velocity; length `n * dim`.
 * @param f_int Internal force; length `n * dim`, or NULL.
 * @param n Number of nodes.
 * @param dim Components per node, 1, 2, or 3.
 * @param alpha Mass-proportional damping coefficient.
 * @param beta Stiffness-proportional damping coefficient.
 *
 * @return false if a required pointer is NULL.
 */
VEC_API bool vm_rayleigh(vm_float_t *f, const vm_float_t *m, const vm_float_t *v,
                         const vm_float_t *f_int, int n, int dim,
                         vm_float_t alpha, vm_float_t beta);

#endif /* VECMAT_ODE_H */
