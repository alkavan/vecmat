// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_SPECTRAL_H
#define VECMAT_SPECTRAL_H

/**
 * @file
 * @brief Dense spectral primitives.
 * @ingroup vecmat_extras
 *
 * Matrix-vector products (`vm_matvec`, `vm_gemv`, `vm_symv`), rank-1 updates
 * (`vm_ger`, `vm_syr`), triangular solve (`vm_trsv`), symmetric eigensolve
 * (`vm_syev`, `vm_syev_topk`), unnormalized graph Laplacian, and
 * nearest-neighbor spacing (`vm_nn_spacing_mean`, `vm_nn_spacing_hist`,
 * `vm_pair_correlation`).
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Dense matrix-vector product `y = A x`.
 *
 * `A` is `rows × cols`. `x` has length `cols`, `y` has length `rows`.
 *
 * @param y Output vector.
 * @param A Input matrix.
 * @param x Input vector.
 */
VEC_API void vm_matvec(vm_float_t *y, const vm_mat *A, const vm_float_t *x);

/**
 * @brief `y = alpha * op(A) * x + beta * y`.
 *
 * `A` is column-major. `trans` false uses `A` (`x` length `cols`, `y` length
 * `rows`). `trans` true uses `Aᵀ` (`x` length `rows`, `y` length `cols`).
 * A null pointer, or a matrix with a non-positive dimension, does not read
 * or write. `beta == 0` does not read `y`, so a NaN already in `y` is
 * replaced. `alpha == 0` does not read `x`. `y` may exactly alias `x` when
 * the buffer is long enough for both lengths; a partial overlap is caller
 * error. The exact-alias case allocates one temporary and frees it.
 * Allocation failure leaves `y` unchanged. When the inner length is at
 * least 16, the product may use a register-blocked SIMD kernel.
 * `vm_matvec` stays the no-transpose, `alpha = 1`, `beta = 0` path.
 *
 * @param y Output. Length is `rows`, or `cols` when `trans` is true.
 * @param alpha Scale on `op(A) x`.
 * @param A Matrix. Not modified.
 * @param x Input. May exactly alias `y`.
 * @param beta Scale on the incoming `y`. Zero skips the read.
 * @param trans True to apply `Aᵀ`.
 */
VEC_API void vm_gemv(vm_float_t *y, vm_float_t alpha, const vm_mat *A, const vm_float_t *x,
                     vm_float_t beta, bool trans);

/**
 * @brief Rank-1 update `A += alpha * x * yᵀ`.
 *
 * `x` has length `A->rows` and `y` has length `A->cols`. `x` may exactly
 * alias `y`. `A` must not overlap either vector. No allocation. `alpha == 0`
 * or an empty matrix does not read `x` or `y` and does not write `A`.
 *
 * @param A Matrix updated in place.
 * @param alpha Scale on the outer product.
 * @param x Left vector, length `rows`.
 * @param y Right vector, length `cols`.
 */
VEC_API void vm_ger(vm_mat *A, vm_float_t alpha, const vm_float_t *x, const vm_float_t *y);

/**
 * @brief Symmetric rank-1 update `A += alpha * x * xᵀ`.
 *
 * Only the lower triangle of `A` is written. `A` must be square. `x` has
 * length `A->rows`. `A` must not overlap `x`. No allocation. `alpha == 0`
 * or an empty matrix does not read `x` and does not write `A`.
 *
 * @param A Symmetric matrix updated in place. Lower triangle only.
 * @param alpha Scale on the outer product.
 * @param x Vector, length `rows`.
 */
VEC_API void vm_syr(vm_mat *A, vm_float_t alpha, const vm_float_t *x);

/**
 * @brief Solve a triangular system `op(A) x = b`.
 *
 * `x` holds `b` on entry and the solution on success. `lower` true reads
 * the lower triangle; false reads the upper. `trans` true uses `Aᵀ`.
 * `unit` true treats the diagonal as 1 and does not read it. Only the
 * selected triangle is read. `A` must be square. No-transpose updates
 * use a contiguous column `vm_axpy`. Transpose updates use a
 * left-looking contiguous column `vm_dot`. `vm_lu_solve` and
 * `vm_chol_solve` stay the factored dense solves.
 *
 * A null pointer, a non-square, or a non-unit diagonal whose absolute
 * value is at most `n * VECMAT_EPSILON * max|diag|` returns false. On
 * that failure `x` may already have been overwritten.
 *
 * @param A Triangular matrix. Not modified.
 * @param x Right-hand side on entry, solution on success. Length `rows`.
 * @param lower True to read the lower triangle.
 * @param trans True to apply `Aᵀ`.
 * @param unit True to treat the diagonal as 1.
 *
 * @return true when `x` holds the solution.
 */
VEC_API bool vm_trsv(const vm_mat *A, vm_float_t *x, bool lower, bool trans, bool unit);

/**
 * @brief Symmetric matrix-vector product.
 *
 * Only the lower triangle of `A` is read. `A` must be square.
 *
 * @param y Output vector.
 * @param A Symmetric matrix (lower triangle used).
 * @param x Input vector.
 */
VEC_API void vm_symv(vm_float_t *y, const vm_mat *A, const vm_float_t *x);

/**
 * @brief Symmetric real eigenvalue decomposition.
 *
 * Reduces `A` to tridiagonal form with Householder reflectors, then
 * diagonalizes that tridiagonal with implicit QL. The lower triangle of
 * `A` is the input; the upper triangle is ignored. On success,
 * eigenvalues are written in descending order. Eigenvector columns are
 * written to `V` if non-NULL (`V` must be `n × n`). `A` is overwritten.
 *
 * @param A Symmetric matrix, overwritten on success.
 * @param eigenvalues Output eigenvalues (length `n`), descending.
 * @param V Optional `n × n` eigenvector matrix (columns).
 *
 * @return True on success. False on a non-square matrix, a bad `V`,
 *         allocation failure, or a QL step that does not converge.
 */
VEC_API bool vm_syev(vm_mat *A, vm_float_t *eigenvalues, vm_mat *V);

/**
 * @brief Unnormalized graph Laplacian `L = D − A`.
 *
 * From a dense symmetric adjacency matrix `A`. `L` is allocated or resized
 * as needed.
 *
 * @param L Output Laplacian.
 * @param A Symmetric adjacency (non-negative entries expected).
 *
 * @return true on success.
 */
VEC_API bool vm_laplacian(vm_mat *L, const vm_mat *A);

/**
 * @brief Top-k eigenvectors of a symmetric matrix.
 *
 * Thin wrapper around `vm_syev`. Eigenvalues descending. `eigenvectors` is
 * `n × k` on success.
 *
 * @param A Symmetric matrix (not overwritten).
 * @param k Number of leading eigenpairs (`1 ≤ k ≤ n`).
 * @param eigenvalues Output eigenvalues (length `k`).
 * @param eigenvectors Output `n × k` eigenvectors (columns).
 *
 * @return true on success.
 */
VEC_API bool vm_syev_topk(const vm_mat *A, int k,
                          vm_float_t *eigenvalues, vm_mat *eigenvectors);

/**
 * @brief Mean nearest-neighbor spacing of an ascending spectrum.
 *
 * Returns the mean of `eigenvalues[i + 1] - eigenvalues[i]`. The buffer is
 * not sorted and nothing is allocated. A null pointer, `n < 2`, a non-finite
 * value, a descent, a non-finite sum, or zero mean returns NaN.
 *
 * @param eigenvalues Ascending eigenvalues, length `n`.
 * @param n Number of eigenvalues.
 *
 * @return Mean spacing, or NaN on bad input.
 */
VEC_API vm_float_t vm_nn_spacing_mean(const vm_float_t *eigenvalues, int n);

/**
 * @brief Raw histogram of nearest-neighbor spacings divided by their mean.
 *
 * Each gap is divided by `vm_nn_spacing_mean`. Bin `i` covers
 * `[s_min + i w, s_min + (i + 1) w)` with `w = (s_max - s_min) / bins`.
 * The last bin also includes `s_max`. Counts are raw, not a density.
 * A spacing outside `[s_min, s_max]` is skipped. The caller owns `hist`.
 * Nothing is allocated and the spectrum is not sorted.
 *
 * A null pointer, `n < 2`, a non-finite eigenvalue, a descent, a mean that
 * is not finite and positive, `bins <= 0`, or `s_min >= s_max` returns false
 * and does not write `hist`.
 *
 * @param eigenvalues Ascending eigenvalues, length `n`.
 * @param n Number of eigenvalues.
 * @param s_min Inclusive left edge of the first bin. Must be less than `s_max`.
 * @param s_max Inclusive right edge of the last bin.
 * @param hist Output counts, length `bins`. Overwritten on success.
 * @param bins Number of bins. Must be positive.
 *
 * @return true when `hist` holds counts.
 */
VEC_API bool vm_nn_spacing_hist(const vm_float_t *eigenvalues, int n,
                                vm_float_t s_min, vm_float_t s_max,
                                vm_float_t *hist, int bins);

/**
 * @brief Coarse pair correlation at unfolded distance `s`.
 *
 * Positions are unfolded by the global mean spacing, `ξ_i = λ_i / mean`.
 * Counts unordered pairs whose unfolded distance lies in
 * `[s - 0.25, s + 0.25)` and returns `count / (n * 0.5)`. The window is
 * fixed. A Poisson spectrum is near 1. This is not a literature `R_2`
 * estimator. Local unfolding is not done. Nothing is allocated and the
 * spectrum is not sorted.
 *
 * A null pointer, `n < 2`, a non-finite eigenvalue, a descent, a mean that
 * is not finite and positive, or `s < 0` returns NaN. A non-finite `s`
 * returns NaN.
 *
 * @param eigenvalues Ascending eigenvalues, length `n`.
 * @param n Number of eigenvalues.
 * @param s Center of the unfolded window. Negative is rejected.
 *
 * @return `count / (n * 0.5)`, or NaN on bad input.
 */
VEC_API vm_float_t vm_pair_correlation(const vm_float_t *eigenvalues, int n,
                                       vm_float_t s);

#endif /* VECMAT_SPECTRAL_H */
