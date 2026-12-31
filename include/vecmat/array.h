// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_ARRAY_H
#define VECMAT_ARRAY_H

/**
 * @file
 * @brief Scalar loops on contiguous `vm_float_t` buffers, including
 * `vm_axpy`, `vm_scal`, `vm_copy`, `vm_iamax`, `vm_nrm2`, and `vm_asum`.
 * @ingroup vecmat_extras
 *
 * These rules apply to every function in this file. `n <= 0` reads and
 * writes nothing; null pointers are then allowed. For `n > 0` the pointers
 * must be non-null and address `n` elements. An output may exactly alias
 * an input; a partial overlap is caller error. No allocation.
 *
 * Exception: `vm_array_silu` returns false on a null pointer or `n <= 0`
 * and does not write.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief `res[i] = a[i] + b[i]`.
 *
 * One rounding. Finite results are within 1 ULP of the correctly rounded sum.
 *
 * @param res Output; length `n`. May exactly alias `a` or `b`.
 * @param a   Left input; length `n`.
 * @param b   Right input; length `n`.
 * @param n   Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_array_add(vm_float_t *res, const vm_float_t *a,
                          const vm_float_t *b, int n);

/**
 * @brief `res[i] = a[i] - b[i]`.
 *
 * One rounding. Finite results are within 1 ULP of the correctly rounded difference.
 *
 * @param res Output; length `n`. May exactly alias `a` or `b`.
 * @param a   Left input; length `n`.
 * @param b   Right input; length `n`.
 * @param n   Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_array_sub(vm_float_t *res, const vm_float_t *a,
                          const vm_float_t *b, int n);

/**
 * @brief `res[i] = a[i] * b[i]`.
 *
 * One rounding. Finite results are within 1 ULP of the correctly rounded product.
 *
 * @param res Output; length `n`. May exactly alias `a` or `b`.
 * @param a   Left input; length `n`.
 * @param b   Right input; length `n`.
 * @param n   Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_array_mul(vm_float_t *res, const vm_float_t *a,
                          const vm_float_t *b, int n);

/**
 * @brief `res[i] = a[i] / b[i]`.
 *
 * One rounding. Finite results are within 1 ULP of the correctly rounded
 * quotient. Division by zero follows IEEE (finite nonzero → signed inf,
 * `0/0` → NaN).
 *
 * @param res Output; length `n`. May exactly alias `a` or `b`.
 * @param a   Dividend; length `n`.
 * @param b   Divisor; length `n`.
 * @param n   Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_array_div(vm_float_t *res, const vm_float_t *a,
                          const vm_float_t *b, int n);

/**
 * @brief `res[i] = fma(a[i], b[i], c[i])`.
 *
 * One rounding, through `VECMAT_FMA` (`fma` / `fmaf`). This is not a license
 * to contract other expressions. Finite results are within 1 ULP of the
 * correctly rounded fused operation.
 *
 * @param res Output; length `n`. May exactly alias `a`, `b`, or `c`.
 * @param a   Factor; length `n`.
 * @param b   Factor; length `n`.
 * @param c   Addend; length `n`.
 * @param n   Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_array_fma(vm_float_t *res, const vm_float_t *a,
                          const vm_float_t *b, const vm_float_t *c, int n);

/**
 * @brief `y[i] += alpha * x[i]`.
 *
 * A multiply, then an add. Not a fused multiply-add. `x` may exactly alias
 * `y`. For finite inputs the forward error is at most
 * 8 eps × `(|y_old| + |alpha * x|)`.
 *
 * @param y     Input and output; length `n`.
 * @param alpha Scale applied to `x`.
 * @param x     Input; length `n`. May exactly alias `y`.
 * @param n     Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_axpy(vm_float_t *y, vm_float_t alpha, const vm_float_t *x, int n);

/**
 * @brief `x[i] *= alpha`.
 *
 * `alpha == 1` still writes. `n <= 0` or a null `x` is a no-op.
 *
 * @param x     Input and output; length `n`.
 * @param alpha Scale applied to `x`.
 * @param n     Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_scal(vm_float_t *x, vm_float_t alpha, int n);

/**
 * @brief `y[i] = x[i]`.
 *
 * `y` may exactly alias `x`. A partial overlap is caller error.
 * `n <= 0` or a null pointer is a no-op.
 *
 * @param y Output; length `n`. May exactly alias `x`.
 * @param x Input; length `n`.
 * @param n Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_copy(vm_float_t *y, const vm_float_t *x, int n);

/**
 * @brief Index of the first maximum `|x[i]|`.
 *
 * The index is 0-based. A NaN is skipped. An infinity is larger than every
 * finite value. Ties keep the earlier index. `n <= 0`, a null `x`, or an
 * all-NaN buffer returns `-1` and does not read past a missing pointer.
 *
 * @param x Input; length `n`.
 * @param n Element count.
 *
 * @return 0-based index, or `-1` when no finite or infinite value was seen.
 */
VEC_API int vm_iamax(const vm_float_t *x, int n);

/**
 * @brief Euclidean norm of `x`, scaled so a finite result does not overflow early.
 *
 * `n <= 0` or a null `x` returns `+0` and does not read. A NaN in `x`
 * returns a NaN. An infinity returns `+inf`. Finite values in a safe
 * exponent band may use a SIMD sum of squares. Any other input uses the
 * scaled loop. No allocation.
 *
 * @param x Input; length `n`.
 * @param n Element count.
 *
 * @return `sqrt(sum x[i]^2)`, or `+0` when `n <= 0`.
 */
VEC_API vm_float_t vm_nrm2(const vm_float_t *x, int n);

/**
 * @brief Sum of absolute values, Neumaier compensated.
 *
 * `n <= 0` or a null `x` returns `+0` and does not read. SIMD takes the
 * absolute value of a block and Neumaier-combines the block sums. No
 * allocation.
 *
 * @param x Input; length `n`.
 * @param n Element count.
 *
 * @return Compensated `sum |x[i]|`, or `+0` when `n <= 0`.
 */
VEC_API vm_float_t vm_asum(const vm_float_t *x, int n);

/**
 * @brief `res[i] = 1 / sqrt(x[i])`.
 *
 * Strict reciprocal square root. The SIMD path uses hardware `sqrt` then
 * `div` (not an estimate). `+0` → `+inf`, `−0` → `−inf`, `+inf` → `+0`, a
 * negative nonzero (including `−inf`) → NaN, and a NaN stays a NaN. Positive
 * finite normals whose reciprocal square root is finite are within 2 ULP of
 * the correctly rounded value. `res` may exactly alias `x`.
 *
 * @param res Output; length `n`.
 * @param x   Input; length `n`.
 * @param n   Element count. `n <= 0` is a no-op.
 */
VEC_API void vm_rsqrt_array(vm_float_t *res, const vm_float_t *x, int n);

/**
 * @brief `y[i] = x[i] * sigmoid(x[i])`.
 *
 * `sigmoid(x) = 1 / (1 + exp(-x))`, evaluated with `VECMAT_EXP`. The
 * reciprocal is one rounding, then the multiply is another. `y` may
 * exactly alias `x`. A partial overlap is caller error. No allocation.
 *
 * A null pointer or `n <= 0` returns false and does not write `y`.
 *
 * On a finite input, the result differs from the same steps in IEEE-754
 * double by less than `16 * VECMAT_EPSILON * (1 + |x|)` absolute.
 * `+inf` stays `+inf`. `-inf` and a NaN yield a NaN.
 *
 * @param y Output; length `n`. May exactly alias `x`. Unchanged on failure.
 * @param x Input; length `n`.
 * @param n Element count. `n <= 0` is a failure.
 *
 * @return false when a pointer or the count is invalid.
 */
VEC_API bool vm_array_silu(vm_float_t *y, const vm_float_t *x, int n);

#endif /* VECMAT_ARRAY_H */
