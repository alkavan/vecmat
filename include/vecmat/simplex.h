// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_SIMPLEX_H
#define VECMAT_SIMPLEX_H

/**
 * @file
 * @brief A*_n simplex-lattice maps.
 * @ingroup vecmat_extras
 *
 * Skew, unskew, axis rank, and simplex vertices. This is not a noise
 * evaluator: no hash, no gradient table, and no summed sample. A caller
 * writes the radial kernel as `(max(0, r2 - d2))^4 * dot`.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Simplex skew factor `F = (sqrt(n+1) - 1) / n`.
 * @param n Dimension, 2, 3, or 4.
 * @return `F`, or 0 when `n` is outside that range.
 */
VEC_API vm_float_t vm_simplex_skew_factor(int n);

/**
 * @brief Simplex unskew factor `G = (1 - 1/sqrt(n+1)) / n`.
 * @param n Dimension, 2, 3, or 4.
 * @return `G`, or 0 when `n` is outside that range.
 */
VEC_API vm_float_t vm_simplex_unskew_factor(int n);

/**
 * @brief Skew a 2-D point onto the simplex lattice.
 *
 * @see vm_simplex_skew2_ptr
 *
 * @param p Input point.
 * @return Skewed point.
 */
VEC_API vector2 vm_simplex_skew2(vector2 p);

/**
 * @brief Skew a 3-D point onto the simplex lattice.
 *
 * @see vm_simplex_skew3_ptr
 *
 * @param p Input point.
 * @return Skewed point.
 */
VEC_API vector3 vm_simplex_skew3(vector3 p);

/**
 * @brief Skew a 4-D point onto the simplex lattice.
 *
 * @see vm_simplex_skew4_ptr
 *
 * @param p Input point.
 * @return Skewed point.
 */
VEC_API vector4 vm_simplex_skew4(vector4 p);

/**
 * @brief Unskew a 2-D simplex-lattice point.
 *
 * @see vm_simplex_unskew2_ptr
 *
 * @param p Skewed point.
 * @return Unskewed point.
 */
VEC_API vector2 vm_simplex_unskew2(vector2 p);

/**
 * @brief Unskew a 3-D simplex-lattice point.
 *
 * @see vm_simplex_unskew3_ptr
 *
 * @param p Skewed point.
 * @return Unskewed point.
 */
VEC_API vector3 vm_simplex_unskew3(vector3 p);

/**
 * @brief Unskew a 4-D simplex-lattice point.
 *
 * @see vm_simplex_unskew4_ptr
 *
 * @param p Skewed point.
 * @return Unskewed point.
 */
VEC_API vector4 vm_simplex_unskew4(vector4 p);

/**
 * @brief Pointer kernel for `vm_simplex_skew2`.
 *
 * @param res Output. Must not be NULL.
 * @param p Input point.
 */
VEC_API void vm_simplex_skew2_ptr(vector2 *res, const vector2 *p);

/**
 * @brief Pointer kernel for `vm_simplex_skew3`.
 *
 * @param res Output. Must not be NULL.
 * @param p Input point.
 */
VEC_API void vm_simplex_skew3_ptr(vector3 *res, const vector3 *p);

/**
 * @brief Pointer kernel for `vm_simplex_skew4`.
 *
 * @param res Output. Must not be NULL.
 * @param p Input point.
 */
VEC_API void vm_simplex_skew4_ptr(vector4 *res, const vector4 *p);

/**
 * @brief Pointer kernel for `vm_simplex_unskew2`.
 *
 * @param res Output. Must not be NULL.
 * @param p Skewed point.
 */
VEC_API void vm_simplex_unskew2_ptr(vector2 *res, const vector2 *p);

/**
 * @brief Pointer kernel for `vm_simplex_unskew3`.
 *
 * @param res Output. Must not be NULL.
 * @param p Skewed point.
 */
VEC_API void vm_simplex_unskew3_ptr(vector3 *res, const vector3 *p);

/**
 * @brief Pointer kernel for `vm_simplex_unskew4`.
 *
 * @param res Output. Must not be NULL.
 * @param p Skewed point.
 */
VEC_API void vm_simplex_unskew4_ptr(vector4 *res, const vector4 *p);

/**
 * @brief Rank 2-D fractional coordinates in decreasing order.
 *
 * Ties keep `x` before `y`. A null `order` writes nothing.
 *
 * @param f Fractional skewed coordinates.
 * @param order Output axis indices, largest first.
 */
VEC_API void vm_simplex_rank2(vector2 f, int order[2]);

/**
 * @brief Rank 3-D fractional coordinates in decreasing order.
 *
 * Ties keep `x` before `y` before `z`. A null `order` writes nothing.
 *
 * @param f Fractional skewed coordinates.
 * @param order Output axis indices, largest first.
 */
VEC_API void vm_simplex_rank3(vector3 f, int order[3]);

/**
 * @brief Rank 4-D fractional coordinates in decreasing order.
 *
 * Ties keep `x` before `y` before `z` before `w`. A null `order` writes
 * nothing.
 *
 * @param f Fractional skewed coordinates.
 * @param order Output axis indices, largest first.
 */
VEC_API void vm_simplex_rank4(vector4 f, int order[4]);

/**
 * @brief Simplex vertices of a 2-D skewed cell.
 *
 * @param f Fractional skewed coordinates.
 * @param out Three vertices. Unchanged when NULL.
 * @return 3, or 0 when `out` is NULL.
 */
VEC_API int vm_simplex_vertices2(vector2 f, vector2i out[3]);

/**
 * @brief Simplex vertices of a 3-D skewed cell.
 *
 * @param f Fractional skewed coordinates.
 * @param out Four vertices. Unchanged when NULL.
 * @return 4, or 0 when `out` is NULL.
 */
VEC_API int vm_simplex_vertices3(vector3 f, vector3i out[4]);

/**
 * @brief Simplex vertices of a 4-D skewed cell.
 *
 * @param f Fractional skewed coordinates.
 * @param out Five vertices. Unchanged when NULL.
 * @return 5, or 0 when `out` is NULL.
 */
VEC_API int vm_simplex_vertices4(vector4 f, vector4i out[5]);

#endif /* VECMAT_SIMPLEX_H */
