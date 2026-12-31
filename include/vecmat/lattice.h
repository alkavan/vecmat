// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_LATTICE_H
#define VECMAT_LATTICE_H

/**
 * @file
 * @brief Cubic-lattice neighbor offsets.
 * @ingroup vecmat_extras
 *
 * Offsets lie in `{-1, 0, 1}^n` with `x` fastest. The count is `3^dim`.
 * Index 0 is `(-1, -1, ...)` .
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Number of neighbor offsets, `3^dim`.
 * @param dim Dimension, 1, 2, 3, or 4.
 * @return `3^dim`, or 0 when `dim` is outside that range.
 */
VEC_API int vm_lattice_neighbor_count(int dim);

/**
 * @brief 2-D neighbor offset for `index`.
 *
 * @param index Offset index in `[0, 9)`.
 * @param offset Output. Unchanged on failure.
 * @return false when `offset` is NULL or `index` is out of range.
 */
VEC_API bool vm_lattice_neighbor2(int index, vector2i *offset);

/**
 * @brief 3-D neighbor offset for `index`.
 *
 * @param index Offset index in `[0, 27)`.
 * @param offset Output. Unchanged on failure.
 * @return false when `offset` is NULL or `index` is out of range.
 */
VEC_API bool vm_lattice_neighbor3(int index, vector3i *offset);

/**
 * @brief 4-D neighbor offset for `index`.
 *
 * @param index Offset index in `[0, 81)`.
 * @param offset Output. Unchanged on failure.
 * @return false when `offset` is NULL or `index` is out of range.
 */
VEC_API bool vm_lattice_neighbor4(int index, vector4i *offset);

#endif /* VECMAT_LATTICE_H */
