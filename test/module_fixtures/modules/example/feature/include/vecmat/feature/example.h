// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURE_EXAMPLE_H
#define VECMAT_FEATURE_EXAMPLE_H

/**
 * @file
 * @brief Generic fixture feature compiled into libvecmat.
 *
 * Callers include `<vecmat/feature/example.h>`. Available only when the
 * `example/feature` module is loaded.
 */

#include <vecmat.h>

#define vm_example_scale VECMAT_SYMBOL(vm_example_scale)

/**
 * @brief Scale `x` by two.
 * @param x Input value.
 * @return `2 * x`.
 */
VEC_API vm_float_t vm_example_scale(vm_float_t x);

/**
 * @brief Integer tag used to check `VECMAT_ABI_REPLICA` emission.
 * @return The constant 7.
 */
VEC_API int vm_example_tag(void);

#endif /* VECMAT_FEATURE_EXAMPLE_H */
