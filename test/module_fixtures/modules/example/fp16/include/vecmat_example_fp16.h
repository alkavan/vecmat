// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_EXAMPLE_FP16_H
#define VECMAT_EXAMPLE_FP16_H

/**
 * @file
 * @brief Generic fixture fp16 width override. Not a backend.
 */

#include <vecmat/fp16.h>

/**
 * @brief Install the fixture fp16 GEMM slot.
 * @return 1 when the slot is installed.
 */
VEC_API int vm_example_fp16_register(void);

#endif /* VECMAT_EXAMPLE_FP16_H */
