// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_SIMD_POSZERO_H
#define VECMAT_SIMD_POSZERO_H

/**
 * @file
 * @brief Positive-zero helpers for SIMD kernels.
 *
 * `+0 + (-0)` is `+0`. MSVC `/O2` folds an add of a literal `+0` vector to
 * a no-op, which leaves `-0` unchanged. A volatile `+0` keeps the add.
 */
static inline float vm_poszero_f32(void)
{
    volatile float z = 0.0f;
    return z;
}

static inline double vm_poszero_f64(void)
{
    volatile double z = 0.0;
    return z;
}

#endif /* VECMAT_SIMD_POSZERO_H */
