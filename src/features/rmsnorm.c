// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * @brief One row. The sum of squares is finished before `y` is written.
 *
 * `y` may exactly alias `x`. Each residual element is read before that
 * slot of `residual_out` is stored, so `residual_out` may exactly alias
 * `residual`.
 */
static void rmsnorm_row(vm_float_t *y, const vm_float_t *x,
                        const vm_float_t *weight,
                        const vm_float_t *residual,
                        vm_float_t *residual_out,
                        const int cols, const vm_float_t epsilon)
{
    vm_float_t sum_sq = VM_F(0.0);
    for (int j = 0; j < cols; ++j) {
        vm_float_t v = x[j];
        if (residual) {
            v += residual[j];
            if (residual_out) {
                residual_out[j] = v;
            }
        }
        sum_sq += v * v;
    }

    const vm_float_t rms = VECMAT_SQRT(sum_sq / (vm_float_t)cols + epsilon);
    for (int j = 0; j < cols; ++j) {
        vm_float_t v;
        if (residual && residual_out) {
            v = residual_out[j];
        } else if (residual) {
            v = x[j] + residual[j];
        } else {
            v = x[j];
        }
        v /= rms;
        if (weight) {
            v *= weight[j];
        }
        y[j] = v;
    }
}

bool vm_rmsnorm(vm_float_t *y, const vm_float_t *x,
                const vm_float_t *weight,
                const vm_float_t *residual,
                vm_float_t *residual_out,
                const int rows, const int cols, const vm_float_t epsilon)
{
    if (!y || !x || rows <= 0 || cols <= 0 || !(epsilon > VM_F(0.0))) {
        return false;
    }

    const vm_float_t *src = x;
    const vm_float_t *res = residual;
    vm_float_t *dst = y;
    vm_float_t *saved = residual_out;
    for (int i = 0; i < rows; ++i) {
        rmsnorm_row(dst, src, weight, res, saved, cols, epsilon);
        src += cols;
        dst += cols;
        if (res) {
            res += cols;
        }
        if (saved) {
            saved += cols;
        }
    }

    return true;
}
