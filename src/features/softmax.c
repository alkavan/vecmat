// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * @brief One row. `used` is the unmasked prefix; the tail is written as +0.
 *
 * `dst` may exactly alias `src`. The max is read before any store.
 */
static void softmax_row(vm_float_t *dst, const vm_float_t *src, const int cols,
                        const int used, const vm_float_t temperature)
{
    vm_float_t max_logit = src[0];
    for (int j = 1; j < used; ++j) {
        if (src[j] > max_logit) {
            max_logit = src[j];
        }
    }

    vm_float_t sum = VM_F(0.0);
    for (int j = 0; j < used; ++j) {
        const vm_float_t e = VECMAT_EXP((src[j] - max_logit) / temperature);
        dst[j] = e;
        sum += e;
    }

    for (int j = 0; j < used; ++j) {
        dst[j] /= sum;
    }

    for (int j = used; j < cols; ++j) {
        dst[j] = VM_F(0.0);
    }
}

bool vm_softmax(vm_float_t *out, const vm_float_t *x, const int rows, const int cols,
                const vm_float_t temperature)
{
    if (!out || !x || rows <= 0 || cols <= 0 || !(temperature > VM_F(0.0))) {
        return false;
    }

    const vm_float_t *src = x;
    vm_float_t *dst = out;
    for (int i = 0; i < rows; ++i) {
        softmax_row(dst, src, cols, cols, temperature);
        src += cols;
        dst += cols;
    }

    return true;
}

bool vm_softmax_causal(vm_float_t *out, const vm_float_t *x, const int rows,
                       const int cols, const vm_float_t temperature)
{
    if (!out || !x || rows <= 0 || cols <= 0 || rows != cols ||
        !(temperature > VM_F(0.0))) {
        return false;
    }

    const vm_float_t *src = x;
    vm_float_t *dst = out;
    for (int i = 0; i < rows; ++i) {
        softmax_row(dst, src, cols, i + 1, temperature);
        src += cols;
        dst += cols;
    }

    return true;
}
