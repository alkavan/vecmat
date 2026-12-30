// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stddef.h>

#include <vecmat_example_fp16.h>

static void example_fp16_gemm(
    float *c, const int ldc,
    const vm_fp16_t *a, const int lda,
    const vm_fp16_t *b, const int ldb,
    const int m, const int n, const int k,
    const float alpha, const float beta)
{
    if (m <= 0 || n <= 0 || !c) {
        return;
    }

    for (int i = 0; i < m; ++i) {
        float *row = c + (size_t)i * (size_t)ldc;
        if (beta == 0.0f) {
            for (int j = 0; j < n; ++j) {
                row[j] = 0.0f;
            }
        } else if (beta != 1.0f) {
            for (int j = 0; j < n; ++j) {
                row[j] *= beta;
            }
        }
    }
    if (alpha == 0.0f || k <= 0 || !a || !b) {
        return;
    }

    for (int i = 0; i < m; ++i) {
        const vm_fp16_t *arow = a + (size_t)i * (size_t)lda;
        float *crow = c + (size_t)i * (size_t)ldc;
        for (int p = 0; p < k; ++p) {
            const float av = vm_f32_from_fp16(arow[p]);
            if (av == 0.0f) {
                continue;
            }
            const vm_fp16_t *brow = b + (size_t)p * (size_t)ldb;
            const float scale = alpha * av;
            for (int j = 0; j < n; ++j) {
                crow[j] += scale * vm_f32_from_fp16(brow[j]);
            }
        }
    }
}

int vm_example_fp16_register(void)
{
    vm_fp16_set_gemm(example_fp16_gemm, "fp16=example");
    return 1;
}
