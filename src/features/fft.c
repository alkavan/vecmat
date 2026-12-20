// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

static bool fft_ready(const vm_float_t *re, const vm_float_t *im, const int n)
{
    return re && im && n >= 1 && (n & (n - 1)) == 0;
}

static void swap_pair(vm_float_t *a, vm_float_t *b)
{
    const vm_float_t t = *a;
    *a = *b;
    *b = t;
}

/* In-place bit reversal of the two length-n buffers. */
static void bit_reverse(vm_float_t *re, vm_float_t *im, const int n)
{
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            swap_pair(&re[i], &re[j]);
            swap_pair(&im[i], &im[j]);
        }
    }
}

/*
 * Iterative Cooley–Tukey. `sign` is -1 for the forward transform and +1
 * for the inverse. Twiddles come from VECMAT_SIN / VECMAT_COS. No table.
 */
static void fft_radix2(vm_float_t *re, vm_float_t *im, const int n, const vm_float_t sign)
{
    bit_reverse(re, im, n);
    if (n == 1) {
        return;
    }

    for (int len = 2; ;) {
        const int half = len >> 1;
        const vm_float_t ang = sign * VM_F(2.0) * (vm_float_t)M_PI / (vm_float_t)len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                const vm_float_t theta = ang * (vm_float_t)j;
                const vm_float_t wr = VECMAT_COS(theta);
                const vm_float_t wi = VECMAT_SIN(theta);
                const int even = i + j;
                const int odd = even + half;
                const vm_float_t tr = wr * re[odd] - wi * im[odd];
                const vm_float_t ti = wr * im[odd] + wi * re[odd];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] = re[even] + tr;
                im[even] = im[even] + ti;
            }
        }
        if (len == n) {
            break;
        }
        len <<= 1;
    }
}

bool vm_fft(vm_float_t *re, vm_float_t *im, const int n)
{
    if (!fft_ready(re, im, n)) {
        return false;
    }

    fft_radix2(re, im, n, VM_F(-1.0));
    return true;
}

bool vm_ifft(vm_float_t *re, vm_float_t *im, const int n)
{
    if (!fft_ready(re, im, n)) {
        return false;
    }

    fft_radix2(re, im, n, VM_F(1.0));
    const vm_float_t inv = VM_F(1.0) / (vm_float_t)n;
    for (int i = 0; i < n; ++i) {
        re[i] *= inv;
        im[i] *= inv;
    }
    return true;
}
