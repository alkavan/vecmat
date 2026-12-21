// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

static bool fft_pow2(const int n)
{
    return n >= 1 && (n & (n - 1)) == 0;
}

static bool fft_ready(const vm_float_t *re, const vm_float_t *im, const int n)
{
    return re && im && fft_pow2(n);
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

static void fft_scale(vm_float_t *re, vm_float_t *im, const int n, const vm_float_t scale)
{
    for (int i = 0; i < n; ++i) {
        re[i] *= scale;
        im[i] *= scale;
    }
}

/* Smallest power of two at least `x`, or 0 when that value does not fit. */
static int fft_next_pow2(const int x)
{
    int m = 1;
    if (x < 1) {
        return 0;
    }
    while (m < x) {
        if (m > (INT_MAX >> 1)) {
            return 0;
        }
        m <<= 1;
    }
    return m;
}

/*
 * Bluestein convolution length: smallest power of two at least 2n-1.
 * Returns 0 when n is invalid or 2m does not fit in int.
 */
static int fft_bluestein_m(const int n)
{
    int need;
    int m;

    if (n < 1 || n > (INT_MAX / 2)) {
        return 0;
    }
    need = 2 * n - 1;
    m = fft_next_pow2(need);
    if (m < 1 || m > (INT_MAX / 2)) {
        return 0;
    }
    return m;
}

int vm_fft_work_len(const int n)
{
    int m;

    if (n < 1 || fft_pow2(n)) {
        return 0;
    }
    m = fft_bluestein_m(n);
    if (m < 1) {
        return 0;
    }
    return 2 * m;
}

/*
 * Chirp exp(sign * i * π * j^2 / n). j^2 is reduced modulo 2n, which
 * leaves that phase unchanged and keeps the product inside int64.
 */
static void fft_chirp(const int j, const int n, const vm_float_t sign,
                      vm_float_t *cr, vm_float_t *ci)
{
    const int64_t mod = 2 * (int64_t)n;
    const int64_t sq = ((int64_t)j * (int64_t)j) % mod;
    const vm_float_t theta = sign * (vm_float_t)M_PI * (vm_float_t)sq / (vm_float_t)n;
    *cr = VECMAT_COS(theta);
    *ci = VECMAT_SIN(theta);
}

static void fft_mul(const vm_float_t ar, const vm_float_t ai,
                    const vm_float_t br, const vm_float_t bi,
                    vm_float_t *outr, vm_float_t *outi)
{
    *outr = ar * br - ai * bi;
    *outi = ar * bi + ai * br;
}

/*
 * Bluestein: chirp, pad, convolve by a radix-2 FFT of length m, chirp.
 * `sign` is -1 forward and +1 inverse. Workspace layout is two length-m
 * complex buffers packed in work_re / work_im of length 2m.
 */
static void fft_bluestein(vm_float_t *re, vm_float_t *im, const int n,
                          vm_float_t *work_re, vm_float_t *work_im, const int m,
                          const vm_float_t sign)
{
    vm_float_t *a_re = work_re;
    vm_float_t *a_im = work_im;
    vm_float_t *b_re = work_re + m;
    vm_float_t *b_im = work_im + m;
    const vm_float_t inv_m = VM_F(1.0) / (vm_float_t)m;

    for (int j = 0; j < n; ++j) {
        vm_float_t cr;
        vm_float_t ci;
        fft_chirp(j, n, sign, &cr, &ci);
        fft_mul(re[j], im[j], cr, ci, &a_re[j], &a_im[j]);
    }
    for (int j = n; j < m; ++j) {
        a_re[j] = VM_F(0.0);
        a_im[j] = VM_F(0.0);
    }

    for (int j = 0; j < m; ++j) {
        b_re[j] = VM_F(0.0);
        b_im[j] = VM_F(0.0);
    }
    for (int k = 0; k < n; ++k) {
        vm_float_t cr;
        vm_float_t ci;
        fft_chirp(k, n, -sign, &cr, &ci);
        b_re[k] = cr;
        b_im[k] = ci;
        if (k > 0) {
            b_re[m - k] = cr;
            b_im[m - k] = ci;
        }
    }

    fft_radix2(a_re, a_im, m, VM_F(-1.0));
    fft_radix2(b_re, b_im, m, VM_F(-1.0));
    for (int i = 0; i < m; ++i) {
        vm_float_t tr;
        vm_float_t ti;
        fft_mul(a_re[i], a_im[i], b_re[i], b_im[i], &tr, &ti);
        a_re[i] = tr;
        a_im[i] = ti;
    }
    fft_radix2(a_re, a_im, m, VM_F(1.0));
    fft_scale(a_re, a_im, m, inv_m);

    for (int k = 0; k < n; ++k) {
        vm_float_t cr;
        vm_float_t ci;
        fft_chirp(k, n, sign, &cr, &ci);
        fft_mul(a_re[k], a_im[k], cr, ci, &re[k], &im[k]);
    }
}

static bool fft_any_ready(const vm_float_t *re, const vm_float_t *im, const int n,
                          const vm_float_t *work_re, const vm_float_t *work_im,
                          const int work_n)
{
    int need;

    if (!re || !im || n < 1) {
        return false;
    }
    if (fft_pow2(n)) {
        return true;
    }
    need = vm_fft_work_len(n);
    return need > 0 && work_re && work_im && work_n >= need;
}

static bool fft_any(vm_float_t *re, vm_float_t *im, const int n,
                    vm_float_t *work_re, vm_float_t *work_im, const int work_n,
                    const vm_float_t sign, const bool inverse)
{
    if (!fft_any_ready(re, im, n, work_re, work_im, work_n)) {
        return false;
    }

    if (fft_pow2(n)) {
        fft_radix2(re, im, n, sign);
    } else {
        fft_bluestein(re, im, n, work_re, work_im, fft_bluestein_m(n), sign);
    }

    if (inverse) {
        fft_scale(re, im, n, VM_F(1.0) / (vm_float_t)n);
    }
    return true;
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
    fft_scale(re, im, n, VM_F(1.0) / (vm_float_t)n);
    return true;
}

bool vm_fft_any(vm_float_t *re, vm_float_t *im, const int n,
                vm_float_t *work_re, vm_float_t *work_im, const int work_n)
{
    return fft_any(re, im, n, work_re, work_im, work_n, VM_F(-1.0), false);
}

bool vm_ifft_any(vm_float_t *re, vm_float_t *im, const int n,
                 vm_float_t *work_re, vm_float_t *work_im, const int work_n)
{
    return fft_any(re, im, n, work_re, work_im, work_n, VM_F(1.0), true);
}
