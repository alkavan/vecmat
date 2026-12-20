// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FFT_H
#define VECMAT_FFT_H

/**
 * @file
 * @brief Radix-2 complex FFT on caller-owned buffers.
 * @ingroup vecmat_extras
 *
 * CPU only. Scalar. In-place. `n` is a power of two. Real and imaginary
 * parts are two length-`n` buffers. No allocation. No device op.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief In-place radix-2 forward FFT.
 *
 * `X[k] = sum_{j=0}^{n-1} x[j] exp(-2 π i j k / n)`. Unnormalized.
 * `n` is a power of two and at least 1. `n == 1` leaves the sample
 * unchanged.
 *
 * A null `re` or `im`, `n < 1`, or an `n` that is not a power of two
 * returns false and does not write.
 *
 * @param re Real part; length `n`. Overwritten on success.
 * @param im Imaginary part; length `n`. Overwritten on success.
 * @param n Transform length. Power of two, at least 1.
 *
 * @return false when a pointer or the length is invalid.
 */
VEC_API bool vm_fft(vm_float_t *re, vm_float_t *im, int n);

/**
 * @brief In-place radix-2 inverse FFT.
 *
 * `x[j] = (1/n) sum_{k=0}^{n-1} X[k] exp(+2 π i j k / n)`. The 1/n scale
 * is applied after the butterflies, so `vm_ifft` after `vm_fft` recovers
 * the input within rounding. `n` is a power of two and at least 1.
 * `n == 1` leaves the sample unchanged.
 *
 * A null `re` or `im`, `n < 1`, or an `n` that is not a power of two
 * returns false and does not write.
 *
 * @param re Real part; length `n`. Overwritten on success.
 * @param im Imaginary part; length `n`. Overwritten on success.
 * @param n Transform length. Power of two, at least 1.
 *
 * @return false when a pointer or the length is invalid.
 */
VEC_API bool vm_ifft(vm_float_t *re, vm_float_t *im, int n);

#endif /* VECMAT_FFT_H */
