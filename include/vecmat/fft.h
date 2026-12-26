// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FFT_H
#define VECMAT_FFT_H

/**
 * @file
 * @brief Complex FFT on caller-owned buffers.
 * @ingroup vecmat_extras
 *
 * CPU only. Scalar. In-place. Real and imaginary parts are two length-`n`
 * buffers. `vm_fft` and `vm_ifft` require a power-of-two `n` and use
 * radix-2. `vm_fft_any` and `vm_ifft_any` accept any `n >= 1`. A length
 * that is not a power of two uses Bluestein's algorithm and caller-owned
 * workspace. No allocation. No device op.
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

/**
 * @brief Workspace length for `vm_fft_any` and `vm_ifft_any`.
 *
 * A power-of-two `n` needs no workspace and returns 0. Any other `n >= 1`
 * returns `2 m`, where `m` is the smallest power of two at least
 * `2 n - 1`. Each of `work_re` and `work_im` then has that length.
 * `n < 1`, or an `n` whose workspace length does not fit in `int`,
 * returns 0.
 *
 * @param n Transform length.
 * @return Length of each workspace buffer, or 0 when none is required.
 */
VEC_API int vm_fft_work_len(int n);

/**
 * @brief In-place complex forward FFT of any length `n >= 1`.
 *
 * Same unnormalized sum as `vm_fft`. A power-of-two `n` uses that same
 * radix-2 path and does not read `work_re`, `work_im`, or `work_n`; those
 * pointers can be null. Any other length uses Bluestein's algorithm.
 * `work_re` and `work_im` are then caller-owned, each of length at least
 * `vm_fft_work_len(n)`, and `work_n` is that length. The workspace is
 * overwritten on success and must not overlap `re` or `im`.
 *
 * A null `re` or `im`, `n < 1`, a missing or short workspace on a length
 * that is not a power of two, or an `n` whose workspace does not fit in
 * `int`, returns false and does not write `re` or `im`.
 *
 * @param re Real part; length `n`. Overwritten on success.
 * @param im Imaginary part; length `n`. Overwritten on success.
 * @param n Transform length. At least 1.
 * @param work_re Workspace real part. Unused when `n` is a power of two.
 * @param work_im Workspace imaginary part. Unused when `n` is a power of two.
 * @param work_n Length of each workspace buffer.
 *
 * @return false when a pointer, the length, or the workspace is invalid.
 */
VEC_API bool vm_fft_any(vm_float_t *re, vm_float_t *im, int n,
                        vm_float_t *work_re, vm_float_t *work_im, int work_n);

/**
 * @brief In-place complex inverse FFT of any length `n >= 1`.
 *
 * Same 1/n-scaled inverse as `vm_ifft`, so `vm_ifft_any` after
 * `vm_fft_any` recovers the input within rounding. Workspace rules match
 * `vm_fft_any`. A power-of-two `n` uses the same radix-2 path as
 * `vm_ifft`.
 *
 * A null `re` or `im`, `n < 1`, a missing or short workspace on a length
 * that is not a power of two, or an `n` whose workspace does not fit in
 * `int`, returns false and does not write `re` or `im`.
 *
 * @param re Real part; length `n`. Overwritten on success.
 * @param im Imaginary part; length `n`. Overwritten on success.
 * @param n Transform length. At least 1.
 * @param work_re Workspace real part. Unused when `n` is a power of two.
 * @param work_im Workspace imaginary part. Unused when `n` is a power of two.
 * @param work_n Length of each workspace buffer.
 *
 * @return false when a pointer, the length, or the workspace is invalid.
 */
VEC_API bool vm_ifft_any(vm_float_t *re, vm_float_t *im, int n,
                         vm_float_t *work_re, vm_float_t *work_im, int work_n);

#endif /* VECMAT_FFT_H */
