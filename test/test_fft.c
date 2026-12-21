// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "unitest.h"

enum { FFT_CAP = 64 };

static double fft_abs_tol(const int n, const double mag)
{
    return 64.0 * (double)n * (double)EPSILON * (1.0 + fabs(mag));
}

static void dft_ref(double *xr, double *xi, const double *re, const double *im,
                    const int n, const int inverse)
{
    const double sign = inverse ? 1.0 : -1.0;
    const double scale = inverse ? 1.0 / (double)n : 1.0;
    for (int k = 0; k < n; ++k) {
        double sr = 0.0;
        double si = 0.0;
        for (int j = 0; j < n; ++j) {
            const double theta = sign * 2.0 * M_PI * (double)j * (double)k / (double)n;
            const double wr = cos(theta);
            const double wi = sin(theta);
            sr += re[j] * wr - im[j] * wi;
            si += re[j] * wi + im[j] * wr;
        }
        xr[k] = sr * scale;
        xi[k] = si * scale;
    }
}

static void require_match(const vm_float_t *re, const vm_float_t *im,
                          const double *xr, const double *xi, const int n)
{
    for (int i = 0; i < n; ++i) {
        REQUIRE(fabs((double)re[i] - xr[i]) < fft_abs_tol(n, xr[i]));
        REQUIRE(fabs((double)im[i] - xi[i]) < fft_abs_tol(n, xi[i]));
    }
}

TEST_CASE(fft_rejects_bad_arguments, "[fft]") {
    vm_float_t re[4] = { VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0) };
    vm_float_t im[4] = { VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0) };
    REQUIRE(!vm_fft(NULL, im, 4));
    REQUIRE(!vm_fft(re, NULL, 4));
    REQUIRE(!vm_fft(re, im, 0));
    REQUIRE(!vm_fft(re, im, -2));
    REQUIRE(!vm_fft(re, im, 3));
    REQUIRE(!vm_fft(re, im, 6));
    REQUIRE(!vm_ifft(NULL, im, 4));
    REQUIRE(!vm_ifft(re, NULL, 4));
    REQUIRE(!vm_ifft(re, im, 0));
    REQUIRE(!vm_ifft(re, im, 5));
    REQUIRE(re[0] == VM_F(1.0));
    REQUIRE(re[3] == VM_F(4.0));
    REQUIRE(im[0] == VM_F(0.0));
}

TEST_CASE(fft_length_one, "[fft]") {
    vm_float_t re = VM_F(3.5);
    vm_float_t im = VM_F(-1.25);
    REQUIRE(vm_fft(&re, &im, 1));
    REQUIRE(re == VM_F(3.5));
    REQUIRE(im == VM_F(-1.25));
    REQUIRE(vm_ifft(&re, &im, 1));
    REQUIRE(re == VM_F(3.5));
    REQUIRE(im == VM_F(-1.25));
}

TEST_CASE(fft_impulse_and_constant, "[fft]") {
    vm_float_t re[8];
    vm_float_t im[8];
    for (int i = 0; i < 8; ++i) {
        re[i] = VM_F(0.0);
        im[i] = VM_F(0.0);
    }
    re[0] = VM_F(1.0);
    REQUIRE(vm_fft(re, im, 8));
    for (int i = 0; i < 8; ++i) {
        REQUIRE(VECMAT_EQ(re[i], VM_F(1.0), EPSILON * VM_F(8.0)));
        REQUIRE(VECMAT_EQ(im[i], VM_F(0.0), EPSILON * VM_F(8.0)));
    }

    for (int i = 0; i < 8; ++i) {
        re[i] = VM_F(2.0);
        im[i] = VM_F(0.0);
    }
    REQUIRE(vm_fft(re, im, 8));
    REQUIRE(VECMAT_EQ(re[0], VM_F(16.0), EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(im[0], VM_F(0.0), EPSILON * VM_F(16.0)));
    for (int i = 1; i < 8; ++i) {
        REQUIRE(VECMAT_EQ(re[i], VM_F(0.0), EPSILON * VM_F(16.0)));
        REQUIRE(VECMAT_EQ(im[i], VM_F(0.0), EPSILON * VM_F(16.0)));
    }
}

TEST_CASE(fft_matches_dft_and_round_trip, "[fft]") {
    const int n = 16;
    vm_float_t re[FFT_CAP];
    vm_float_t im[FFT_CAP];
    vm_float_t orig_re[FFT_CAP];
    vm_float_t orig_im[FFT_CAP];
    double dre[FFT_CAP];
    double dim[FFT_CAP];
    double xr[FFT_CAP];
    double xi[FFT_CAP];
    REQUIRE(n <= FFT_CAP);

    for (int i = 0; i < n; ++i) {
        orig_re[i] = VM_F(0.25) * (vm_float_t)(i - 3);
        orig_im[i] = VM_F(0.1) * (vm_float_t)((i % 5) - 2);
        re[i] = orig_re[i];
        im[i] = orig_im[i];
        dre[i] = (double)orig_re[i];
        dim[i] = (double)orig_im[i];
    }

    dft_ref(xr, xi, dre, dim, n, 0);
    REQUIRE(vm_fft(re, im, n));
    require_match(re, im, xr, xi, n);

    REQUIRE(vm_ifft(re, im, n));
    for (int i = 0; i < n; ++i) {
        REQUIRE(fabs((double)re[i] - dre[i]) < fft_abs_tol(n, dre[i]));
        REQUIRE(fabs((double)im[i] - dim[i]) < fft_abs_tol(n, dim[i]));
    }

    dft_ref(xr, xi, dre, dim, n, 1);
    for (int i = 0; i < n; ++i) {
        re[i] = orig_re[i];
        im[i] = orig_im[i];
    }
    REQUIRE(vm_ifft(re, im, n));
    require_match(re, im, xr, xi, n);
}

TEST_CASE(fft_parseval, "[fft]") {
    const int n = 32;
    vm_float_t re[FFT_CAP];
    vm_float_t im[FFT_CAP];
    REQUIRE(n <= FFT_CAP);
    double time = 0.0;
    for (int i = 0; i < n; ++i) {
        re[i] = VM_F(0.05) * (vm_float_t)(i + 1);
        im[i] = VM_F(-0.02) * (vm_float_t)(i % 7);
        time += (double)re[i] * (double)re[i] + (double)im[i] * (double)im[i];
    }

    REQUIRE(vm_fft(re, im, n));
    double freq = 0.0;
    for (int i = 0; i < n; ++i) {
        freq += (double)re[i] * (double)re[i] + (double)im[i] * (double)im[i];
    }
    REQUIRE(fabs(freq / (double)n - time) < fft_abs_tol(n, time));
}

TEST_CASE(fft_suffixed_matches_unsuffixed, "[fft]") {
    vm_float_t a_re[4] = { VM_F(1.0), VM_F(0.0), VM_F(-1.0), VM_F(0.5) };
    vm_float_t a_im[4] = { VM_F(0.0), VM_F(1.0), VM_F(0.0), VM_F(-0.5) };
    vm_float_t b_re[4];
    vm_float_t b_im[4];
    for (int i = 0; i < 4; ++i) {
        b_re[i] = a_re[i];
        b_im[i] = a_im[i];
    }
    REQUIRE(vm_fft(a_re, a_im, 4));
#if VECMAT_FLOAT_BITS == 64
    REQUIRE(vm_fft64(b_re, b_im, 4));
#else
    REQUIRE(vm_fft32(b_re, b_im, 4));
#endif
    for (int i = 0; i < 4; ++i) {
        REQUIRE(a_re[i] == b_re[i]);
        REQUIRE(a_im[i] == b_im[i]);
    }
}

enum { FFT_ANY_CAP = 32, FFT_WORK_CAP = 64 };

TEST_CASE(fft_work_len_values, "[fft]") {
    REQUIRE(vm_fft_work_len(0) == 0);
    REQUIRE(vm_fft_work_len(-4) == 0);
    REQUIRE(vm_fft_work_len(1) == 0);
    REQUIRE(vm_fft_work_len(8) == 0);
    REQUIRE(vm_fft_work_len(3) == 16);
    REQUIRE(vm_fft_work_len(6) == 32);
    REQUIRE(vm_fft_work_len(7) == 32);
}

TEST_CASE(fft_any_rejects_bad_arguments, "[fft]") {
    vm_float_t re[6] = { VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0), VM_F(5.0), VM_F(6.0) };
    vm_float_t im[6] = { VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0) };
    vm_float_t work_re[FFT_WORK_CAP];
    vm_float_t work_im[FFT_WORK_CAP];
    REQUIRE(!vm_fft_any(NULL, im, 6, work_re, work_im, 32));
    REQUIRE(!vm_fft_any(re, NULL, 6, work_re, work_im, 32));
    REQUIRE(!vm_fft_any(re, im, 0, work_re, work_im, 32));
    REQUIRE(!vm_fft_any(re, im, -3, work_re, work_im, 32));
    REQUIRE(!vm_fft_any(re, im, 6, NULL, work_im, 32));
    REQUIRE(!vm_fft_any(re, im, 6, work_re, NULL, 32));
    REQUIRE(!vm_fft_any(re, im, 6, work_re, work_im, 31));
    REQUIRE(!vm_ifft_any(NULL, im, 6, work_re, work_im, 32));
    REQUIRE(!vm_ifft_any(re, im, 5, work_re, work_im, 8));
    REQUIRE(re[0] == VM_F(1.0));
    REQUIRE(re[5] == VM_F(6.0));
    REQUIRE(im[0] == VM_F(0.0));
}

TEST_CASE(fft_any_power_of_two_matches_radix2, "[fft]") {
    vm_float_t a_re[8];
    vm_float_t a_im[8];
    vm_float_t b_re[8];
    vm_float_t b_im[8];
    for (int i = 0; i < 8; ++i) {
        a_re[i] = VM_F(0.2) * (vm_float_t)(i - 2);
        a_im[i] = VM_F(-0.15) * (vm_float_t)(i % 3);
        b_re[i] = a_re[i];
        b_im[i] = a_im[i];
    }
    REQUIRE(vm_fft(a_re, a_im, 8));
    REQUIRE(vm_fft_any(b_re, b_im, 8, NULL, NULL, 0));
    for (int i = 0; i < 8; ++i) {
        REQUIRE(a_re[i] == b_re[i]);
        REQUIRE(a_im[i] == b_im[i]);
    }
    REQUIRE(vm_ifft(a_re, a_im, 8));
    REQUIRE(vm_ifft_any(b_re, b_im, 8, NULL, NULL, 0));
    for (int i = 0; i < 8; ++i) {
        REQUIRE(a_re[i] == b_re[i]);
        REQUIRE(a_im[i] == b_im[i]);
    }
}

static void fill_any_signal(vm_float_t *re, vm_float_t *im, const int n)
{
    for (int i = 0; i < n; ++i) {
        re[i] = VM_F(0.25) * (vm_float_t)(i - 3);
        im[i] = VM_F(0.1) * (vm_float_t)((i % 5) - 2);
    }
}

static void require_any_matches_dft(const int n)
{
    vm_float_t re[FFT_ANY_CAP];
    vm_float_t im[FFT_ANY_CAP];
    vm_float_t orig_re[FFT_ANY_CAP];
    vm_float_t orig_im[FFT_ANY_CAP];
    vm_float_t work_re[FFT_WORK_CAP];
    vm_float_t work_im[FFT_WORK_CAP];
    double dre[FFT_ANY_CAP];
    double dim[FFT_ANY_CAP];
    double xr[FFT_ANY_CAP];
    double xi[FFT_ANY_CAP];
    const int work_n = vm_fft_work_len(n);
    REQUIRE(n <= FFT_ANY_CAP);
    REQUIRE(work_n <= FFT_WORK_CAP);

    fill_any_signal(orig_re, orig_im, n);
    for (int i = 0; i < n; ++i) {
        re[i] = orig_re[i];
        im[i] = orig_im[i];
        dre[i] = (double)orig_re[i];
        dim[i] = (double)orig_im[i];
    }

    dft_ref(xr, xi, dre, dim, n, 0);
    REQUIRE(vm_fft_any(re, im, n, work_re, work_im, work_n));
    require_match(re, im, xr, xi, n);

    REQUIRE(vm_ifft_any(re, im, n, work_re, work_im, work_n));
    for (int i = 0; i < n; ++i) {
        REQUIRE(fabs((double)re[i] - dre[i]) < fft_abs_tol(n, dre[i]));
        REQUIRE(fabs((double)im[i] - dim[i]) < fft_abs_tol(n, dim[i]));
    }

    dft_ref(xr, xi, dre, dim, n, 1);
    for (int i = 0; i < n; ++i) {
        re[i] = orig_re[i];
        im[i] = orig_im[i];
    }
    REQUIRE(vm_ifft_any(re, im, n, work_re, work_im, work_n));
    require_match(re, im, xr, xi, n);
}

TEST_CASE(fft_any_matches_dft_and_round_trip, "[fft]") {
    require_any_matches_dft(3);
    require_any_matches_dft(5);
    require_any_matches_dft(6);
    require_any_matches_dft(7);
    require_any_matches_dft(9);
    require_any_matches_dft(12);
    require_any_matches_dft(15);
}

TEST_CASE(fft_any_impulse_and_constant, "[fft]") {
    vm_float_t re[6];
    vm_float_t im[6];
    vm_float_t work_re[FFT_WORK_CAP];
    vm_float_t work_im[FFT_WORK_CAP];
    for (int i = 0; i < 6; ++i) {
        re[i] = VM_F(0.0);
        im[i] = VM_F(0.0);
    }
    re[0] = VM_F(1.0);
    REQUIRE(vm_fft_any(re, im, 6, work_re, work_im, 32));
    for (int i = 0; i < 6; ++i) {
        REQUIRE(VECMAT_EQ(re[i], VM_F(1.0), EPSILON * VM_F(8.0)));
        REQUIRE(VECMAT_EQ(im[i], VM_F(0.0), EPSILON * VM_F(8.0)));
    }

    for (int i = 0; i < 6; ++i) {
        re[i] = VM_F(2.0);
        im[i] = VM_F(0.0);
    }
    REQUIRE(vm_fft_any(re, im, 6, work_re, work_im, 32));
    REQUIRE(VECMAT_EQ(re[0], VM_F(12.0), EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(im[0], VM_F(0.0), EPSILON * VM_F(16.0)));
    for (int i = 1; i < 6; ++i) {
        REQUIRE(VECMAT_EQ(re[i], VM_F(0.0), EPSILON * VM_F(16.0)));
        REQUIRE(VECMAT_EQ(im[i], VM_F(0.0), EPSILON * VM_F(16.0)));
    }
}

TEST_CASE(fft_any_parseval, "[fft]") {
    const int n = 7;
    vm_float_t re[FFT_ANY_CAP];
    vm_float_t im[FFT_ANY_CAP];
    vm_float_t work_re[FFT_WORK_CAP];
    vm_float_t work_im[FFT_WORK_CAP];
    double time = 0.0;
    for (int i = 0; i < n; ++i) {
        re[i] = VM_F(0.05) * (vm_float_t)(i + 1);
        im[i] = VM_F(-0.02) * (vm_float_t)(i % 7);
        time += (double)re[i] * (double)re[i] + (double)im[i] * (double)im[i];
    }

    REQUIRE(vm_fft_any(re, im, n, work_re, work_im, vm_fft_work_len(n)));
    double freq = 0.0;
    for (int i = 0; i < n; ++i) {
        freq += (double)re[i] * (double)re[i] + (double)im[i] * (double)im[i];
    }
    REQUIRE(fabs(freq / (double)n - time) < fft_abs_tol(n, time));
}

TEST_CASE(fft_any_suffixed_matches_unsuffixed, "[fft]") {
    vm_float_t a_re[6] = { VM_F(1.0), VM_F(0.0), VM_F(-1.0), VM_F(0.5), VM_F(0.25), VM_F(-0.75) };
    vm_float_t a_im[6] = { VM_F(0.0), VM_F(1.0), VM_F(0.0), VM_F(-0.5), VM_F(0.1), VM_F(0.2) };
    vm_float_t b_re[6];
    vm_float_t b_im[6];
    vm_float_t work_re[FFT_WORK_CAP];
    vm_float_t work_im[FFT_WORK_CAP];
    for (int i = 0; i < 6; ++i) {
        b_re[i] = a_re[i];
        b_im[i] = a_im[i];
    }
    REQUIRE(vm_fft_any(a_re, a_im, 6, work_re, work_im, 32));
#if VECMAT_FLOAT_BITS == 64
    REQUIRE(vm_fft_any64(b_re, b_im, 6, work_re, work_im, 32));
    REQUIRE(vm_fft_work_len64(6) == 32);
#else
    REQUIRE(vm_fft_any32(b_re, b_im, 6, work_re, work_im, 32));
    REQUIRE(vm_fft_work_len32(6) == 32);
#endif
    for (int i = 0; i < 6; ++i) {
        REQUIRE(a_re[i] == b_re[i]);
        REQUIRE(a_im[i] == b_im[i]);
    }
}
