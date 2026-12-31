// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <float.h>
#include <math.h>
#include <vecmat.h>

#include "unitest.h"

#ifdef VECMAT_USE_F64
#define MACH_EPS DBL_EPSILON
#else
#define MACH_EPS FLT_EPSILON
#endif

static vm_float_t neg_zero(void)
{
    return VECMAT_COPYSIGN(VM_F(0.0), VM_F(-1.0));
}

TEST_CASE(array_add_sub_mul_matches_scalar, "[array]") {
    const vm_float_t a[4] = { VM_F(1.0), VM_F(-2.0), VM_F(3.5), VM_F(0.0) };
    const vm_float_t b[4] = { VM_F(4.0), VM_F(2.0), VM_F(-1.0), VM_F(8.0) };
    vm_float_t r[4];

    vm_array_add(r, a, b, 4);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(VECMAT_EQ(r[i], a[i] + b[i], EPSILON));
    }
    vm_array_sub(r, a, b, 4);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(VECMAT_EQ(r[i], a[i] - b[i], EPSILON));
    }
    vm_array_mul(r, a, b, 4);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(VECMAT_EQ(r[i], a[i] * b[i], EPSILON));
    }
}

TEST_CASE(array_div_matches_scalar, "[array]") {
    const vm_float_t a[4] = { VM_F(8.0), VM_F(-6.0), VM_F(3.5), VM_F(1.0) };
    const vm_float_t b[4] = { VM_F(2.0), VM_F(3.0), VM_F(-1.0), VM_F(4.0) };
    vm_float_t r[4];
    vm_array_div(r, a, b, 4);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(VECMAT_EQ(r[i], a[i] / b[i], EPSILON));
    }
    /* exact alias */
    vm_float_t c[3] = { VM_F(9.0), VM_F(4.0), VM_F(-2.0) };
    const vm_float_t d[3] = { VM_F(3.0), VM_F(2.0), VM_F(4.0) };
    vm_array_div(c, c, d, 3);
    REQUIRE(VECMAT_EQ(c[0], VM_F(3.0), EPSILON));
    REQUIRE(VECMAT_EQ(c[1], VM_F(2.0), EPSILON));
    REQUIRE(VECMAT_EQ(c[2], VM_F(-0.5), EPSILON));
    /* division by zero and empty */
    vm_array_div(NULL, NULL, NULL, 0);
    const vm_float_t z[2] = { VM_F(1.0), VM_F(0.0) };
    const vm_float_t w[2] = { VM_F(0.0), VM_F(0.0) };
    vm_float_t s[2];
    vm_array_div(s, z, w, 2);
    REQUIRE(isinf(s[0]) && !signbit(s[0]));
    REQUIRE(isnan(s[1]));
}

TEST_CASE(array_fma_matches_libm, "[array]") {
    const vm_float_t a[3] = { VM_F(1.25), VM_F(-2.0), VM_F(0.5) };
    const vm_float_t b[3] = { VM_F(4.0), VM_F(3.5), VM_F(-8.0) };
    const vm_float_t c[3] = { VM_F(0.5), VM_F(1.0), VM_F(2.0) };
    vm_float_t r[3];
    vm_array_fma(r, a, b, c, 3);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(r[i] == VECMAT_FMA(a[i], b[i], c[i]));
    }
}

TEST_CASE(array_alias_and_odd_length, "[array]") {
    vm_float_t a[7];
    vm_float_t b[7];
    for (int i = 0; i < 7; ++i) {
        a[i] = VM_F(0.5) * (vm_float_t)(i + 1);
        b[i] = VM_F(0.25) * (vm_float_t)(i - 2);
    }
    vm_array_add(a, a, b, 7);
    for (int i = 0; i < 7; ++i) {
        const vm_float_t left = VM_F(0.5) * (vm_float_t)(i + 1);
        const vm_float_t right = VM_F(0.25) * (vm_float_t)(i - 2);
        REQUIRE(VECMAT_EQ(a[i], left + right, EPSILON));
    }

    vm_float_t y[3] = { VM_F(1.0), VM_F(2.0), VM_F(3.0) };
    vm_axpy(y, VM_F(2.0), y, 3);
    REQUIRE(VECMAT_EQ(y[0], VM_F(3.0), EPSILON));
    REQUIRE(VECMAT_EQ(y[1], VM_F(6.0), EPSILON));
    REQUIRE(VECMAT_EQ(y[2], VM_F(9.0), EPSILON));
}

TEST_CASE(array_axpy_forward_error, "[array]") {
    vm_float_t y[4] = { VM_F(1.0), VM_F(-2.0), VM_F(3.5), VM_F(8.0) };
    const vm_float_t x[4] = { VM_F(0.5), VM_F(4.0), VM_F(-1.0), VM_F(0.25) };
    const vm_float_t old[4] = { y[0], y[1], y[2], y[3] };
    const vm_float_t alpha = VM_F(-1.5);
    vm_axpy(y, alpha, x, 4);
    for (int i = 0; i < 4; ++i) {
        const double ref = (double)old[i] + (double)alpha * (double)x[i];
        const double scale = fabs((double)old[i]) + fabs((double)alpha * (double)x[i]);
        const double bound = 8.0 * (double)MACH_EPS * scale;
        REQUIRE(fabs((double)y[i] - ref) <= bound + (double)MACH_EPS);
        REQUIRE(VECMAT_EQ(y[i], (vm_float_t)ref, EPSILON));
    }
}

TEST_CASE(array_empty_and_specials, "[array]") {
    vm_array_add(NULL, NULL, NULL, 0);
    vm_array_sub(NULL, NULL, NULL, -1);
    vm_array_mul(NULL, NULL, NULL, 0);
    vm_array_div(NULL, NULL, NULL, 0);
    vm_array_fma(NULL, NULL, NULL, NULL, -4);
    vm_axpy(NULL, VM_F(1.0), NULL, 0);
    REQUIRE(vm_nrm2(NULL, 0) == VM_F(0.0));
    REQUIRE(vm_asum(NULL, -1) == VM_F(0.0));

    const vm_float_t a[2] = { INFINITY, INFINITY };
    const vm_float_t b[2] = { VM_F(-1.0), -INFINITY };
    vm_float_t r[2];
    vm_array_add(r, a, b, 2);
    REQUIRE(isinf(r[0]) && !signbit(r[0]));
    REQUIRE(isnan(r[1]));
}

TEST_CASE(array_scal_copy_iamax, "[array]") {
    vm_float_t x[4] = { VM_F(1.0), VM_F(-2.0), VM_F(3.5), VM_F(0.0) };
    vm_scal(x, VM_F(2.0), 4);
    REQUIRE(VECMAT_EQ(x[0], VM_F(2.0), EPSILON));
    REQUIRE(VECMAT_EQ(x[1], VM_F(-4.0), EPSILON));
    REQUIRE(VECMAT_EQ(x[2], VM_F(7.0), EPSILON));
    REQUIRE(VECMAT_EQ(x[3], VM_F(0.0), EPSILON));

    vm_float_t y[4];
    vm_copy(y, x, 4);
    REQUIRE(VECMAT_EQ(y[0], x[0], EPSILON));
    REQUIRE(VECMAT_EQ(y[3], x[3], EPSILON));
    vm_copy(y, y, 4);
    REQUIRE(VECMAT_EQ(y[1], VM_F(-4.0), EPSILON));

    const vm_float_t v[5] = { VM_F(1.0), VM_F(-4.0), VM_F(3.0), VM_F(-4.0), VM_F(2.0) };
    REQUIRE(vm_iamax(v, 5) == 1);

    const vm_float_t nans[3] = { NAN, VM_F(-2.0), NAN };
    REQUIRE(vm_iamax(nans, 3) == 1);
    const vm_float_t all_nan[2] = { NAN, NAN };
    REQUIRE(vm_iamax(all_nan, 2) == -1);

    vm_scal(NULL, VM_F(1.0), 0);
    vm_copy(NULL, NULL, -1);
    REQUIRE(vm_iamax(NULL, 0) == -1);
    REQUIRE(vm_iamax(NULL, -3) == -1);

    /* SIMD width plus a scalar tail. `alpha == 1` still writes. */
    vm_float_t wide[17];
    vm_float_t ones[17];
    for (int i = 0; i < 17; ++i) {
        wide[i] = VM_F(0.5) * (vm_float_t)(i - 8);
        ones[i] = wide[i];
    }
    vm_scal(wide, VM_F(-2.0), 17);
    for (int i = 0; i < 17; ++i) {
        REQUIRE(VECMAT_EQ(wide[i], VM_F(-1.0) * (vm_float_t)(i - 8), EPSILON));
    }
    vm_scal(ones, VM_F(1.0), 17);
    for (int i = 0; i < 17; ++i) {
        REQUIRE(ones[i] == VM_F(0.5) * (vm_float_t)(i - 8));
    }

    vm_float_t zeros[9] = {
        VM_F(0.0), -VM_F(0.0), VM_F(1.0), -VM_F(1.0), VM_F(0.0),
        -VM_F(0.0), VM_F(2.0), -VM_F(2.0), VM_F(0.0)
    };
    vm_scal(zeros, VM_F(-1.0), 9);
    REQUIRE(zeros[0] == VM_F(0.0) && signbit(zeros[0]));
    REQUIRE(zeros[1] == VM_F(0.0) && !signbit(zeros[1]));
    REQUIRE(VECMAT_EQ(zeros[2], VM_F(-1.0), EPSILON));
    REQUIRE(VECMAT_EQ(zeros[3], VM_F(1.0), EPSILON));

    /* Cross the short-vector cutoff used by `vm_scal`. */
    vm_float_t x32[32];
    for (int i = 0; i < 32; ++i) {
        x32[i] = VM_F(0.5);
    }
    vm_scal(x32, VM_F(4.0), 32);
    for (int i = 0; i < 32; ++i) {
        REQUIRE(VECMAT_EQ(x32[i], VM_F(2.0), EPSILON));
    }
}

TEST_CASE(array_nrm2_asum, "[array]") {
    const vm_float_t v[3] = { VM_F(3.0), VM_F(-4.0), VM_F(0.0) };
    REQUIRE(VECMAT_EQ(vm_nrm2(v, 3), VM_F(5.0), EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(vm_asum(v, 3), VM_F(7.0), EPSILON));

    const vm_float_t big[2] = { VM_F(1e20), VM_F(-1e20) };
    const vm_float_t expect = VM_F(1e20) * VECMAT_SQRT(VM_F(2.0));
    REQUIRE(VECMAT_EQ(vm_nrm2(big, 2), expect, expect * EPSILON * VM_F(8.0)));
    REQUIRE(isfinite(vm_nrm2(big, 2)));

    const vm_float_t special[2] = { VM_F(1.0), NAN };
    REQUIRE(isnan(vm_nrm2(special, 2)));
    const vm_float_t infv[2] = { VM_F(1.0), -INFINITY };
    REQUIRE(isinf(vm_nrm2(infv, 2)) && !signbit(vm_nrm2(infv, 2)));
}

TEST_CASE(array_nrm2_asum_long, "[array]") {
    enum { n = 1024 };
    vm_float_t ones[n];
    vm_float_t mixed[n];
    vm_float_t tiny[n];
    for (int i = 0; i < n; ++i) {
        ones[i] = VM_F(1.0);
        mixed[i] = VM_F(1.0);
        tiny[i] = VM_F(0.1);
    }
    mixed[n / 2] = VM_F(1e20);

    REQUIRE(VECMAT_EQ(vm_nrm2(ones, n), VECMAT_SQRT((vm_float_t)n), EPSILON * VM_F(32.0)));
    const vm_float_t mixed_n = vm_nrm2(mixed, n);
    const vm_float_t mixed_expect = VM_F(1e20);
    REQUIRE(isfinite(mixed_n));
    REQUIRE(VECMAT_EQ(mixed_n, mixed_expect, mixed_expect * EPSILON * VM_F(32.0)));

    REQUIRE(VECMAT_EQ(vm_asum(ones, n), (vm_float_t)n, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(vm_asum(tiny, n), VM_F(0.1) * (vm_float_t)n, EPSILON * VM_F(64.0)));
}

TEST_CASE(array_suffix_matches_unsuffixed, "[array]") {
    const vm_float_t a[2] = { VM_F(1.0), VM_F(2.0) };
    const vm_float_t b[2] = { VM_F(3.0), VM_F(4.0) };
    vm_float_t r[2];
    vm_float_t s[2];
    vm_array_add(r, a, b, 2);
#if VECMAT_FLOAT_BITS == 64
    vm_array_add64(s, a, b, 2);
#else
    vm_array_add32(s, a, b, 2);
#endif
    REQUIRE(VECMAT_EQ(r[0], s[0], EPSILON));
    REQUIRE(VECMAT_EQ(r[1], s[1], EPSILON));
    REQUIRE(VECMAT_EQ(r[0], VM_F(4.0), EPSILON));
}

TEST_CASE(rsqrt_specials_and_normals, "[array]") {
    const vm_float_t x[6] = {
        VM_F(0.0), neg_zero(), INFINITY, VM_F(-1.0), -INFINITY, NAN
    };
    vm_float_t y[6];
    vm_rsqrt_array(y, x, 6);
    REQUIRE(isinf(y[0]) && !signbit(y[0]));
    REQUIRE(isinf(y[1]) && signbit(y[1]));
    REQUIRE(y[2] == VM_F(0.0) && !signbit(y[2]));
    REQUIRE(isnan(y[3]));
    REQUIRE(isnan(y[4]));
    REQUIRE(isnan(y[5]));

    vm_float_t squares[3] = { VM_F(1.0), VM_F(4.0), VM_F(0.25) };
    vm_rsqrt_array(squares, squares, 3);
    REQUIRE(VECMAT_EQ(squares[0], VM_F(1.0), EPSILON));
    REQUIRE(VECMAT_EQ(squares[1], VM_F(0.5), EPSILON));
    REQUIRE(VECMAT_EQ(squares[2], VM_F(2.0), EPSILON));

#ifdef VECMAT_USE_F64
    const vm_float_t sub = 0x1p-140;
    const vm_float_t expect = 0x1p70;
#else
    const vm_float_t sub = 0x1p-140f;
    const vm_float_t expect = 0x1p70f;
#endif
    vm_float_t got;
    vm_rsqrt_array(&got, &sub, 1);
    REQUIRE(VECMAT_EQ(got, expect, EPSILON));

    const vm_float_t sample = VM_F(2.5);
    vm_rsqrt_array(&got, &sample, 1);
    const double ref = 1.0 / sqrt((double)sample);
    const double ulp = 2.0 * (double)MACH_EPS * fabs(ref);
    REQUIRE(fabs((double)got - ref) <= ulp + (double)MACH_EPS);

    /* wider positive range, including a tail past the SIMD width */
    vm_float_t xs[17];
    vm_float_t ys[17];
    for (int i = 0; i < 17; ++i) {
        xs[i] = VM_F(0.1) * (vm_float_t)(i + 1);
    }
    vm_rsqrt_array(ys, xs, 17);
    for (int i = 0; i < 17; ++i) {
        const double r = 1.0 / sqrt((double)xs[i]);
        const double bound = 2.0 * (double)MACH_EPS * fabs(r);
        REQUIRE(fabs((double)ys[i] - r) <= bound + (double)MACH_EPS);
    }
}

/**
 * @brief Same steps as `vm_array_silu`, in IEEE-754 double.
 */
static double silu_double(const double x)
{
    const double sig = 1.0 / (1.0 + exp(-x));
    return x * sig;
}

static double silu_abs_tol(const double x)
{
    return 16.0 * (double)EPSILON * (1.0 + fabs(x));
}

static void require_silu(const vm_float_t *got, const vm_float_t *x, const int n)
{
    for (int i = 0; i < n; ++i) {
        const double xd = (double)x[i];
        REQUIRE(isfinite(xd));
        REQUIRE(fabs((double)got[i] - silu_double(xd)) < silu_abs_tol(xd));
    }
}

static void fill_sentinel(vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        p[i] = v;
    }
}

static void require_sentinel(const vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        REQUIRE(p[i] == v);
    }
}

TEST_CASE(array_silu_matches_double_reference, "[array]") {
    const vm_float_t samples[] = {
        VM_F(0.0), VM_F(1.0), VM_F(-1.0), VM_F(2.0), VM_F(-2.0),
        VM_F(0.5), VM_F(-0.5), VM_F(20.0), VM_F(-20.0),
        VM_F(40.0), VM_F(-40.0), VM_F(100.0), VM_F(-100.0)
    };
    enum { N = (int)(sizeof(samples) / sizeof(samples[0])) };
    vm_float_t y[N];
    REQUIRE(vm_array_silu(y, samples, N));
    require_silu(y, samples, N);

    /* exp(-800) overflows both widths, so the positive tail is exact. */
    const vm_float_t huge[2] = { VM_F(800.0), VM_F(-800.0) };
    vm_float_t huge_out[2];
    REQUIRE(vm_array_silu(huge_out, huge, 2));
    REQUIRE(huge_out[0] == VM_F(800.0));
    REQUIRE(huge_out[1] == VM_F(0.0) && signbit(huge_out[1]));
    require_silu(huge_out, huge, 2);

    vm_float_t odd[7];
    for (int i = 0; i < 7; ++i) {
        odd[i] = VM_F(0.35) * (vm_float_t)(i - 3);
    }
    vm_float_t odd_out[7];
    REQUIRE(vm_array_silu(odd_out, odd, 7));
    require_silu(odd_out, odd, 7);

    vm_float_t inplace[7];
    for (int i = 0; i < 7; ++i) {
        inplace[i] = odd[i];
    }
    REQUIRE(vm_array_silu(inplace, inplace, 7));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(inplace[i] == odd_out[i]);
    }

    const vm_float_t one = VM_F(1.0);
    vm_float_t one_out;
    REQUIRE(vm_array_silu(&one_out, &one, 1));
    require_silu(&one_out, &one, 1);
}

TEST_CASE(array_silu_specials, "[array]") {
    const vm_float_t x[5] = {
        VM_F(0.0), neg_zero(), INFINITY, -INFINITY, NAN
    };
    vm_float_t y[5];
    REQUIRE(vm_array_silu(y, x, 5));
    REQUIRE(y[0] == VM_F(0.0) && !signbit(y[0]));
    REQUIRE(y[1] == VM_F(0.0) && signbit(y[1]));
    REQUIRE(isinf(y[2]) && !signbit(y[2]));
    REQUIRE(isnan(y[3]));
    REQUIRE(isnan(y[4]));
}

TEST_CASE(array_silu_rejects_without_writing, "[array]") {
    const vm_float_t x[4] = { VM_F(1.0), VM_F(-2.0), VM_F(3.0), VM_F(0.5) };
    vm_float_t y[4];
    const vm_float_t sentinel = VM_F(7.5);
    fill_sentinel(y, 4, sentinel);

    REQUIRE(!vm_array_silu(NULL, x, 4));
    REQUIRE(!vm_array_silu(y, NULL, 4));
    require_sentinel(y, 4, sentinel);
    REQUIRE(!vm_array_silu(NULL, NULL, 4));
    REQUIRE(!vm_array_silu(y, x, 0));
    REQUIRE(!vm_array_silu(y, x, -1));
    REQUIRE(!vm_array_silu(NULL, NULL, 0));
    REQUIRE(!vm_array_silu(NULL, NULL, -3));
    require_sentinel(y, 4, sentinel);
}

TEST_CASE(array_silu_suffix_matches_unsuffixed, "[array]") {
    const vm_float_t x[2] = { VM_F(1.0), VM_F(-1.0) };
    vm_float_t a[2];
    vm_float_t b[2];
    REQUIRE(vm_array_silu(a, x, 2));
#if VECMAT_FLOAT_BITS == 64
    REQUIRE(vm_array_silu64(b, x, 2));
#else
    REQUIRE(vm_array_silu32(b, x, 2));
#endif
    REQUIRE(a[0] == b[0]);
    REQUIRE(a[1] == b[1]);
    require_silu(a, x, 2);
}
