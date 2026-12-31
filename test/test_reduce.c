// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "unitest.h"

static vm_float_t neg_zero(void)
{
    return VECMAT_COPYSIGN(VM_F(0.0), VM_F(-1.0));
}

TEST_CASE(sum_compensated_recovers_one, "[reduce]") {
#ifdef VECMAT_USE_F64
    const vm_float_t big = 0x1p53;
#else
    const vm_float_t big = 0x1p24f;
#endif
    const vm_float_t x[3] = { big, VM_F(1.0), -big };
    const vm_float_t ones[3] = { VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    REQUIRE(vm_sum_compensated(x, 3) == VM_F(1.0));
    REQUIRE(vm_dot_compensated(x, ones, 3) == VM_F(1.0));
    const vm_float_t v[4] = { VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0) };
    REQUIRE(vm_dot_compensated(v, v, 4) == VM_F(30.0));
    REQUIRE(vm_sum_compensated(NULL, 0) == VM_F(0.0));
    REQUIRE(!signbit(vm_sum_compensated(NULL, -2)));
    REQUIRE(vm_dot_compensated(NULL, NULL, 0) == VM_F(0.0));
}

TEST_CASE(vm_dot_uncompensated, "[reduce]") {
    const vm_float_t a[3] = { VM_F(1.0), VM_F(2.0), VM_F(3.0) };
    const vm_float_t b[3] = { VM_F(4.0), VM_F(-1.0), VM_F(0.5) };
    REQUIRE(VECMAT_EQ(vm_dot(a, b, 3), VM_F(3.5), EPSILON));
    REQUIRE(VECMAT_EQ(vm_dot(a, a, 3), VM_F(14.0), EPSILON));
    REQUIRE(vm_dot(NULL, NULL, 0) == VM_F(0.0));
    REQUIRE(!signbit(vm_dot(NULL, NULL, -2)));
    REQUIRE(vm_dot(a, NULL, 3) == VM_F(0.0));

    enum { n = 1024 };
    vm_float_t ones[n];
    vm_float_t ramp[n];
    for (int i = 0; i < n; ++i) {
        ones[i] = VM_F(1.0);
        ramp[i] = (vm_float_t)(i + 1);
    }
    REQUIRE(VECMAT_EQ(vm_dot(ones, ones, n), (vm_float_t)n, EPSILON * VM_F(8.0)));
    REQUIRE(VECMAT_EQ(vm_dot(ones, ramp, n), (vm_float_t)n * (vm_float_t)(n + 1) / VM_F(2.0),
                      EPSILON * (vm_float_t)n * (vm_float_t)n));
    REQUIRE(VECMAT_EQ(vm_dot(ones, ramp, 16), VM_F(136.0), EPSILON * VM_F(16.0)));
    REQUIRE(VECMAT_EQ(vm_dot(ones, ramp, 32), VM_F(528.0), EPSILON * VM_F(32.0)));
#if VECMAT_FLOAT_BITS == 64
    REQUIRE(vm_dot64(a, b, 3) == vm_dot(a, b, 3));
#else
    REQUIRE(vm_dot32(a, b, 3) == vm_dot(a, b, 3));
#endif
}

TEST_CASE(sum_compensated_many_small_terms, "[reduce]") {
    enum { n = 1000 };
    vm_float_t x[n];
    for (int i = 0; i < n; ++i) {
        x[i] = VM_F(0.1);
    }
    const vm_float_t got = vm_sum_compensated(x, n);
    REQUIRE(VECMAT_EQ(got, VM_F(100.0), EPSILON * VM_F(100.0)));
}

TEST_CASE(sum_f32f64_widens_before_multiply, "[reduce]") {
    const float big24 = 0x1p24f;
    const float x24[3] = { big24, 1.0f, -big24 };
    const float ones[3] = { 1.0f, 1.0f, 1.0f };
    REQUIRE(vm_sum_f32f64(x24, 3) == 1.0);
    REQUIRE(vm_dot_f32f64(x24, ones, 3) == 1.0);

    const float big53 = 0x1p53f;
    const float x53[3] = { big53, 1.0f, -big53 };
    REQUIRE(vm_sum_f32f64(x53, 3) == 1.0);
    REQUIRE(vm_dot_f32f64(x53, ones, 3) == 1.0);

    const float huge = 1.0e30f;
    const double prod = vm_dot_f32f64(&huge, &huge, 1);
    REQUIRE(isfinite(prod));
    REQUIRE(isinf(huge * huge));
    REQUIRE(prod == (double)huge * (double)huge);
    REQUIRE(vm_sum_f32f64(NULL, 0) == 0.0);
    REQUIRE(!signbit(vm_dot_f32f64(NULL, NULL, -1)));
}

TEST_CASE(array_minmax_policy, "[reduce]") {
    vm_float_t lo = VM_F(5.0);
    vm_float_t hi = VM_F(6.0);
    REQUIRE(!vm_array_minmax(&lo, &hi, NULL, 0));
    REQUIRE(!vm_array_minmax(&lo, &hi, NULL, -3));
    REQUIRE(VECMAT_EQ(lo, VM_F(5.0), EPSILON));
    REQUIRE(VECMAT_EQ(hi, VM_F(6.0), EPSILON));

    const vm_float_t nans[3] = { NAN, NAN, NAN };
    REQUIRE(!vm_array_minmax(&lo, &hi, nans, 3));
    REQUIRE(VECMAT_EQ(lo, VM_F(5.0), EPSILON));
    REQUIRE(VECMAT_EQ(hi, VM_F(6.0), EPSILON));

    const vm_float_t zeros[2] = { VM_F(0.0), neg_zero() };
    REQUIRE(vm_array_minmax(&lo, &hi, zeros, 2));
    REQUIRE(lo == VM_F(0.0) && signbit(lo));
    REQUIRE(hi == VM_F(0.0) && !signbit(hi));

    const vm_float_t zeros_rev[2] = { neg_zero(), VM_F(0.0) };
    REQUIRE(vm_array_minmax(&lo, &hi, zeros_rev, 2));
    REQUIRE(signbit(lo));
    REQUIRE(!signbit(hi));

    const vm_float_t only_neg[1] = { neg_zero() };
    REQUIRE(vm_array_minmax(&lo, &hi, only_neg, 1));
    REQUIRE(signbit(lo) && signbit(hi));

    const vm_float_t mixed[5] = { NAN, VM_F(2.0), -INFINITY, VM_F(-1.0), INFINITY };
    REQUIRE(vm_array_minmax(&lo, &hi, mixed, 5));
    REQUIRE(isinf(lo) && signbit(lo));
    REQUIRE(isinf(hi) && !signbit(hi));
}

TEST_CASE(knn_keeps_three_smallest, "[reduce][knn]") {
    vm_float_t dist[3];
    int id[3];
    vm_knn_reset(dist, id, 3);
    REQUIRE(vm_knn_insert(dist, id, 3, VM_F(5.0), 1));
    REQUIRE(vm_knn_insert(dist, id, 3, VM_F(1.0), 2));
    REQUIRE(vm_knn_insert(dist, id, 3, VM_F(3.0), 3));
    REQUIRE(vm_knn_insert(dist, id, 3, VM_F(4.0), 4));
    REQUIRE(!vm_knn_insert(dist, id, 3, VM_F(9.0), 5));
    REQUIRE(!vm_knn_insert(dist, id, 3, NAN, 6));
    REQUIRE(dist[0] == VM_F(1.0) && id[0] == 2);
    REQUIRE(dist[1] == VM_F(3.0) && id[1] == 3);
    REQUIRE(dist[2] == VM_F(4.0) && id[2] == 4);
}
