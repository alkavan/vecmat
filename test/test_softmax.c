// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "unitest.h"

enum { SOFTMAX_CAP = 16 };

/**
 * @brief Same steps as `vm_softmax`, in IEEE-754 double, over the prefix `used`.
 */
static void softmax_scalar_ref(double *dst, const double *src, const int cols,
                               const int used, const double temperature)
{
    double max_logit = src[0];
    for (int j = 1; j < used; ++j) {
        if (src[j] > max_logit) {
            max_logit = src[j];
        }
    }

    double sum = 0.0;
    for (int j = 0; j < used; ++j) {
        dst[j] = exp((src[j] - max_logit) / temperature);
        sum += dst[j];
    }
    for (int j = 0; j < used; ++j) {
        dst[j] /= sum;
    }
    for (int j = used; j < cols; ++j) {
        dst[j] = 0.0;
    }
}

static vm_float_t elem_tol(const int cols)
{
    return VM_F(32.0) * (vm_float_t)cols * EPSILON;
}

static vm_float_t sum_tol(const int cols)
{
    return VM_F(16.0) * (vm_float_t)cols * EPSILON;
}

static void require_matches_ref(const vm_float_t *got, const vm_float_t *x,
                                const int cols, const int used,
                                const vm_float_t temperature)
{
    double src[SOFTMAX_CAP];
    double ref[SOFTMAX_CAP];
    for (int j = 0; j < cols; ++j) {
        src[j] = (double)x[j];
    }
    softmax_scalar_ref(ref, src, cols, used, (double)temperature);

    vm_float_t sum = VM_F(0.0);
    for (int j = 0; j < cols; ++j) {
        REQUIRE(VECMAT_EQ(got[j], (vm_float_t)ref[j], elem_tol(cols)));
        sum += got[j];
        if (j >= used) {
            REQUIRE(got[j] == VM_F(0.0));
            REQUIRE(!signbit(got[j]));
        }
    }
    REQUIRE(VECMAT_EQ(sum, VM_F(1.0), sum_tol(cols)));
}

static void fill(vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        p[i] = v;
    }
}

static void require_fill(const vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        REQUIRE(p[i] == v);
    }
}

TEST_CASE(softmax_rows_match_double_reference, "[softmax]") {
    const vm_float_t one[1] = { VM_F(4.0) };
    vm_float_t out[SOFTMAX_CAP];
    REQUIRE(vm_softmax(out, one, 1, 1, VM_F(1.0)));
    require_matches_ref(out, one, 1, 1, VM_F(1.0));
    REQUIRE(VECMAT_EQ(out[0], VM_F(1.0), EPSILON));

    const vm_float_t uniform[3] = { VM_F(2.0), VM_F(2.0), VM_F(2.0) };
    REQUIRE(vm_softmax(out, uniform, 1, 3, VM_F(1.0)));
    require_matches_ref(out, uniform, 3, 3, VM_F(1.0));
    REQUIRE(VECMAT_EQ(out[0], VM_F(1.0) / VM_F(3.0), elem_tol(3)));

    const vm_float_t ramp[3] = { VM_F(0.0), VM_F(1.0), VM_F(2.0) };
    REQUIRE(vm_softmax(out, ramp, 1, 3, VM_F(1.0)));
    require_matches_ref(out, ramp, 3, 3, VM_F(1.0));

    const vm_float_t pair[2] = { VM_F(0.0), VECMAT_LOG(VM_F(3.0)) };
    REQUIRE(vm_softmax(out, pair, 1, 2, VM_F(1.0)));
    require_matches_ref(out, pair, 2, 2, VM_F(1.0));

    const vm_float_t odd[5] = {
        VM_F(-1.5), VM_F(0.25), VM_F(3.0), VM_F(-0.5), VM_F(1.25)
    };
    REQUIRE(vm_softmax(out, odd, 1, 5, VM_F(1.0)));
    require_matches_ref(out, odd, 5, 5, VM_F(1.0));

    const vm_float_t rows[6] = {
        VM_F(0.0), VM_F(0.0), VM_F(0.0),
        VM_F(1.0), VM_F(-1.0), VM_F(0.5)
    };
    REQUIRE(vm_softmax(out, rows, 2, 3, VM_F(1.0)));
    require_matches_ref(out, rows, 3, 3, VM_F(1.0));
    require_matches_ref(out + 3, rows + 3, 3, 3, VM_F(1.0));

    const vm_float_t hot[3] = { VM_F(1000.0), VM_F(1001.0), VM_F(1002.0) };
    REQUIRE(vm_softmax(out, hot, 1, 3, VM_F(1.0)));
    require_matches_ref(out, hot, 3, 3, VM_F(1.0));
    for (int j = 0; j < 3; ++j) {
        REQUIRE(isfinite(out[j]));
    }
}

TEST_CASE(softmax_shift_and_temperature, "[softmax]") {
    const vm_float_t base[3] = { VM_F(0.0), VM_F(1.0), VM_F(2.0) };
    const vm_float_t shifted[3] = { VM_F(1000.0), VM_F(1001.0), VM_F(1002.0) };
    vm_float_t a[3];
    vm_float_t b[3];
    REQUIRE(vm_softmax(a, base, 1, 3, VM_F(1.0)));
    REQUIRE(vm_softmax(b, shifted, 1, 3, VM_F(1.0)));
    for (int j = 0; j < 3; ++j) {
        REQUIRE(VECMAT_EQ(a[j], b[j], elem_tol(3)));
    }

    const vm_float_t wide[2] = { VM_F(0.0), VM_F(2.0) };
    const vm_float_t half[2] = { VM_F(0.0), VM_F(1.0) };
    vm_float_t scaled[2];
    vm_float_t plain[2];
    REQUIRE(vm_softmax(scaled, wide, 1, 2, VM_F(2.0)));
    REQUIRE(vm_softmax(plain, half, 1, 2, VM_F(1.0)));
    REQUIRE(VECMAT_EQ(scaled[0], plain[0], elem_tol(2)));
    REQUIRE(VECMAT_EQ(scaled[1], plain[1], elem_tol(2)));
    require_matches_ref(scaled, wide, 2, 2, VM_F(2.0));
}

TEST_CASE(softmax_inplace_alias, "[softmax]") {
    const vm_float_t src[4] = { VM_F(1.0), VM_F(3.0), VM_F(-2.0), VM_F(0.5) };
    vm_float_t inplace[4];
    vm_float_t separate[4];
    for (int i = 0; i < 4; ++i) {
        inplace[i] = src[i];
    }
    REQUIRE(vm_softmax(separate, src, 2, 2, VM_F(1.0)));
    REQUIRE(vm_softmax(inplace, inplace, 2, 2, VM_F(1.0)));
    for (int i = 0; i < 4; ++i) {
        REQUIRE(inplace[i] == separate[i]);
    }
    require_matches_ref(inplace, src, 2, 2, VM_F(1.0));
    require_matches_ref(inplace + 2, src + 2, 2, 2, VM_F(1.0));
}

TEST_CASE(softmax_rejects_without_writing, "[softmax]") {
    const vm_float_t x[4] = { VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0) };
    vm_float_t out[4];
    const vm_float_t sentinel = VM_F(7.5);
    const vm_float_t neg0 = VECMAT_COPYSIGN(VM_F(0.0), VM_F(-1.0));
    fill(out, 4, sentinel);

    REQUIRE(!vm_softmax(NULL, x, 2, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax(out, NULL, 2, 2, VM_F(1.0)));
    require_fill(out, 4, sentinel);
    REQUIRE(!vm_softmax(NULL, NULL, 2, 2, VM_F(1.0)));

    REQUIRE(!vm_softmax(out, x, 0, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax(out, x, 2, 0, VM_F(1.0)));
    REQUIRE(!vm_softmax(out, x, -1, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax(out, x, 2, -3, VM_F(1.0)));
    REQUIRE(!vm_softmax(out, x, 2, 2, VM_F(0.0)));
    REQUIRE(!vm_softmax(out, x, 2, 2, VM_F(-1.0)));
    REQUIRE(!vm_softmax(out, x, 2, 2, neg0));
    REQUIRE(!vm_softmax(out, x, 2, 2, (vm_float_t)NAN));
    require_fill(out, 4, sentinel);
}

TEST_CASE(softmax_causal_square, "[softmax]") {
    const vm_float_t x[9] = {
        VM_F(0.0), VM_F(80.0), VM_F(80.0),
        VM_F(1.0), VM_F(0.0), VM_F(80.0),
        VM_F(0.0), VM_F(1.0), VM_F(2.0)
    };
    vm_float_t out[9];
    REQUIRE(vm_softmax_causal(out, x, 3, 3, VM_F(1.0)));

    require_matches_ref(out, x, 3, 1, VM_F(1.0));
    REQUIRE(VECMAT_EQ(out[0], VM_F(1.0), EPSILON));
    REQUIRE(out[1] == VM_F(0.0) && !signbit(out[1]));
    REQUIRE(out[2] == VM_F(0.0) && !signbit(out[2]));

    require_matches_ref(out + 3, x + 3, 3, 2, VM_F(1.0));
    REQUIRE(out[5] == VM_F(0.0) && !signbit(out[5]));

    require_matches_ref(out + 6, x + 6, 3, 3, VM_F(1.0));

    vm_float_t full[3];
    REQUIRE(vm_softmax(full, x + 6, 1, 3, VM_F(1.0)));
    for (int j = 0; j < 3; ++j) {
        REQUIRE(out[6 + j] == full[j]);
    }

    const vm_float_t one[1] = { VM_F(-4.0) };
    vm_float_t single[1];
    REQUIRE(vm_softmax_causal(single, one, 1, 1, VM_F(1.0)));
    REQUIRE(VECMAT_EQ(single[0], VM_F(1.0), EPSILON));

    vm_float_t inplace[9];
    for (int i = 0; i < 9; ++i) {
        inplace[i] = x[i];
    }
    REQUIRE(vm_softmax_causal(inplace, inplace, 3, 3, VM_F(1.0)));
    for (int i = 0; i < 9; ++i) {
        REQUIRE(inplace[i] == out[i]);
    }
}

TEST_CASE(softmax_causal_rejects_without_writing, "[softmax]") {
    const vm_float_t x[6] = {
        VM_F(1.0), VM_F(2.0), VM_F(3.0),
        VM_F(4.0), VM_F(5.0), VM_F(6.0)
    };
    vm_float_t out[6];
    const vm_float_t sentinel = VM_F(7.5);
    fill(out, 6, sentinel);

    REQUIRE(!vm_softmax_causal(out, x, 2, 3, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(out, x, 3, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(out, x, 1, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(NULL, x, 2, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(out, NULL, 2, 2, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(out, x, 0, 0, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(out, x, -2, -2, VM_F(1.0)));
    REQUIRE(!vm_softmax_causal(out, x, 2, 2, VM_F(0.0)));
    REQUIRE(!vm_softmax_causal(out, x, 2, 2, VM_F(-0.5)));
    REQUIRE(!vm_softmax_causal(out, x, 2, 2, (vm_float_t)NAN));
    require_fill(out, 6, sentinel);
}
