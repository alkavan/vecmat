// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "unitest.h"

enum { RMS_CAP = 16 };

static double rms_abs_tol(const int cols, const double mag)
{
    return 32.0 * (double)cols * (double)EPSILON * (1.0 + fabs(mag));
}

static void promote(double *dst, const vm_float_t *src, const int n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] = (double)src[i];
    }
}

/**
 * @brief Same steps as `vm_rmsnorm` on one row, in IEEE-754 double.
 *
 * `h` receives `x`, or `x + residual` when `residual` is set.
 */
static void rms_ref_row(double *y, double *h, const double *x,
                        const double *weight, const double *residual,
                        const int cols, const double epsilon)
{
    double sumsq = 0.0;
    for (int j = 0; j < cols; ++j) {
        double v = x[j];
        if (residual) {
            v += residual[j];
        }
        h[j] = v;
        sumsq += v * v;
    }

    const double rms = sqrt(sumsq / (double)cols + epsilon);
    for (int j = 0; j < cols; ++j) {
        double nrm = h[j] / rms;
        if (weight) {
            nrm *= weight[j];
        }
        y[j] = nrm;
    }
}

static void require_row(const vm_float_t *got, const vm_float_t *hgot,
                        const vm_float_t *x, const vm_float_t *weight,
                        const vm_float_t *residual, const int cols,
                        const vm_float_t epsilon, const int check_h)
{
    double xd[RMS_CAP];
    double wd[RMS_CAP];
    double rd[RMS_CAP];
    double yd[RMS_CAP];
    double hd[RMS_CAP];
    REQUIRE(cols > 0 && cols <= RMS_CAP);
    promote(xd, x, cols);
    if (weight) {
        promote(wd, weight, cols);
    }
    if (residual) {
        promote(rd, residual, cols);
    }
    rms_ref_row(yd, hd, xd, weight ? wd : NULL, residual ? rd : NULL,
                cols, (double)epsilon);
    for (int j = 0; j < cols; ++j) {
        REQUIRE(fabs((double)got[j] - yd[j]) < rms_abs_tol(cols, fabs(yd[j])));
        if (check_h) {
            REQUIRE(hgot);
            REQUIRE(fabs((double)hgot[j] - hd[j]) < rms_abs_tol(cols, fabs(hd[j])));
        }
    }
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

static void copy_n(vm_float_t *dst, const vm_float_t *src, const int n)
{
    for (int i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

static void require_same(const vm_float_t *a, const vm_float_t *b, const int n)
{
    for (int i = 0; i < n; ++i) {
        REQUIRE(a[i] == b[i]);
    }
}

TEST_CASE(rmsnorm_rows_match_double_reference, "[rmsnorm]") {
    const vm_float_t eps = VM_F(0.5);
    const vm_float_t x34[2] = { VM_F(3.0), VM_F(4.0) };
    const vm_float_t w34[2] = { VM_F(2.0), VM_F(0.5) };
    vm_float_t y[RMS_CAP];
    const double rms13 = sqrt(13.0);

    REQUIRE(vm_rmsnorm(y, x34, w34, NULL, NULL, 1, 2, eps));
    REQUIRE(fabs((double)y[0] - (3.0 / rms13 * 2.0)) < rms_abs_tol(2, fabs(3.0 / rms13 * 2.0)));
    REQUIRE(fabs((double)y[1] - (4.0 / rms13 * 0.5)) < rms_abs_tol(2, fabs(4.0 / rms13 * 0.5)));
    require_row(y, NULL, x34, w34, NULL, 2, eps, 0);

    const vm_float_t one[1] = { VM_F(-2.0) };
    const vm_float_t wone[1] = { VM_F(0.25) };
    REQUIRE(vm_rmsnorm(y, one, wone, NULL, NULL, 1, 1, VM_F(1.0e-5)));
    require_row(y, NULL, one, wone, NULL, 1, VM_F(1.0e-5), 0);

    const vm_float_t odd[7] = {
        VM_F(-1.5), VM_F(0.25), VM_F(3.0), VM_F(-0.5),
        VM_F(1.25), VM_F(0.0), VM_F(2.5)
    };
    const vm_float_t wodd[7] = {
        VM_F(1.0), VM_F(-1.0), VM_F(0.5), VM_F(2.0),
        VM_F(1.5), VM_F(0.25), VM_F(-0.5)
    };
    REQUIRE(vm_rmsnorm(y, odd, wodd, NULL, NULL, 1, 7, VM_F(1.0e-5)));
    require_row(y, NULL, odd, wodd, NULL, 7, VM_F(1.0e-5), 0);

    /* Two rows do not share a norm. Row 0 is the [3, 4] case above. */
    const vm_float_t rows[4] = {
        VM_F(3.0), VM_F(4.0),
        VM_F(5.0), VM_F(12.0)
    };
    const vm_float_t wrow[2] = { VM_F(2.0), VM_F(0.5) };
    REQUIRE(vm_rmsnorm(y, rows, wrow, NULL, NULL, 2, 2, eps));
    REQUIRE(fabs((double)y[0] - (3.0 / rms13 * 2.0)) < rms_abs_tol(2, fabs(3.0 / rms13 * 2.0)));
    REQUIRE(fabs((double)y[1] - (4.0 / rms13 * 0.5)) < rms_abs_tol(2, fabs(4.0 / rms13 * 0.5)));
    require_row(y, NULL, rows, wrow, NULL, 2, eps, 0);
    require_row(y + 2, NULL, rows + 2, wrow, NULL, 2, eps, 0);

    const vm_float_t zeros[3] = { VM_F(0.0), VM_F(0.0), VM_F(0.0) };
    REQUIRE(vm_rmsnorm(y, zeros, NULL, NULL, NULL, 1, 3, VM_F(1.0)));
    require_row(y, NULL, zeros, NULL, NULL, 3, VM_F(1.0), 0);
    require_fill(y, 3, VM_F(0.0));

    vm_float_t inplace[7];
    vm_float_t separate[7];
    copy_n(inplace, odd, 7);
    REQUIRE(vm_rmsnorm(separate, odd, wodd, NULL, NULL, 1, 7, VM_F(1.0e-5)));
    REQUIRE(vm_rmsnorm(inplace, inplace, wodd, NULL, NULL, 1, 7, VM_F(1.0e-5)));
    require_same(inplace, separate, 7);
}

TEST_CASE(rmsnorm_weight_null_skips_scale, "[rmsnorm]") {
    const vm_float_t eps = VM_F(0.5);
    const vm_float_t x[2] = { VM_F(3.0), VM_F(4.0) };
    const vm_float_t ones[2] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t scaled[2] = { VM_F(2.0), VM_F(0.5) };
    vm_float_t bare[2];
    vm_float_t with_ones[2];
    vm_float_t with_scale[2];
    const double rms13 = sqrt(13.0);

    REQUIRE(vm_rmsnorm(bare, x, NULL, NULL, NULL, 1, 2, eps));
    REQUIRE(fabs((double)bare[0] - (3.0 / rms13)) < rms_abs_tol(2, fabs(3.0 / rms13)));
    REQUIRE(fabs((double)bare[1] - (4.0 / rms13)) < rms_abs_tol(2, fabs(4.0 / rms13)));
    require_row(bare, NULL, x, NULL, NULL, 2, eps, 0);

    REQUIRE(vm_rmsnorm(with_ones, x, ones, NULL, NULL, 1, 2, eps));
    require_same(bare, with_ones, 2);

    REQUIRE(vm_rmsnorm(with_scale, x, scaled, NULL, NULL, 1, 2, eps));
    REQUIRE(with_scale[0] != bare[0]);
    REQUIRE(with_scale[1] != bare[1]);

    const vm_float_t residual[2] = { VM_F(1.0), VM_F(-1.0) };
    vm_float_t y[2];
    vm_float_t h[2];
    REQUIRE(vm_rmsnorm(y, x, NULL, residual, h, 1, 2, eps));
    require_row(y, h, x, NULL, residual, 2, eps, 1);
    REQUIRE(h[0] == VM_F(4.0));
    REQUIRE(h[1] == VM_F(3.0));
    REQUIRE(fabs((double)y[0] - (4.0 / rms13)) < rms_abs_tol(2, fabs(4.0 / rms13)));
    REQUIRE(fabs((double)y[1] - (3.0 / rms13)) < rms_abs_tol(2, fabs(3.0 / rms13)));
}

TEST_CASE(rmsnorm_residual_preadd, "[rmsnorm]") {
    const vm_float_t eps = VM_F(0.5);
    const vm_float_t x[4] = {
        VM_F(3.0), VM_F(4.0),
        VM_F(1.0), VM_F(-2.0)
    };
    const vm_float_t residual[4] = {
        VM_F(1.0), VM_F(-1.0),
        VM_F(0.5), VM_F(0.25)
    };
    const vm_float_t w[2] = { VM_F(2.0), VM_F(0.5) };
    vm_float_t y[4];
    vm_float_t h[4];
    vm_float_t x_keep[4];
    vm_float_t r_keep[4];
    const double rms13 = sqrt(13.0);
    const vm_float_t sentinel = VM_F(7.5);

    copy_n(x_keep, x, 4);
    copy_n(r_keep, residual, 4);
    REQUIRE(vm_rmsnorm(y, x_keep, w, r_keep, h, 2, 2, eps));
    require_same(x_keep, x, 4);
    require_same(r_keep, residual, 4);
    REQUIRE(h[0] == VM_F(4.0));
    REQUIRE(h[1] == VM_F(3.0));
    REQUIRE(fabs((double)y[0] - (4.0 / rms13 * 2.0)) < rms_abs_tol(2, fabs(4.0 / rms13 * 2.0)));
    REQUIRE(fabs((double)y[1] - (3.0 / rms13 * 0.5)) < rms_abs_tol(2, fabs(3.0 / rms13 * 0.5)));
    require_row(y, h, x, w, residual, 2, eps, 1);
    require_row(y + 2, h + 2, x + 2, w, residual + 2, 2, eps, 1);

    vm_float_t y_nosave[4];
    copy_n(x_keep, x, 4);
    copy_n(r_keep, residual, 4);
    REQUIRE(vm_rmsnorm(y_nosave, x_keep, w, r_keep, NULL, 2, 2, eps));
    require_same(y_nosave, y, 4);
    require_same(x_keep, x, 4);
    require_same(r_keep, residual, 4);

    vm_float_t untouched[4];
    vm_float_t y_plain[4];
    fill(untouched, 4, sentinel);
    REQUIRE(vm_rmsnorm(y_plain, x, w, NULL, untouched, 2, 2, eps));
    require_fill(untouched, 4, sentinel);
    require_row(y_plain, NULL, x, w, NULL, 2, eps, 0);
    require_row(y_plain + 2, NULL, x + 2, w, NULL, 2, eps, 0);
    REQUIRE(y_plain[0] != y[0]);
}

TEST_CASE(rmsnorm_residual_out_aliases_residual, "[rmsnorm]") {
    const vm_float_t eps = VM_F(1.0e-5);
    const vm_float_t x[4] = {
        VM_F(0.5), VM_F(-1.25),
        VM_F(2.0), VM_F(0.75)
    };
    const vm_float_t residual[4] = {
        VM_F(1.0), VM_F(0.5),
        VM_F(-0.25), VM_F(1.5)
    };
    const vm_float_t w[2] = { VM_F(1.25), VM_F(-0.5) };
    vm_float_t y_sep[4];
    vm_float_t h_sep[4];
    vm_float_t residual_alias[4];
    vm_float_t y_alias[4];

    REQUIRE(vm_rmsnorm(y_sep, x, w, residual, h_sep, 2, 2, eps));
    copy_n(residual_alias, residual, 4);
    REQUIRE(vm_rmsnorm(y_alias, x, w, residual_alias, residual_alias, 2, 2, eps));
    require_same(y_alias, y_sep, 4);
    require_same(residual_alias, h_sep, 4);
    require_row(y_sep, h_sep, x, w, residual, 2, eps, 1);
    require_row(y_sep + 2, h_sep + 2, x + 2, w, residual + 2, 2, eps, 1);

    vm_float_t x_inplace[4];
    vm_float_t r_inplace[4];
    copy_n(x_inplace, x, 4);
    copy_n(r_inplace, residual, 4);
    REQUIRE(vm_rmsnorm(x_inplace, x_inplace, w, r_inplace, r_inplace, 2, 2, eps));
    require_same(x_inplace, y_sep, 4);
    require_same(r_inplace, h_sep, 4);

    vm_float_t y_noweight[4];
    vm_float_t h_noweight[4];
    copy_n(residual_alias, residual, 4);
    REQUIRE(vm_rmsnorm(y_noweight, x, NULL, residual_alias, residual_alias, 2, 2, eps));
    REQUIRE(vm_rmsnorm(y_sep, x, NULL, residual, h_noweight, 2, 2, eps));
    require_same(y_noweight, y_sep, 4);
    require_same(residual_alias, h_noweight, 4);
}

TEST_CASE(rmsnorm_rejects_without_writing, "[rmsnorm]") {
    const vm_float_t x[4] = { VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0) };
    const vm_float_t w[2] = { VM_F(0.5), VM_F(1.5) };
    const vm_float_t residual[4] = { VM_F(0.25), VM_F(-0.5), VM_F(1.0), VM_F(0.0) };
    vm_float_t y[4];
    vm_float_t h[4];
    const vm_float_t sentinel = VM_F(7.5);
    const vm_float_t neg0 = VECMAT_COPYSIGN(VM_F(0.0), VM_F(-1.0));
    fill(y, 4, sentinel);
    fill(h, 4, sentinel);

    REQUIRE(!vm_rmsnorm(NULL, x, w, residual, h, 2, 2, VM_F(1.0e-5)));
    REQUIRE(!vm_rmsnorm(y, NULL, w, residual, h, 2, 2, VM_F(1.0e-5)));
    require_fill(y, 4, sentinel);
    require_fill(h, 4, sentinel);
    REQUIRE(!vm_rmsnorm(NULL, NULL, NULL, NULL, NULL, 2, 2, VM_F(1.0e-5)));

    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 0, 2, VM_F(1.0e-5)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 2, 0, VM_F(1.0e-5)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, -1, 2, VM_F(1.0e-5)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 2, -3, VM_F(1.0e-5)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 0, 0, VM_F(1.0e-5)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, -2, -2, VM_F(1.0e-5)));

    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 2, 2, VM_F(0.0)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 2, 2, VM_F(-1.0)));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 2, 2, neg0));
    REQUIRE(!vm_rmsnorm(y, x, w, residual, h, 2, 2, (vm_float_t)NAN));
    REQUIRE(!vm_rmsnorm(y, x, NULL, NULL, NULL, 2, 2, VM_F(0.0)));
    require_fill(y, 4, sentinel);
    require_fill(h, 4, sentinel);
}

TEST_CASE(rmsnorm_suffix_matches_unsuffixed, "[rmsnorm]") {
    const vm_float_t x[2] = { VM_F(3.0), VM_F(4.0) };
    const vm_float_t w[2] = { VM_F(1.0), VM_F(2.0) };
    vm_float_t a[2];
    vm_float_t b[2];
    REQUIRE(vm_rmsnorm(a, x, w, NULL, NULL, 1, 2, VM_F(0.5)));
#if VECMAT_FLOAT_BITS == 64
    REQUIRE(vm_rmsnorm64(b, x, w, NULL, NULL, 1, 2, VM_F(0.5)));
#else
    REQUIRE(vm_rmsnorm32(b, x, w, NULL, NULL, 1, 2, VM_F(0.5)));
#endif
    require_same(a, b, 2);
    require_row(a, NULL, x, w, NULL, 2, VM_F(0.5), 0);
}
