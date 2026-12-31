// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief NEON register-blocked GEMV kernels.
 *
 * No-transpose work updates four columns at a time. Transpose work forms
 * four column dots at a time. Products are a multiply then an add.
 */

#include <arm_neon.h>
#include <stddef.h>
#include <vecmat.h>

#if defined(VECMAT_USE_F64)
#define LANES 2
typedef float64x2_t vec_t;
#define vload(p)     vld1q_f64(p)
#define vstore(p, v) vst1q_f64((p), (v))
#define vadd(a, b)   vaddq_f64((a), (b))
#define vmul(a, b)   vmulq_f64((a), (b))
#define vset1(x)     vdupq_n_f64(x)
#define vzero()      vdupq_n_f64(0.0)
#else
#define LANES 4
typedef float32x4_t vec_t;
#define vload(p)     vld1q_f32(p)
#define vstore(p, v) vst1q_f32((p), (v))
#define vadd(a, b)   vaddq_f32((a), (b))
#define vmul(a, b)   vmulq_f32((a), (b))
#define vset1(x)     vdupq_n_f32(x)
#define vzero()      vdupq_n_f32(0.0f)
#endif

static vm_float_t hsum(const vec_t v)
{
#if defined(VECMAT_USE_F64)
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
#else
    return vaddvq_f32(v);
#endif
}

void vm_gemv_n_neon(vm_float_t *y, const vm_float_t alpha, const vm_float_t *A,
                    const int m, const int n, const vm_float_t *x)
{
    const size_t ld = (size_t)m;
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const vec_t a0 = vset1(alpha * x[j + 0]);
        const vec_t a1 = vset1(alpha * x[j + 1]);
        const vec_t a2 = vset1(alpha * x[j + 2]);
        const vec_t a3 = vset1(alpha * x[j + 3]);
        const vm_float_t *c0 = A + (size_t)(j + 0) * ld;
        const vm_float_t *c1 = A + (size_t)(j + 1) * ld;
        const vm_float_t *c2 = A + (size_t)(j + 2) * ld;
        const vm_float_t *c3 = A + (size_t)(j + 3) * ld;

        int i = 0;
        for (; i + LANES <= m; i += LANES) {
            vec_t yi = vload(y + i);
            yi = vadd(yi, vmul(vload(c0 + i), a0));
            yi = vadd(yi, vmul(vload(c1 + i), a1));
            yi = vadd(yi, vmul(vload(c2 + i), a2));
            yi = vadd(yi, vmul(vload(c3 + i), a3));
            vstore(y + i, yi);
        }

        for (; i < m; ++i) {
            y[i] += (alpha * x[j + 0]) * c0[i] + (alpha * x[j + 1]) * c1[i]
                  + (alpha * x[j + 2]) * c2[i] + (alpha * x[j + 3]) * c3[i];
        }
    }

    for (; j < n; ++j) {
        const vm_float_t aj = alpha * x[j];
        const vec_t a0 = vset1(aj);
        const vm_float_t *c0 = A + (size_t)j * ld;

        int i = 0;
        for (; i + LANES <= m; i += LANES) {
            vstore(y + i, vadd(vload(y + i), vmul(vload(c0 + i), a0)));
        }

        for (; i < m; ++i) {
            y[i] += aj * c0[i];
        }
    }
}

void vm_gemv_t_neon(vm_float_t *y, const vm_float_t alpha, const vm_float_t *A,
                    const int m, const int n, const vm_float_t *x)
{
    const size_t ld = (size_t)m;
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        vec_t s0 = vzero();
        vec_t s1 = vzero();
        vec_t s2 = vzero();
        vec_t s3 = vzero();
        const vm_float_t *c0 = A + (size_t)(j + 0) * ld;
        const vm_float_t *c1 = A + (size_t)(j + 1) * ld;
        const vm_float_t *c2 = A + (size_t)(j + 2) * ld;
        const vm_float_t *c3 = A + (size_t)(j + 3) * ld;

        int i = 0;
        for (; i + LANES <= m; i += LANES) {
            const vec_t vx = vload(x + i);
            s0 = vadd(s0, vmul(vload(c0 + i), vx));
            s1 = vadd(s1, vmul(vload(c1 + i), vx));
            s2 = vadd(s2, vmul(vload(c2 + i), vx));
            s3 = vadd(s3, vmul(vload(c3 + i), vx));
        }

        vm_float_t r0 = hsum(s0);
        vm_float_t r1 = hsum(s1);
        vm_float_t r2 = hsum(s2);
        vm_float_t r3 = hsum(s3);
        for (; i < m; ++i) {
            r0 += c0[i] * x[i];
            r1 += c1[i] * x[i];
            r2 += c2[i] * x[i];
            r3 += c3[i] * x[i];
        }
        y[j + 0] += alpha * r0;
        y[j + 1] += alpha * r1;
        y[j + 2] += alpha * r2;
        y[j + 3] += alpha * r3;
    }

    for (; j < n; ++j) {
        const vm_float_t *c0 = A + (size_t)j * ld;
        vec_t s0 = vzero();

        int i = 0;
        for (; i + LANES <= m; i += LANES) {
            s0 = vadd(s0, vmul(vload(c0 + i), vload(x + i)));
        }

        vm_float_t r0 = hsum(s0);
        for (; i < m; ++i) {
            r0 += c0[i] * x[i];
        }
        y[j] += alpha * r0;
    }
}
