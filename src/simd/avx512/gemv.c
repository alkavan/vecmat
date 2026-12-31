// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief AVX-512 register-blocked GEMV kernels.
 *
 * No-transpose work updates eight columns at a time. Transpose work forms
 * eight column dots at a time. Products are a multiply then an add.
 */

#include <immintrin.h>
#include <stddef.h>
#include <vecmat.h>

#if defined(VECMAT_USE_F64)
#define LANES 8
typedef __m512d vec_t;
#define vload(p)     _mm512_loadu_pd(p)
#define vstore(p, v) _mm512_storeu_pd((p), (v))
#define vadd(a, b)   _mm512_add_pd((a), (b))
#define vmul(a, b)   _mm512_mul_pd((a), (b))
#define vset1(x)     _mm512_set1_pd(x)
#define vzero()      _mm512_setzero_pd()
#define hsum(v)      _mm512_reduce_add_pd(v)
#else
#define LANES 16
typedef __m512 vec_t;
#define vload(p)     _mm512_loadu_ps(p)
#define vstore(p, v) _mm512_storeu_ps((p), (v))
#define vadd(a, b)   _mm512_add_ps((a), (b))
#define vmul(a, b)   _mm512_mul_ps((a), (b))
#define vset1(x)     _mm512_set1_ps(x)
#define vzero()      _mm512_setzero_ps()
#define hsum(v)      _mm512_reduce_add_ps(v)
#endif

void vm_gemv_n_avx512(vm_float_t *y, const vm_float_t alpha, const vm_float_t *A,
                      const int m, const int n, const vm_float_t *x)
{
    const size_t ld = (size_t)m;
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const vec_t a0 = vset1(alpha * x[j + 0]);
        const vec_t a1 = vset1(alpha * x[j + 1]);
        const vec_t a2 = vset1(alpha * x[j + 2]);
        const vec_t a3 = vset1(alpha * x[j + 3]);
        const vec_t a4 = vset1(alpha * x[j + 4]);
        const vec_t a5 = vset1(alpha * x[j + 5]);
        const vec_t a6 = vset1(alpha * x[j + 6]);
        const vec_t a7 = vset1(alpha * x[j + 7]);
        const vm_float_t *c0 = A + (size_t)(j + 0) * ld;
        const vm_float_t *c1 = A + (size_t)(j + 1) * ld;
        const vm_float_t *c2 = A + (size_t)(j + 2) * ld;
        const vm_float_t *c3 = A + (size_t)(j + 3) * ld;
        const vm_float_t *c4 = A + (size_t)(j + 4) * ld;
        const vm_float_t *c5 = A + (size_t)(j + 5) * ld;
        const vm_float_t *c6 = A + (size_t)(j + 6) * ld;
        const vm_float_t *c7 = A + (size_t)(j + 7) * ld;

        int i = 0;
        for (; i + LANES <= m; i += LANES) {
            vec_t yi = vload(y + i);
            yi = vadd(yi, vmul(vload(c0 + i), a0));
            yi = vadd(yi, vmul(vload(c1 + i), a1));
            yi = vadd(yi, vmul(vload(c2 + i), a2));
            yi = vadd(yi, vmul(vload(c3 + i), a3));
            yi = vadd(yi, vmul(vload(c4 + i), a4));
            yi = vadd(yi, vmul(vload(c5 + i), a5));
            yi = vadd(yi, vmul(vload(c6 + i), a6));
            yi = vadd(yi, vmul(vload(c7 + i), a7));
            vstore(y + i, yi);
        }

        for (; i < m; ++i) {
            y[i] += (alpha * x[j + 0]) * c0[i] + (alpha * x[j + 1]) * c1[i]
                  + (alpha * x[j + 2]) * c2[i] + (alpha * x[j + 3]) * c3[i]
                  + (alpha * x[j + 4]) * c4[i] + (alpha * x[j + 5]) * c5[i]
                  + (alpha * x[j + 6]) * c6[i] + (alpha * x[j + 7]) * c7[i];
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

void vm_gemv_t_avx512(vm_float_t *y, const vm_float_t alpha, const vm_float_t *A,
                      const int m, const int n, const vm_float_t *x)
{
    const size_t ld = (size_t)m;
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        vec_t s0 = vzero(), s1 = vzero(), s2 = vzero(), s3 = vzero();
        vec_t s4 = vzero(), s5 = vzero(), s6 = vzero(), s7 = vzero();
        const vm_float_t *c0 = A + (size_t)(j + 0) * ld;
        const vm_float_t *c1 = A + (size_t)(j + 1) * ld;
        const vm_float_t *c2 = A + (size_t)(j + 2) * ld;
        const vm_float_t *c3 = A + (size_t)(j + 3) * ld;
        const vm_float_t *c4 = A + (size_t)(j + 4) * ld;
        const vm_float_t *c5 = A + (size_t)(j + 5) * ld;
        const vm_float_t *c6 = A + (size_t)(j + 6) * ld;
        const vm_float_t *c7 = A + (size_t)(j + 7) * ld;

        int i = 0;
        for (; i + LANES <= m; i += LANES) {
            const vec_t vx = vload(x + i);
            s0 = vadd(s0, vmul(vload(c0 + i), vx));
            s1 = vadd(s1, vmul(vload(c1 + i), vx));
            s2 = vadd(s2, vmul(vload(c2 + i), vx));
            s3 = vadd(s3, vmul(vload(c3 + i), vx));
            s4 = vadd(s4, vmul(vload(c4 + i), vx));
            s5 = vadd(s5, vmul(vload(c5 + i), vx));
            s6 = vadd(s6, vmul(vload(c6 + i), vx));
            s7 = vadd(s7, vmul(vload(c7 + i), vx));
        }

        vm_float_t r0 = hsum(s0), r1 = hsum(s1), r2 = hsum(s2), r3 = hsum(s3);
        vm_float_t r4 = hsum(s4), r5 = hsum(s5), r6 = hsum(s6), r7 = hsum(s7);
        for (; i < m; ++i) {
            r0 += c0[i] * x[i];
            r1 += c1[i] * x[i];
            r2 += c2[i] * x[i];
            r3 += c3[i] * x[i];
            r4 += c4[i] * x[i];
            r5 += c5[i] * x[i];
            r6 += c6[i] * x[i];
            r7 += c7[i] * x[i];
        }
        y[j + 0] += alpha * r0;
        y[j + 1] += alpha * r1;
        y[j + 2] += alpha * r2;
        y[j + 3] += alpha * r3;
        y[j + 4] += alpha * r4;
        y[j + 5] += alpha * r5;
        y[j + 6] += alpha * r6;
        y[j + 7] += alpha * r7;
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
