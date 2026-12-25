// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief AVX2 elementwise array kernels.
 *
 * f32 is 8-wide, f64 is 4-wide. Unaligned loads and stores. Exact alias is
 * safe because each element is written in order. `vm_axpy` is a multiply
 * then an add, not a fused multiply-add.
 */

#include <immintrin.h>
#include <math.h>
#include <vecmat.h>

#if defined(VECMAT_USE_F64)
#define LANES 4
typedef __m256d vec_t;
#define vload(p)   _mm256_loadu_pd((p))
#define vstore(p, v) _mm256_storeu_pd((p), (v))
#define vadd(a, b) _mm256_add_pd((a), (b))
#define vsub(a, b) _mm256_sub_pd((a), (b))
#define vmul(a, b) _mm256_mul_pd((a), (b))
#define vsqrt(a)   _mm256_sqrt_pd((a))
#define vdiv(a, b) _mm256_div_pd((a), (b))
#define vfma(a, b, c) _mm256_fmadd_pd((a), (b), (c))
#define vset1(x)   _mm256_set1_pd((x))
#else
#define LANES 8
typedef __m256 vec_t;
#define vload(p)   _mm256_loadu_ps((p))
#define vstore(p, v) _mm256_storeu_ps((p), (v))
#define vadd(a, b) _mm256_add_ps((a), (b))
#define vsub(a, b) _mm256_sub_ps((a), (b))
#define vmul(a, b) _mm256_mul_ps((a), (b))
#define vsqrt(a)   _mm256_sqrt_ps((a))
#define vdiv(a, b) _mm256_div_ps((a), (b))
#define vfma(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#define vset1(x)   _mm256_set1_ps((x))
#endif

void vm_array_add_avx2(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vadd(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] + b[i];
    }
}

void vm_array_sub_avx2(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vsub(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] - b[i];
    }
}

void vm_array_mul_avx2(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vmul(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] * b[i];
    }
}

void vm_array_div_avx2(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vdiv(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] / b[i];
    }
}

void vm_array_fma_avx2(vm_float_t *res, const vm_float_t *a, const vm_float_t *b,
                       const vm_float_t *c, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vfma(vload(a + i), vload(b + i), vload(c + i)));
    }
    for (; i < n; ++i) {
        res[i] = VECMAT_FMA(a[i], b[i], c[i]);
    }
}

void vm_axpy_avx2(vm_float_t *y, const vm_float_t alpha, const vm_float_t *x, const int n)
{
    const vec_t scale = vset1(alpha);
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        const vec_t term = vmul(scale, vload(x + i));
        vstore(y + i, vadd(vload(y + i), term));
    }
    for (; i < n; ++i) {
        y[i] = y[i] + alpha * x[i];
    }
}

void vm_scal_avx2(vm_float_t *x, const vm_float_t alpha, const int n)
{
    const vec_t scale = vset1(alpha);
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(x + i, vmul(vload(x + i), scale));
    }
    for (; i < n; ++i) {
        x[i] *= alpha;
    }
}

static vm_float_t hsum(const vec_t v)
{
#if defined(VECMAT_USE_F64)
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
#else
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
#endif
}

static vec_t vabs(const vec_t v)
{
#if defined(VECMAT_USE_F64)
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), v);
#else
    return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
#endif
}

static vm_float_t neumaier_step(const vm_float_t sum, vm_float_t *comp, const vm_float_t x)
{
    volatile vm_float_t t = sum + x;
    if (VECMAT_FABS(sum) >= VECMAT_FABS(x)) {
        const volatile vm_float_t lost = sum - t;
        *comp += lost + x;
    } else {
        const volatile vm_float_t lost = x - t;
        *comp += lost + sum;
    }
    return t;
}

vm_float_t vm_dot_avx2(const vm_float_t *a, const vm_float_t *b, const int n)
{
    vec_t acc0 = vset1(VM_F(0.0));
    vec_t acc1 = vset1(VM_F(0.0));
    vec_t acc2 = vset1(VM_F(0.0));
    vec_t acc3 = vset1(VM_F(0.0));
    int i = 0;
    for (; i + 4 * LANES <= n; i += 4 * LANES) {
        acc0 = vadd(acc0, vmul(vload(a + i), vload(b + i)));
        acc1 = vadd(acc1, vmul(vload(a + i + LANES), vload(b + i + LANES)));
        acc2 = vadd(acc2, vmul(vload(a + i + 2 * LANES), vload(b + i + 2 * LANES)));
        acc3 = vadd(acc3, vmul(vload(a + i + 3 * LANES), vload(b + i + 3 * LANES)));
    }
    vm_float_t sum = hsum(vadd(vadd(acc0, acc1), vadd(acc2, acc3)));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

vm_float_t vm_asum_avx2(const vm_float_t *x, const int n)
{
    vm_float_t sum = VM_F(0.0);
    vm_float_t comp = VM_F(0.0);
    int i = 0;
    for (; i + 4 * LANES <= n; i += 4 * LANES) {
        vec_t acc = vabs(vload(x + i));
        acc = vadd(acc, vabs(vload(x + i + LANES)));
        acc = vadd(acc, vabs(vload(x + i + 2 * LANES)));
        acc = vadd(acc, vabs(vload(x + i + 3 * LANES)));
        sum = neumaier_step(sum, &comp, hsum(acc));
    }
    for (; i < n; ++i) {
        sum = neumaier_step(sum, &comp, VECMAT_FABS(x[i]));
    }
    volatile vm_float_t total = sum + comp;
    return total;
}

static int nrm2_lane_ok(const vec_t v)
{
    const vec_t ax = vabs(v);
    const vec_t zero = vset1(VM_F(0.0));
    const vec_t lo = vset1(VM_F(1.0e-10));
    const vec_t hi = vset1(VM_F(1.0e10));
#if defined(VECMAT_USE_F64)
    const vec_t finite = _mm256_cmp_pd(ax, hi, _CMP_LE_OQ);
    const vec_t nonzero = _mm256_cmp_pd(ax, zero, _CMP_GT_OQ);
    const vec_t tiny = _mm256_and_pd(nonzero, _mm256_cmp_pd(ax, lo, _CMP_LT_OQ));
    return _mm256_movemask_pd(finite) == 0xF && _mm256_movemask_pd(tiny) == 0;
#else
    const vec_t finite = _mm256_cmp_ps(ax, hi, _CMP_LE_OQ);
    const vec_t nonzero = _mm256_cmp_ps(ax, zero, _CMP_GT_OQ);
    const vec_t tiny = _mm256_and_ps(nonzero, _mm256_cmp_ps(ax, lo, _CMP_LT_OQ));
    return _mm256_movemask_ps(finite) == 0xFF && _mm256_movemask_ps(tiny) == 0;
#endif
}

int vm_nrm2_try_avx2(const vm_float_t *x, const int n, vm_float_t *out)
{
    vec_t acc0 = vset1(VM_F(0.0));
    vec_t acc1 = vset1(VM_F(0.0));
    int i = 0;
    for (; i + 2 * LANES <= n; i += 2 * LANES) {
        const vec_t a0 = vload(x + i);
        const vec_t a1 = vload(x + i + LANES);
        if (!nrm2_lane_ok(a0) || !nrm2_lane_ok(a1)) {
            return 0;
        }
        acc0 = vadd(acc0, vmul(a0, a0));
        acc1 = vadd(acc1, vmul(a1, a1));
    }
    vm_float_t ssq = hsum(vadd(acc0, acc1));
    for (; i < n; ++i) {
        const vm_float_t v = x[i];
        if (!isfinite(v)) {
            return 0;
        }
        const vm_float_t m = VECMAT_FABS(v);
        if (m > VM_F(0.0) && (m < VM_F(1.0e-10) || m > VM_F(1.0e10))) {
            return 0;
        }
        ssq += v * v;
    }
    if (!isfinite(ssq)) {
        return 0;
    }
    *out = VECMAT_SQRT(ssq);
    return 1;
}

void vm_rsqrt_array_avx2(vm_float_t *res, const vm_float_t *x, const int n)
{
    const vec_t one = vset1(VM_F(1.0));
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
#if defined(VECMAT_USE_F64)
        vstore(res + i, _mm256_div_pd(one, vsqrt(vload(x + i))));
#else
        vstore(res + i, _mm256_div_ps(one, vsqrt(vload(x + i))));
#endif
    }
    for (; i < n; ++i) {
        res[i] = VM_F(1.0) / VECMAT_SQRT(x[i]);
    }
}
