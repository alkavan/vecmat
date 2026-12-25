// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief NEON elementwise array kernels.
 *
 * f32 is 4-wide, f64 is 2-wide. Unaligned loads and stores. Exact alias is
 * safe because each element is written in order. `vm_axpy` is a multiply
 * then an add, not a fused multiply-add.
 */

#include <arm_neon.h>
#include <math.h>
#include <vecmat.h>

#if defined(VECMAT_USE_F64)
#define LANES 2
typedef float64x2_t vec_t;
#define vload(p)   vld1q_f64((p))
#define vstore(p, v) vst1q_f64((p), (v))
#define vadd(a, b) vaddq_f64((a), (b))
#define vsub(a, b) vsubq_f64((a), (b))
#define vmul(a, b) vmulq_f64((a), (b))
#define vsqrt(a)   vsqrtq_f64((a))
#define vdiv(a, b) vdivq_f64((a), (b))
#define vfma(a, b, c) vfmaq_f64((c), (a), (b))
#define vset1(x)   vdupq_n_f64((x))
#else
#define LANES 4
typedef float32x4_t vec_t;
#define vload(p)   vld1q_f32((p))
#define vstore(p, v) vst1q_f32((p), (v))
#define vadd(a, b) vaddq_f32((a), (b))
#define vsub(a, b) vsubq_f32((a), (b))
#define vmul(a, b) vmulq_f32((a), (b))
#define vsqrt(a)   vsqrtq_f32((a))
#define vdiv(a, b) vdivq_f32((a), (b))
#define vfma(a, b, c) vfmaq_f32((c), (a), (b))
#define vset1(x)   vdupq_n_f32((x))
#endif

void vm_array_add_neon(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vadd(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] + b[i];
    }
}

void vm_array_sub_neon(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vsub(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] - b[i];
    }
}

void vm_array_mul_neon(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vmul(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] * b[i];
    }
}

void vm_array_div_neon(vm_float_t *res, const vm_float_t *a, const vm_float_t *b, const int n)
{
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
        vstore(res + i, vdiv(vload(a + i), vload(b + i)));
    }
    for (; i < n; ++i) {
        res[i] = a[i] / b[i];
    }
}

void vm_array_fma_neon(vm_float_t *res, const vm_float_t *a, const vm_float_t *b,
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

void vm_axpy_neon(vm_float_t *y, const vm_float_t alpha, const vm_float_t *x, const int n)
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

void vm_scal_neon(vm_float_t *x, const vm_float_t alpha, const int n)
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
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
#else
    return vaddvq_f32(v);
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

vm_float_t vm_dot_neon(const vm_float_t *a, const vm_float_t *b, const int n)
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

vm_float_t vm_asum_neon(const vm_float_t *x, const int n)
{
    vm_float_t sum = VM_F(0.0);
    vm_float_t comp = VM_F(0.0);
    int i = 0;
    for (; i + 4 * LANES <= n; i += 4 * LANES) {
#if defined(VECMAT_USE_F64)
        vec_t acc = vabsq_f64(vload(x + i));
        acc = vadd(acc, vabsq_f64(vload(x + i + LANES)));
        acc = vadd(acc, vabsq_f64(vload(x + i + 2 * LANES)));
        acc = vadd(acc, vabsq_f64(vload(x + i + 3 * LANES)));
#else
        vec_t acc = vabsq_f32(vload(x + i));
        acc = vadd(acc, vabsq_f32(vload(x + i + LANES)));
        acc = vadd(acc, vabsq_f32(vload(x + i + 2 * LANES)));
        acc = vadd(acc, vabsq_f32(vload(x + i + 3 * LANES)));
#endif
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
#if defined(VECMAT_USE_F64)
    const vec_t ax = vabsq_f64(v);
    const uint64x2_t finite = vcleq_f64(ax, vset1(VM_F(1.0e10)));
    const uint64x2_t nonzero = vcgtq_f64(ax, vset1(VM_F(0.0)));
    const uint64x2_t tiny = vandq_u64(nonzero, vcltq_f64(ax, vset1(VM_F(1.0e-10))));
    return vminvq_u32(vreinterpretq_u32_u64(finite)) != 0
        && vmaxvq_u32(vreinterpretq_u32_u64(tiny)) == 0;
#else
    const vec_t ax = vabsq_f32(v);
    const uint32x4_t finite = vcleq_f32(ax, vset1(VM_F(1.0e10)));
    const uint32x4_t nonzero = vcgtq_f32(ax, vset1(VM_F(0.0)));
    const uint32x4_t tiny = vandq_u32(nonzero, vcltq_f32(ax, vset1(VM_F(1.0e-10))));
    return vminvq_u32(finite) != 0 && vmaxvq_u32(tiny) == 0;
#endif
}

int vm_nrm2_try_neon(const vm_float_t *x, const int n, vm_float_t *out)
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

void vm_rsqrt_array_neon(vm_float_t *res, const vm_float_t *x, const int n)
{
    const vec_t one = vset1(VM_F(1.0));
    int i = 0;
    for (; i + LANES <= n; i += LANES) {
#if defined(VECMAT_USE_F64)
        vstore(res + i, vdivq_f64(one, vsqrt(vload(x + i))));
#else
        vstore(res + i, vdivq_f32(one, vsqrt(vload(x + i))));
#endif
    }
    for (; i < n; ++i) {
        res[i] = VM_F(1.0) / VECMAT_SQRT(x[i]);
    }
}
