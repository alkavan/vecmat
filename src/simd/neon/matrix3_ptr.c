// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief NEON `mat3_mul_vec3`. Three-lane loads stay inside the 3×3 / vec3.
 */

#include <arm_neon.h>
#include <vecmat.h>

#if defined(VECMAT_STRICT_MATH)
#define VM_FMAQ_N_F64(acc, a, n) vaddq_f64((acc), vmulq_n_f64((a), (n)))
#define VM_FMAQ_N_F32(acc, a, n) vaddq_f32((acc), vmulq_n_f32((a), (n)))
#else
#define VM_FMAQ_N_F64(acc, a, n) vfmaq_n_f64((acc), (a), (n))
#define VM_FMAQ_N_F32(acc, a, n) vfmaq_n_f32((acc), (a), (n))
#endif

#if defined(VECMAT_USE_F64)

void mat3_mul_vec3_ptr_neon(vector3 *res, const matrix3 *m, const vector3 *v)
{
    float64x2_t r = vmulq_n_f64(vld1q_f64(&m->v[0]), v->x);
    r = VM_FMAQ_N_F64(r, vld1q_f64(&m->v[3]), v->y);
    r = VM_FMAQ_N_F64(r, vld1q_f64(&m->v[6]), v->z);
    vst1q_f64(res->v, r);
    res->z = m->v[2] * v->x + m->v[5] * v->y + m->v[8] * v->z;
}

#else /* float */

static inline float32x4_t load3(const vm_float_t *p)
{
    float32x4_t x = vcombine_f32(vld1_f32(p), vdup_n_f32(0.0f));
    return vld1q_lane_f32(p + 2, x, 2);
}

static inline void store3(vm_float_t *p, const float32x4_t x)
{
    vst1_f32(p, vget_low_f32(x));
    vst1q_lane_f32(p + 2, x, 2);
}

void mat3_mul_vec3_ptr_neon(vector3 *res, const matrix3 *m, const vector3 *v)
{
    float32x4_t r = vmulq_n_f32(load3(&m->v[0]), v->x);
    r = VM_FMAQ_N_F32(r, load3(&m->v[3]), v->y);
    r = VM_FMAQ_N_F32(r, load3(&m->v[6]), v->z);
    store3(res->v, r);
}

#endif
