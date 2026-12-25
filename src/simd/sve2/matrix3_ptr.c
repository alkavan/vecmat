// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief SVE `mat3_mul_vec3`. Predicated loads stay inside the 3×3 / vec3.
 *
 * f64 walks three doubles in `svcntd()` chunks so 128-bit VL still covers `z`.
 */

#include <arm_sve.h>
#include <vecmat.h>

#if defined(VECMAT_STRICT_MATH)
#define VM_MLA_N_F64(pg, acc, a, n) svadd_f64_z((pg), (acc), svmul_n_f64_z((pg), (a), (n)))
#define VM_MLA_N_F32(pg, acc, a, n) svadd_f32_z((pg), (acc), svmul_n_f32_z((pg), (a), (n)))
#else
#define VM_MLA_N_F64(pg, acc, a, n) svmla_n_f64_z((pg), (acc), (a), (n))
#define VM_MLA_N_F32(pg, acc, a, n) svmla_n_f32_z((pg), (acc), (a), (n))
#endif

#if defined(VECMAT_USE_F64)

void mat3_mul_vec3_ptr_sve2(vector3 *res, const matrix3 *m, const vector3 *v)
{
    /* Three doubles may not fit in one SVE register (minimum VL is 128 bits). */
    for (uint64_t i = 0; i < 3; i += svcntd()) {
        const svbool_t pg = svwhilelt_b64(i, (uint64_t)3);
        svfloat64_t r = svmul_n_f64_z(pg, svld1_f64(pg, &m->v[0 + i]), v->x);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[3 + i]), v->y);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[6 + i]), v->z);
        svst1_f64(pg, res->v + i, r);
    }
}

#else /* float */

void mat3_mul_vec3_ptr_sve2(vector3 *res, const matrix3 *m, const vector3 *v)
{
    const svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)3);
    svfloat32_t r = svmul_n_f32_z(pg, svld1_f32(pg, &m->v[0]), v->x);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[3]), v->y);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[6]), v->z);
    svst1_f32(pg, res->v, r);
}

#endif
