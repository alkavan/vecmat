// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <arm_sve.h>
#include <string.h>
#include <vecmat.h>
#include "simd/poszero.h"

#if defined(VECMAT_STRICT_MATH)
#define VM_MLA_N_F64(pg, acc, a, n) svadd_f64_z((pg), (acc), svmul_n_f64_z((pg), (a), (n)))
#define VM_MLA_N_F32(pg, acc, a, n) svadd_f32_z((pg), (acc), svmul_n_f32_z((pg), (a), (n)))
#else
#define VM_MLA_N_F64(pg, acc, a, n) svmla_n_f64_z((pg), (acc), (a), (n))
#define VM_MLA_N_F32(pg, acc, a, n) svmla_n_f32_z((pg), (acc), (a), (n))
#endif

#if defined(VECMAT_USE_F64)

/* Four doubles may not fit in one SVE register. Chunk by svcntd(). */

void mat4_mul_ptr_sve2(matrix4 *res, const matrix4 *a, const matrix4 *b)
{
    matrix4 tmp;
    for (uint64_t i = 0; i < 4; i += svcntd()) {
        const svbool_t pg = svwhilelt_b64(i, (uint64_t)4);
        const svfloat64_t a0 = svld1_f64(pg, &a->v[0 + i]);
        const svfloat64_t a1 = svld1_f64(pg, &a->v[4 + i]);
        const svfloat64_t a2 = svld1_f64(pg, &a->v[8 + i]);
        const svfloat64_t a3 = svld1_f64(pg, &a->v[12 + i]);
        for (int c = 0; c < 4; c++) {
            /* Start from 0.0 so an all -0 product sum is +0, matching scalar. */
            svfloat64_t col = svdup_n_f64_z(pg, vm_poszero_f64());
            col = svadd_f64_z(pg, col, svmul_n_f64_z(pg, a0, b->v[c * 4 + 0]));
            col = VM_MLA_N_F64(pg, col, a1, b->v[c * 4 + 1]);
            col = VM_MLA_N_F64(pg, col, a2, b->v[c * 4 + 2]);
            col = VM_MLA_N_F64(pg, col, a3, b->v[c * 4 + 3]);
            svst1_f64(pg, &tmp.v[c * 4 + i], col);
        }
    }
    memcpy(res->v, tmp.v, sizeof(tmp.v));
}

void mat4_transpose_ptr_sve2(matrix4 *res, const matrix4 *m)
{
    matrix4 tmp;
    for (uint64_t i = 0; i < 4; i += svcntd()) {
        const svbool_t pg = svwhilelt_b64(i, (uint64_t)4);
        const svuint64_t idx = svindex_u64(i * 4, 4);
        svst1_f64(pg, &tmp.v[i],      svld1_gather_u64index_f64(pg, &m->v[0], idx));
        svst1_f64(pg, &tmp.v[4 + i],  svld1_gather_u64index_f64(pg, &m->v[1], idx));
        svst1_f64(pg, &tmp.v[8 + i],  svld1_gather_u64index_f64(pg, &m->v[2], idx));
        svst1_f64(pg, &tmp.v[12 + i], svld1_gather_u64index_f64(pg, &m->v[3], idx));
    }
    memcpy(res->v, tmp.v, sizeof(tmp.v));
}

void mat4_mul_vec4_ptr_sve2(vector4 *res, const matrix4 *m, const vector4 *v)
{
    for (uint64_t i = 0; i < 4; i += svcntd()) {
        const svbool_t pg = svwhilelt_b64(i, (uint64_t)4);
        svfloat64_t r = svmul_n_f64_z(pg, svld1_f64(pg, &m->v[0 + i]), v->x);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[4 + i]), v->y);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[8 + i]), v->z);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[12 + i]), v->w);
        svst1_f64(pg, res->v + i, r);
    }
}

void mat4_mul_vec3_ptr_sve2(vector3 *res, const matrix4 *m, const vector3 *v, vm_float_t w)
{
    double t[4];
    for (uint64_t i = 0; i < 4; i += svcntd()) {
        const svbool_t pg = svwhilelt_b64(i, (uint64_t)4);
        svfloat64_t r = svmul_n_f64_z(pg, svld1_f64(pg, &m->v[0 + i]), v->x);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[4 + i]), v->y);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[8 + i]), v->z);
        r = VM_MLA_N_F64(pg, r, svld1_f64(pg, &m->v[12 + i]), w);
        svst1_f64(pg, t + i, r);
    }
    res->x = t[0];
    res->y = t[1];
    res->z = t[2];
}

#else /* float */

void mat4_mul_ptr_sve2(matrix4 *res, const matrix4 *a, const matrix4 *b)
{
    const svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)4);
    matrix4 tmp;
    const svfloat32_t a0 = svld1_f32(pg, &a->v[0]);
    const svfloat32_t a1 = svld1_f32(pg, &a->v[4]);
    const svfloat32_t a2 = svld1_f32(pg, &a->v[8]);
    const svfloat32_t a3 = svld1_f32(pg, &a->v[12]);
    for (int c = 0; c < 4; c++) {
        /* Start from 0.0 so an all -0 product sum is +0, matching scalar. */
        svfloat32_t col = svdup_n_f32_z(pg, vm_poszero_f32());
        col = svadd_f32_z(pg, col, svmul_n_f32_z(pg, a0, b->v[c * 4 + 0]));
        col = VM_MLA_N_F32(pg, col, a1, b->v[c * 4 + 1]);
        col = VM_MLA_N_F32(pg, col, a2, b->v[c * 4 + 2]);
        col = VM_MLA_N_F32(pg, col, a3, b->v[c * 4 + 3]);
        svst1_f32(pg, &tmp.v[c * 4], col);
    }
    memcpy(res->v, tmp.v, sizeof(tmp.v));
}

void mat4_transpose_ptr_sve2(matrix4 *res, const matrix4 *m)
{
    const svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)4);
    const svuint32_t idx = svindex_u32(0, 4);
    matrix4 tmp;
    svst1_f32(pg, &tmp.v[0],  svld1_gather_u32index_f32(pg, &m->v[0], idx));
    svst1_f32(pg, &tmp.v[4],  svld1_gather_u32index_f32(pg, &m->v[1], idx));
    svst1_f32(pg, &tmp.v[8],  svld1_gather_u32index_f32(pg, &m->v[2], idx));
    svst1_f32(pg, &tmp.v[12], svld1_gather_u32index_f32(pg, &m->v[3], idx));
    memcpy(res->v, tmp.v, sizeof(tmp.v));
}

void mat4_mul_vec4_ptr_sve2(vector4 *res, const matrix4 *m, const vector4 *v)
{
    const svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)4);
    svfloat32_t r = svmul_n_f32_z(pg, svld1_f32(pg, &m->v[0]), v->x);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[4]), v->y);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[8]), v->z);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[12]), v->w);
    svst1_f32(pg, res->v, r);
}

void mat4_mul_vec3_ptr_sve2(vector3 *res, const matrix4 *m, const vector3 *v, vm_float_t w)
{
    const svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)4);
    svfloat32_t r = svmul_n_f32_z(pg, svld1_f32(pg, &m->v[0]), v->x);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[4]), v->y);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[8]), v->z);
    r = VM_MLA_N_F32(pg, r, svld1_f32(pg, &m->v[12]), w);
    float t[4];
    svst1_f32(pg, t, r);
    res->x = t[0];
    res->y = t[1];
    res->z = t[2];
}

#endif
