// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdint.h>
#include <string.h>
#include <vecmat.h>

#include "unitest.h"

/* Local reference is the unfused scalar loop. */

static int same_bytes(const void *a, const void *b, const size_t n)
{
    return memcmp(a, b, n) == 0;
}

static vm_float_t fma_probe(void)
{
#ifdef VECMAT_USE_F64
    return VM_F(0x1.0000000000001p+0);
#else
    return VM_F(0x1.000002p+0);
#endif
}

static void ref_mat4_mul(matrix4 *res, const matrix4 *a, const matrix4 *b)
{
    matrix4 tmp;
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            vm_float_t s = VM_F(0.0);
            for (int k = 0; k < 4; k++)
                s += a->v[k * 4 + r] * b->v[c * 4 + k];
            tmp.v[c * 4 + r] = s;
        }
    }
    *res = tmp;
}

static void ref_mat4_mul_vec4(vector4 *res, const matrix4 *m, const vector4 *v)
{
    res->x = m->v[0] * v->x + m->v[4] * v->y + m->v[8] * v->z + m->v[12] * v->w;
    res->y = m->v[1] * v->x + m->v[5] * v->y + m->v[9] * v->z + m->v[13] * v->w;
    res->z = m->v[2] * v->x + m->v[6] * v->y + m->v[10] * v->z + m->v[14] * v->w;
    res->w = m->v[3] * v->x + m->v[7] * v->y + m->v[11] * v->z + m->v[15] * v->w;
}

static void ref_mat4_mul_vec3(vector3 *res, const matrix4 *m, const vector3 *v, const vm_float_t w)
{
    res->x = m->v[0] * v->x + m->v[4] * v->y + m->v[8] * v->z + m->v[12] * w;
    res->y = m->v[1] * v->x + m->v[5] * v->y + m->v[9] * v->z + m->v[13] * w;
    res->z = m->v[2] * v->x + m->v[6] * v->y + m->v[10] * v->z + m->v[14] * w;
}

static void ref_quat_mul(quaternion *res, const quaternion *a, const quaternion *b)
{
    res->w = a->w * b->w - a->x * b->x - a->y * b->y - a->z * b->z;
    res->x = a->w * b->x + a->x * b->w + a->y * b->z - a->z * b->y;
    res->y = a->w * b->y - a->x * b->z + a->y * b->w + a->z * b->x;
    res->z = a->w * b->z + a->x * b->y - a->y * b->x + a->z * b->w;
}

static void ref_vec4_lerp(vector4 *res, const vector4 *a, const vector4 *b, const vm_float_t t)
{
    res->x = a->x + t * (b->x - a->x);
    res->y = a->y + t * (b->y - a->y);
    res->z = a->z + t * (b->z - a->z);
    res->w = a->w + t * (b->w - a->w);
}

static void ref_mat3_mul_vec3(vector3 *res, const matrix3 *m, const vector3 *v)
{
    res->x = m->v[0] * v->x + m->v[3] * v->y + m->v[6] * v->z;
    res->y = m->v[1] * v->x + m->v[4] * v->y + m->v[7] * v->z;
    res->z = m->v[2] * v->x + m->v[5] * v->y + m->v[8] * v->z;
}

static void ref_mat2_mul(matrix2 *res, const matrix2 *a, const matrix2 *b)
{
    const matrix2 tmp = {
        .m11 = a->m11 * b->m11 + a->m12 * b->m21,
        .m21 = a->m21 * b->m11 + a->m22 * b->m21,
        .m12 = a->m11 * b->m12 + a->m12 * b->m22,
        .m22 = a->m21 * b->m12 + a->m22 * b->m22
    };
    *res = tmp;
}

static void ref_mat3_mul(matrix3 *res, const matrix3 *a, const matrix3 *b)
{
    matrix3 tmp;
    tmp.m11 = a->m11 * b->m11 + a->m12 * b->m21 + a->m13 * b->m31;
    tmp.m12 = a->m11 * b->m12 + a->m12 * b->m22 + a->m13 * b->m32;
    tmp.m13 = a->m11 * b->m13 + a->m12 * b->m23 + a->m13 * b->m33;
    tmp.m21 = a->m21 * b->m11 + a->m22 * b->m21 + a->m23 * b->m31;
    tmp.m22 = a->m21 * b->m12 + a->m22 * b->m22 + a->m23 * b->m32;
    tmp.m23 = a->m21 * b->m13 + a->m22 * b->m23 + a->m23 * b->m33;
    tmp.m31 = a->m31 * b->m11 + a->m32 * b->m21 + a->m33 * b->m31;
    tmp.m32 = a->m31 * b->m12 + a->m32 * b->m22 + a->m33 * b->m32;
    tmp.m33 = a->m31 * b->m13 + a->m32 * b->m23 + a->m33 * b->m33;
    *res = tmp;
}

/* xorshift32 so the sequence is the same on every platform. */
static uint32_t rng_state = 0xC0FFEEu;

static vm_float_t rng_float(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    /* Keep values away from 0 so +0 / -0 products do not enter the compare. */
    const vm_float_t u = (vm_float_t)(rng_state & 0xFFFFu) / VM_F(65535.0);
    const vm_float_t mag = VM_F(0.25) + u * VM_F(1.5);
    return (rng_state & 0x10000u) ? mag : -mag;
}

static void fill_mat4(matrix4 *m)
{
    for (int i = 0; i < 16; ++i)
        m->v[i] = rng_float();
}

static void fill_vec4(vector4 *v)
{
    v->x = rng_float();
    v->y = rng_float();
    v->z = rng_float();
    v->w = rng_float();
}

static void fill_quat(quaternion *q)
{
    q->x = rng_float();
    q->y = rng_float();
    q->z = rng_float();
    q->w = rng_float();
}

static int selected_uses_fma_kernels(void)
{
    const vm_cpu_features_t selected = vm_cpu_selected_features();
    return selected == VM_CPU_AVX2 || selected == VM_CPU_AVX512F ||
           selected == VM_CPU_NEON || selected == VM_CPU_SVE ||
           selected == VM_CPU_SVE2;
}

static int dispatched_matches_ref(void)
{
    matrix4 a, b, got_m, want_m;
    vector4 v, got_v, want_v, la, lb, got_l, want_l;
    vector3 v3, got_v3, want_v3;
    quaternion qa, qb, got_q, want_q;
    matrix2 a2, b2, got_2, want_2;
    matrix3 a3, b3, got_3, want_3;

    fill_mat4(&a);
    fill_mat4(&b);
    fill_vec4(&v);
    v3.x = rng_float();
    v3.y = rng_float();
    v3.z = rng_float();
    fill_quat(&qa);
    fill_quat(&qb);
    fill_vec4(&la);
    fill_vec4(&lb);
    for (int i = 0; i < 4; ++i) {
        a2.v[i] = rng_float();
        b2.v[i] = rng_float();
    }
    for (int i = 0; i < 9; ++i) {
        a3.v[i] = rng_float();
        b3.v[i] = rng_float();
    }

    mat4_mul_ptr(&got_m, &a, &b);
    ref_mat4_mul(&want_m, &a, &b);
    if (!same_bytes(got_m.v, want_m.v, sizeof got_m.v))
        return 0;

    mat4_mul_vec4_ptr(&got_v, &a, &v);
    ref_mat4_mul_vec4(&want_v, &a, &v);
    if (!same_bytes(got_v.v, want_v.v, sizeof got_v.v))
        return 0;

    mat4_mul_vec3_ptr(&got_v3, &a, &v3, v.w);
    ref_mat4_mul_vec3(&want_v3, &a, &v3, v.w);
    if (!same_bytes(&got_v3, &want_v3, sizeof got_v3))
        return 0;

    quat_mul_ptr(&got_q, &qa, &qb);
    ref_quat_mul(&want_q, &qa, &qb);
    if (!same_bytes(got_q.v, want_q.v, sizeof got_q.v))
        return 0;

    {
        const vm_float_t t = rng_float();
        vec4_lerp_ptr(&got_l, &la, &lb, t);
        ref_vec4_lerp(&want_l, &la, &lb, t);
        if (!same_bytes(got_l.v, want_l.v, sizeof got_l.v))
            return 0;
    }

    mat2_mul_ptr(&got_2, &a2, &b2);
    ref_mat2_mul(&want_2, &a2, &b2);
    if (!same_bytes(got_2.v, want_2.v, sizeof got_2.v))
        return 0;

    mat3_mul_ptr(&got_3, &a3, &b3);
    ref_mat3_mul(&want_3, &a3, &b3);
    if (!same_bytes(got_3.v, want_3.v, sizeof got_3.v))
        return 0;

    mat3_mul_vec3_ptr(&got_v3, &a3, &v3);
    ref_mat3_mul_vec3(&want_v3, &a3, &v3);
    if (!same_bytes(&got_v3, &want_v3, sizeof got_v3))
        return 0;

    return 1;
}

#ifdef VECMAT_STRICT_MATH
TEST_CASE(strict_math_matches_unfused_scalar, "[strict_math]") {
    vm_cpu_init();
    rng_state = 0xC0FFEEu;

    for (int i = 0; i < 64; ++i)
        REQUIRE(dispatched_matches_ref());
}

/* These inputs change bits if the compiler fuses the multiply-adds.
 * The references above are compiled with contraction off. */
static vm_float_t probe_value(const uint64_t f32_bits, const uint64_t f64_bits)
{
#ifdef VECMAT_USE_F64
    vm_float_t v;
    memcpy(&v, &f64_bits, sizeof v);
    return v;
#else
    const uint32_t bits = (uint32_t)f32_bits;
    vm_float_t v;
    memcpy(&v, &bits, sizeof v);
    return v;
#endif
}

TEST_CASE(strict_math_by_value_matches_unfused_scalar, "[strict_math]") {
#ifdef VECMAT_USE_F64
    const vector2 a2 = { .x = probe_value(0, 0x3ff2e533cc45a813ULL),
                         .y = probe_value(0, 0x3fedbc7622bb2b26ULL) };
    const vector2 b2 = { .x = probe_value(0, 0x3fd10617ebc72b34ULL),
                         .y = probe_value(0, 0x3fd32ae18a38099aULL) };
    const vector3 a3 = { .x = probe_value(0, 0x3feb0a3e85a992afULL),
                         .y = probe_value(0, 0x3ff4bb5f646404a5ULL),
                         .z = probe_value(0, 0x3fe60e0b608522fdULL) };
    const vector3 b3 = { .x = probe_value(0, 0x3ff00b18ccf4e252ULL),
                         .y = probe_value(0, 0x3ff07033129d2bd1ULL),
                         .z = probe_value(0, 0x3fd83f576d0e9dd8ULL) };
    const vector4 a4 = { .x = probe_value(0, 0x3ff2e533cc45a813ULL),
                         .y = probe_value(0, 0x3fedbc7622bb2b26ULL),
                         .z = probe_value(0, 0x3ff7043bfa4b17f4ULL),
                         .w = probe_value(0, 0x3fe6ea42caec4838ULL) };
    const vector4 b4 = { .x = probe_value(0, 0x3fd10617ebc72b34ULL),
                         .y = probe_value(0, 0x3fd32ae18a38099aULL),
                         .z = probe_value(0, 0x3fde60543a7e7742ULL),
                         .w = probe_value(0, 0x3ff0d9a2fdb475a5ULL) };
    matrix4 m;
    const uint64_t mb[16] = {
        0x3ff2e533cc45a813ULL, 0x3fedbc7622bb2b26ULL, 0x3ff7043bfa4b17f4ULL, 0x3fe6ea42caec4838ULL,
        0x3fd10617ebc72b34ULL, 0x3fd32ae18a38099aULL, 0x3fde60543a7e7742ULL, 0x3ff0d9a2fdb475a5ULL,
        0x3feb0a3e85a992afULL, 0x3ff4bb5f646404a5ULL, 0x3fe60e0b608522fdULL, 0x3ff1a8b7f78da6efULL,
        0x3ff00b18ccf4e252ULL, 0x3ff07033129d2bd1ULL, 0x3fd83f576d0e9dd8ULL, 0x3fe2052b3b025606ULL
    };
#else
    const vector2 a2 = { .x = probe_value(0x3f00a22au, 0), .y = probe_value(0x3f1c2976u, 0) };
    const vector2 b2 = { .x = probe_value(0x3ea901e0u, 0), .y = probe_value(0x3f7b02deu, 0) };
    const vector3 a3 = { .x = probe_value(0x3fa22792u, 0),
                         .y = probe_value(0x3f5347a8u, 0),
                         .z = probe_value(0x3f2dff9eu, 0) };
    const vector3 b3 = { .x = probe_value(0x3ed622f4u, 0),
                         .y = probe_value(0x3f3bc8ddu, 0),
                         .z = probe_value(0x3f8eb7a8u, 0) };
    const vector4 a4 = { .x = probe_value(0x3f0a7eecu, 0),
                         .y = probe_value(0x3fb301e2u, 0),
                         .z = probe_value(0x3faf9942u, 0),
                         .w = probe_value(0x3f98389cu, 0) };
    const vector4 b4 = { .x = probe_value(0x3f2367edu, 0),
                         .y = probe_value(0x3f5b5187u, 0),
                         .z = probe_value(0x3f70e24au, 0),
                         .w = probe_value(0x3f84fbe0u, 0) };
    matrix4 m;
    const uint32_t mb[16] = {
        0x3f4341f4u, 0x3fb31352u, 0x3f8cc03eu, 0x3f075e35u,
        0x3f8a6057u, 0x3f47a4cau, 0x3f353635u, 0x3f150367u,
        0x3f0a7eecu, 0x3fb301e2u, 0x3faf9942u, 0x3f98389cu,
        0x3f2367edu, 0x3f5b5187u, 0x3f70e24au, 0x3f84fbe0u
    };
#endif
    quaternion qa, qb;
    vector3 refl, want_refl;
    vm_float_t want_dot;
    vm_float_t c1, c2, c3, c4, want_det;

    for (int i = 0; i < 16; ++i)
        m.v[i] = probe_value(mb[i], mb[i]);

    qa.x = a4.x; qa.y = a4.y; qa.z = a4.z; qa.w = a4.w;
    qb.x = b4.x; qb.y = b4.y; qb.z = b4.z; qb.w = b4.w;

    want_dot = a2.x * b2.x + a2.y * b2.y;
    REQUIRE(same_bytes(&(vm_float_t){ vec2_dot(a2, b2) }, &want_dot, sizeof want_dot));

    want_dot = a3.x * b3.x + a3.y * b3.y + a3.z * b3.z;
    REQUIRE(same_bytes(&(vm_float_t){ vec3_dot(a3, b3) }, &want_dot, sizeof want_dot));

    want_dot = a4.x * b4.x + a4.y * b4.y + a4.z * b4.z + a4.w * b4.w;
    REQUIRE(same_bytes(&(vm_float_t){ vec4_dot(a4, b4) }, &want_dot, sizeof want_dot));
    REQUIRE(same_bytes(&(vm_float_t){ quat_dot(qa, qb) }, &want_dot, sizeof want_dot));

    want_dot = a3.x * b3.x + a3.y * b3.y + a3.z * b3.z;
    want_refl.x = a3.x - VM_F(2.0) * want_dot * b3.x;
    want_refl.y = a3.y - VM_F(2.0) * want_dot * b3.y;
    want_refl.z = a3.z - VM_F(2.0) * want_dot * b3.z;
    vec3_reflect_ptr(&refl, &a3, &b3);
    REQUIRE(same_bytes(&refl, &want_refl, sizeof refl));

    c1 = m.v[5] * m.v[10] * m.v[15] - m.v[5] * m.v[14] * m.v[11] - m.v[9] * m.v[6] * m.v[15] +
         m.v[9] * m.v[14] * m.v[7] + m.v[13] * m.v[6] * m.v[11] - m.v[13] * m.v[10] * m.v[7];
    c2 = -m.v[4] * m.v[10] * m.v[15] + m.v[4] * m.v[14] * m.v[11] + m.v[8] * m.v[6] * m.v[15] -
         m.v[8] * m.v[14] * m.v[7] - m.v[12] * m.v[6] * m.v[11] + m.v[12] * m.v[10] * m.v[7];
    c3 = m.v[4] * m.v[9] * m.v[15] - m.v[4] * m.v[13] * m.v[11] - m.v[8] * m.v[5] * m.v[15] +
         m.v[8] * m.v[13] * m.v[7] + m.v[12] * m.v[5] * m.v[11] - m.v[12] * m.v[9] * m.v[7];
    c4 = -m.v[4] * m.v[9] * m.v[14] + m.v[4] * m.v[13] * m.v[10] + m.v[8] * m.v[5] * m.v[14] -
         m.v[8] * m.v[13] * m.v[6] - m.v[12] * m.v[5] * m.v[10] + m.v[12] * m.v[9] * m.v[6];
    want_det = m.v[0] * c1 + m.v[1] * c2 + m.v[2] * c3 + m.v[3] * c4;
    REQUIRE(same_bytes(&(vm_float_t){ mat4_determinant(m) }, &want_det, sizeof want_det));
}
#endif

TEST_CASE(strict_math_fma_probe, "[strict_math]") {
    vm_cpu_init();

    const vm_float_t p = fma_probe();
    matrix4 a, b, got_m, want_m;
    vector4 v, got_v, want_v, la, lb, got_l, want_l;
    quaternion qa, qb, got_q, want_q;

    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    a.v[0] = p;
    a.v[4] = -p;
    b.v[0] = p;
    b.v[1] = VM_F(1.0);

    memset(&v, 0, sizeof v);
    v.x = p;
    v.y = VM_F(1.0);

    memset(&qa, 0, sizeof qa);
    memset(&qb, 0, sizeof qb);
    qa.w = p;
    qa.x = -p;
    qb.x = p;
    qb.w = VM_F(1.0);

    la = (vector4){ .x = -p, .y = -p, .z = -p, .w = -p };
    lb = (vector4){ .x = VM_F(0.0), .y = VM_F(0.0), .z = VM_F(0.0), .w = VM_F(0.0) };

    mat4_mul_ptr(&got_m, &a, &b);
    ref_mat4_mul(&want_m, &a, &b);
    mat4_mul_vec4_ptr(&got_v, &a, &v);
    ref_mat4_mul_vec4(&want_v, &a, &v);
    quat_mul_ptr(&got_q, &qa, &qb);
    ref_quat_mul(&want_q, &qa, &qb);
    vec4_lerp_ptr(&got_l, &la, &lb, p);
    ref_vec4_lerp(&want_l, &la, &lb, p);

    const int mat_diff = !same_bytes(got_m.v, want_m.v, sizeof got_m.v);
    const int vec_diff = !same_bytes(got_v.v, want_v.v, sizeof got_v.v);
    const int quat_diff = !same_bytes(got_q.v, want_q.v, sizeof got_q.v);
    const int lerp_diff = !same_bytes(got_l.v, want_l.v, sizeof got_l.v);

#ifdef VECMAT_STRICT_MATH
    REQUIRE(!mat_diff);
    REQUIRE(!vec_diff);
    REQUIRE(!quat_diff);
    REQUIRE(!lerp_diff);
#else
    if (selected_uses_fma_kernels())
        REQUIRE(mat_diff || vec_diff || quat_diff || lerp_diff);
#endif
}
