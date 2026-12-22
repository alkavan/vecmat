// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief SVE MAC Laplacian and upwind.
 *
 * VL-agnostic along x. Unaligned loads and stores. Separate multiplies
 * and adds in the scalar order, never fused. SVE2 hardware runs this
 * kernel; SVE2 adds nothing it needs. The remainder of a row stays scalar.
 */

#include <arm_sve.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

/* Architectural SVE VL is at most 2048 bits: 64 f32 lanes or 32 f64 lanes. */
#define MAC_LANES 64

#if defined(VECMAT_USE_F64)
typedef svfloat64_t mac_vec;
typedef svbool_t mac_mask;
#define MACV_PTRUE()        svptrue_b64()
#define MACV_LOAD(p)        svld1_f64(MACV_PTRUE(), (p))
#define MACV_STORE(p, v)    svst1_f64(MACV_PTRUE(), (p), (v))
#define MACV_ADD(a, b)      svadd_f64_x(MACV_PTRUE(), (a), (b))
#define MACV_SUB(a, b)      svsub_f64_x(MACV_PTRUE(), (a), (b))
#define MACV_MUL(a, b)      svmul_f64_x(MACV_PTRUE(), (a), (b))
#define MACV_ZERO()         svdup_n_f64(0.0)
#define MACV_SET1(s)        svdup_n_f64((s))
#define MACV_CMP_GT(a, b)   svcmpgt_f64(MACV_PTRUE(), (a), (b))
#define MACV_CMP_LT(a, b)   svcmplt_f64(MACV_PTRUE(), (a), (b))
#define MACV_BLEND(m, y, n) svsel_f64((m), (y), (n))
#define MAC_CHUNK           ((int)svcntd())
#else
typedef svfloat32_t mac_vec;
typedef svbool_t mac_mask;
#define MACV_PTRUE()        svptrue_b32()
#define MACV_LOAD(p)        svld1_f32(MACV_PTRUE(), (p))
#define MACV_STORE(p, v)    svst1_f32(MACV_PTRUE(), (p), (v))
#define MACV_ADD(a, b)      svadd_f32_x(MACV_PTRUE(), (a), (b))
#define MACV_SUB(a, b)      svsub_f32_x(MACV_PTRUE(), (a), (b))
#define MACV_MUL(a, b)      svmul_f32_x(MACV_PTRUE(), (a), (b))
#define MACV_ZERO()         svdup_n_f32(0.0f)
#define MACV_SET1(s)        svdup_n_f32((s))
#define MACV_CMP_GT(a, b)   svcmpgt_f32(MACV_PTRUE(), (a), (b))
#define MACV_CMP_LT(a, b)   svcmplt_f32(MACV_PTRUE(), (a), (b))
#define MACV_BLEND(m, y, n) svsel_f32((m), (y), (n))
#define MAC_CHUNK           ((int)svcntw())
#endif

static mac_vec macv_load(const vm_float_t *p)
{
    return MACV_LOAD(p);
}

static void macv_store(vm_float_t *p, const mac_vec v)
{
    MACV_STORE(p, v);
}

static mac_vec macv_add(const mac_vec a, const mac_vec b)
{
    return MACV_ADD(a, b);
}

static mac_vec macv_sub(const mac_vec a, const mac_vec b)
{
    return MACV_SUB(a, b);
}

static mac_vec macv_mul(const mac_vec a, const mac_vec b)
{
    return MACV_MUL(a, b);
}

static mac_vec macv_zero(void)
{
    return MACV_ZERO();
}

static mac_vec macv_set1(const vm_float_t s)
{
    return MACV_SET1(s);
}

static mac_mask macv_cmp_gt(const mac_vec a, const mac_vec b)
{
    return MACV_CMP_GT(a, b);
}

static mac_mask macv_cmp_lt(const mac_vec a, const mac_vec b)
{
    return MACV_CMP_LT(a, b);
}

static mac_vec macv_blend(const mac_mask m, const mac_vec yes, const mac_vec no)
{
    return MACV_BLEND(m, yes, no);
}

static mac_mask macv_mask_flags(const uint8_t *f)
{
    const int lanes = MAC_CHUNK;
    uint8_t bits[MAC_LANES];
    for (int s = 0; s < lanes; ++s) {
        bits[s] = f[s] ? 1 : 0;
    }
#if defined(VECMAT_USE_F64)
    const svbool_t pg = svwhilelt_b64((uint64_t)0, (uint64_t)lanes);
    const svuint64_t v = svld1ub_u64(pg, bits);
    return svcmpne_n_u64(pg, v, 0);
#else
    const svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)lanes);
    const svuint32_t v = svld1ub_u32(pg, bits);
    return svcmpne_n_u32(pg, v, 0);
#endif
}

#include "simd/mac_row.h"

void vm_mac_laplacian_sve(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                          const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                          const uint8_t *solid, const vm_grid3 g)
{
    mac_row_laplacian(lu, lv, lw, u, v, w, solid, g);
}

void vm_mac_advect_sve(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                       const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                       const uint8_t *solid, const vm_grid3 g)
{
    mac_row_advect(au, av, aw, u, v, w, solid, g);
}
