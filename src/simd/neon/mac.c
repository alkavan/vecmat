// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief NEON MAC Laplacian and upwind.
 *
 * f32 is 4-wide, f64 is 2-wide, along x. Unaligned loads and stores.
 * Separate multiplies and adds in the scalar order, never fused.
 */

#include <arm_neon.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

#if defined(VECMAT_USE_F64)
#define MAC_LANES 2
typedef float64x2_t mac_vec;
typedef uint64x2_t mac_mask;
#define MACV_LOAD(p)        vld1q_f64((p))
#define MACV_STORE(p, v)    vst1q_f64((p), (v))
#define MACV_ADD(a, b)      vaddq_f64((a), (b))
#define MACV_SUB(a, b)      vsubq_f64((a), (b))
#define MACV_MUL(a, b)      vmulq_f64((a), (b))
#define MACV_ZERO()         vdupq_n_f64(0.0)
#define MACV_SET1(s)        vdupq_n_f64((s))
#define MACV_CMP_GT(a, b)   vcgtq_f64((a), (b))
#define MACV_CMP_LT(a, b)   vcltq_f64((a), (b))
#define MACV_BLEND(m, y, n) vbslq_f64((m), (y), (n))
#else
#define MAC_LANES 4
typedef float32x4_t mac_vec;
typedef uint32x4_t mac_mask;
#define MACV_LOAD(p)        vld1q_f32((p))
#define MACV_STORE(p, v)    vst1q_f32((p), (v))
#define MACV_ADD(a, b)      vaddq_f32((a), (b))
#define MACV_SUB(a, b)      vsubq_f32((a), (b))
#define MACV_MUL(a, b)      vmulq_f32((a), (b))
#define MACV_ZERO()         vdupq_n_f32(0.0f)
#define MACV_SET1(s)        vdupq_n_f32((s))
#define MACV_CMP_GT(a, b)   vcgtq_f32((a), (b))
#define MACV_CMP_LT(a, b)   vcltq_f32((a), (b))
#define MACV_BLEND(m, y, n) vbslq_f32((m), (y), (n))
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
#if defined(VECMAT_USE_F64)
    uint64x2_t m = vdupq_n_u64(0);
    m = vsetq_lane_u64(f[0] ? ~0ULL : 0ULL, m, 0);
    m = vsetq_lane_u64(f[1] ? ~0ULL : 0ULL, m, 1);
    return m;
#else
    uint32x4_t m = vdupq_n_u32(0);
    m = vsetq_lane_u32(f[0] ? ~0u : 0u, m, 0);
    m = vsetq_lane_u32(f[1] ? ~0u : 0u, m, 1);
    m = vsetq_lane_u32(f[2] ? ~0u : 0u, m, 2);
    m = vsetq_lane_u32(f[3] ? ~0u : 0u, m, 3);
    return m;
#endif
}

#include "simd/mac_row.h"

void vm_mac_laplacian_neon(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                           const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                           const uint8_t *solid, const vm_grid3 g)
{
    mac_row_laplacian(lu, lv, lw, u, v, w, solid, g);
}

void vm_mac_advect_neon(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                        const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                        const uint8_t *solid, const vm_grid3 g)
{
    mac_row_advect(au, av, aw, u, v, w, solid, g);
}
