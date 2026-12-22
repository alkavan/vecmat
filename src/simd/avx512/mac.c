// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief AVX-512 MAC Laplacian and upwind.
 *
 * f32 is 16-wide, f64 is 8-wide, along x. Unaligned loads and stores.
 * Separate multiplies and adds in the scalar order, never fused.
 */

#include <immintrin.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

#if defined(VECMAT_USE_F64)
#define MAC_LANES 8
typedef __m512d mac_vec;
typedef __mmask8 mac_mask;
#define MACV_LOAD(p)        _mm512_loadu_pd((p))
#define MACV_STORE(p, v)    _mm512_storeu_pd((p), (v))
#define MACV_ADD(a, b)      _mm512_add_pd((a), (b))
#define MACV_SUB(a, b)      _mm512_sub_pd((a), (b))
#define MACV_MUL(a, b)      _mm512_mul_pd((a), (b))
#define MACV_ZERO()         _mm512_setzero_pd()
#define MACV_SET1(s)        _mm512_set1_pd((s))
#define MACV_CMP_GT(a, b)   _mm512_cmp_pd_mask((a), (b), _CMP_GT_OQ)
#define MACV_CMP_LT(a, b)   _mm512_cmp_pd_mask((a), (b), _CMP_LT_OQ)
#define MACV_BLEND(m, y, n) _mm512_mask_blend_pd((m), (n), (y))
#else
#define MAC_LANES 16
typedef __m512 mac_vec;
typedef __mmask16 mac_mask;
#define MACV_LOAD(p)        _mm512_loadu_ps((p))
#define MACV_STORE(p, v)    _mm512_storeu_ps((p), (v))
#define MACV_ADD(a, b)      _mm512_add_ps((a), (b))
#define MACV_SUB(a, b)      _mm512_sub_ps((a), (b))
#define MACV_MUL(a, b)      _mm512_mul_ps((a), (b))
#define MACV_ZERO()         _mm512_setzero_ps()
#define MACV_SET1(s)        _mm512_set1_ps((s))
#define MACV_CMP_GT(a, b)   _mm512_cmp_ps_mask((a), (b), _CMP_GT_OQ)
#define MACV_CMP_LT(a, b)   _mm512_cmp_ps_mask((a), (b), _CMP_LT_OQ)
#define MACV_BLEND(m, y, n) _mm512_mask_blend_ps((m), (n), (y))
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
    mac_mask m = 0;
    for (int s = 0; s < MAC_LANES; ++s) {
        if (f[s]) {
            m = (mac_mask)(m | (mac_mask)(1u << s));
        }
    }
    return m;
}

#include "simd/mac_row.h"

void vm_mac_laplacian_avx512(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                             const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                             const uint8_t *solid, const vm_grid3 g)
{
    mac_row_laplacian(lu, lv, lw, u, v, w, solid, g);
}

void vm_mac_advect_avx512(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                          const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                          const uint8_t *solid, const vm_grid3 g)
{
    mac_row_advect(au, av, aw, u, v, w, solid, g);
}
