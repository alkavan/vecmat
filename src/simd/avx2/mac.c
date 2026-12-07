// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief AVX2 MAC Laplacian and upwind.
 *
 * f32 is 8-wide, f64 is 4-wide, along x. Unaligned loads and stores.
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
#define MAC_LANES 4
typedef __m256d mac_vec;
typedef __m256d mac_mask;
#define MACV_LOAD(p)        _mm256_loadu_pd((p))
#define MACV_STORE(p, v)    _mm256_storeu_pd((p), (v))
#define MACV_ADD(a, b)      _mm256_add_pd((a), (b))
#define MACV_SUB(a, b)      _mm256_sub_pd((a), (b))
#define MACV_MUL(a, b)      _mm256_mul_pd((a), (b))
#define MACV_ZERO()         _mm256_setzero_pd()
#define MACV_SET1(s)        _mm256_set1_pd((s))
#define MACV_CMP_GT(a, b)   _mm256_cmp_pd((a), (b), _CMP_GT_OQ)
#define MACV_CMP_LT(a, b)   _mm256_cmp_pd((a), (b), _CMP_LT_OQ)
#define MACV_BLEND(m, y, n) _mm256_blendv_pd((n), (y), (m))
#else
#define MAC_LANES 8
typedef __m256 mac_vec;
typedef __m256 mac_mask;
#define MACV_LOAD(p)        _mm256_loadu_ps((p))
#define MACV_STORE(p, v)    _mm256_storeu_ps((p), (v))
#define MACV_ADD(a, b)      _mm256_add_ps((a), (b))
#define MACV_SUB(a, b)      _mm256_sub_ps((a), (b))
#define MACV_MUL(a, b)      _mm256_mul_ps((a), (b))
#define MACV_ZERO()         _mm256_setzero_ps()
#define MACV_SET1(s)        _mm256_set1_ps((s))
#define MACV_CMP_GT(a, b)   _mm256_cmp_ps((a), (b), _CMP_GT_OQ)
#define MACV_CMP_LT(a, b)   _mm256_cmp_ps((a), (b), _CMP_LT_OQ)
#define MACV_BLEND(m, y, n) _mm256_blendv_ps((n), (y), (m))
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
    return _mm256_castsi256_pd(_mm256_setr_epi64x(
        f[0] ? -1LL : 0LL,
        f[1] ? -1LL : 0LL,
        f[2] ? -1LL : 0LL,
        f[3] ? -1LL : 0LL));
#else
    return _mm256_castsi256_ps(_mm256_setr_epi32(
        f[0] ? -1 : 0, f[1] ? -1 : 0, f[2] ? -1 : 0, f[3] ? -1 : 0,
        f[4] ? -1 : 0, f[5] ? -1 : 0, f[6] ? -1 : 0, f[7] ? -1 : 0));
#endif
}

#include "simd/mac_row.h"

void vm_mac_laplacian_avx2(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                           const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                           const uint8_t *solid, const vm_grid3 g)
{
    mac_row_laplacian(lu, lv, lw, u, v, w, solid, g);
}

void vm_mac_advect_avx2(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                        const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                        const uint8_t *solid, const vm_grid3 g)
{
    mac_row_advect(au, av, aw, u, v, w, solid, g);
}
