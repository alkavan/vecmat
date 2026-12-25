// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief AVX-512 `mat3_mul_vec3`. Three-lane loads stay inside the 3×3 / vec3.
 *
 * f32 uses SSE 2+1 loads so a packed `vector3` is never read past `z`.
 * f64 uses AVX 2+1 loads for the same reason.
 */

#include <immintrin.h>
#include <vecmat.h>

#if defined(VECMAT_STRICT_MATH)
#define VM_FMADD_PD(a, b, c) _mm256_add_pd((c), _mm256_mul_pd((a), (b)))
#define VM_FMADD_PS(a, b, c) _mm_add_ps((c), _mm_mul_ps((a), (b)))
#else
#define VM_FMADD_PD(a, b, c) _mm256_fmadd_pd((a), (b), (c))
#define VM_FMADD_PS(a, b, c) _mm_fmadd_ps((a), (b), (c))
#endif

#if defined(VECMAT_USE_F64)

static inline __m256d load3(const vm_float_t *p)
{
    return _mm256_set_m128d(_mm_load_sd(p + 2), _mm_loadu_pd(p));
}

static inline void store3(vm_float_t *p, const __m256d x)
{
    _mm_storeu_pd(p, _mm256_castpd256_pd128(x));
    _mm_store_sd(p + 2, _mm256_extractf128_pd(x, 1));
}

void mat3_mul_vec3_ptr_avx512(vector3 *res, const matrix3 *m, const vector3 *v)
{
    __m256d r = _mm256_mul_pd(load3(&m->v[0]), _mm256_set1_pd(v->x));
    r = VM_FMADD_PD(load3(&m->v[3]), _mm256_set1_pd(v->y), r);
    r = VM_FMADD_PD(load3(&m->v[6]), _mm256_set1_pd(v->z), r);
    store3(res->v, r);
}

#else /* float */

static inline __m128 load3(const vm_float_t *p)
{
    const __m128 xy = _mm_castpd_ps(_mm_load_sd((const double *)p));
    return _mm_insert_ps(xy, _mm_load_ss(p + 2), 0x20);
}

static inline void store3(vm_float_t *p, const __m128 x)
{
    _mm_store_sd((double *)p, _mm_castps_pd(x));
    _mm_store_ss(p + 2, _mm_shuffle_ps(x, x, _MM_SHUFFLE(2, 2, 2, 2)));
}

void mat3_mul_vec3_ptr_avx512(vector3 *res, const matrix3 *m, const vector3 *v)
{
    __m128 r = _mm_mul_ps(load3(&m->v[0]), _mm_set1_ps(v->x));
    r = VM_FMADD_PS(load3(&m->v[3]), _mm_set1_ps(v->y), r);
    r = VM_FMADD_PS(load3(&m->v[6]), _mm_set1_ps(v->z), r);
    store3(res->v, r);
}

#endif
