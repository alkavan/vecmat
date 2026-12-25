// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief Throughput benches for `mat3_mul_vec3`.
 *
 * The older matrix benches reuse one matrix and mix in `mat3_inverse`, so a
 * faster multiply is hard to see. These cases walk independent arrays and
 * time the scalar kernel, the kernel already selected in the dispatch table,
 * and the public call. A volatile sink keeps the compiler from deleting the
 * work. The table pointer and the scalar kernel are exported only when
 * runtime dispatch is on; otherwise every case uses the public function.
 */

#include <stdlib.h>
#include <vecmat.h>

#include "unitest.h"

typedef void (*mvec_fn)(vector3 *res, const matrix3 *m, const vector3 *v);

static volatile vm_float_t sink;

#if defined(VECMAT_RUNTIME_DISPATCH)
void mat3_mul_vec3_ptr_scalar(vector3 *res, const matrix3 *m, const vector3 *v);
extern mvec_fn mat3_mul_vec3_ptr_;

static void mat3_mul_vec3_scalar_bench(vector3 *res, const matrix3 *m, const vector3 *v)
{
    mat3_mul_vec3_ptr_scalar(res, m, v);
}

static void mat3_mul_vec3_simd_bench(vector3 *res, const matrix3 *m, const vector3 *v)
{
    mat3_mul_vec3_ptr_(res, m, v);
}
#else
static void mat3_mul_vec3_scalar_bench(vector3 *res, const matrix3 *m, const vector3 *v)
{
    mat3_mul_vec3_ptr(res, m, v);
}

static void mat3_mul_vec3_simd_bench(vector3 *res, const matrix3 *m, const vector3 *v)
{
    mat3_mul_vec3_ptr(res, m, v);
}
#endif

static void fill_mat3(matrix3 *m, const int i)
{
    for (int k = 0; k < 9; ++k) {
        m->v[k] = VM_F(0.1) * (vm_float_t)(k + 1) + VM_F(0.001) * (vm_float_t)i;
    }
    m->v[0] += VM_F(1.0);
    m->v[4] += VM_F(1.0);
    m->v[8] += VM_F(1.0);
}

static void fill_vec3(vector3 *v, const int i)
{
    v->x = VM_F(1.0) + VM_F(0.01) * (vm_float_t)i;
    v->y = VM_F(2.0) + VM_F(0.02) * (vm_float_t)i;
    v->z = VM_F(3.0) + VM_F(0.03) * (vm_float_t)i;
}

static matrix3 *alloc_mats(const int n)
{
    matrix3 *p = malloc((size_t)n * sizeof(matrix3));
    if (!p) {
        abort();
    }
    for (int i = 0; i < n; ++i) {
        fill_mat3(&p[i], i);
    }
    return p;
}

static vector3 *alloc_vecs(const int n)
{
    vector3 *p = malloc((size_t)n * sizeof(vector3));
    if (!p) {
        abort();
    }
    for (int i = 0; i < n; ++i) {
        fill_vec3(&p[i], i);
    }
    return p;
}

#define MVEC_BENCH(fn, n, iters)                                                       \
    do {                                                                               \
        matrix3 *m = alloc_mats((n));                                                  \
        vector3 *v = alloc_vecs((n));                                                  \
        vector3 *r = alloc_vecs((n));                                                  \
        for (int k = 0; k < (iters); ++k) {                                            \
            for (int i = 0; i < (n); ++i) {                                            \
                fn(&r[i], &m[i], &v[i]);                                               \
            }                                                                          \
            v[0].x = r[0].x;                                                           \
        }                                                                              \
        sink = r[0].x + r[(n) - 1].z;                                                  \
        free(m);                                                                       \
        free(v);                                                                       \
        free(r);                                                                       \
    } while (0)

BENCHMARK(mat3_mul_vec3_scalar_n4096, "iterations: 4000 [mat3,mul_vec3,scalar,n=4096]")
{
    MVEC_BENCH(mat3_mul_vec3_scalar_bench, 4096, 4000);
}

BENCHMARK(mat3_mul_vec3_simd_n4096, "iterations: 4000 [mat3,mul_vec3,simd,n=4096]")
{
    MVEC_BENCH(mat3_mul_vec3_simd_bench, 4096, 4000);
}

BENCHMARK(mat3_mul_vec3_public_n4096, "iterations: 4000 [mat3,mul_vec3,public,n=4096]")
{
    MVEC_BENCH(mat3_mul_vec3_ptr, 4096, 4000);
}

BENCHMARK(mat3_mul_vec3_scalar_n16384, "iterations: 1000 [mat3,mul_vec3,scalar,n=16384]")
{
    MVEC_BENCH(mat3_mul_vec3_scalar_bench, 16384, 1000);
}

BENCHMARK(mat3_mul_vec3_simd_n16384, "iterations: 1000 [mat3,mul_vec3,simd,n=16384]")
{
    MVEC_BENCH(mat3_mul_vec3_simd_bench, 16384, 1000);
}

BENCHMARK(mat3_mul_vec3_public_n16384, "iterations: 1000 [mat3,mul_vec3,public,n=16384]")
{
    MVEC_BENCH(mat3_mul_vec3_ptr, 16384, 1000);
}

#undef MVEC_BENCH
