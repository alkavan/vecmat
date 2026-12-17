// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief CPU device versus the direct f32 kernel.
 *
 * Add, mul, and axpy at 32, 128, 1 Ki, 64 Ki, 1 Mi, and 16 Mi. Gemm at
 * square 16, 17, 64, 256, 1024, and skinny 64×1024×64. Each case reports
 * direct (`vm_*32`), end-to-end (write, op, read, finish), and resident
 * (op and finish). A chain runs four resident adds and four axpys, then
 * one read. f32 only. Buffers are `vm_buffer_create`; there is no wrap column.
 *
 * `vm_*32` is the direct call. On x86-64 the array kernels take AVX2 when
 * the CPU has it; NEON stays behind the library's own `vm_cpu_has` check
 * and is not called from this file. Gemm pins the AVX2 12×8 tile when this
 * CPU can run it, then clears that pin so later benches keep the default.
 * The harness times the whole function. The iteration count in the tag is
 * the repeated region.
 */

#include <stdlib.h>
#include <vecmat.h>

#include "unitest.h"

#if defined(VECMAT_HAVE_ABI_32)

#if defined(VECMAT_USE_F64)
void vm_array_add32(vm_float32_t *res, const vm_float32_t *a, const vm_float32_t *b, int n);
void vm_array_mul32(vm_float32_t *res, const vm_float32_t *a, const vm_float32_t *b, int n);
void vm_axpy32(vm_float32_t *y, vm_float32_t alpha, const vm_float32_t *x, int n);
void vm_gemm32(vm_float32_t *C, int ldc, const vm_float32_t *A, int lda,
               const vm_float32_t *B, int ldb, int M, int N, int K,
               vm_float32_t alpha, vm_float32_t beta, bool transA, bool transB,
               vm_layout_t layout);
#endif

enum { CHAIN_PAIRS = 4 };

static volatile vm_float32_t sink;
static int gemm_avx2_pinned;

static void consume(const vm_float32_t *p, const int n)
{
    sink = p[0] + p[n - 1];
}

static void must(const int status)
{
    if (status != VM_DEVICE_OK) {
        abort();
    }
}

static vm_float32_t *fill_alloc(const int n, const int seed)
{
    if (n <= 0) {
        return NULL;
    }
    vm_float32_t *p = malloc((size_t)n * sizeof(vm_float32_t));
    if (!p) {
        abort();
    }
    for (int i = 0; i < n; ++i) {
        p[i] = (vm_float32_t)((i * 3 + seed) % 17) - 8.0f;
    }
    return p;
}

static void gemm_avx2_begin(void)
{
    gemm_avx2_pinned = 0;
    if (vm_cpu_has(VM_LEVEL_AVX2) && vm_gemm_tile_select(12, 8) == 0) {
        gemm_avx2_pinned = 1;
    }
}

static void gemm_avx2_end(void)
{
    if (gemm_avx2_pinned) {
        (void)vm_gemm_tile_select(0, 0);
        gemm_avx2_pinned = 0;
    }
}

typedef struct cpu_ws {
    vm_queue *q;
    vm_buffer *a;
    vm_buffer *b;
    vm_buffer *c;
    vm_float32_t *ha;
    vm_float32_t *hb;
    vm_float32_t *hc;
    size_t bytes_a;
    size_t bytes_b;
    size_t bytes_c;
} cpu_ws;

static void cpu_ws_open(cpu_ws *w, const int na, const int nb, const int nc, const int seed)
{
    vm_device *dev = vm_device_get(0);

    if (!dev || !vm_device_supports(dev, VM_DEVICE_OP_ARRAY_ADD, VM_DTYPE_F32) ||
        !vm_device_supports(dev, VM_DEVICE_OP_GEMM, VM_DTYPE_F32)) {
        abort();
    }
    w->q = NULL;
    w->a = w->b = w->c = NULL;
    w->ha = w->hb = w->hc = NULL;
    w->bytes_a = (size_t)na * sizeof(vm_float32_t);
    w->bytes_b = (size_t)nb * sizeof(vm_float32_t);
    w->bytes_c = (size_t)nc * sizeof(vm_float32_t);
    must(vm_queue_create(dev, &w->q));
    if (na > 0) {
        must(vm_buffer_create(dev, w->bytes_a, &w->a));
    }
    if (nb > 0) {
        must(vm_buffer_create(dev, w->bytes_b, &w->b));
    }
    if (nc > 0) {
        must(vm_buffer_create(dev, w->bytes_c, &w->c));
    }
    w->ha = fill_alloc(na, seed);
    w->hb = fill_alloc(nb, seed + 1);
    w->hc = fill_alloc(nc, seed + 2);
}

static void cpu_ws_close(cpu_ws *w)
{
    vm_queue_destroy(w->q);
    vm_buffer_destroy(w->a);
    vm_buffer_destroy(w->b);
    vm_buffer_destroy(w->c);
    free(w->ha);
    free(w->hb);
    free(w->hc);
}

static void ew_add_direct(const int n, const int iters)
{
    vm_float32_t *a = fill_alloc(n, 1);
    vm_float32_t *b = fill_alloc(n, 2);
    vm_float32_t *r = fill_alloc(n, 3);

    for (int i = 0; i < iters; ++i) {
        vm_array_add32(r, a, b, n);
        a[0] = r[0];
    }
    consume(r, n);
    free(a);
    free(b);
    free(r);
}

static void ew_mul_direct(const int n, const int iters)
{
    vm_float32_t *a = fill_alloc(n, 1);
    vm_float32_t *b = fill_alloc(n, 2);
    vm_float32_t *r = fill_alloc(n, 3);

    for (int i = 0; i < iters; ++i) {
        vm_array_mul32(r, a, b, n);
        a[0] = r[0];
    }
    consume(r, n);
    free(a);
    free(b);
    free(r);
}

static void ew_axpy_direct(const int n, const int iters)
{
    vm_float32_t *x = fill_alloc(n, 1);
    vm_float32_t *y = fill_alloc(n, 3);

    for (int i = 0; i < iters; ++i) {
        vm_axpy32(y, 1.5f, x, n);
        x[0] = y[0];
    }
    consume(y, n);
    free(x);
    free(y);
}

/* resident != 0: inputs already on the device; the loop is op and finish. */
static void ew_add_device(const int n, const int iters, const int resident)
{
    cpu_ws w;

    cpu_ws_open(&w, n, n, n, 1);
    if (resident) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        if (!resident) {
            must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
            must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        }
        must(vm_queue_array_add(w.q, VM_DTYPE_F32, w.c, w.a, w.b, n));
        if (!resident) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
            w.ha[0] = w.hc[0];
        }
        must(vm_queue_finish(w.q));
    }
    if (resident) {
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, n);
    cpu_ws_close(&w);
}

static void ew_mul_device(const int n, const int iters, const int resident)
{
    cpu_ws w;

    cpu_ws_open(&w, n, n, n, 1);
    if (resident) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        if (!resident) {
            must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
            must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        }
        must(vm_queue_array_mul(w.q, VM_DTYPE_F32, w.c, w.a, w.b, n));
        if (!resident) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
            w.ha[0] = w.hc[0];
        }
        must(vm_queue_finish(w.q));
    }
    if (resident) {
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, n);
    cpu_ws_close(&w);
}

static void ew_axpy_device(const int n, const int iters, const int resident)
{
    cpu_ws w;

    cpu_ws_open(&w, n, 0, n, 1); /* a = x, c = y */
    if (resident) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        must(vm_queue_write(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        if (!resident) {
            must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
            must(vm_queue_write(w.q, w.c, 0, w.hc, w.bytes_c));
        }
        must(vm_queue_axpy(w.q, VM_DTYPE_F32, w.c, 1.5, w.a, n));
        if (!resident) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
            w.ha[0] = w.hc[0];
        }
        must(vm_queue_finish(w.q));
    }
    if (resident) {
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, n);
    cpu_ws_close(&w);
}

static void gemm_direct(const int m, const int n, const int k, const int iters)
{
    const int na = m * k;
    const int nb = k * n;
    const int nc = m * n;
    vm_float32_t *A = fill_alloc(na, 1);
    vm_float32_t *B = fill_alloc(nb, 2);
    vm_float32_t *C = fill_alloc(nc, 3);

    gemm_avx2_begin();
    for (int i = 0; i < iters; ++i) {
        vm_gemm32(C, n, A, k, B, n, m, n, k,
                  1.0f, 0.0f, false, false, VM_LAYOUT_ROW_MAJOR);
        A[0] = C[0];
    }
    gemm_avx2_end();
    consume(C, nc);
    free(A);
    free(B);
    free(C);
}

static void gemm_device(const int m, const int n, const int k, const int iters, const int resident)
{
    cpu_ws w;

    gemm_avx2_begin();
    cpu_ws_open(&w, m * k, k * n, m * n, 1);
    if (resident) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        if (!resident) {
            must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
            must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        }
        must(vm_queue_gemm(w.q, VM_DTYPE_F32, m, n, k, 1.0, w.a, w.b, 0.0, w.c));
        if (!resident) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
            w.ha[0] = w.hc[0];
        }
        must(vm_queue_finish(w.q));
    }
    if (resident) {
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, m * n);
    cpu_ws_close(&w);
    gemm_avx2_end();
}

static void chain_direct(const int n, const int iters)
{
    vm_float32_t *a = fill_alloc(n, 1);
    vm_float32_t *b = fill_alloc(n, 2);
    vm_float32_t *r = fill_alloc(n, 3);

    for (int i = 0; i < iters; ++i) {
        for (int k = 0; k < CHAIN_PAIRS; ++k) {
            vm_array_add32(r, a, b, n);
            vm_axpy32(r, 1.5f, b, n);
        }
        a[0] = r[0];
    }
    consume(r, n);
    free(a);
    free(b);
    free(r);
}

/* Resident adds and axpys, then one read and finish. */
static void chain_device(const int n, const int iters)
{
    cpu_ws w;

    cpu_ws_open(&w, n, n, n, 1);
    must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
    must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
    must(vm_queue_finish(w.q));
    for (int i = 0; i < iters; ++i) {
        for (int k = 0; k < CHAIN_PAIRS; ++k) {
            must(vm_queue_array_add(w.q, VM_DTYPE_F32, w.c, w.a, w.b, n));
            must(vm_queue_axpy(w.q, VM_DTYPE_F32, w.c, 1.5, w.b, n));
        }
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, n);
    cpu_ws_close(&w);
}

#define CPU_BENCH(id, iters, tags, call) \
    BENCHMARK(id, "iterations: " #iters " [" tags "]") \
    { \
        call; \
    }

#define EW_SET(kind, n, iters, ntag) \
    CPU_BENCH(cpu_##kind##_direct_##ntag, iters, \
              "cpu-device," #kind ",direct,f32,n=" #n, \
              (ew_##kind##_direct(n, iters))) \
    CPU_BENCH(cpu_##kind##_e2e_##ntag, iters, \
              "cpu-device," #kind ",e2e,f32,n=" #n, \
              (ew_##kind##_device(n, iters, 0))) \
    CPU_BENCH(cpu_##kind##_resident_##ntag, iters, \
              "cpu-device," #kind ",resident,f32,n=" #n, \
              (ew_##kind##_device(n, iters, 1)))

#define GEMM_SET(m, n, k, iters, tag) \
    CPU_BENCH(cpu_gemm_direct_##tag, iters, \
              "cpu-device,gemm,direct,f32,m=" #m ",n=" #n ",k=" #k, \
              (gemm_direct(m, n, k, iters))) \
    CPU_BENCH(cpu_gemm_e2e_##tag, iters, \
              "cpu-device,gemm,e2e,f32,m=" #m ",n=" #n ",k=" #k, \
              (gemm_device(m, n, k, iters, 0))) \
    CPU_BENCH(cpu_gemm_resident_##tag, iters, \
              "cpu-device,gemm,resident,f32,m=" #m ",n=" #n ",k=" #k, \
              (gemm_device(m, n, k, iters, 1)))

#define CHAIN_SET(n, iters, ntag) \
    CPU_BENCH(cpu_chain_direct_##ntag, iters, \
              "cpu-device,chain,direct,f32,n=" #n ",add4+axpy4", \
              (chain_direct(n, iters))) \
    CPU_BENCH(cpu_chain_read_##ntag, iters, \
              "cpu-device,chain,read,f32,n=" #n ",add4+axpy4", \
              (chain_device(n, iters)))

EW_SET(add, 32, 200000, n32)
EW_SET(add, 128, 100000, n128)
EW_SET(add, 1024, 20000, n1ki)
EW_SET(add, 65536, 2000, n64ki)
EW_SET(add, 1048576, 100, n1mi)
EW_SET(add, 16777216, 20, n16mi)

EW_SET(mul, 32, 200000, n32)
EW_SET(mul, 128, 100000, n128)
EW_SET(mul, 1024, 20000, n1ki)
EW_SET(mul, 65536, 2000, n64ki)
EW_SET(mul, 1048576, 100, n1mi)
EW_SET(mul, 16777216, 20, n16mi)

EW_SET(axpy, 32, 200000, n32)
EW_SET(axpy, 128, 100000, n128)
EW_SET(axpy, 1024, 20000, n1ki)
EW_SET(axpy, 65536, 2000, n64ki)
EW_SET(axpy, 1048576, 100, n1mi)
EW_SET(axpy, 16777216, 20, n16mi)

GEMM_SET(16, 16, 16, 20000, s16)
GEMM_SET(17, 17, 17, 10000, s17)
GEMM_SET(64, 64, 64, 2000, s64)
GEMM_SET(256, 256, 256, 40, s256)
GEMM_SET(1024, 1024, 1024, 6, s1024)
GEMM_SET(64, 1024, 64, 200, s64x1024x64)

CHAIN_SET(32, 50000, n32)
CHAIN_SET(128, 20000, n128)
CHAIN_SET(1024, 4000, n1ki)
CHAIN_SET(65536, 400, n64ki)
CHAIN_SET(1048576, 20, n1mi)
CHAIN_SET(16777216, 4, n16mi)

#undef CHAIN_SET
#undef GEMM_SET
#undef EW_SET
#undef CPU_BENCH

#endif /* VECMAT_HAVE_ABI_32 */
