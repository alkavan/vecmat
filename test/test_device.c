// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vecmat.h>

#include "unitest.h"

#ifdef VECMAT_USE_F64
#define DT VM_DTYPE_F64
#else
#define DT VM_DTYPE_F32
#endif

#define DEV_N 37

static vm_device *cpu_dev(void)
{
    return vm_device_get(0);
}

static void fill(vm_float_t *x, const int n, const int seed)
{
    for (int i = 0; i < n; ++i) {
        x[i] = (vm_float_t)((i * 7 + seed * 13) % 23) / VM_F(8.0) - VM_F(1.25);
    }
}

/* ---- Fake device: host memory, f32 ARRAY_ADD only ----------------------- */

typedef struct fake_ctx {
    const char *name;
    int submits;
    int queues;
    int fail_next;  /* next submit reports a device failure */
} fake_ctx;

static void fake_info(void *ctx, vm_device_info *out)
{
    out->kind = VM_DEVICE_ACCEL;
    out->name = ((fake_ctx *)ctx)->name;
    out->dtypes = VM_DTYPE_BIT(VM_DTYPE_F32);
    out->caps = VM_DEVICE_CAP_HOST_MEMORY;
    out->mem_bytes = 1u << 20;
}

static int fake_supports(void *ctx, const vm_device_op op, const vm_dtype dt)
{
    (void)ctx;
    return op == VM_DEVICE_OP_ARRAY_ADD && dt == VM_DTYPE_F32;
}

static int fake_buffer_create(void *ctx, const size_t bytes, void **native)
{
    (void)ctx;
    *native = calloc(1, bytes);
    return *native ? VM_DEVICE_OK : VM_DEVICE_ERR_NOMEM;
}

static void fake_buffer_destroy(void *ctx, void *native, const int wrapped)
{
    (void)ctx;
    if (!wrapped) {
        free(native);
    }
}

static int fake_queue_create(void *ctx, void **native)
{
    ++((fake_ctx *)ctx)->queues;
    *native = ctx;
    return VM_DEVICE_OK;
}

static void fake_queue_destroy(void *ctx, void *q)
{
    (void)q;
    --((fake_ctx *)ctx)->queues;
}

static int fake_write(void *ctx, void *q, void *dst, const size_t offset,
                      const void *src, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memcpy((unsigned char *)dst + offset, src, bytes);
    return VM_DEVICE_OK;
}

static int fake_read(void *ctx, void *q, const void *src, const size_t offset,
                     void *dst, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memcpy(dst, (const unsigned char *)src + offset, bytes);
    return VM_DEVICE_OK;
}

static int fake_copy(void *ctx, void *q, void *dst, const size_t dst_offset,
                     const void *src, const size_t src_offset, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memmove((unsigned char *)dst + dst_offset, (const unsigned char *)src + src_offset, bytes);
    return VM_DEVICE_OK;
}

static int fake_submit(void *ctx, void *q, const vm_device_cmd *cmd)
{
    fake_ctx *f = ctx;
    float *d = cmd->dst;
    const float *a = cmd->a, *b = cmd->b;

    (void)q;
    if (f->fail_next) {
        f->fail_next = 0;
        return VM_DEVICE_ERR_DEVICE;
    }

    /* Flat ops leave the SoA component handles NULL. */
    if (cmd->dy || cmd->dz || cmd->ax || cmd->ay || cmd->az || cmd->bx || cmd->by || cmd->bz) {
        return VM_DEVICE_ERR_DEVICE;
    }

    ++f->submits;
    for (int i = 0; i < cmd->n; ++i) {
        d[i] = a[i] + b[i];
    }

    return VM_DEVICE_OK;
}

static int fake_finish(void *ctx, void *q)
{
    (void)ctx;
    (void)q;
    return VM_DEVICE_OK;
}

static const vm_device_ops fake_ops = {
    .struct_size = sizeof(vm_device_ops),
    .version = VM_DEVICE_OPS_VERSION,
    .info = fake_info,
    .supports = fake_supports,
    .buffer_create = fake_buffer_create,
    .buffer_wrap = NULL,
    .buffer_destroy = fake_buffer_destroy,
    .queue_create = fake_queue_create,
    .queue_destroy = fake_queue_destroy,
    .write = fake_write,
    .read = fake_read,
    .copy = fake_copy,
    .submit = fake_submit,
    .finish = fake_finish
};

static fake_ctx fake_state = {
    .name = "test-fake",
    .submits = 0,
    .queues = 0,
    .fail_next = 0
};

/* Registers on first use (idempotent), returns the fake device. */
static vm_device *fake_dev(void)
{
    if (vm_device_register(&fake_ops, &fake_state) != VM_DEVICE_OK) {
        return NULL;
    }
    for (int i = 0; i < vm_device_count(); ++i) {
        vm_device_info info;
        vm_device *d = vm_device_get(i);
        if (vm_device_info_get(d, &info) == VM_DEVICE_OK && strcmp(info.name, "test-fake") == 0) {
            return d;
        }
    }
    return NULL;
}

static int float_arrays_equal(const vm_float_t *a, const vm_float_t *b, const size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

/* ---- CPU device -------------------------------------------------------- */

TEST_CASE(device_cpu_is_device_zero, "[device]")
{
    vm_device_info info;
    const vm_device *d = cpu_dev();

    REQUIRE(vm_device_count() >= 1);
    REQUIRE(d != NULL);
    REQUIRE(vm_device_get(-1) == NULL);
    REQUIRE(vm_device_get(vm_device_count()) == NULL);
    REQUIRE(vm_device_info_get(d, &info) == VM_DEVICE_OK);
    REQUIRE(info.kind == VM_DEVICE_CPU);
    REQUIRE(strcmp(info.name, "cpu") == 0);
    REQUIRE((info.dtypes & VM_DTYPE_BIT(DT)) != 0);
    REQUIRE((info.caps & VM_DEVICE_CAP_HOST_MEMORY) != 0);
    REQUIRE((info.caps & VM_DEVICE_CAP_ASYNC) == 0);
    REQUIRE((info.caps & (1u << 2)) == 0); /* bit 2 stays reserved */
    REQUIRE(vm_device_info_get(NULL, &info) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_device_info_get(d, NULL) == VM_DEVICE_ERR_INVAL);

    for (int op = 0; op < VM_DEVICE_OP_COUNT; ++op) {
        REQUIRE(vm_device_supports(d, (vm_device_op)op, DT) == 1);
        for (int dt = VM_DTYPE_F32; dt <= VM_DTYPE_F64; ++dt) {
            REQUIRE(vm_device_supports(d, (vm_device_op)op, (vm_dtype)dt) ==
                    ((info.dtypes & VM_DTYPE_BIT(dt)) != 0));
        }
    }
    REQUIRE(vm_device_supports(d, (vm_device_op)VM_DEVICE_OP_COUNT, DT) == 0);
    REQUIRE(vm_device_supports(d, VM_DEVICE_OP_GEMM, (vm_dtype)7) == 0);
    REQUIRE(vm_device_supports(NULL, VM_DEVICE_OP_GEMM, DT) == 0);
}

TEST_CASE(device_buffers_and_transfers, "[device]")
{
    vm_device *d = cpu_dev();
    vm_buffer *a = NULL, *b = NULL, *w = NULL;
    vm_queue *q = NULL;
    unsigned char src[64], dst[64], host[16];

    for (int i = 0; i < 64; ++i) {
        src[i] = (unsigned char)i;
    }
    memset(host, 0, sizeof host);

    REQUIRE(vm_buffer_create(d, 64, &a) == VM_DEVICE_OK);
    REQUIRE(vm_buffer_create(d, 64, &b) == VM_DEVICE_OK);
    REQUIRE(vm_buffer_size(a) == 64);
    REQUIRE(vm_buffer_size(NULL) == 0);
    REQUIRE(vm_queue_create(d, &q) == VM_DEVICE_OK);

    REQUIRE(vm_queue_write(q, a, 0, src, 64) == VM_DEVICE_OK);
    REQUIRE(vm_queue_copy(q, b, 8, a, 0, 56) == VM_DEVICE_OK);
    REQUIRE(vm_queue_copy(q, a, 1, a, 0, 63) == VM_DEVICE_OK);  /* overlap */
    memset(dst, 0xff, sizeof dst);
    REQUIRE(vm_queue_read(q, b, 8, dst, 56) == VM_DEVICE_OK);
    REQUIRE(memcmp(dst, src, 56) == 0);
    REQUIRE(vm_queue_read(q, a, 1, dst, 63) == VM_DEVICE_OK);
    REQUIRE(memcmp(dst, src, 63) == 0);

    /* Wrapped memory is the caller's: writes land there directly. */
    REQUIRE(vm_buffer_wrap(d, host, sizeof host, &w) == VM_DEVICE_OK);
    REQUIRE(vm_queue_copy(q, w, 0, a, 1, 16) == VM_DEVICE_OK);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK);
    REQUIRE(memcmp(host, src, 16) == 0);
    vm_buffer_destroy(w);  /* must not free `host` (ASan checks) */
    REQUIRE(host[15] == 15);

    /* Zero bytes is a no-op, even with NULL host memory. */
    REQUIRE(vm_queue_write(q, a, 64, NULL, 0) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, a, 0, NULL, 0) == VM_DEVICE_OK);
    REQUIRE(vm_queue_copy(q, a, 64, b, 64, 0) == VM_DEVICE_OK);

    /* Ranges, including ones whose end overflows size_t. */
    REQUIRE(vm_queue_write(q, a, 1, src, 64) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_write(q, a, 65, src, 0) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_read(q, a, SIZE_MAX, dst, 2) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_read(q, a, 2, dst, SIZE_MAX) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_copy(q, a, 0, b, 32, 33) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_write(q, a, 0, NULL, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_write(NULL, a, 0, src, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_write(q, NULL, 0, src, 4) == VM_DEVICE_ERR_INVAL);

    /* Creation errors leave *out NULL. */
    w = a;
    REQUIRE(vm_buffer_create(d, 0, &w) == VM_DEVICE_ERR_INVAL && w == NULL);
    REQUIRE(vm_buffer_create(NULL, 8, &w) == VM_DEVICE_ERR_INVAL && w == NULL);
    REQUIRE(vm_buffer_create(d, 8, NULL) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_buffer_create(d, SIZE_MAX, &w) == VM_DEVICE_ERR_INVAL && w == NULL);
    REQUIRE(vm_buffer_wrap(d, host, (size_t)PTRDIFF_MAX + 1u, &w) == VM_DEVICE_ERR_INVAL && w == NULL);
    REQUIRE(vm_buffer_wrap(d, NULL, 8, &w) == VM_DEVICE_ERR_INVAL && w == NULL);
    REQUIRE(vm_buffer_wrap(d, host, 0, &w) == VM_DEVICE_ERR_INVAL && w == NULL);
    {
        vm_queue *bad = q;
        REQUIRE(vm_queue_create(NULL, &bad) == VM_DEVICE_ERR_INVAL && bad == NULL);
    }

    vm_buffer_destroy(NULL);
    vm_queue_destroy(NULL);
    REQUIRE(vm_queue_finish(NULL) == VM_DEVICE_ERR_INVAL);
    vm_buffer_destroy(a);
    vm_buffer_destroy(b);
    vm_queue_destroy(q);
}

/* Upload `n` values, return the buffer. */
static vm_buffer *upload(vm_queue *q, const vm_float_t *x, const int n)
{
    vm_buffer *buf = NULL;
    if (vm_buffer_create(vm_device_get(0), (size_t)n * sizeof(vm_float_t), &buf) != VM_DEVICE_OK) {
        return NULL;
    }
    if (vm_queue_write(q, buf, 0, x, (size_t)n * sizeof(vm_float_t)) != VM_DEVICE_OK) {
        vm_buffer_destroy(buf);
        return NULL;
    }
    return buf;
}

TEST_CASE(device_cpu_ops_match_direct_calls, "[device]")
{
    vm_queue *q = NULL;
    vm_float_t a[DEV_N], b[DEV_N], want[DEV_N], got[DEV_N];

    fill(a, DEV_N, 1);
    fill(b, DEV_N, 2);
    REQUIRE(vm_queue_create(cpu_dev(), &q) == VM_DEVICE_OK);
    
    vm_buffer *ba = upload(q, a, DEV_N);
    vm_buffer *bb = upload(q, b, DEV_N);
    vm_buffer *br = upload(q, b, DEV_N);
    REQUIRE(ba && bb && br);

    vm_array_add(want, a, b, DEV_N);
    REQUIRE(vm_queue_array_add(q, DT, br, ba, bb, DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, DEV_N));

    vm_array_mul(want, a, b, DEV_N);
    REQUIRE(vm_queue_array_mul(q, DT, br, ba, bb, DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, DEV_N));

    /* Exact alias, as vm_array_add allows: res = a + a in place. */
    vm_array_add(want, a, a, DEV_N);
    REQUIRE(vm_queue_array_add(q, DT, ba, ba, ba, DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, ba, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, DEV_N));

    memcpy(want, b, sizeof want);
    vm_axpy(want, VM_F(0.75), a, DEV_N);
    REQUIRE(vm_queue_write(q, bb, 0, b, sizeof b) == VM_DEVICE_OK);
    REQUIRE(vm_queue_write(q, ba, 0, a, sizeof a) == VM_DEVICE_OK);
    REQUIRE(vm_queue_axpy(q, DT, bb, 0.75, ba, DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bb, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, DEV_N));

    /* n == 0 is a no-op; n < 0 and short buffers are errors. */
    REQUIRE(vm_queue_array_add(q, DT, br, ba, bb, 0) == VM_DEVICE_OK);
    REQUIRE(vm_queue_array_add(q, DT, br, ba, bb, -1) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_array_add(q, DT, br, ba, bb, DEV_N + 1) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_array_add(q, DT, br, ba, bb, INT_MAX) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_axpy(q, DT, bb, 1.0, ba, -3) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_array_mul(q, DT, br, NULL, bb, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_array_mul(NULL, DT, br, ba, bb, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_array_mul(q, (vm_dtype)9, br, ba, bb, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK);  /* argument errors do not stick */

    vm_buffer_destroy(ba);
    vm_buffer_destroy(bb);
    vm_buffer_destroy(br);
    vm_queue_destroy(q);
}

TEST_CASE(device_cpu_gemm_matches_vm_gemm, "[device]")
{
    enum { M = 5, N = 7, K = 3 };
    vm_queue *q = NULL;
    vm_float_t A[M * K], B[K * N], C0[M * N], want[M * N], got[M * N];

    fill(A, M * K, 3);
    fill(B, K * N, 4);
    fill(C0, M * N, 5);
    REQUIRE(vm_queue_create(cpu_dev(), &q) == VM_DEVICE_OK);

    vm_buffer *bA = upload(q, A, M * K);
    vm_buffer *bB = upload(q, B, K * N);
    vm_buffer *bC = upload(q, C0, M * N);
    REQUIRE(bA && bB && bC);

    memcpy(want, C0, sizeof want);
    vm_gemm(want, N, A, K, B, N, M, N, K, VM_F(1.5), VM_F(0.5), false, false, VM_LAYOUT_ROW_MAJOR);
    REQUIRE(vm_queue_gemm(q, DT, M, N, K, 1.5, bA, bB, 0.5, bC) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bC, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, (size_t)M * (size_t)N));

    /* k == 0 only scales C. */
    vm_gemm(want, N, A, K, B, N, M, N, 0, VM_F(1.0), VM_F(2.0), false, false, VM_LAYOUT_ROW_MAJOR);
    REQUIRE(vm_queue_gemm(q, DT, M, N, 0, 1.0, bA, bB, 2.0, bC) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bC, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, (size_t)M * (size_t)N));

    REQUIRE(vm_queue_gemm(q, DT, 0, N, K, 1.0, bA, bB, 0.0, bC) == VM_DEVICE_OK);
    REQUIRE(vm_queue_gemm(q, DT, M, 0, K, 1.0, bA, bB, 0.0, bC) == VM_DEVICE_OK);
    REQUIRE(vm_queue_gemm(q, DT, -1, N, K, 1.0, bA, bB, 0.0, bC) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_gemm(q, DT, M, N, K + 1, 1.0, bA, bB, 0.0, bC) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_gemm(q, DT, M, N, K, 1.0, bA, bB, 0.0, bA) == VM_DEVICE_ERR_INVAL);
    /* m * n * sizeof overflows on 32-bit hosts and exceeds C on 64-bit ones. */
    REQUIRE(vm_queue_gemm(q, DT, INT_MAX, INT_MAX, 1, 1.0, bA, bB, 0.0, bC) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_gemm(q, DT, 1, 1, INT_MAX, 1.0, bA, bB, 0.0, bC) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_read(q, bC, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(float_arrays_equal(want, got, (size_t)M * (size_t)N));  /* rejected calls wrote nothing */

    vm_buffer_destroy(bA);
    vm_buffer_destroy(bB);
    vm_buffer_destroy(bC);
    vm_queue_destroy(q);
}

TEST_CASE(device_cpu_rejects_misaligned_wrap, "[device]")
{
    vm_float_t store[DEV_N + 1];
    vm_buffer *w = NULL;
    vm_queue *q = NULL;

    fill(store, DEV_N + 1, 6);
    REQUIRE(vm_queue_create(cpu_dev(), &q) == VM_DEVICE_OK);
    REQUIRE(vm_buffer_wrap(cpu_dev(), (unsigned char *)store + 1, sizeof store - 1, &w) == VM_DEVICE_OK);
    REQUIRE(vm_queue_array_add(q, DT, w, w, w, 4) == VM_DEVICE_ERR_INVAL);
    vm_buffer_destroy(w);
    vm_queue_destroy(q);
}

/* 19 covers the AVX2 tail (8-wide f32, 4-wide f64) and the scalar loop. */
#define SOA_DEV_N 19
#define SOA_DEV_PAD 24
#define SOA_SENTINEL VM_F(-777.0)

static void fill_soa(vm_float_t *x, const int seed)
{
    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        x[i] = i < SOA_DEV_N
            ? VM_F(3.0) / (vm_float_t)((i * 7 + seed) % 23 + 3) - VM_F(0.37)
            : SOA_SENTINEL;
    }
}

static void soa_sentinel(vm_float_t *x)
{
    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        x[i] = SOA_SENTINEL;
    }
}

static int soa_eq(const vm_float_t *a, const vm_float_t *b)
{
    return memcmp(a, b, sizeof(vm_float_t) * (size_t)SOA_DEV_PAD) == 0;
}

TEST_CASE(device_cpu_soa3_matches_vm_soa3, "[device]")
{
    vm_queue *q = NULL;
    vm_float_t ax[SOA_DEV_PAD], ay[SOA_DEV_PAD], az[SOA_DEV_PAD];
    vm_float_t bx[SOA_DEV_PAD], by[SOA_DEV_PAD], bz[SOA_DEV_PAD];
    vm_float_t want[SOA_DEV_PAD], got[SOA_DEV_PAD];
    vm_float_t cx[SOA_DEV_PAD], cy[SOA_DEV_PAD], cz[SOA_DEV_PAD];
    vm_float_t cwx[SOA_DEV_PAD], cwy[SOA_DEV_PAD], cwz[SOA_DEV_PAD];
    vm_float_t snap[SOA_DEV_PAD];
    const vm_csoa3 a = { .x = ax, .y = ay, .z = az };
    const vm_csoa3 b = { .x = bx, .y = by, .z = bz };

    fill_soa(ax, 1);
    fill_soa(ay, 2);
    fill_soa(az, 3);
    fill_soa(bx, 4);
    fill_soa(by, 5);
    fill_soa(bz, 6);
    REQUIRE(vm_queue_create(cpu_dev(), &q) == VM_DEVICE_OK);

    vm_buffer *bax = upload(q, ax, SOA_DEV_PAD);
    vm_buffer *bay = upload(q, ay, SOA_DEV_PAD);
    vm_buffer *baz = upload(q, az, SOA_DEV_PAD);
    vm_buffer *bbx = upload(q, bx, SOA_DEV_PAD);
    vm_buffer *bby = upload(q, by, SOA_DEV_PAD);
    vm_buffer *bbz = upload(q, bz, SOA_DEV_PAD);
    vm_buffer *br = upload(q, ax, SOA_DEV_PAD);
    vm_buffer *bcx = upload(q, ax, SOA_DEV_PAD);
    vm_buffer *bcy = upload(q, ay, SOA_DEV_PAD);
    vm_buffer *bcz = upload(q, az, SOA_DEV_PAD);
    REQUIRE(bax && bay && baz && bbx && bby && bbz && br && bcx && bcy && bcz);

    soa_sentinel(want);
    vm_soa3_dot(want, a, b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_dot(q, DT, br, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(soa_eq(want, got));

    /* a may be the same three buffers as b. */
    soa_sentinel(want);
    vm_soa3_dot(want, a, a, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_dot(q, DT, br, bax, bay, baz, bax, bay, baz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(soa_eq(want, got));

    soa_sentinel(want);
    vm_soa3_length_squared(want, a, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_length_squared(q, DT, br, bax, bay, baz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(soa_eq(want, got));

    soa_sentinel(want);
    vm_soa3_distance_squared(want, a, b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_distance_squared(q, DT, br, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(soa_eq(want, got));

    soa_sentinel(want);
    vm_soa3_distance_squared(want, a, a, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_distance_squared(q, DT, br, bax, bay, baz, bax, bay, baz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(soa_eq(want, got));

    soa_sentinel(cwx);
    soa_sentinel(cwy);
    soa_sentinel(cwz);
    vm_soa3_cross((vm_soa3){ .x = cwx, .y = cwy, .z = cwz }, a, b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_cross(q, DT, bcx, bcy, bcz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bcx, 0, cx, sizeof cx) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bcy, 0, cy, sizeof cy) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bcz, 0, cz, sizeof cz) == VM_DEVICE_OK);
    REQUIRE(soa_eq(cwx, cx));
    REQUIRE(soa_eq(cwy, cy));
    REQUIRE(soa_eq(cwz, cz));

    /* A scalar result that is an input component is rejected and writes nothing. */
    REQUIRE(vm_queue_read(q, bax, 0, snap, sizeof snap) == VM_DEVICE_OK);
    REQUIRE(vm_queue_soa3_dot(q, DT, bax, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_length_squared(q, DT, bay, bax, bay, baz, SOA_DEV_N) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_distance_squared(q, DT, bbz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_read(q, bax, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(soa_eq(snap, got));

    /* Cross may replace `a` exactly. A partial share is rejected. */
    REQUIRE(vm_queue_soa3_cross(q, DT, bcx, bay, bcz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_ERR_INVAL);
    memcpy(cwx, ax, sizeof cwx);
    memcpy(cwy, ay, sizeof cwy);
    memcpy(cwz, az, sizeof cwz);
    vm_soa3_cross(
        (vm_soa3){ .x = cwx, .y = cwy, .z = cwz },
        (vm_csoa3){ .x = cwx, .y = cwy, .z = cwz },
        b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_cross(q, DT, bax, bay, baz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bax, 0, cx, sizeof cx) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bay, 0, cy, sizeof cy) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, baz, 0, cz, sizeof cz) == VM_DEVICE_OK);
    REQUIRE(soa_eq(cwx, cx));
    REQUIRE(soa_eq(cwy, cy));
    REQUIRE(soa_eq(cwz, cz));

    /* Restore `a`, then replace b in place. */
    REQUIRE(vm_queue_write(q, bax, 0, ax, sizeof ax) == VM_DEVICE_OK);
    REQUIRE(vm_queue_write(q, bay, 0, ay, sizeof ay) == VM_DEVICE_OK);
    REQUIRE(vm_queue_write(q, baz, 0, az, sizeof az) == VM_DEVICE_OK);
    memcpy(cwx, bx, sizeof cwx);
    memcpy(cwy, by, sizeof cwy);
    memcpy(cwz, bz, sizeof cwz);
    vm_soa3_cross(
        (vm_soa3){ .x = cwx, .y = cwy, .z = cwz }, a,
        (vm_csoa3){ .x = cwx, .y = cwy, .z = cwz }, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_cross(q, DT, bbx, bby, bbz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bbx, 0, cx, sizeof cx) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bby, 0, cy, sizeof cy) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bbz, 0, cz, sizeof cz) == VM_DEVICE_OK);
    REQUIRE(soa_eq(cwx, cx));
    REQUIRE(soa_eq(cwy, cy));
    REQUIRE(soa_eq(cwz, cz));

    soa_sentinel(got);
    REQUIRE(vm_queue_write(q, br, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(vm_queue_soa3_dot(q, DT, br, bax, bay, baz, bbx, bby, bbz, 0) == VM_DEVICE_OK);
    REQUIRE(vm_queue_soa3_cross(q, DT, bcx, bcy, bcz, bax, bay, baz, bbx, bby, bbz, 0) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, want, sizeof want) == VM_DEVICE_OK);
    REQUIRE(soa_eq(got, want));

    REQUIRE(vm_queue_soa3_dot(q, DT, br, bax, bay, baz, bbx, bby, bbz, -1) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_dot(q, DT, br, bax, bay, baz, bbx, bby, bbz, SOA_DEV_PAD + 1) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_length_squared(q, DT, br, bax, bay, baz, INT_MAX) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_dot(q, DT, br, NULL, bay, baz, bbx, bby, bbz, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_cross(NULL, DT, bcx, bcy, bcz, bax, bay, baz, bbx, bby, bbz, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_distance_squared(q, (vm_dtype)9, br, bax, bay, baz, bbx, bby, bbz, 4) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_soa3_dot(q, DT, bax, bax, bay, baz, bbx, bby, bbz, 0) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK); /* argument errors do not stick */

    {
        vm_buffer *foreign = NULL;
        vm_device *fake = fake_dev();
        REQUIRE(fake != NULL);
        REQUIRE(vm_buffer_create(fake, sizeof ax, &foreign) == VM_DEVICE_OK);
        REQUIRE(vm_queue_soa3_dot(q, DT, br, foreign, bay, baz, bbx, bby, bbz, 4) == VM_DEVICE_ERR_INVAL);
        vm_buffer_destroy(foreign);
    }

    vm_buffer_destroy(bax);
    vm_buffer_destroy(bay);
    vm_buffer_destroy(baz);
    vm_buffer_destroy(bbx);
    vm_buffer_destroy(bby);
    vm_buffer_destroy(bbz);
    vm_buffer_destroy(br);
    vm_buffer_destroy(bcx);
    vm_buffer_destroy(bcy);
    vm_buffer_destroy(bcz);
    vm_queue_destroy(q);

    /* Misaligned wrap is a device error and sticks to that queue. */
    {
        vm_float_t store[SOA_DEV_PAD + 1];
        vm_float_t host[SOA_DEV_PAD];
        vm_buffer *w = NULL, *res = NULL, *y = NULL, *z = NULL;
        vm_queue *bad = NULL;

        fill_soa(store, 8);
        fill_soa(host, 9);
        REQUIRE(vm_queue_create(cpu_dev(), &bad) == VM_DEVICE_OK);
        REQUIRE(vm_buffer_create(cpu_dev(), sizeof host, &res) == VM_DEVICE_OK);
        REQUIRE(vm_buffer_create(cpu_dev(), sizeof host, &y) == VM_DEVICE_OK);
        REQUIRE(vm_buffer_create(cpu_dev(), sizeof host, &z) == VM_DEVICE_OK);
        REQUIRE(vm_queue_write(bad, y, 0, host, sizeof host) == VM_DEVICE_OK);
        REQUIRE(vm_queue_write(bad, z, 0, host, sizeof host) == VM_DEVICE_OK);
        REQUIRE(vm_buffer_wrap(cpu_dev(), (unsigned char *)store + 1,
                               sizeof(vm_float_t) * (size_t)SOA_DEV_PAD, &w) == VM_DEVICE_OK);
        REQUIRE(vm_queue_soa3_length_squared(bad, DT, res, w, y, z, 4) == VM_DEVICE_ERR_INVAL);
        REQUIRE(vm_queue_finish(bad) == VM_DEVICE_ERR_INVAL);
        vm_buffer_destroy(w);
        vm_buffer_destroy(res);
        vm_buffer_destroy(y);
        vm_buffer_destroy(z);
        vm_queue_destroy(bad);
    }
}

#if defined(VECMAT_HAVE_ABI_32) && defined(VECMAT_HAVE_ABI_64)
#ifdef VECMAT_USE_F64
typedef float soa_other_t;
#define SOA_OTHER_DT VM_DTYPE_F32
typedef struct { soa_other_t *x, *y, *z; } soa_other_mut;
typedef struct { const soa_other_t *x, *y, *z; } soa_other_in;
extern void vm_soa3_dot32(soa_other_t *res, soa_other_in a, soa_other_in b, int n);
extern void vm_soa3_cross32(soa_other_mut res, soa_other_in a, soa_other_in b, int n);
extern void vm_soa3_length_squared32(soa_other_t *res, soa_other_in a, int n);
extern void vm_soa3_distance_squared32(soa_other_t *res, soa_other_in a, soa_other_in b, int n);
#define soa_other_dot vm_soa3_dot32
#define soa_other_cross vm_soa3_cross32
#define soa_other_length vm_soa3_length_squared32
#define soa_other_distance vm_soa3_distance_squared32
#else
typedef double soa_other_t;
#define SOA_OTHER_DT VM_DTYPE_F64
typedef struct { soa_other_t *x, *y, *z; } soa_other_mut;
typedef struct { const soa_other_t *x, *y, *z; } soa_other_in;
extern void vm_soa3_dot64(soa_other_t *res, soa_other_in a, soa_other_in b, int n);
extern void vm_soa3_cross64(soa_other_mut res, soa_other_in a, soa_other_in b, int n);
extern void vm_soa3_length_squared64(soa_other_t *res, soa_other_in a, int n);
extern void vm_soa3_distance_squared64(soa_other_t *res, soa_other_in a, soa_other_in b, int n);
#define soa_other_dot vm_soa3_dot64
#define soa_other_cross vm_soa3_cross64
#define soa_other_length vm_soa3_length_squared64
#define soa_other_distance vm_soa3_distance_squared64
#endif

static void fill_other(soa_other_t *x, const int seed)
{
    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        x[i] = i < SOA_DEV_N
            ? (soa_other_t)3.0 / (soa_other_t)((i * 7 + seed) % 23 + 3) - (soa_other_t)0.37
            : (soa_other_t)-777.0;
    }
}

static vm_buffer *upload_other(vm_queue *q, const soa_other_t *x)
{
    vm_buffer *buf = NULL;
    const size_t bytes = sizeof(soa_other_t) * (size_t)SOA_DEV_PAD;

    if (vm_buffer_create(cpu_dev(), bytes, &buf) != VM_DEVICE_OK) {
        return NULL;
    }

    if (vm_queue_write(q, buf, 0, x, bytes) != VM_DEVICE_OK) {
        vm_buffer_destroy(buf);
        return NULL;
    }

    return buf;
}

/* The other compiled width, called by its suffixed entry point. */
TEST_CASE(device_cpu_soa3_other_width, "[device]")
{
    vm_queue *q = NULL;
    soa_other_t ax[SOA_DEV_PAD], ay[SOA_DEV_PAD], az[SOA_DEV_PAD];
    soa_other_t bx[SOA_DEV_PAD], by[SOA_DEV_PAD], bz[SOA_DEV_PAD];
    soa_other_t want[SOA_DEV_PAD], got[SOA_DEV_PAD];
    soa_other_t cx[SOA_DEV_PAD], cy[SOA_DEV_PAD], cz[SOA_DEV_PAD];
    const size_t bytes = sizeof(soa_other_t) * (size_t)SOA_DEV_PAD;
    const soa_other_in a = { .x = ax, .y = ay, .z = az };
    const soa_other_in b = { .x = bx, .y = by, .z = bz };

    fill_other(ax, 1);
    fill_other(ay, 2);
    fill_other(az, 3);
    fill_other(bx, 4);
    fill_other(by, 5);
    fill_other(bz, 6);
    REQUIRE(vm_queue_create(cpu_dev(), &q) == VM_DEVICE_OK);

    vm_buffer *bax = upload_other(q, ax);
    vm_buffer *bay = upload_other(q, ay);
    vm_buffer *baz = upload_other(q, az);
    vm_buffer *bbx = upload_other(q, bx);
    vm_buffer *bby = upload_other(q, by);
    vm_buffer *bbz = upload_other(q, bz);
    vm_buffer *br = upload_other(q, ax);
    vm_buffer *bcx = upload_other(q, ax);
    vm_buffer *bcy = upload_other(q, ay);
    vm_buffer *bcz = upload_other(q, az);
    REQUIRE(bax && bay && baz && bbx && bby && bbz && br && bcx && bcy && bcz);

    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        want[i] = (soa_other_t)-777.0;
    }
    soa_other_dot(want, a, b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_dot(q, SOA_OTHER_DT, br, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(want, got, bytes) == 0);

    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        want[i] = (soa_other_t)-777.0;
    }
    soa_other_length(want, a, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_length_squared(q, SOA_OTHER_DT, br, bax, bay, baz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(want, got, bytes) == 0);

    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        want[i] = (soa_other_t)-777.0;
    }
    soa_other_distance(want, a, b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_distance_squared(q, SOA_OTHER_DT, br, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, br, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(want, got, bytes) == 0);

    for (int i = 0; i < SOA_DEV_PAD; ++i) {
        cx[i] = cy[i] = cz[i] = (soa_other_t)-777.0;
    }
    soa_other_cross((soa_other_mut){ cx, cy, cz }, a, b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_cross(q, SOA_OTHER_DT, bcx, bcy, bcz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bcx, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(cx, got, bytes) == 0);
    REQUIRE(vm_queue_read(q, bcy, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(cy, got, bytes) == 0);
    REQUIRE(vm_queue_read(q, bcz, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(cz, got, bytes) == 0);

    memcpy(cx, ax, bytes);
    memcpy(cy, ay, bytes);
    memcpy(cz, az, bytes);
    soa_other_cross(
        (soa_other_mut){ .x = cx, .y = cy, .z = cz },
        (soa_other_in){ .x = cx, .y = cy, .z = cz },
        b, SOA_DEV_N);
    REQUIRE(vm_queue_soa3_cross(q, SOA_OTHER_DT, bax, bay, baz, bax, bay, baz, bbx, bby, bbz, SOA_DEV_N) == VM_DEVICE_OK);
    REQUIRE(vm_queue_read(q, bax, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(cx, got, bytes) == 0);
    REQUIRE(vm_queue_read(q, bay, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(cy, got, bytes) == 0);
    REQUIRE(vm_queue_read(q, baz, 0, got, bytes) == VM_DEVICE_OK);
    REQUIRE(memcmp(cz, got, bytes) == 0);

    REQUIRE(vm_queue_soa3_dot(q, SOA_OTHER_DT, br, bax, bay, baz, bbx, bby, bbz, -2) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK);

    vm_buffer_destroy(bax);
    vm_buffer_destroy(bay);
    vm_buffer_destroy(baz);
    vm_buffer_destroy(bbx);
    vm_buffer_destroy(bby);
    vm_buffer_destroy(bbz);
    vm_buffer_destroy(br);
    vm_buffer_destroy(bcx);
    vm_buffer_destroy(bcy);
    vm_buffer_destroy(bcz);
    vm_queue_destroy(q);
}
#endif

/* ---- Registration and the fake device ---------------------------------- */

TEST_CASE(device_register_validates_table, "[device]")
{
    vm_device_ops ops = fake_ops;
    fake_ctx other = { .name = "test-other", .submits = 0, .queues = 0, .fail_next = 0 };
    fake_ctx empty = { .name = "", .submits = 0, .queues = 0, .fail_next = 0 };
    fake_ctx cpu_name = { .name = "cpu", .submits = 0, .queues = 0, .fail_next = 0 };
    const vm_device *f = fake_dev();
    const int count = vm_device_count();

    REQUIRE(f != NULL);
    REQUIRE(f != vm_device_get(0));
    REQUIRE(vm_device_register(&fake_ops, &fake_state) == VM_DEVICE_OK);  /* idempotent */
    REQUIRE(vm_device_register(NULL, &other) == VM_DEVICE_ERR_INVAL);

    ops.struct_size = sizeof(vm_device_ops) - 1;
    REQUIRE(vm_device_register(&ops, &other) == VM_DEVICE_ERR_INVAL);
    ops = fake_ops;
    ops.version = VM_DEVICE_OPS_VERSION + 1;
    REQUIRE(vm_device_register(&ops, &other) == VM_DEVICE_ERR_UNSUPPORTED);
    ops = fake_ops;
    ops.submit = NULL;
    REQUIRE(vm_device_register(&ops, &other) == VM_DEVICE_ERR_INVAL);
    ops = fake_ops;
    ops.queue_destroy = NULL;  /* half a pair */
    REQUIRE(vm_device_register(&ops, &other) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_device_register(&fake_ops, &empty) == VM_DEVICE_ERR_INVAL);
    REQUIRE(vm_device_register(&fake_ops, &cpu_name) == VM_DEVICE_ERR_CONFLICT);
    REQUIRE(vm_device_count() == count);
    REQUIRE(vm_device_get(0) != NULL);

    /* Fill the table; indices stay valid and the next one is FULL. */
    {
        static char names[VM_DEVICE_MAX][16];
        static fake_ctx fill_ctx[VM_DEVICE_MAX];
        for (int i = 0; i < VM_DEVICE_MAX; ++i) {
            names[i][0] = 'f';
            names[i][1] = (char)('a' + i);
            names[i][2] = '\0';
            fill_ctx[i].name = names[i];
            const int rc = vm_device_register(&fake_ops, &fill_ctx[i]);
            REQUIRE(rc == VM_DEVICE_OK || rc == VM_DEVICE_ERR_FULL);
            REQUIRE(rc == VM_DEVICE_OK || vm_device_count() == VM_DEVICE_MAX);
        }
        REQUIRE(vm_device_count() == VM_DEVICE_MAX);
        REQUIRE(vm_device_get(VM_DEVICE_MAX - 1) != NULL);
        REQUIRE(fake_dev() == f);  /* still found, still idempotent */
    }
}

TEST_CASE(device_fake_unsupported_falls_back, "[device]")
{
    vm_device *f = fake_dev();
    vm_queue *q = NULL;
    vm_buffer *a = NULL, *b = NULL, *r = NULL, *c = NULL;
    float x[8], y[8], got[8];

    REQUIRE(f != NULL);
    for (int i = 0; i < 8; ++i) {
        x[i] = (float)i;
        y[i] = 0.5f * (float)i;
    }
    REQUIRE(vm_device_supports(f, VM_DEVICE_OP_ARRAY_ADD, VM_DTYPE_F32) == 1);
    REQUIRE(vm_device_supports(f, VM_DEVICE_OP_ARRAY_MUL, VM_DTYPE_F32) == 0);
    REQUIRE(vm_device_supports(f, VM_DEVICE_OP_ARRAY_ADD, VM_DTYPE_F64) == 0);

    REQUIRE(vm_queue_create(f, &q) == VM_DEVICE_OK);
    REQUIRE(fake_state.queues >= 1);
    REQUIRE(vm_buffer_create(f, sizeof x, &a) == VM_DEVICE_OK);
    REQUIRE(vm_buffer_create(f, sizeof y, &b) == VM_DEVICE_OK);
    REQUIRE(vm_buffer_create(f, sizeof got, &r) == VM_DEVICE_OK);
    REQUIRE(vm_buffer_wrap(f, got, sizeof got, &c) == VM_DEVICE_ERR_UNSUPPORTED && c == NULL);
    REQUIRE(vm_queue_write(q, a, 0, x, sizeof x) == VM_DEVICE_OK);
    REQUIRE(vm_queue_write(q, b, 0, y, sizeof y) == VM_DEVICE_OK);

    const int submits = fake_state.submits;
    REQUIRE(vm_queue_array_add(q, VM_DTYPE_F32, r, a, b, 8) == VM_DEVICE_OK);
    REQUIRE(fake_state.submits == submits + 1);
    REQUIRE(vm_queue_read(q, r, 0, got, sizeof got) == VM_DEVICE_OK);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_OK);
    for (int i = 0; i < 8; ++i) {
        REQUIRE(got[i] == x[i] + y[i]);
    }

    /* Unsupported ops never reach the backend; the caller falls back. */
    REQUIRE(vm_queue_array_mul(q, VM_DTYPE_F32, r, a, b, 8) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(vm_queue_array_add(q, VM_DTYPE_F64, r, a, b, 1) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(vm_queue_gemm(q, VM_DTYPE_F32, 1, 1, 1, 1.0, a, b, 0.0, r) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(vm_device_supports(f, VM_DEVICE_OP_SOA3_DOT, VM_DTYPE_F32) == 0);
    REQUIRE(vm_queue_soa3_dot(q, VM_DTYPE_F32, r, a, b, r, a, b, r, 4) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(vm_queue_soa3_cross(q, VM_DTYPE_F32, r, a, b, a, b, r, a, b, r, 4) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(vm_queue_soa3_length_squared(q, VM_DTYPE_F32, r, a, b, r, 4) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(vm_queue_soa3_distance_squared(q, VM_DTYPE_F32, r, a, b, r, a, b, r, 4) == VM_DEVICE_ERR_UNSUPPORTED);
    REQUIRE(fake_state.submits == submits + 1);
    REQUIRE(vm_queue_read(q, a, 0, got, sizeof got) == VM_DEVICE_OK);
    for (int i = 0; i < 8; ++i) {
        got[i] *= y[i];  /* the caller's host fallback */
    }
    for (int i = 0; i < 8; ++i) {
        REQUIRE(got[i] == x[i] * y[i]);
    }

    /* Buffers cannot cross devices. */
    {
        vm_queue *cq = NULL;
        REQUIRE(vm_queue_create(cpu_dev(), &cq) == VM_DEVICE_OK);
        REQUIRE(vm_queue_read(cq, a, 0, got, 4) == VM_DEVICE_ERR_INVAL);
        REQUIRE(vm_queue_copy(q, r, 0, a, 0, 4) == VM_DEVICE_OK);
        vm_queue_destroy(cq);
    }

    /* A device failure is returned and sticks to the queue. */
    fake_state.fail_next = 1;
    REQUIRE(vm_queue_array_add(q, VM_DTYPE_F32, r, a, b, 8) == VM_DEVICE_ERR_DEVICE);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_ERR_DEVICE);
    REQUIRE(vm_queue_finish(q) == VM_DEVICE_ERR_DEVICE);

    vm_buffer_destroy(a);
    vm_buffer_destroy(b);
    vm_buffer_destroy(r);
    vm_queue_destroy(q);
    REQUIRE(fake_state.queues == 0);
}
