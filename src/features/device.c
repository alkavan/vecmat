// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/*
 * Device registry, argument checks, and the built-in CPU device.
 *
 * Compiled once (not per float width). The CPU device calls the suffixed
 * width entry points that this library build provides.
 */

#if !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "vecmat/device.h"
#include "vecmat/types.h"

/* SoA views are three component pointers, the same layout as `vm_soa3` in
 * each width's objects. This file is compiled once, so the structs are
 * declared here and passed by value to the suffixed entry points. The f64
 * objects are the replica when both widths are built; these calls stay on
 * the float symbols and do not pull in integer bodies. */
#ifdef VECMAT_HAVE_ABI_32
/**
 * @brief Writable f32 SoA view of 3-vectors.
 */
typedef struct {
    vm_float32_t *x, *y, *z;
} vm_soa3_32;

/**
 * @brief Read-only f32 SoA view of 3-vectors.
 */
typedef struct {
    const vm_float32_t *x, *y, *z;
} vm_csoa3_32;

_Static_assert(sizeof(vm_soa3_32) == 3 * sizeof(void *), "f32 SoA view");
_Static_assert(offsetof(vm_soa3_32, y) == sizeof(void *), "f32 SoA view");
_Static_assert(offsetof(vm_soa3_32, z) == 2 * sizeof(void *), "f32 SoA view");
_Static_assert(sizeof(vm_csoa3_32) == sizeof(vm_soa3_32), "f32 SoA view");

VEC_API void vm_array_add32(vm_float32_t *res, const vm_float32_t *a, const vm_float32_t *b, int n);
VEC_API void vm_array_mul32(vm_float32_t *res, const vm_float32_t *a, const vm_float32_t *b, int n);
VEC_API void vm_axpy32(vm_float32_t *y, vm_float32_t alpha, const vm_float32_t *x, int n);
VEC_API void vm_gemm32(vm_float32_t *C, int ldc, const vm_float32_t *A, int lda,
    const vm_float32_t *B, int ldb, int M, int N, int K,
    vm_float32_t alpha, vm_float32_t beta, bool transA, bool transB, vm_layout_t layout);
VEC_API void vm_soa3_dot32(vm_float32_t *res, vm_csoa3_32 a, vm_csoa3_32 b, int n);
VEC_API void vm_soa3_cross32(vm_soa3_32 res, vm_csoa3_32 a, vm_csoa3_32 b, int n);
VEC_API void vm_soa3_length_squared32(vm_float32_t *res, vm_csoa3_32 a, int n);
VEC_API void vm_soa3_distance_squared32(vm_float32_t *res, vm_csoa3_32 a, vm_csoa3_32 b, int n);
#endif
#ifdef VECMAT_HAVE_ABI_64
/**
 * @brief Writable f64 SoA view of 3-vectors.
 */
typedef struct {
    vm_float64_t *x, *y, *z;
} vm_soa3_64;

/**
 * @brief Read-only f64 SoA view of 3-vectors.
 */
typedef struct {
    const vm_float64_t *x, *y, *z;
} vm_csoa3_64;

_Static_assert(sizeof(vm_soa3_64) == 3 * sizeof(void *), "f64 SoA view");
_Static_assert(offsetof(vm_soa3_64, y) == sizeof(void *), "f64 SoA view");
_Static_assert(offsetof(vm_soa3_64, z) == 2 * sizeof(void *), "f64 SoA view");
_Static_assert(sizeof(vm_csoa3_64) == sizeof(vm_soa3_64), "f64 SoA view");

VEC_API void vm_array_add64(vm_float64_t *res, const vm_float64_t *a, const vm_float64_t *b, int n);
VEC_API void vm_array_mul64(vm_float64_t *res, const vm_float64_t *a, const vm_float64_t *b, int n);
VEC_API void vm_axpy64(vm_float64_t *y, vm_float64_t alpha, const vm_float64_t *x, int n);
VEC_API void vm_gemm64(vm_float64_t *C, int ldc, const vm_float64_t *A, int lda,
    const vm_float64_t *B, int ldb, int M, int N, int K,
    vm_float64_t alpha, vm_float64_t beta, bool transA, bool transB, vm_layout_t layout);
VEC_API void vm_soa3_dot64(vm_float64_t *res, vm_csoa3_64 a, vm_csoa3_64 b, int n);
VEC_API void vm_soa3_cross64(vm_soa3_64 res, vm_csoa3_64 a, vm_csoa3_64 b, int n);
VEC_API void vm_soa3_length_squared64(vm_float64_t *res, vm_csoa3_64 a, int n);
VEC_API void vm_soa3_distance_squared64(vm_float64_t *res, vm_csoa3_64 a, vm_csoa3_64 b, int n);
#endif

/**
 * @brief Registered device; never freed.
 */
struct vm_device {
    const vm_device_ops *ops;
    void *ctx;
};

/**
 * @brief Device memory or wrapped host memory.
 */
struct vm_buffer {
    vm_device *dev;
    void *native;
    size_t bytes;
    int wrapped;
};

/**
 * @brief In-order command queue.
 */
struct vm_queue {
    vm_device *dev;
    void *native;
    int status;  /* first error from the device, sticky */
};

/* ---- CPU device -------------------------------------------------------- */

static void cpu_info(void *ctx, vm_device_info *out)
{
    (void)ctx;
    out->kind = VM_DEVICE_CPU;
    out->name = "cpu";
    out->dtypes = 0;
#ifdef VECMAT_HAVE_ABI_32
    out->dtypes |= VM_DTYPE_BIT(VM_DTYPE_F32);
#endif
#ifdef VECMAT_HAVE_ABI_64
    out->dtypes |= VM_DTYPE_BIT(VM_DTYPE_F64);
#endif
    out->caps = VM_DEVICE_CAP_HOST_MEMORY;
    out->mem_bytes = 0;
}

static int cpu_supports(void *ctx, vm_device_op op, vm_dtype dt)
{
    vm_device_info info;
    (void)op;  /* every op exists for every built width */
    cpu_info(ctx, &info);
    return (info.dtypes & VM_DTYPE_BIT(dt)) != 0;
}

static int cpu_buffer_create(void *ctx, size_t bytes, void **native)
{
    (void)ctx;
    *native = malloc(bytes);  /* aligned for any object type */
    return *native ? VM_DEVICE_OK : VM_DEVICE_ERR_NOMEM;
}

static int cpu_buffer_wrap(void *ctx, void *host, const size_t bytes, void **native)
{
    (void)ctx;
    (void)bytes;
    *native = host;
    return VM_DEVICE_OK;
}

static void cpu_buffer_destroy(void *ctx, void *native, const int wrapped)
{
    (void)ctx;
    if (!wrapped) {
        free(native);
    }
}

static int cpu_write(void *ctx, void *q, void *dst, const size_t offset, const void *src, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memcpy((unsigned char *)dst + offset, src, bytes);
    return VM_DEVICE_OK;
}

static int cpu_read(void *ctx, void *q, const void *src, const size_t offset, void *dst, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memcpy(dst, (const unsigned char *)src + offset, bytes);
    return VM_DEVICE_OK;
}

static int cpu_copy(void *ctx, void *q, void *dst, const size_t dst_offset,
                    const void *src, const size_t src_offset, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memmove((unsigned char *)dst + dst_offset, (const unsigned char *)src + src_offset, bytes);
    return VM_DEVICE_OK;
}

static bool cpu_aligned(const void *p, const size_t align)
{
    return p == NULL || ((uintptr_t)p % align) == 0;
}

/* Every native the command might touch. NULL is aligned, so unused fields pass. */
static bool cpu_cmd_aligned(const vm_device_cmd *c, const size_t align)
{
    const void *ps[] = {
        c->dst, c->dy, c->dz, c->a, c->b,
        c->ax, c->ay, c->az, c->bx, c->by, c->bz
    };

    for (size_t i = 0; i < sizeof ps / sizeof ps[0]; ++i) {
        if (!cpu_aligned(ps[i], align)) {
            return false;
        }
    }
    return true;
}

static int cpu_submit(void *ctx, void *q, const vm_device_cmd *c)
{
    const size_t es = c->dtype == VM_DTYPE_F64 ? sizeof(vm_float64_t) : sizeof(vm_float32_t);

    (void)ctx;
    (void)q;
    /* Wrapped host memory may be misaligned; the kernels need natural alignment. */
    if (!cpu_cmd_aligned(c, es)) {
        return VM_DEVICE_ERR_INVAL;
    }

    switch (c->dtype) {
#ifdef VECMAT_HAVE_ABI_32
    case VM_DTYPE_F32: {
        vm_float32_t *d = c->dst;
        const vm_float32_t *a = c->a, *b = c->b;
        const vm_csoa3_32 av = { .x = c->ax, .y = c->ay, .z = c->az };
        const vm_csoa3_32 bv = { .x = c->bx, .y = c->by, .z = c->bz };
        switch (c->op) {
        case VM_DEVICE_OP_ARRAY_ADD: vm_array_add32(d, a, b, c->n); return VM_DEVICE_OK;
        case VM_DEVICE_OP_ARRAY_MUL: vm_array_mul32(d, a, b, c->n); return VM_DEVICE_OK;
        case VM_DEVICE_OP_AXPY: vm_axpy32(d, (vm_float32_t)c->alpha, a, c->n); return VM_DEVICE_OK;
        case VM_DEVICE_OP_GEMM:
            vm_gemm32(d, c->n, a, c->k, b, c->n, c->m, c->n, c->k,
                      (vm_float32_t)c->alpha, (vm_float32_t)c->beta,
                      false, false, VM_LAYOUT_ROW_MAJOR);
            return VM_DEVICE_OK;
        case VM_DEVICE_OP_SOA3_DOT:
            vm_soa3_dot32(d, av, bv, c->n);
            return VM_DEVICE_OK;
        case VM_DEVICE_OP_SOA3_CROSS: {
            const vm_soa3_32 res = { d, c->dy, c->dz };
            vm_soa3_cross32(res, av, bv, c->n);
            return VM_DEVICE_OK;
        }
        case VM_DEVICE_OP_SOA3_LENGTH_SQUARED:
            vm_soa3_length_squared32(d, av, c->n);
            return VM_DEVICE_OK;
        case VM_DEVICE_OP_SOA3_DISTANCE_SQUARED:
            vm_soa3_distance_squared32(d, av, bv, c->n);
            return VM_DEVICE_OK;
        }
        break;
    }
#endif
#ifdef VECMAT_HAVE_ABI_64
    case VM_DTYPE_F64: {
        vm_float64_t *d = c->dst;
        const vm_float64_t *a = c->a, *b = c->b;
        const vm_csoa3_64 av = { .x = c->ax, .y = c->ay, .z = c->az };
        const vm_csoa3_64 bv = { .x = c->bx, .y = c->by, .z = c->bz };
        switch (c->op) {
        case VM_DEVICE_OP_ARRAY_ADD: vm_array_add64(d, a, b, c->n); return VM_DEVICE_OK;
        case VM_DEVICE_OP_ARRAY_MUL: vm_array_mul64(d, a, b, c->n); return VM_DEVICE_OK;
        case VM_DEVICE_OP_AXPY: vm_axpy64(d, c->alpha, a, c->n); return VM_DEVICE_OK;
        case VM_DEVICE_OP_GEMM:
            vm_gemm64(d, c->n, a, c->k, b, c->n, c->m, c->n, c->k,
                      c->alpha, c->beta, false, false, VM_LAYOUT_ROW_MAJOR);
            return VM_DEVICE_OK;
        case VM_DEVICE_OP_SOA3_DOT:
            vm_soa3_dot64(d, av, bv, c->n);
            return VM_DEVICE_OK;
        case VM_DEVICE_OP_SOA3_CROSS: {
            const vm_soa3_64 res = { .x = d, .y = c->dy, .z = c->dz };
            vm_soa3_cross64(res, av, bv, c->n);
            return VM_DEVICE_OK;
        }
        case VM_DEVICE_OP_SOA3_LENGTH_SQUARED:
            vm_soa3_length_squared64(d, av, c->n);
            return VM_DEVICE_OK;
        case VM_DEVICE_OP_SOA3_DISTANCE_SQUARED:
            vm_soa3_distance_squared64(d, av, bv, c->n);
            return VM_DEVICE_OK;
        }
        break;
    }
#endif
    default:
        break;
    }
    return VM_DEVICE_ERR_UNSUPPORTED;
}

static int cpu_finish(void *ctx, void *q)
{
    (void)ctx;
    (void)q;
    return VM_DEVICE_OK;  /* every op ran inside its queue call */
}

static const vm_device_ops cpu_ops = {
    .struct_size = sizeof(vm_device_ops),
    .version = VM_DEVICE_OPS_VERSION,
    .info = cpu_info,
    .supports = cpu_supports,
    .buffer_create = cpu_buffer_create,
    .buffer_wrap = cpu_buffer_wrap,
    .buffer_destroy = cpu_buffer_destroy,
    .queue_create = NULL,
    .queue_destroy = NULL,
    .write = cpu_write,
    .read = cpu_read,
    .copy = cpu_copy,
    .submit = cpu_submit,
    .finish = cpu_finish
};

/* ---- Registry ---------------------------------------------------------- */

/* Slots are written under the lock, then published by the release store of
 * the count, so readers need only an acquire load and no lock. Without
 * C11 atomics the count is a plain int, as in cpu.c. */
static vm_device devices[VM_DEVICE_MAX] = { { .ops = &cpu_ops, .ctx = NULL} };
#if !defined(__STDC_NO_ATOMICS__)
static atomic_int device_count = 1;
static atomic_flag device_lock = ATOMIC_FLAG_INIT;
#else
static int device_count = 1;
#endif

int vm_device_count(void)
{
#if !defined(__STDC_NO_ATOMICS__)
    return atomic_load_explicit(&device_count, memory_order_acquire);
#else
    return device_count;
#endif
}

vm_device *vm_device_get(const int index)
{
    if (index < 0 || index >= vm_device_count()) {
        return NULL;
    }
    return &devices[index];
}

static bool ops_complete(const vm_device_ops *o)
{
    return o->info && o->supports && o->buffer_create && o->buffer_destroy &&
           o->write && o->read && o->copy && o->submit && o->finish &&
           (o->queue_create == NULL) == (o->queue_destroy == NULL);
}

int vm_device_register(const vm_device_ops *ops, void *ctx)
{
    vm_device_info info;
    int n, status = VM_DEVICE_OK;

    if (!ops || ops->struct_size < sizeof(vm_device_ops)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (ops->version != VM_DEVICE_OPS_VERSION) {
        return VM_DEVICE_ERR_UNSUPPORTED;
    }

    if (!ops_complete(ops)) {
        return VM_DEVICE_ERR_INVAL;
    }

    memset(&info, 0, sizeof info);
    ops->info(ctx, &info);

    if (!info.name || info.name[0] == '\0') {
        return VM_DEVICE_ERR_INVAL;
    }

#if !defined(__STDC_NO_ATOMICS__)
    while (atomic_flag_test_and_set_explicit(&device_lock, memory_order_acquire)) {
        /* spin; registration is rare and short */
    }
    n = atomic_load_explicit(&device_count, memory_order_relaxed);
#else
    n = device_count;
#endif
    for (int i = 0; i < n; ++i) {
        vm_device_info other;
        if (devices[i].ops == ops && devices[i].ctx == ctx) {
            goto out;
        }
        devices[i].ops->info(devices[i].ctx, &other);
        if (strcmp(other.name, info.name) == 0) {
            status = VM_DEVICE_ERR_CONFLICT;
            goto out;
        }
    }

    if (n >= VM_DEVICE_MAX) {
        status = VM_DEVICE_ERR_FULL;
        goto out;
    }

    devices[n].ops = ops;
    devices[n].ctx = ctx;
#if !defined(__STDC_NO_ATOMICS__)
    atomic_store_explicit(&device_count, n + 1, memory_order_release);
#else
    device_count = n + 1;
#endif
out:
#if !defined(__STDC_NO_ATOMICS__)
    atomic_flag_clear_explicit(&device_lock, memory_order_release);
#endif
    return status;
}

int vm_device_info_get(const vm_device *dev, vm_device_info *out)
{
    if (!dev || !out) {
        return VM_DEVICE_ERR_INVAL;
    }
    dev->ops->info(dev->ctx, out);
    return VM_DEVICE_OK;
}

static bool dtype_valid(const vm_dtype dt)
{
    return dt == VM_DTYPE_F32 || dt == VM_DTYPE_F64;
}

int vm_device_supports(const vm_device *dev, const vm_device_op op, const vm_dtype dt)
{
    vm_device_info info;

    if (!dev || (unsigned)op >= VM_DEVICE_OP_COUNT || !dtype_valid(dt)) {
        return 0;
    }

    dev->ops->info(dev->ctx, &info);
    if ((info.dtypes & VM_DTYPE_BIT(dt)) == 0) {
        return 0;
    }

    return dev->ops->supports(dev->ctx, op, dt) != 0;
}

/* ---- Buffers and queues ------------------------------------------------ */

static int buffer_new(vm_device *dev, void *host, const size_t bytes, vm_buffer **out)
{
    if (!out) {
        return VM_DEVICE_ERR_INVAL;
    }

    *out = NULL;
    if (!dev || bytes == 0 || bytes > PTRDIFF_MAX) {
        return VM_DEVICE_ERR_INVAL;
    }

    vm_buffer *buf = malloc(sizeof *buf);
    if (!buf) {
        return VM_DEVICE_ERR_NOMEM;
    }
    buf->dev = dev;
    buf->bytes = bytes;
    buf->native = NULL;
    buf->wrapped = host != NULL;

    const int status = host
        ? dev->ops->buffer_wrap(dev->ctx, host, bytes, &buf->native)
        : dev->ops->buffer_create(dev->ctx, bytes, &buf->native);

    if (status != VM_DEVICE_OK) {
        free(buf);
        return status < 0 ? status : VM_DEVICE_ERR_DEVICE;
    }

    *out = buf;
    return VM_DEVICE_OK;
}

int vm_buffer_create(vm_device *dev, const size_t bytes, vm_buffer **out)
{
    return buffer_new(dev, NULL, bytes, out);
}

int vm_buffer_wrap(vm_device *dev, void *host, const size_t bytes, vm_buffer **out)
{
    if (out) {
        *out = NULL;
    }

    if (!host) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (dev && !dev->ops->buffer_wrap) {
        return VM_DEVICE_ERR_UNSUPPORTED;
    }

    return buffer_new(dev, host, bytes, out);
}

void vm_buffer_destroy(vm_buffer *buf)
{
    if (!buf) {
        return;
    }
    buf->dev->ops->buffer_destroy(buf->dev->ctx, buf->native, buf->wrapped);
    free(buf);
}

size_t vm_buffer_size(const vm_buffer *buf)
{
    return buf ? buf->bytes : 0;
}

int vm_queue_create(vm_device *dev, vm_queue **out)
{
    int status = VM_DEVICE_OK;

    if (!out) {
        return VM_DEVICE_ERR_INVAL;
    }
    *out = NULL;

    if (!dev) {
        return VM_DEVICE_ERR_INVAL;
    }

    vm_queue *q = malloc(sizeof *q);
    if (!q) {
        return VM_DEVICE_ERR_NOMEM;
    }

    q->dev = dev;
    q->native = NULL;
    q->status = VM_DEVICE_OK;
    if (dev->ops->queue_create) {
        status = dev->ops->queue_create(dev->ctx, &q->native);
    }

    if (status != VM_DEVICE_OK) {
        free(q);
        return status < 0 ? status : VM_DEVICE_ERR_DEVICE;
    }

    *out = q;
    return VM_DEVICE_OK;
}

/* Record a device result; the first error sticks to the queue. */
static int queue_note(vm_queue *q, int status)
{
    if (status > 0) {
        status = VM_DEVICE_ERR_DEVICE;
    }
    if (status != VM_DEVICE_OK && q->status == VM_DEVICE_OK) {
        q->status = status;
    }
    return status;
}

int vm_queue_finish(vm_queue *q)
{
    if (!q) {
        return VM_DEVICE_ERR_INVAL;
    }
    queue_note(q, q->dev->ops->finish(q->dev->ctx, q->native));
    return q->status;
}

void vm_queue_destroy(vm_queue *q)
{
    if (!q) {
        return;
    }

    (void)vm_queue_finish(q);

    if (q->dev->ops->queue_destroy) {
        q->dev->ops->queue_destroy(q->dev->ctx, q->native);
    }

    free(q);
}

/* `offset + bytes <= buf->bytes` without overflow. */
static bool range_ok(const vm_buffer *buf, const size_t offset, const size_t bytes)
{
    return offset <= buf->bytes && bytes <= buf->bytes - offset;
}

/* Queue usable and the buffer belongs to its device. */
static bool same_dev(const vm_queue *q, const vm_buffer *buf)
{
    return buf && buf->dev == q->dev;
}

int vm_queue_write(vm_queue *q, vm_buffer *dst, const size_t offset,
                   const void *src, const size_t bytes)
{
    if (!q || !same_dev(q, dst) || !range_ok(dst, offset, bytes)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (bytes == 0) {
        return VM_DEVICE_OK;
    }

    if (!src) {
        return VM_DEVICE_ERR_INVAL;
    }

    return queue_note(q, q->dev->ops->write(q->dev->ctx, q->native, dst->native, offset, src, bytes));
}

int vm_queue_read(vm_queue *q, const vm_buffer *src, const size_t offset,
                  void *dst, const size_t bytes)
{
    if (!q || !same_dev(q, src) || !range_ok(src, offset, bytes)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (bytes == 0) {
        return VM_DEVICE_OK;
    }

    if (!dst) {
        return VM_DEVICE_ERR_INVAL;
    }

    return queue_note(q, q->dev->ops->read(q->dev->ctx, q->native, src->native, offset, dst, bytes));
}

int vm_queue_copy(vm_queue *q, vm_buffer *dst, const size_t dst_offset,
                  const vm_buffer *src, const size_t src_offset, const size_t bytes)
{
    if (!q || !same_dev(q, dst) || !same_dev(q, src) ||
        !range_ok(dst, dst_offset, bytes) || !range_ok(src, src_offset, bytes)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (bytes == 0) {
        return VM_DEVICE_OK;
    }

    return queue_note(q, q->dev->ops->copy(q->dev->ctx, q->native, dst->native, dst_offset,
                                           src->native, src_offset, bytes));
}

static size_t dtype_size(const vm_dtype dt)
{
    return dt == VM_DTYPE_F64 ? 8u : 4u;
}

/* Buffer holds `rows * cols` elements of `dt`, checked for overflow. */
static bool fits(const vm_buffer *buf, const size_t rows, const size_t cols, const vm_dtype dt)
{
    const size_t es = dtype_size(dt);
    if (cols != 0 && rows > SIZE_MAX / cols) {
        return false;
    }

    if (rows * cols > SIZE_MAX / es) {
        return false;
    }

    return rows * cols * es <= buf->bytes;
}

/* Checks shared by every op, before the op-specific ones. */
static int op_begin(const vm_queue *q, const vm_device_op op, const vm_dtype dt)
{
    if (!q || !dtype_valid(dt)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (!vm_device_supports(q->dev, op, dt)) {
        return VM_DEVICE_ERR_UNSUPPORTED;
    }

    return VM_DEVICE_OK;
}

static int submit(vm_queue *q, const vm_device_cmd *cmd)
{
    return queue_note(q, q->dev->ops->submit(q->dev->ctx, q->native, cmd));
}

static int queue_binary(vm_queue *q, const vm_device_op op, const vm_dtype dt, vm_buffer *res,
                        const vm_buffer *a, const vm_buffer *b, const int n)
{
    vm_device_cmd cmd;

    const int status = op_begin(q, op, dt);
    if (status != VM_DEVICE_OK) {
        return status;
    }

    if (n < 0 || !same_dev(q, res) || !same_dev(q, a) || !same_dev(q, b)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (n == 0) {
        return VM_DEVICE_OK;
    }

    if (!fits(res, 1, (size_t)n, dt) || !fits(a, 1, (size_t)n, dt) || !fits(b, 1, (size_t)n, dt)) {
        return VM_DEVICE_ERR_INVAL;
    }

    memset(&cmd, 0, sizeof cmd);
    cmd.op = op;
    cmd.dtype = dt;
    cmd.n = n;
    cmd.dst = res->native;
    cmd.a = a->native;
    cmd.b = b->native;

    return submit(q, &cmd);
}

int vm_queue_array_add(vm_queue *q, const vm_dtype dt, vm_buffer *res,
                       const vm_buffer *a, const vm_buffer *b, const int n)
{
    return queue_binary(q, VM_DEVICE_OP_ARRAY_ADD, dt, res, a, b, n);
}

int vm_queue_array_mul(vm_queue *q, const vm_dtype dt, vm_buffer *res,
                       const vm_buffer *a, const vm_buffer *b, const int n)
{
    return queue_binary(q, VM_DEVICE_OP_ARRAY_MUL, dt, res, a, b, n);
}

int vm_queue_axpy(vm_queue *q, const vm_dtype dt, vm_buffer *y, const double alpha,
                  const vm_buffer *x, const int n)
{
    vm_device_cmd cmd;
    const int status = op_begin(q, VM_DEVICE_OP_AXPY, dt);

    if (status != VM_DEVICE_OK) {
        return status;
    }

    if (n < 0 || !same_dev(q, y) || !same_dev(q, x)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (n == 0) {
        return VM_DEVICE_OK;
    }

    if (!fits(y, 1, (size_t)n, dt) || !fits(x, 1, (size_t)n, dt)) {
        return VM_DEVICE_ERR_INVAL;
    }

    memset(&cmd, 0, sizeof cmd);
    cmd.op = VM_DEVICE_OP_AXPY;
    cmd.dtype = dt;
    cmd.n = n;
    cmd.alpha = alpha;
    cmd.dst = y->native;
    cmd.a = x->native;

    return submit(q, &cmd);
}

int vm_queue_gemm(vm_queue *q, const vm_dtype dt, const int m, const int n, const int k,
                  const double alpha, const vm_buffer *A, const vm_buffer *B,
                  const double beta, vm_buffer *C)
{
    vm_device_cmd cmd;
    const int status = op_begin(q, VM_DEVICE_OP_GEMM, dt);

    if (status != VM_DEVICE_OK) {
        return status;
    }

    if (m < 0 || n < 0 || k < 0 || !same_dev(q, A) || !same_dev(q, B) || !same_dev(q, C)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (C == A || C == B) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (m == 0 || n == 0) {
        return VM_DEVICE_OK;
    }

    if (!fits(C, (size_t)m, (size_t)n, dt) ||
        (k > 0 && (!fits(A, (size_t)m, (size_t)k, dt) || !fits(B, (size_t)k, (size_t)n, dt)))) {
        return VM_DEVICE_ERR_INVAL;
    }

    memset(&cmd, 0, sizeof cmd);
    cmd.op = VM_DEVICE_OP_GEMM;
    cmd.dtype = dt;
    cmd.m = m;
    cmd.n = n;
    cmd.k = k;
    cmd.alpha = alpha;
    cmd.beta = beta;
    cmd.dst = C->native;
    cmd.a = k > 0 ? A->native : NULL;
    cmd.b = k > 0 ? B->native : NULL;

    return submit(q, &cmd);
}

/* Every buffer belongs to the queue's device. */
static bool all_same_dev(const vm_queue *q, const vm_buffer *const *bufs, const int n)
{
    for (int i = 0; i < n; ++i) {
        if (!same_dev(q, bufs[i])) {
            return false;
        }
    }
    return true;
}

/* Every buffer holds `count` elements of `dt`. */
static bool all_fit(const vm_buffer *const *bufs, const int n, const size_t count, const vm_dtype dt)
{
    for (int i = 0; i < n; ++i) {
        if (!fits(bufs[i], 1, count, dt)) {
            return false;
        }
    }
    return true;
}

/* A scalar SoA result must not be an input component buffer. */
static bool scalar_res_ok(const vm_buffer *res, const vm_buffer *const *in, const int n)
{
    for (int i = 0; i < n; ++i) {
        if (res == in[i]) {
            return false;
        }
    }
    return true;
}

static bool view_same(const vm_buffer *x, const vm_buffer *y, const vm_buffer *z,
                      const vm_buffer *ox, const vm_buffer *oy, const vm_buffer *oz)
{
    return x == ox && y == oy && z == oz;
}

/* Cross may replace `a` or `b` exactly. Any other shared result buffer is an error. */
static bool cross_alias_ok(const vm_buffer *rx, const vm_buffer *ry, const vm_buffer *rz,
                           const vm_buffer *ax, const vm_buffer *ay, const vm_buffer *az,
                           const vm_buffer *bx, const vm_buffer *by, const vm_buffer *bz)
{
    const vm_buffer *res[3] = { rx, ry, rz };
    const vm_buffer *in[6] = { ax, ay, az, bx, by, bz };

    if (view_same(rx, ry, rz, ax, ay, az) || view_same(rx, ry, rz, bx, by, bz)) {
        return true;
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 6; ++j) {
            if (res[i] == in[j]) {
                return false;
            }
        }
    }

    return true;
}

static void cmd_soa(vm_device_cmd *cmd, const vm_device_op op, const vm_dtype dt, const int n,
                    void *dst, void *dy, void *dz,
                    const void *ax, const void *ay, const void *az,
                    const void *bx, const void *by, const void *bz)
{
    memset(cmd, 0, sizeof *cmd);
    cmd->op = op;
    cmd->dtype = dt;
    cmd->n = n;
    cmd->dst = dst;
    cmd->dy = dy;
    cmd->dz = dz;
    cmd->ax = ax;
    cmd->ay = ay;
    cmd->az = az;
    cmd->bx = bx;
    cmd->by = by;
    cmd->bz = bz;
}

/* Dot and distance share the checks. `with_b` is false for length. */
static int queue_soa_scalar(vm_queue *q, const vm_device_op op, const vm_dtype dt, vm_buffer *res,
                            const vm_buffer *ax, const vm_buffer *ay, const vm_buffer *az,
                            const vm_buffer *bx, const vm_buffer *by, const vm_buffer *bz,
                            const int n, const bool with_b)
{
    vm_device_cmd cmd;
    const vm_buffer *bufs[7];
    const vm_buffer *in[6];
    int n_buf = 4;
    int nin = 3;
    const int status = op_begin(q, op, dt);

    if (status != VM_DEVICE_OK) {
        return status;
    }

    bufs[0] = res;
    bufs[1] = ax;
    bufs[2] = ay;
    bufs[3] = az;
    in[0] = ax;
    in[1] = ay;
    in[2] = az;

    if (with_b) {
        bufs[4] = bx;
        bufs[5] = by;
        bufs[6] = bz;
        in[3] = bx;
        in[4] = by;
        in[5] = bz;
        n_buf = 7;
        nin = 6;
    }

    if (n < 0 || !all_same_dev(q, bufs, n_buf) || !scalar_res_ok(res, in, nin)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (n == 0) {
        return VM_DEVICE_OK;
    }

    if (!all_fit(bufs, n_buf, (size_t)n, dt)) {
        return VM_DEVICE_ERR_INVAL;
    }

    cmd_soa(&cmd, op, dt, n, res->native, NULL, NULL,
            ax->native, ay->native, az->native,
            with_b ? bx->native : NULL, with_b ? by->native : NULL, with_b ? bz->native : NULL);
    return submit(q, &cmd);
}

int vm_queue_soa3_dot(vm_queue *q, const vm_dtype dt, vm_buffer *res,
                      const vm_buffer *ax, const vm_buffer *ay, const vm_buffer *az,
                      const vm_buffer *bx, const vm_buffer *by, const vm_buffer *bz, const int n)
{
    return queue_soa_scalar(q, VM_DEVICE_OP_SOA3_DOT, dt, res, ax, ay, az, bx, by, bz, n, true);
}

int vm_queue_soa3_length_squared(vm_queue *q, const vm_dtype dt, vm_buffer *res,
                                 const vm_buffer *ax, const vm_buffer *ay, const vm_buffer *az,
                                 const int n)
{
    return queue_soa_scalar(q, VM_DEVICE_OP_SOA3_LENGTH_SQUARED, dt, res,
                            ax, ay, az, NULL, NULL, NULL, n, false);
}

int vm_queue_soa3_distance_squared(vm_queue *q, const vm_dtype dt, vm_buffer *res,
                                   const vm_buffer *ax, const vm_buffer *ay, const vm_buffer *az,
                                   const vm_buffer *bx, const vm_buffer *by, const vm_buffer *bz,
                                   const int n)
{
    return queue_soa_scalar(q, VM_DEVICE_OP_SOA3_DISTANCE_SQUARED, dt, res,
                            ax, ay, az, bx, by, bz, n, true);
}

int vm_queue_soa3_cross(vm_queue *q, const vm_dtype dt,
                        vm_buffer *rx, vm_buffer *ry, vm_buffer *rz,
                        const vm_buffer *ax, const vm_buffer *ay, const vm_buffer *az,
                        const vm_buffer *bx, const vm_buffer *by, const vm_buffer *bz, const int n)
{
    vm_device_cmd cmd;
    const vm_buffer *bufs[9] = { rx, ry, rz, ax, ay, az, bx, by, bz };
    const int status = op_begin(q, VM_DEVICE_OP_SOA3_CROSS, dt);

    if (status != VM_DEVICE_OK) {
        return status;
    }

    if (n < 0 || !all_same_dev(q, bufs, 9) ||
        !cross_alias_ok(rx, ry, rz, ax, ay, az, bx, by, bz)) {
        return VM_DEVICE_ERR_INVAL;
    }

    if (n == 0) {
        return VM_DEVICE_OK;
    }

    if (!all_fit(bufs, 9, (size_t)n, dt)) {
        return VM_DEVICE_ERR_INVAL;
    }

    cmd_soa(&cmd, VM_DEVICE_OP_SOA3_CROSS, dt, n,
            rx->native, ry->native, rz->native,
            ax->native, ay->native, az->native,
            bx->native, by->native, bz->native);

    return submit(q, &cmd);
}
