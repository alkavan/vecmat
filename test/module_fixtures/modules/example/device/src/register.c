// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdlib.h>
#include <string.h>

#include <vecmat_example_device.h>

typedef struct example_device_ctx {
    const char *name;
} example_device_ctx;

static example_device_ctx example_device_state = {
    .name = "example-device"
};

static void example_device_info(void *ctx, vm_device_info *out)
{
    out->kind = VM_DEVICE_ACCEL;
    out->name = ((example_device_ctx *)ctx)->name;
    out->dtypes = VM_DTYPE_BIT(VM_DTYPE_F32) | VM_DTYPE_BIT(VM_DTYPE_F64);
    out->caps = VM_DEVICE_CAP_HOST_MEMORY;
    out->mem_bytes = 1u << 20;
}

static int example_device_supports(void *ctx, const vm_device_op op, const vm_dtype dt)
{
    (void)ctx;
    return op == VM_DEVICE_OP_ARRAY_ADD && (dt == VM_DTYPE_F32 || dt == VM_DTYPE_F64);
}

static int example_device_buffer_create(void *ctx, const size_t bytes, void **native)
{
    (void)ctx;
    *native = calloc(1, bytes);
    return *native ? VM_DEVICE_OK : VM_DEVICE_ERR_NOMEM;
}

static void example_device_buffer_destroy(void *ctx, void *native, const int wrapped)
{
    (void)ctx;
    if (!wrapped) {
        free(native);
    }
}

static int example_device_write(void *ctx, void *q, void *dst, const size_t offset,
                                const void *src, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memcpy((unsigned char *)dst + offset, src, bytes);
    return VM_DEVICE_OK;
}

static int example_device_read(void *ctx, void *q, const void *src, const size_t offset,
                               void *dst, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memcpy(dst, (const unsigned char *)src + offset, bytes);
    return VM_DEVICE_OK;
}

static int example_device_copy(void *ctx, void *q, void *dst, const size_t dst_offset,
                               const void *src, const size_t src_offset, const size_t bytes)
{
    (void)ctx;
    (void)q;
    memmove((unsigned char *)dst + dst_offset,
            (const unsigned char *)src + src_offset, bytes);
    return VM_DEVICE_OK;
}

static int example_device_submit(void *ctx, void *q, const vm_device_cmd *cmd)
{
    (void)ctx;
    (void)q;
    if (cmd->dtype == VM_DTYPE_F32) {
        float *d = cmd->dst;
        const float *a = cmd->a;
        const float *b = cmd->b;
        for (int i = 0; i < cmd->n; ++i) {
            d[i] = a[i] + b[i];
        }
        return VM_DEVICE_OK;
    }
    if (cmd->dtype == VM_DTYPE_F64) {
        double *d = cmd->dst;
        const double *a = cmd->a;
        const double *b = cmd->b;
        for (int i = 0; i < cmd->n; ++i) {
            d[i] = a[i] + b[i];
        }
        return VM_DEVICE_OK;
    }
    return VM_DEVICE_ERR_UNSUPPORTED;
}

static int example_device_finish(void *ctx, void *q)
{
    (void)ctx;
    (void)q;
    return VM_DEVICE_OK;
}

static const vm_device_ops example_device_ops = {
    .struct_size = sizeof(vm_device_ops),
    .version = VM_DEVICE_OPS_VERSION,
    .info = example_device_info,
    .supports = example_device_supports,
    .buffer_create = example_device_buffer_create,
    .buffer_wrap = NULL,
    .buffer_destroy = example_device_buffer_destroy,
    .queue_create = NULL,
    .queue_destroy = NULL,
    .write = example_device_write,
    .read = example_device_read,
    .copy = example_device_copy,
    .submit = example_device_submit,
    .finish = example_device_finish
};

int vm_example_device_register(void)
{
    return vm_device_register(&example_device_ops, &example_device_state);
}
