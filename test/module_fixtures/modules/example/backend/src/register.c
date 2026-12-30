// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat_example_backend.h>

/* Scalar kernels have external linkage when runtime dispatch is on. */
#define VECMAT_EXAMPLE_DECL(name, params, args) void name##_scalar params;
VECMAT_DISPATCH_LIST(VECMAT_EXAMPLE_DECL)
#undef VECMAT_EXAMPLE_DECL

static vm_backend_ops ops;
static vm_backend backend;
static int ready;

int vm_example_backend_register(void)
{
    if (ready) {
        return vm_backend_register(&backend);
    }

#define VECMAT_EXAMPLE_FILL(name, params, args) ops.name = name##_scalar;
    VECMAT_DISPATCH_LIST(VECMAT_EXAMPLE_FILL)
#undef VECMAT_EXAMPLE_FILL

    backend.name = "example-backend";
    backend.features = VM_CPU_BACKEND;
    backend.priority = 1;
    backend.ops = &ops;
    vm_cpu_set_note("module example/backend");
    ready = 1;
    return vm_backend_register(&backend);
}
