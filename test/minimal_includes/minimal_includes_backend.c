// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat/backend.h>

#ifdef VECMAT_H
#error "backend consumer included vecmat.h"
#endif

/* backend.h pulls types.h, abi.h, and cpu.h. */
int minimal_includes_backend(void)
{
    (void)vm_backend_builtin(VM_CPU_SCALAR);
    return 0;
}
