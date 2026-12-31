// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat/cpu.h>

#ifdef VECMAT_H
#error "cpu consumer included vecmat.h"
#endif

/* CPU probes: vecmat/cpu.h pulls config.h. vm_cpu_* stay unsuffixed. */
int minimal_includes_cpu(void)
{
    (void)vm_cpu_compiled_features();
    (void)vm_cpu_name(VM_CPU_SCALAR);
    return 0;
}
