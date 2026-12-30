// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat/feature/example.h>

vm_float_t vm_example_scale(const vm_float_t x)
{
    return x * VM_F(2.0);
}

#ifndef VECMAT_ABI_REPLICA
int vm_example_tag(void)
{
    return 7;
}
#endif /* VECMAT_ABI_REPLICA */
