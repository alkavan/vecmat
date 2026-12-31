// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat/types.h>

#ifdef VECMAT_H
#error "types-only consumer included vecmat.h"
#endif

/* Types-only: vecmat/types.h pulls config.h. */
int minimal_includes_types(void)
{
    vector3 p = { .x = VM_F(1.0), .y = VM_F(2.0), .z = VM_F(3.0) };
#if VECMAT_FLOAT_BITS != 32 && VECMAT_FLOAT_BITS != 64
#error "unexpected VECMAT_FLOAT_BITS"
#endif
    (void)p.v[1];
    (void)p.y;
    return 0;
}
