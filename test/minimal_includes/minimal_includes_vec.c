// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat/vec.h>

#ifdef VECMAT_H
#error "vec-module consumer included vecmat.h"
#endif

/* vec.h pulls types.h and abi.h; float and integer APIs share this header. */
int minimal_includes_vec(void)
{
    const vector3 a = vec3(VM_F(1.0), VM_F(2.0), VM_F(3.0));
    const vector3 b = vec3(VM_F(4.0), VM_F(5.0), VM_F(6.0));
    (void)vec3_add(a, b);

    const vector3i ia = vec3i(1, 2, 3);
    const vector3i ib = vec3i(4, 5, 6);
    (void)vec3i_add(ia, ib);
    return 0;
}
