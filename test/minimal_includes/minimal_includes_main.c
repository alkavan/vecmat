// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdio.h>

int minimal_includes_types(void);
int minimal_includes_vec(void);
int minimal_includes_cpu(void);
int minimal_includes_device(void);
int minimal_includes_backend(void);

/* Each consumer TU includes only its documented minimal header. */
int main(void)
{
    const int types = minimal_includes_types();
    const int vec = minimal_includes_vec();
    const int cpu = minimal_includes_cpu();
    const int device = minimal_includes_device();
    const int backend = minimal_includes_backend();
    if (types != 0 || vec != 0 || cpu != 0 || device != 0 || backend != 0) {
        fprintf(stderr,
                "minimal includes: types=%d vec=%d cpu=%d device=%d backend=%d\n",
                types, vec, cpu, device, backend);
        return 1;
    }
    return 0;
}
