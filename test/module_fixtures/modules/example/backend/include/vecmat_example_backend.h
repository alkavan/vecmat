// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_EXAMPLE_BACKEND_H
#define VECMAT_EXAMPLE_BACKEND_H

/**
 * @file
 * @brief Generic fixture backend. Not part of the default library.
 *
 * Call `vm_example_backend_register()` before the first `vm_cpu_init()`.
 */

#include <vecmat.h>

#if VECMAT_FLOAT_BITS == 64
#define vm_example_backend_register vm_example_backend_register64
#endif

/**
 * @brief Register a complete scalar `_ptr` table as a fixture backend.
 * @return `VM_BACKEND_OK`, or a negative `VM_BACKEND_ERR_*`.
 */
VEC_API int vm_example_backend_register(void);

#endif /* VECMAT_EXAMPLE_BACKEND_H */
