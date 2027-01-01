// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_MODULE_REGISTER_H
#define VECMAT_MODULE_REGISTER_H

/**
 * @file
 * @brief Generated backend-module registration for tests and benchmarks.
 */

/**
 * @brief Register every backend named in `VECMAT_MODULES`.
 *
 * Defined in the generated `vecmat_module_register.c`. Empty unless a
 * backend appended a register call. Not a library export.
 */
void vm_backend_modules_register(void);

#endif
