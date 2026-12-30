// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_EXAMPLE_DEVICE_H
#define VECMAT_EXAMPLE_DEVICE_H

/**
 * @file
 * @brief Generic fixture device. Registers with `vm_device_register()`.
 */

#include <vecmat.h>

/**
 * @brief Register the fixture host-memory accelerator.
 * @return `VM_DEVICE_OK`, or a negative `VM_DEVICE_ERR_*`.
 */
VEC_API int vm_example_device_register(void);

#endif /* VECMAT_EXAMPLE_DEVICE_H */
