// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat/device.h>

#ifdef VECMAT_H
#error "device consumer included vecmat.h"
#endif

/* Device API: vecmat/device.h pulls config.h. Device symbols stay unsuffixed. */
int minimal_includes_device(void)
{
    vm_device *dev;

    if (vm_device_count() < 1)
        return 1;
    dev = vm_device_get(0);
    if (dev == NULL)
        return 1;
    (void)vm_device_supports(dev, VM_DEVICE_OP_ARRAY_ADD, VM_DTYPE_F32);
    return 0;
}
