// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

int vm_lattice_neighbor_count(const int dim)
{
    if (dim < 1 || dim > 4) {
        return 0;
    }
    int count = 1;
    for (int i = 0; i < dim; ++i) {
        count *= 3;
    }
    return count;
}

bool vm_lattice_neighbor2(const int index, vector2i *offset)
{
    if (!offset || index < 0 || index >= 9) {
        return false;
    }
    offset->x = (vm_int_t)((index % 3) - 1);
    offset->y = (vm_int_t)(((index / 3) % 3) - 1);
    return true;
}

bool vm_lattice_neighbor3(const int index, vector3i *offset)
{
    if (!offset || index < 0 || index >= 27) {
        return false;
    }
    offset->x = (vm_int_t)((index % 3) - 1);
    offset->y = (vm_int_t)(((index / 3) % 3) - 1);
    offset->z = (vm_int_t)(((index / 9) % 3) - 1);
    return true;
}

bool vm_lattice_neighbor4(const int index, vector4i *offset)
{
    if (!offset || index < 0 || index >= 81) {
        return false;
    }
    offset->x = (vm_int_t)((index % 3) - 1);
    offset->y = (vm_int_t)(((index / 3) % 3) - 1);
    offset->z = (vm_int_t)(((index / 9) % 3) - 1);
    offset->w = (vm_int_t)(((index / 27) % 3) - 1);
    return true;
}
