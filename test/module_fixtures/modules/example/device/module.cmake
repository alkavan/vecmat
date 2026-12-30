# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Generic fixture device. Loaded as example/device.
# Own library. Does not append VECMAT_MODULE_HOOKS or a register list.
# Uses VECMAT_INCLUDE_DIR so a fetched consumer still finds vecmat.h.

set(VECMAT_MODULE_KIND device)

set(_example_device "${CMAKE_CURRENT_LIST_DIR}")

add_library(vecmat_example_device STATIC
        ${_example_device}/src/register.c)
target_include_directories(vecmat_example_device PRIVATE
        ${_example_device}/include
        ${VECMAT_INCLUDE_DIR})
set_target_properties(vecmat_example_device PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
