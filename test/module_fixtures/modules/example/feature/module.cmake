# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Generic fixture feature. Loaded as example/feature.
# Sources go through VECMAT_MODULE_HOOKS. Does not register.

set(VECMAT_MODULE_KIND feature)
if(NOT EXISTS "${VECMAT_INCLUDE_DIR}/vecmat.h")
    message(FATAL_ERROR "example/feature: VECMAT_INCLUDE_DIR is not Vecmat")
endif()

set(_example_feature "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_example_feature_sources name)
    target_sources(${name} PRIVATE ${_example_feature}/src/example.c)
    target_include_directories(${name} PRIVATE
            ${_example_feature}/include ${VECMAT_INCLUDE_DIR})
endfunction()

list(APPEND VECMAT_MODULE_HOOKS vecmat_module_example_feature_sources)
