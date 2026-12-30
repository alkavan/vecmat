# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Generic fixture width module. Loaded as example/fp16.
# The loader enables VECMAT_ENABLE_FP16 from the last path component.

set(VECMAT_MODULE_KIND width)
if(NOT VECMAT_ENABLE_FP16)
    message(FATAL_ERROR "example/fp16 needs VECMAT_ENABLE_FP16")
endif()

set(_example_fp16 "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_example_fp16_sources name)
    target_sources(${name} PRIVATE ${_example_fp16}/src/register.c)
    target_include_directories(${name} PRIVATE
            ${_example_fp16}/include ${VECMAT_INCLUDE_DIR})
endfunction()

list(APPEND VECMAT_FP16_MODULE_HOOKS vecmat_module_example_fp16_sources)
string(APPEND VECMAT_FP16_MODULE_REGISTER_INCLUDES "#include <vecmat_example_fp16.h>\n")
string(APPEND VECMAT_FP16_MODULE_REGISTER_CALLS "    vm_example_fp16_register();\n")
