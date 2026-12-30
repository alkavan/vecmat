# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Generic fixture backend. Loaded as example/backend.

set(VECMAT_MODULE_KIND backend)
if(NOT VECMAT_RUNTIME_DISPATCH)
    message(FATAL_ERROR "example/backend needs VECMAT_RUNTIME_DISPATCH")
endif()
if(NOT EXISTS "${VECMAT_INCLUDE_DIR}/vecmat.h")
    message(FATAL_ERROR "example/backend: VECMAT_INCLUDE_DIR is not Vecmat")
endif()

set(_example_backend "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_example_backend_sources name)
    target_sources(${name} PRIVATE ${_example_backend}/src/register.c)
    target_include_directories(${name} PRIVATE
            ${_example_backend}/include ${VECMAT_INCLUDE_DIR})
endfunction()

list(APPEND VECMAT_MODULE_HOOKS vecmat_module_example_backend_sources)
string(APPEND VECMAT_MODULE_REGISTER_INCLUDES "#include <vecmat_example_backend.h>\n")
string(APPEND VECMAT_MODULE_REGISTER_CALLS "    vm_example_backend_register();\n")
