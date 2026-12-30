# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.21)
project(vecmat_module_consumer C)

if(NOT VECMAT_SOURCE_DIR)
    message(FATAL_ERROR "VECMAT_SOURCE_DIR is required")
endif()
if(NOT VECMAT_FIXTURE_MODULES)
    message(FATAL_ERROR "VECMAT_FIXTURE_MODULES is required")
endif()

set(VECMAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(VECMAT_INSTALL OFF CACHE BOOL "" FORCE)
set(VECMAT_RUNTIME_DISPATCH ON CACHE BOOL "" FORCE)
set(VECMAT_MODULES_PATH "${VECMAT_FIXTURE_MODULES}" CACHE STRING "" FORCE)
set(VECMAT_MODULES
        "example/backend;example/fp16;example/feature;example/device"
        CACHE STRING "" FORCE)

# CMAKE_SOURCE_DIR is this consumer. Vecmat must still publish module
# headers and the device library on vecmat::vecmat.
add_subdirectory("${VECMAT_SOURCE_DIR}" vecmat)

get_target_property(_incs vecmat_static INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(_libs vecmat_static INTERFACE_LINK_LIBRARIES)
if(NOT _incs MATCHES "example/feature/include")
    message(FATAL_ERROR "vecmat_static did not publish example/feature includes: ${_incs}")
endif()
if(NOT _incs MATCHES "example/backend/include")
    message(FATAL_ERROR "vecmat_static did not publish example/backend includes: ${_incs}")
endif()
if(NOT _incs MATCHES "example/fp16/include")
    message(FATAL_ERROR "vecmat_static did not publish example/fp16 includes: ${_incs}")
endif()
if(NOT _incs MATCHES "example/device/include")
    message(FATAL_ERROR "vecmat_static did not publish example/device includes: ${_incs}")
endif()
if(NOT _libs MATCHES "vecmat_example_device")
    message(FATAL_ERROR "vecmat_static did not publish the device library: ${_libs}")
endif()

add_executable(vecmat_module_consumer main.c)
target_link_libraries(vecmat_module_consumer PRIVATE vecmat::vecmat)
if(NOT MSVC)
    target_link_libraries(vecmat_module_consumer PRIVATE m)
endif()
