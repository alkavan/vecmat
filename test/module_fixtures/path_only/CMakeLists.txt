# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.21)
project(vecmat_module_path_only C)

if(NOT VECMAT_SOURCE_DIR OR NOT VECMAT_FIXTURE_MODULES)
    message(FATAL_ERROR "VECMAT_SOURCE_DIR and VECMAT_FIXTURE_MODULES are required")
endif()

set(VECMAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(VECMAT_INSTALL OFF CACHE BOOL "" FORCE)
set(VECMAT_MODULES_PATH "${VECMAT_FIXTURE_MODULES}" CACHE STRING "" FORCE)
set(VECMAT_MODULES "" CACHE STRING "" FORCE)

add_subdirectory("${VECMAT_SOURCE_DIR}" vecmat)

add_executable(path_only main.c)
target_link_libraries(path_only PRIVATE vecmat::vecmat)
