# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.21)
project(vecmat LANGUAGES C VERSION 0.6.0)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(VECMAT_USE_F64 "This target's unsuffixed float API is the 64-bit aliases" OFF)
set(VECMAT_FLOAT_ABI "BOTH" CACHE STRING "Float symbols in the library: BOTH, 32, or 64")
set_property(CACHE VECMAT_FLOAT_ABI PROPERTY STRINGS BOTH 32 64)
string(TOUPPER "${VECMAT_FLOAT_ABI}" _vecmat_float_abi)
if(NOT _vecmat_float_abi MATCHES "^(BOTH|32|64)$")
    message(FATAL_ERROR "VECMAT_FLOAT_ABI must be BOTH, 32, or 64 (got '${VECMAT_FLOAT_ABI}')")
endif()
set(VECMAT_BUILD_ABI_32 OFF)
set(VECMAT_BUILD_ABI_64 OFF)
if(_vecmat_float_abi STREQUAL "BOTH" OR _vecmat_float_abi STREQUAL "32")
    set(VECMAT_BUILD_ABI_32 ON)
endif()
if(_vecmat_float_abi STREQUAL "BOTH" OR _vecmat_float_abi STREQUAL "64")
    set(VECMAT_BUILD_ABI_64 ON)
endif()
message(STATUS "VECMAT_FLOAT_ABI=${_vecmat_float_abi} (32=${VECMAT_BUILD_ABI_32} 64=${VECMAT_BUILD_ABI_64})")
unset(_vecmat_float_abi)
option(VECMAT_USE_INT8 "Use int8_t for integer vectors/matrices (VECMAT_USE_INT8)" OFF)
option(VECMAT_USE_INT16 "Use int16_t for integer vectors/matrices (VECMAT_USE_INT16)" OFF)
option(VECMAT_USE_INT32 "Use int32_t for integer vectors/matrices (VECMAT_USE_INT32)" OFF)

# Only default-on when vecmat is the top-level project
option(VECMAT_BUILD_TESTS "Build vecmat tests" ${PROJECT_IS_TOP_LEVEL})
option(VECMAT_INSTALL "Generate install targets" ${PROJECT_IS_TOP_LEVEL})
if(VECMAT_BUILD_TESTS AND VECMAT_USE_F64 AND NOT VECMAT_BUILD_ABI_64)
    message(FATAL_ERROR "VECMAT_USE_F64=ON requires VECMAT_FLOAT_ABI=BOTH or 64")
endif()
if(VECMAT_BUILD_TESTS AND NOT VECMAT_USE_F64 AND NOT VECMAT_BUILD_ABI_32)
    message(FATAL_ERROR "Default (f32) tests require VECMAT_FLOAT_ABI=BOTH or 32")
endif()

# ---- CPU FEATURE FLAGS (START) -----------------------------------------------
set(_vecmat_x86 OFF)
set(_vecmat_arm64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
    set(_vecmat_x86 ON)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(_vecmat_arm64 ON)
endif()

if(_vecmat_x86 OR _vecmat_arm64)
    set(_vecmat_dispatch_default ON)
else()
    set(_vecmat_dispatch_default OFF)
endif()

option(VECMAT_RUNTIME_DISPATCH
        "Build SIMD variants and select the best one at runtime"
        ${_vecmat_dispatch_default})
option(VECMAT_ENABLE_AVX "Compile AVX kernels (x86-64)" ${_vecmat_x86})
option(VECMAT_ENABLE_AVX2 "Compile AVX2 kernels (x86-64)" ${_vecmat_x86})
option(VECMAT_ENABLE_AVX512F "Compile AVX-512F kernels (x86-64)" ${_vecmat_x86})
option(VECMAT_ENABLE_NEON "Compile NEON / ASIMD kernels (AArch64)" ${_vecmat_arm64})
option(VECMAT_ENABLE_SVE "Compile SVE kernels (AArch64)" ${_vecmat_arm64})
option(VECMAT_ENABLE_SVE2 "Compile SVE2 kernels (AArch64)" ${_vecmat_arm64})
option(VECMAT_ENABLE_FP16 "IEEE binary16 width" OFF)
option(VECMAT_ENABLE_BF16 "bfloat16 width" OFF)
option(VECMAT_STRICT_MATH
        "Bit-identical fixed-size kernels: no FMA on dispatched mat4 / quat / lerp"
        OFF)

# Build experimental code
option(VECMAT_EXPERIMENTAL "Build experimental vm_x_* features" OFF)

# Optional modules. Empty by default, so they are not part of the shipped
# library. An entry is a path under vendors/ (recommended) or
# VECMAT_MODULES_PATH, e.g. arm/fp16. A module is a backend, a width, a feature,
# or a device. vendors/ may be a submodule; it is optional. Public modules live
# in the vecmat-vendors repository.
set(VECMAT_MODULES "" CACHE STRING
    "Optional modules to build (e.g. arm/fp16). See doc/modules.md.")
set(VECMAT_MODULES_PATH "" CACHE STRING
    "Extra roots searched for <vendor>/<name>/module.cmake.")
set(VECMAT_MODULE_HOOKS "")
set(VECMAT_MODULE_TEST_HOOKS "")
set(VECMAT_MODULE_REGISTER_INCLUDES "")
set(VECMAT_MODULE_REGISTER_CALLS "")
set(VECMAT_MODULE_TEST_SOURCES "")
set(VECMAT_MODULE_BENCH_SOURCES "")

# FP16 module hooks
set(VECMAT_FP16_MODULE_HOOKS "")
set(VECMAT_FP16_MODULE_REGISTER_INCLUDES "")
set(VECMAT_FP16_MODULE_REGISTER_CALLS "")

# BF16 module hooks
set(VECMAT_BF16_MODULE_HOOKS "")
set(VECMAT_BF16_MODULE_REGISTER_INCLUDES "")
set(VECMAT_BF16_MODULE_REGISTER_CALLS "")

# Roots a module.cmake may use. CMAKE_SOURCE_DIR is the consumer when Vecmat
# is fetched, so vendor files should not derive these from that variable.
set(VECMAT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(VECMAT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(VECMAT_TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/test")
set(_vecmat_module_include_dirs "")
set(_vecmat_device_libraries "")

# Relative VECMAT_MODULES_PATH roots are taken from this Vecmat tree.
# Absolute roots stay absolute. Published include dirs must be absolute.
set(_vecmat_module_roots "${CMAKE_CURRENT_SOURCE_DIR}/vendors")
foreach(_vecmat_root IN LISTS VECMAT_MODULES_PATH)
    if(NOT _vecmat_root STREQUAL "")
        get_filename_component(_vecmat_root_abs "${_vecmat_root}" ABSOLUTE
            BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND _vecmat_module_roots "${_vecmat_root_abs}")
    endif()
endforeach()

# Vendors modules registration
foreach(_vecmat_mod IN LISTS VECMAT_MODULES)
    set(_vecmat_mod_cmake "")
    foreach(_vecmat_root IN LISTS _vecmat_module_roots)
        if(EXISTS "${_vecmat_root}/${_vecmat_mod}/module.cmake")
            set(_vecmat_mod_cmake "${_vecmat_root}/${_vecmat_mod}/module.cmake")
            break()
        endif()
    endforeach()
    if(NOT _vecmat_mod_cmake)
        message(FATAL_ERROR
            "Unknown Vecmat module '${_vecmat_mod}' "
            "(vendors/${_vecmat_mod}/module.cmake or VECMAT_MODULES_PATH)")
    endif()
    get_filename_component(_vecmat_mod_dir "${_vecmat_mod_cmake}" DIRECTORY)
    get_filename_component(_vecmat_mod_name "${_vecmat_mod}" NAME)
    if(_vecmat_mod_name STREQUAL "fp16")
        set(VECMAT_ENABLE_FP16 ON CACHE BOOL "IEEE binary16 width" FORCE)
    elseif(_vecmat_mod_name STREQUAL "bf16")
        set(VECMAT_ENABLE_BF16 ON CACHE BOOL "bfloat16 width" FORCE)
    endif()
    set(_vecmat_backend_hooks "${VECMAT_MODULE_HOOKS}")
    set(_vecmat_backend_includes "${VECMAT_MODULE_REGISTER_INCLUDES}")
    set(_vecmat_backend_calls "${VECMAT_MODULE_REGISTER_CALLS}")
    unset(VECMAT_MODULE_KIND)
    unset(VECMAT_MODULE_LIBRARY)
    get_property(_vecmat_targets_before DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    include("${_vecmat_mod_cmake}")
    get_property(_vecmat_targets_after DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_vecmat_new_tgt IN LISTS _vecmat_targets_after)
        if(NOT _vecmat_new_tgt IN_LIST _vecmat_targets_before)
            get_target_property(_vecmat_new_type ${_vecmat_new_tgt} TYPE)
            if(NOT _vecmat_new_type STREQUAL "INTERFACE_LIBRARY"
                    AND NOT _vecmat_new_type STREQUAL "UTILITY")
                target_include_directories(${_vecmat_new_tgt} PRIVATE
                    "${VECMAT_INCLUDE_DIR}")
            endif()
        endif()
    endforeach()
    if(EXISTS "${_vecmat_mod_dir}/include")
        get_filename_component(_vecmat_mod_inc
            "${_vecmat_mod_dir}/include" ABSOLUTE)
        list(APPEND _vecmat_module_include_dirs "${_vecmat_mod_inc}")
    endif()
    if(VECMAT_MODULE_KIND STREQUAL "backend")
        # Attaches to the f32/f64 object libs and vm_backend_modules_register().
    elseif(VECMAT_MODULE_KIND STREQUAL "width")
        if(NOT VECMAT_MODULE_HOOKS STREQUAL _vecmat_backend_hooks
                OR NOT VECMAT_MODULE_REGISTER_INCLUDES STREQUAL _vecmat_backend_includes
                OR NOT VECMAT_MODULE_REGISTER_CALLS STREQUAL _vecmat_backend_calls)
            message(FATAL_ERROR
                "Width module '${_vecmat_mod}' appended to a backend list. "
                "Use that width's lists (VECMAT_FP16_MODULE_HOOKS, ...).")
        endif()
    elseif(VECMAT_MODULE_KIND STREQUAL "feature")
        # Sources via VECMAT_MODULE_HOOKS. Does not register a backend or width.
        if(NOT VECMAT_MODULE_REGISTER_INCLUDES STREQUAL _vecmat_backend_includes
                OR NOT VECMAT_MODULE_REGISTER_CALLS STREQUAL _vecmat_backend_calls)
            message(FATAL_ERROR
                "Feature module '${_vecmat_mod}' appended to a backend register list. "
                "Feature modules do not register.")
        endif()
    elseif(VECMAT_MODULE_KIND STREQUAL "device")
        # Own library and vm_device_register(). Not a CPU backend.
        if(NOT VECMAT_MODULE_HOOKS STREQUAL _vecmat_backend_hooks
                OR NOT VECMAT_MODULE_REGISTER_INCLUDES STREQUAL _vecmat_backend_includes
                OR NOT VECMAT_MODULE_REGISTER_CALLS STREQUAL _vecmat_backend_calls)
            message(FATAL_ERROR
                "Device module '${_vecmat_mod}' appended to VECMAT_MODULE_HOOKS "
                "or a backend register list. "
                "Build a separate library and call vm_device_register().")
        endif()
        if(VECMAT_MODULE_LIBRARY)
            set(_vecmat_dev_lib "${VECMAT_MODULE_LIBRARY}")
        else()
            string(REPLACE "/" "_" _vecmat_dev_lib "${_vecmat_mod}")
            string(REPLACE "-" "_" _vecmat_dev_lib "${_vecmat_dev_lib}")
            set(_vecmat_dev_lib "vecmat_${_vecmat_dev_lib}")
        endif()
        if(NOT TARGET "${_vecmat_dev_lib}")
            message(FATAL_ERROR
                "Device module '${_vecmat_mod}' did not create library "
                "'${_vecmat_dev_lib}'. Set VECMAT_MODULE_LIBRARY if the "
                "target name differs from vecmat_<vendor>_<name>.")
        endif()
        list(APPEND _vecmat_device_libraries "${_vecmat_dev_lib}")
    else()
        message(FATAL_ERROR
            "Unknown Vecmat module '${_vecmat_mod}' "
            "(module.cmake set VECMAT_MODULE_KIND='${VECMAT_MODULE_KIND}', "
            "expected 'backend', 'width', 'feature', or 'device')")
    endif()
endforeach()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vecmat_module_register.c"
"#include <vecmat.h>
${VECMAT_MODULE_REGISTER_INCLUDES}
void vm_backend_modules_register(void)
{
${VECMAT_MODULE_REGISTER_CALLS}}
")

# Generate module registration for FP16
if(VECMAT_ENABLE_FP16)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vecmat_fp16_register.c"
"${VECMAT_FP16_MODULE_REGISTER_INCLUDES}
void vm_fp16_modules_register(void)
{
${VECMAT_FP16_MODULE_REGISTER_CALLS}}
")
endif()

# Generate module registration for BF16
if(VECMAT_ENABLE_BF16)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vecmat_bf16_register.c"
"${VECMAT_BF16_MODULE_REGISTER_INCLUDES}
void vm_bf16_modules_register(void)
{
${VECMAT_BF16_MODULE_REGISTER_CALLS}}
")
endif()
unset(_vecmat_module_roots)
unset(_vecmat_root)
unset(_vecmat_root_abs)
unset(_vecmat_mod_cmake)
unset(_vecmat_mod_dir)
unset(_vecmat_mod_inc)
unset(_vecmat_mod_name)
unset(_vecmat_targets_before)
unset(_vecmat_targets_after)
unset(_vecmat_new_tgt)
unset(_vecmat_new_type)
unset(_vecmat_dev_lib)

if(VECMAT_ENABLE_AVX AND NOT _vecmat_x86)
    message(WARNING "VECMAT_ENABLE_AVX ignored on non-x86 (${CMAKE_SYSTEM_PROCESSOR})")
    set(VECMAT_ENABLE_AVX OFF)
endif()
if(VECMAT_ENABLE_AVX2 AND NOT _vecmat_x86)
    message(WARNING "VECMAT_ENABLE_AVX2 ignored on non-x86 (${CMAKE_SYSTEM_PROCESSOR})")
    set(VECMAT_ENABLE_AVX2 OFF)
endif()
if(VECMAT_ENABLE_AVX512F AND NOT _vecmat_x86)
    message(WARNING "VECMAT_ENABLE_AVX512F ignored on non-x86 (${CMAKE_SYSTEM_PROCESSOR})")
    set(VECMAT_ENABLE_AVX512F OFF)
endif()
if(VECMAT_ENABLE_NEON AND NOT _vecmat_arm64)
    message(WARNING "VECMAT_ENABLE_NEON ignored on non-AArch64 (${CMAKE_SYSTEM_PROCESSOR})")
    set(VECMAT_ENABLE_NEON OFF)
endif()
if(VECMAT_ENABLE_SVE AND NOT _vecmat_arm64)
    message(WARNING "VECMAT_ENABLE_SVE ignored on non-AArch64 (${CMAKE_SYSTEM_PROCESSOR})")
    set(VECMAT_ENABLE_SVE OFF)
endif()
if(VECMAT_ENABLE_SVE2 AND NOT _vecmat_arm64)
    message(WARNING "VECMAT_ENABLE_SVE2 ignored on non-AArch64 (${CMAKE_SYSTEM_PROCESSOR})")
    set(VECMAT_ENABLE_SVE2 OFF)
endif()
if(MSVC AND (VECMAT_ENABLE_SVE OR VECMAT_ENABLE_SVE2))
    message(WARNING "VECMAT_ENABLE_SVE/SVE2 require GNU or Clang; disabled for MSVC")
    set(VECMAT_ENABLE_SVE OFF)
    set(VECMAT_ENABLE_SVE2 OFF)
endif()
if(NOT VECMAT_RUNTIME_DISPATCH)
    if(VECMAT_ENABLE_AVX OR VECMAT_ENABLE_AVX2 OR VECMAT_ENABLE_AVX512F OR VECMAT_ENABLE_NEON OR VECMAT_ENABLE_SVE OR VECMAT_ENABLE_SVE2)
        message(STATUS "VECMAT_RUNTIME_DISPATCH is OFF — SIMD kernels will not be built")
    endif()
    set(VECMAT_ENABLE_AVX OFF)
    set(VECMAT_ENABLE_AVX2 OFF)
    set(VECMAT_ENABLE_AVX512F OFF)
    set(VECMAT_ENABLE_NEON OFF)
    set(VECMAT_ENABLE_SVE OFF)
    set(VECMAT_ENABLE_SVE2 OFF)
endif()
unset(_vecmat_dispatch_default)
# ---- CPU FEATURE FLAGS (END) -------------------------------------------------

set(_vecmat_int_opts 0)
if(VECMAT_USE_INT8)
    math(EXPR _vecmat_int_opts "${_vecmat_int_opts} + 1")
endif()
if(VECMAT_USE_INT16)
    math(EXPR _vecmat_int_opts "${_vecmat_int_opts} + 1")
endif()
if(VECMAT_USE_INT32)
    math(EXPR _vecmat_int_opts "${_vecmat_int_opts} + 1")
endif()
if(_vecmat_int_opts GREATER 1)
    message(FATAL_ERROR
            "VECMAT_USE_INT8, VECMAT_USE_INT16, and VECMAT_USE_INT32 are mutually exclusive. "
            "Pass only one, e.g. -DVECMAT_USE_INT16=ON")
endif()
unset(_vecmat_int_opts)

set(VECMAT_COMMON_SOURCES
        src/vecmat_int.c
        src/matrix2i.c
        src/matrix3i.c
        src/matrix2i_ptr.c
        src/matrix3i_ptr.c
        src/features/cpu.c
        src/features/device.c
        src/features/lattice.c
)

set(VECMAT_FLOAT_SOURCES
        src/vecmat.c
        src/vector2.c
        src/vector3.c
        src/vector4.c
        src/matrix2.c
        src/matrix3.c
        src/matrix4.c
        src/quaternion.c
        src/vector2_ptr.c
        src/vector3_ptr.c
        src/vector4_ptr.c
        src/matrix2_ptr.c
        src/matrix3_ptr.c
        src/matrix4_ptr.c
        src/quaternion_ptr.c
        src/vector2i.c
        src/vector3i.c
        src/vector4i.c
        src/vector2i_ptr.c
        src/vector3i_ptr.c
        src/vector4i_ptr.c
        src/matrix4i.c
        src/matrix4i_ptr.c
        src/features/dense.c
        src/features/easing.c
        src/features/curve.c
        src/features/gemm.c
        src/features/physics.c
        src/features/mac.c
        src/features/lanczos.c
        src/features/sparse.c
        src/features/spectral.c
        src/features/random.c
        src/features/hash.c
        src/features/simplex.c
        src/features/fft.c
        src/features/sym3.c
        src/features/strain.c
        src/features/geom3.c
        src/features/eos.c
        src/features/hydro.c
        src/features/bernoulli.c
        src/features/project.c
        src/features/planck.c
        src/features/angular.c
        src/features/ray.c
        src/features/raddiff.c
        src/features/ordinates.c
        src/features/sph.c
        src/features/batch3.c
        src/features/array.c
        src/features/reduce.c
        src/features/softmax.c
        src/features/rmsnorm.c
        src/features/periodic.c
        src/features/soa3.c
        src/solvers/lu.c
        src/solvers/qr.c
        src/solvers/svd.c
        src/solvers/eigen3.c
        src/solvers/polar.c
)

# Not part of VECMAT_FLOAT_SOURCES. Compiled only with VECMAT_EXPERIMENTAL=ON.
set(VECMAT_EXPERIMENTAL_SOURCES)

add_library(vecmat_shared SHARED ${VECMAT_COMMON_SOURCES})
add_library(vecmat_static STATIC ${VECMAT_COMMON_SOURCES})

set_target_properties(vecmat_shared PROPERTIES
        OUTPUT_NAME vecmat
        EXPORT_NAME vecmat         # exported as vecmat::vecmat
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
)

# Windows has no RPATH. A build-tree consumer executable sits in
# CMAKE_BINARY_DIR (or CMAKE_BINARY_DIR/<config>). Multi-config
# generators append the config name to RUNTIME_OUTPUT_DIRECTORY.
if(WIN32)
    set_target_properties(vecmat_shared PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
set_target_properties(vecmat_static PROPERTIES
        OUTPUT_NAME vecmat
        EXPORT_NAME vecmat_static  # exported as vecmat::vecmat_static
)

# Namespaced aliases for in-tree / FetchContent consumers
add_library(vecmat::vecmat ALIAS vecmat_shared)
add_library(vecmat::vecmat_static ALIAS vecmat_static)

# Non-namespaced alias
add_library(vecmat ALIAS vecmat_shared)

target_compile_definitions(vecmat_shared PRIVATE _USE_MATH_DEFINES VEC_BUILD_SHARED VECMAT_BUILDING)
target_compile_definitions(vecmat_static PRIVATE _USE_MATH_DEFINES VECMAT_BUILDING)

if(NOT MSVC)
    target_compile_options(vecmat_shared PRIVATE -fno-strict-aliasing)
    target_compile_options(vecmat_static PRIVATE -fno-strict-aliasing)
endif()
if(VECMAT_STRICT_MATH AND NOT MSVC)
    target_compile_options(vecmat_shared PRIVATE -ffp-contract=off)
    target_compile_options(vecmat_static PRIVATE -ffp-contract=off)
endif()

set(_vecmat_int_defs)
if(VECMAT_USE_INT8)
    list(APPEND _vecmat_int_defs VECMAT_USE_INT8)
elseif(VECMAT_USE_INT16)
    list(APPEND _vecmat_int_defs VECMAT_USE_INT16)
elseif(VECMAT_USE_INT32)
    list(APPEND _vecmat_int_defs VECMAT_USE_INT32)
endif()

if(_vecmat_int_defs)
    target_compile_definitions(vecmat_shared PUBLIC ${_vecmat_int_defs})
    target_compile_definitions(vecmat_static PUBLIC ${_vecmat_int_defs})
endif()

find_package(Threads)
if(Threads_FOUND)
    target_link_libraries(vecmat_shared PUBLIC Threads::Threads)
    target_link_libraries(vecmat_static PUBLIC Threads::Threads)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_HAS_THREADS)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_HAS_THREADS)
endif()

target_include_directories(vecmat_shared
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_include_directories(vecmat_static
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

foreach(_vecmat_mod_inc IN LISTS _vecmat_module_include_dirs)
    target_include_directories(vecmat_shared PUBLIC
            $<BUILD_INTERFACE:${_vecmat_mod_inc}>)
    target_include_directories(vecmat_static PUBLIC
            $<BUILD_INTERFACE:${_vecmat_mod_inc}>)
endforeach()
foreach(_vecmat_dev_lib IN LISTS _vecmat_device_libraries)
    # A static device archive linked into the shared library needs PIC.
    set_target_properties(${_vecmat_dev_lib} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
    # Build-tree consumers of vecmat::vecmat still get the device library.
    # install(EXPORT) does not yet package module libraries, so the usage
    # requirement stays off the installed interface.
    target_link_libraries(vecmat_shared PUBLIC
            $<BUILD_INTERFACE:${_vecmat_dev_lib}>)
    target_link_libraries(vecmat_static PUBLIC
            $<BUILD_INTERFACE:${_vecmat_dev_lib}>)
endforeach()
if(_vecmat_device_libraries)
    # GNU ld scans an import library or archive once. Consumers link
    # Vecmat first, then the device archive, which still needs
    # vm_device_register. Repeat the Vecmat linker file after those
    # archives so a GNU ld consumer can resolve it.
    target_link_libraries(vecmat_shared INTERFACE
            $<BUILD_INTERFACE:$<TARGET_LINKER_FILE:vecmat_shared>>)
    target_link_libraries(vecmat_static INTERFACE
            $<BUILD_INTERFACE:$<TARGET_LINKER_FILE:vecmat_static>>)
endif()
unset(_vecmat_module_include_dirs)
unset(_vecmat_device_libraries)
unset(_vecmat_mod_inc)
unset(_vecmat_dev_lib)

# ---- CPU SIMD RUNTIME DISPATCH (START) ---------------------------------------
if(VECMAT_BUILD_ABI_32)
    target_compile_definitions(vecmat_shared PUBLIC VECMAT_HAVE_ABI_32)
    target_compile_definitions(vecmat_static PUBLIC VECMAT_HAVE_ABI_32)
endif()
if(VECMAT_BUILD_ABI_64)
    target_compile_definitions(vecmat_shared PUBLIC VECMAT_HAVE_ABI_64)
    target_compile_definitions(vecmat_static PUBLIC VECMAT_HAVE_ABI_64)
endif()

function(vecmat_add_float_objects name bits extra_private_defs)
    add_library(${name} OBJECT ${VECMAT_FLOAT_SOURCES})
    target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${name} PRIVATE
            VECMAT_ABI_BITS=${bits}
            VECMAT_BUILDING
            _USE_MATH_DEFINES
            ${extra_private_defs})
    if(VECMAT_BUILD_ABI_32)
        target_compile_definitions(${name} PRIVATE VECMAT_HAVE_ABI_32)
    endif()
    if(VECMAT_BUILD_ABI_64)
        target_compile_definitions(${name} PRIVATE VECMAT_HAVE_ABI_64)
    endif()
    if(bits EQUAL 64)
        target_compile_definitions(${name} PRIVATE VECMAT_USE_F64)
    endif()
    # f64 objects are the replica when f32 is also built. Integer vendor
    # sources use this to emit their unsuffixed symbols only once.
    if(bits EQUAL 64 AND VECMAT_BUILD_ABI_32)
        target_compile_definitions(${name} PRIVATE VECMAT_ABI_REPLICA)
    endif()
    # Integer vectors are compiled in these object libs. The public int-width
    # define has to match, or an int16 consumer calls an int32 body.
    if(_vecmat_int_defs)
        target_compile_definitions(${name} PRIVATE ${_vecmat_int_defs})
    endif()
    if(NOT MSVC)
        target_compile_options(${name} PRIVATE -fno-strict-aliasing)
    endif()
    if(VECMAT_EXPERIMENTAL)
        target_sources(${name} PRIVATE ${VECMAT_EXPERIMENTAL_SOURCES})
        target_compile_definitions(${name} PRIVATE VECMAT_EXPERIMENTAL)
    endif()
    if(VECMAT_STRICT_MATH)
        target_compile_definitions(${name} PRIVATE VECMAT_STRICT_MATH)
        # Explicit SIMD FMA is selected in the kernels. This flag only stops
        # the compiler from fusing a * b + c in ordinary C expressions.
        if(NOT MSVC)
            target_compile_options(${name} PRIVATE -ffp-contract=off)
        endif()
    endif()
    if(VECMAT_RUNTIME_DISPATCH)
        target_sources(${name} PRIVATE src/features/dispatch.c src/features/backend_builtin.c)
        target_compile_definitions(${name} PRIVATE VECMAT_RUNTIME_DISPATCH)
    else()
        target_sources(${name} PRIVATE src/features/backend_builtin.c)
    endif()
    if(VECMAT_ENABLE_AVX)
        target_sources(${name} PRIVATE
                src/simd/avx/vector4_ptr.c
                src/simd/avx/matrix4_ptr.c
                src/simd/avx/matrix3_ptr.c
                src/simd/avx/gemm.c)
        if(MSVC)
            set(_opts /arch:AVX)
        else()
            set(_opts -mavx)
        endif()
        set_source_files_properties(
                src/simd/avx/vector4_ptr.c
                src/simd/avx/matrix4_ptr.c
                src/simd/avx/matrix3_ptr.c
                src/simd/avx/gemm.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "${_opts}")
        target_compile_definitions(${name} PRIVATE VECMAT_ENABLE_AVX)
    endif()
    if(VECMAT_ENABLE_AVX2)
        target_sources(${name} PRIVATE
                src/simd/avx2/vector4_ptr.c
                src/simd/avx2/matrix4_ptr.c
                src/simd/avx2/matrix3_ptr.c
                src/simd/avx2/gemm.c
                src/simd/avx2/gemm_12x8.c
                src/simd/avx2/sph.c
                src/simd/avx2/batch3.c
                src/simd/avx2/eos.c
                src/simd/avx2/array.c
                src/simd/avx2/soa3.c
                src/simd/avx2/mac.c
                src/simd/avx2/gemv.c)
        if(MSVC)
            set(_opts /arch:AVX2)
        else()
            set(_opts "-mavx2;-mfma")
        endif()
        set_source_files_properties(
                src/simd/avx2/vector4_ptr.c
                src/simd/avx2/matrix4_ptr.c
                src/simd/avx2/matrix3_ptr.c
                src/simd/avx2/gemm.c
                src/simd/avx2/gemm_12x8.c
                src/simd/avx2/sph.c
                src/simd/avx2/batch3.c
                src/simd/avx2/eos.c
                src/simd/avx2/array.c
                src/simd/avx2/soa3.c
                src/simd/avx2/mac.c
                src/simd/avx2/gemv.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "${_opts}")
        target_compile_definitions(${name} PRIVATE VECMAT_ENABLE_AVX2)
    endif()
    if(VECMAT_ENABLE_AVX512F)
        target_sources(${name} PRIVATE
                src/simd/avx512/vector4_ptr.c
                src/simd/avx512/matrix4_ptr.c
                src/simd/avx512/matrix3_ptr.c
                src/simd/avx512/gemm.c
                src/simd/avx512/gemm_16x14.c
                src/simd/avx512/sph.c
                src/simd/avx512/mac.c
                src/simd/avx512/gemv.c)
        if(MSVC)
            set(_opts /arch:AVX512)
        else()
            set(_opts "-mavx512f;-mfma")
        endif()
        set_source_files_properties(
                src/simd/avx512/vector4_ptr.c
                src/simd/avx512/matrix4_ptr.c
                src/simd/avx512/matrix3_ptr.c
                src/simd/avx512/gemm.c
                src/simd/avx512/gemm_16x14.c
                src/simd/avx512/sph.c
                src/simd/avx512/mac.c
                src/simd/avx512/gemv.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "${_opts}")
        target_compile_definitions(${name} PRIVATE VECMAT_ENABLE_AVX512F)
    endif()
    if(VECMAT_ENABLE_NEON)
        target_sources(${name} PRIVATE
                src/simd/neon/vector4_ptr.c
                src/simd/neon/matrix4_ptr.c
                src/simd/neon/matrix3_ptr.c
                src/simd/neon/gemm.c
                src/simd/neon/sph.c
                src/simd/neon/batch3.c
                src/simd/neon/eos.c
                src/simd/neon/array.c
                src/simd/neon/soa3.c
                src/simd/neon/mac.c
                src/simd/neon/gemv.c)
        if(NOT MSVC)
            set_source_files_properties(
                    src/simd/neon/vector4_ptr.c
                    src/simd/neon/matrix4_ptr.c
                    src/simd/neon/matrix3_ptr.c
                    src/simd/neon/gemm.c
                    src/simd/neon/sph.c
                    src/simd/neon/batch3.c
                    src/simd/neon/eos.c
                    src/simd/neon/array.c
                    src/simd/neon/soa3.c
                    src/simd/neon/mac.c
                    src/simd/neon/gemv.c
                    TARGET_DIRECTORY ${name}
                    PROPERTIES COMPILE_OPTIONS "-march=armv8-a+simd")
        endif()
        target_compile_definitions(${name} PRIVATE VECMAT_ENABLE_NEON)
    endif()
    # f64 walks four doubles in svcntd() chunks, so 128-bit VL is safe.
    if(VECMAT_ENABLE_SVE)
        target_sources(${name} PRIVATE
                src/simd/sve/vector4_ptr.c
                src/simd/sve/matrix4_ptr.c
                src/simd/sve/matrix3_ptr.c
                src/simd/sve/gemm.c
                src/simd/sve/sph.c
                src/simd/sve/mac.c)
        set_source_files_properties(
                src/simd/sve/vector4_ptr.c
                src/simd/sve/matrix4_ptr.c
                src/simd/sve/matrix3_ptr.c
                src/simd/sve/gemm.c
                src/simd/sve/sph.c
                src/simd/sve/mac.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sve")
        target_compile_definitions(${name} PRIVATE VECMAT_ENABLE_SVE)
    endif()
    if(VECMAT_ENABLE_SVE2)
        target_sources(${name} PRIVATE
                src/simd/sve2/vector4_ptr.c
                src/simd/sve2/matrix4_ptr.c
                src/simd/sve2/matrix3_ptr.c
                src/simd/sve2/gemm.c)
        set_source_files_properties(
                src/simd/sve2/vector4_ptr.c
                src/simd/sve2/matrix4_ptr.c
                src/simd/sve2/matrix3_ptr.c
                src/simd/sve2/gemm.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sve2")
        target_compile_definitions(${name} PRIVATE VECMAT_ENABLE_SVE2)
        if(NOT VECMAT_ENABLE_SVE)
            target_sources(${name} PRIVATE src/simd/sve/sph.c src/simd/sve/mac.c)
            set_source_files_properties(src/simd/sve/sph.c src/simd/sve/mac.c
                    TARGET_DIRECTORY ${name}
                    PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sve2")
        endif()
    endif()
    # These kernels promise unfused multiply-add in every build, including
    # the default fast-math library. GCC ignores #pragma STDC FP_CONTRACT.
    if(NOT MSVC)
        set(_vecmat_unfused_sources
                src/features/array.c
                src/features/fft.c
                src/features/mac.c
                src/features/periodic.c
                src/features/random.c
                src/features/reduce.c
                src/features/rmsnorm.c
                src/features/soa3.c
                src/features/softmax.c
                src/simd/avx2/array.c
                src/simd/avx2/mac.c
                src/simd/avx2/soa3.c
                src/simd/avx512/mac.c
                src/simd/neon/array.c
                src/simd/neon/mac.c
                src/simd/neon/soa3.c
                src/simd/sve/mac.c)
        foreach(_src IN LISTS _vecmat_unfused_sources)
            get_source_file_property(_opts ${_src} TARGET_DIRECTORY ${name} COMPILE_OPTIONS)
            if(NOT _opts OR _opts STREQUAL "NOTFOUND")
                set(_opts "-ffp-contract=off")
            elseif(NOT "-ffp-contract=off" IN_LIST _opts)
                list(APPEND _opts "-ffp-contract=off")
            endif()
            set_source_files_properties(${_src}
                    TARGET_DIRECTORY ${name}
                    PROPERTIES COMPILE_OPTIONS "${_opts}")
        endforeach()
        unset(_vecmat_unfused_sources)
        unset(_opts)
        unset(_src)
    endif()
    foreach(_vecmat_hook IN LISTS VECMAT_MODULE_HOOKS)
        cmake_language(CALL ${_vecmat_hook} ${name})
    endforeach()
endfunction()

function(vecmat_add_fp16_objects name extra_private_defs)
    add_library(${name} OBJECT
            src/width/fp16_scalar.c
            src/width/gemm_fp16f32_ref.c
            ${CMAKE_CURRENT_BINARY_DIR}/vecmat_fp16_register.c)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(${name} PRIVATE
            _USE_MATH_DEFINES
            VECMAT_ENABLE_FP16
            ${extra_private_defs})
    if(NOT MSVC)
        target_compile_options(${name} PRIVATE -fno-strict-aliasing)
    endif()
    if(VECMAT_STRICT_MATH AND NOT MSVC)
        target_compile_options(${name} PRIVATE -ffp-contract=off)
    endif()
    foreach(_vecmat_hook IN LISTS VECMAT_FP16_MODULE_HOOKS)
        cmake_language(CALL ${_vecmat_hook} ${name})
    endforeach()
endfunction()

function(vecmat_add_bf16_objects name extra_private_defs)
    add_library(${name} OBJECT
            src/width/bf16_scalar.c
            src/width/gemm_bf16f32_ref.c
            ${CMAKE_CURRENT_BINARY_DIR}/vecmat_bf16_register.c)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(${name} PRIVATE
            _USE_MATH_DEFINES
            VECMAT_ENABLE_BF16
            ${extra_private_defs})
    if(NOT MSVC)
        target_compile_options(${name} PRIVATE -fno-strict-aliasing)
    endif()
    if(VECMAT_STRICT_MATH AND NOT MSVC)
        target_compile_options(${name} PRIVATE -ffp-contract=off)
    endif()
    foreach(_vecmat_hook IN LISTS VECMAT_BF16_MODULE_HOOKS)
        cmake_language(CALL ${_vecmat_hook} ${name})
    endforeach()
endfunction()

set(_vecmat_float_objs)
if(VECMAT_BUILD_ABI_32)
    vecmat_add_float_objects(vecmat_f32_shared_objs 32 "VEC_BUILD_SHARED")
    vecmat_add_float_objects(vecmat_f32_static_objs 32 "")
    set_target_properties(vecmat_f32_shared_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
    list(APPEND _vecmat_float_objs vecmat_f32_shared_objs vecmat_f32_static_objs)
    target_sources(vecmat_shared PRIVATE $<TARGET_OBJECTS:vecmat_f32_shared_objs>)
    target_sources(vecmat_static PRIVATE $<TARGET_OBJECTS:vecmat_f32_static_objs>)
endif()

if(VECMAT_BUILD_ABI_64)
    vecmat_add_float_objects(vecmat_f64_shared_objs 64 "VEC_BUILD_SHARED")
    vecmat_add_float_objects(vecmat_f64_static_objs 64 "")
    set_target_properties(vecmat_f64_shared_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
    list(APPEND _vecmat_float_objs vecmat_f64_shared_objs vecmat_f64_static_objs)
    target_sources(vecmat_shared PRIVATE $<TARGET_OBJECTS:vecmat_f64_shared_objs>)
    target_sources(vecmat_static PRIVATE $<TARGET_OBJECTS:vecmat_f64_static_objs>)
endif()

if(VECMAT_ENABLE_FP16)
    vecmat_add_fp16_objects(vecmat_fp16_shared_objs "VEC_BUILD_SHARED")
    vecmat_add_fp16_objects(vecmat_fp16_static_objs "")
    set_target_properties(vecmat_fp16_shared_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_sources(vecmat_shared PRIVATE $<TARGET_OBJECTS:vecmat_fp16_shared_objs>)
    target_sources(vecmat_static PRIVATE $<TARGET_OBJECTS:vecmat_fp16_static_objs>)
    target_compile_definitions(vecmat_shared PUBLIC VECMAT_ENABLE_FP16)
    target_compile_definitions(vecmat_static PUBLIC VECMAT_ENABLE_FP16)
endif()

if(VECMAT_ENABLE_BF16)
    vecmat_add_bf16_objects(vecmat_bf16_shared_objs "VEC_BUILD_SHARED")
    vecmat_add_bf16_objects(vecmat_bf16_static_objs "")
    set_target_properties(vecmat_bf16_shared_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_sources(vecmat_shared PRIVATE $<TARGET_OBJECTS:vecmat_bf16_shared_objs>)
    target_sources(vecmat_static PRIVATE $<TARGET_OBJECTS:vecmat_bf16_static_objs>)
    target_compile_definitions(vecmat_shared PUBLIC VECMAT_ENABLE_BF16)
    target_compile_definitions(vecmat_static PUBLIC VECMAT_ENABLE_BF16)
endif()

if(VECMAT_EXPERIMENTAL)
    target_compile_definitions(vecmat_shared PUBLIC VECMAT_EXPERIMENTAL)
    target_compile_definitions(vecmat_static PUBLIC VECMAT_EXPERIMENTAL)
endif()

if(VECMAT_STRICT_MATH)
    target_compile_definitions(vecmat_shared PUBLIC VECMAT_STRICT_MATH)
    target_compile_definitions(vecmat_static PUBLIC VECMAT_STRICT_MATH)
    message(STATUS "VECMAT_STRICT_MATH=ON (dispatched mat4 / quat / lerp use mul+add)")
endif()

if(Threads_FOUND)
    foreach(_abi_t ${_vecmat_float_objs})
        target_compile_definitions(${_abi_t} PRIVATE VECMAT_HAS_THREADS)
        target_link_libraries(${_abi_t} PUBLIC Threads::Threads)
    endforeach()
endif()
unset(_vecmat_float_objs)

if(VECMAT_RUNTIME_DISPATCH)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_RUNTIME_DISPATCH)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_RUNTIME_DISPATCH)
endif()
if(VECMAT_ENABLE_AVX)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_ENABLE_AVX)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_ENABLE_AVX)
endif()
if(VECMAT_ENABLE_AVX2)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_ENABLE_AVX2)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_ENABLE_AVX2)
endif()
if(VECMAT_ENABLE_AVX512F)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_ENABLE_AVX512F)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_ENABLE_AVX512F)
endif()
if(VECMAT_ENABLE_NEON)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_ENABLE_NEON)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_ENABLE_NEON)
endif()
if(VECMAT_ENABLE_SVE)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_ENABLE_SVE)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_ENABLE_SVE)
endif()
if(VECMAT_ENABLE_SVE2)
    target_compile_definitions(vecmat_shared PRIVATE VECMAT_ENABLE_SVE2)
    target_compile_definitions(vecmat_static PRIVATE VECMAT_ENABLE_SVE2)
endif()
# ---- CPU SIMD RUNTIME DISPATCH (END) -----------------------------------------

if(VECMAT_BUILD_TESTS)
    add_subdirectory(test)
    foreach(_vecmat_hook IN LISTS VECMAT_MODULE_TEST_HOOKS)
        cmake_language(CALL ${_vecmat_hook})
    endforeach()
endif()

if(VECMAT_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS vecmat_shared vecmat_static
            EXPORT vecmatTargets
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    set(_vecmat_install_excludes)
    if(NOT VECMAT_ENABLE_FP16)
        list(APPEND _vecmat_install_excludes PATTERN "fp16.h" EXCLUDE)
    endif()
    if(NOT VECMAT_ENABLE_BF16)
        list(APPEND _vecmat_install_excludes PATTERN "bf16.h" EXCLUDE)
    endif()
    if(NOT VECMAT_EXPERIMENTAL)
        list(APPEND _vecmat_install_excludes PATTERN "x_*" EXCLUDE)
    endif()
    install(DIRECTORY include/
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
            ${_vecmat_install_excludes}
    )

    install(EXPORT vecmatTargets
            FILE vecmatTargets.cmake
            NAMESPACE vecmat::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecmat
    )

    configure_package_config_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vecmatConfig.cmake.in"
            "${CMAKE_CURRENT_BINARY_DIR}/vecmatConfig.cmake"
            INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecmat
    )

    write_basic_package_version_file(
            "${CMAKE_CURRENT_BINARY_DIR}/vecmatConfigVersion.cmake"
            VERSION ${PROJECT_VERSION}
            COMPATIBILITY SameMajorVersion
    )

    install(FILES
            "${CMAKE_CURRENT_BINARY_DIR}/vecmatConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/vecmatConfigVersion.cmake"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecmat
    )
endif()
