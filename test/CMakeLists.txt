# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.21)
project(vecmat_tests C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

# Generated into Vecmat's binary directory, not the top-level build root.
get_filename_component(_vecmat_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/.." ABSOLUTE)

# Tests
add_executable(vecmat_tests
        test_main.c
        ${_vecmat_generated_dir}/vecmat_module_register.c
        test_vector_float.c
        test_vector_int.c
        test_matrix_float.c
        test_matrix_int.c
        test_quaternion.c
        test_vector_float_ptr.c
        test_vector_int_ptr.c
        test_matrix_float_ptr.c
        test_matrix_int_ptr.c
        test_quaternion_ptr.c
        test_common_usage.c
        test_easing.c
        test_curve.c
        test_cpu.c
        test_strict_math.c
        test_extended.c
        test_lanczos.c
        test_gemm_tile.c
        test_physics.c
        test_sym3.c
        test_strain.c
        test_geom3.c
        test_eos.c
        test_hydro.c
        test_bernoulli.c
        test_project.c
        test_mac.c
        test_radiation.c
        test_raddiff.c
        test_ordinates.c
        test_sph.c
        test_batch3.c
        test_array.c
        test_reduce.c
        test_softmax.c
        test_rmsnorm.c
        test_periodic.c
        test_soa3.c
        test_device.c
        test_abi.c
        test_random.c
        test_hash.c
        test_lattice.c
        test_simplex.c
        test_fft.c
        ${VECMAT_MODULE_TEST_SOURCES}
)
if(VECMAT_ENABLE_FP16)
    target_sources(vecmat_tests PRIVATE test_fp16.c)
endif()
if(VECMAT_ENABLE_BF16)
    target_sources(vecmat_tests PRIVATE test_bf16.c)
endif()
if(VECMAT_USE_F64)
    target_compile_definitions(vecmat_tests PRIVATE VECMAT_USE_F64)
endif()
# References in these tests use the same unfused order as the library.
if(NOT MSVC)
    set_source_files_properties(
            test_mac.c
            test_soa3.c
            test_strict_math.c
            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

if(MSVC)
    target_link_libraries(vecmat_tests PRIVATE vecmat_static)
else()
    target_link_libraries(vecmat_tests PRIVATE vecmat_static m)
endif()

find_package(Threads)
if(Threads_FOUND)
    target_link_libraries(vecmat_tests PRIVATE Threads::Threads)
    target_compile_definitions(vecmat_tests PRIVATE VECMAT_TEST_THREADS)
endif()

# Exit test: an f32 TU and an f64 TU link the same BOTH library and run.
if(VECMAT_BUILD_ABI_32 AND VECMAT_BUILD_ABI_64)
    add_executable(vecmat_abi_both
            abi/abi_tu32.c
            abi/abi_tu64.c
            abi/abi_both_main.c)
    # abi_tu64.c defines VECMAT_USE_F64 itself so it does not inherit the test TU.
    if(MSVC)
        target_link_libraries(vecmat_abi_both PRIVATE vecmat_static)
    else()
        target_link_libraries(vecmat_abi_both PRIVATE vecmat_static m)
    endif()
endif()

# Exit test: an f32 TU against a 64-only vm_compiled_float_bits trips.
add_executable(vecmat_abi_mismatch abi/abi_mismatch.c
        ${CMAKE_SOURCE_DIR}/src/features/cpu.c)
target_include_directories(vecmat_abi_mismatch PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(vecmat_abi_mismatch PRIVATE VECMAT_HAVE_ABI_64)
if(NOT MSVC)
    target_link_libraries(vecmat_abi_mismatch PRIVATE m)
endif()

# Integration test: documented minimal includes compile and link without vecmat.h.
add_executable(vecmat_minimal_includes
        minimal_includes/minimal_includes_main.c
        minimal_includes/minimal_includes_types.c
        minimal_includes/minimal_includes_vec.c
        minimal_includes/minimal_includes_cpu.c
        minimal_includes/minimal_includes_device.c
        minimal_includes/minimal_includes_backend.c)
if(VECMAT_USE_F64)
    target_compile_definitions(vecmat_minimal_includes PRIVATE VECMAT_USE_F64)
endif()
if(MSVC)
    target_link_libraries(vecmat_minimal_includes PRIVATE vecmat_static)
else()
    target_link_libraries(vecmat_minimal_includes PRIVATE vecmat_static m)
endif()
add_dependencies(vecmat_tests vecmat_minimal_includes)

# enable if you want to print out successful tests, only failed are printed by default
#target_compile_definitions(vecmat_tests PRIVATE UNITEST_PRINT_SUCCESS)

# Benchmarks
add_executable(vecmat_benchmarks
        bench_main.c
        ${_vecmat_generated_dir}/vecmat_module_register.c
        bench_vector_float.c
        bench_matrix_float.c
        bench_mat3_vec3.c
        bench_quaternion.c
        bench_gemm.c
        bench_array.c
        bench_device.c
        bench_periodic.c
        bench_reduce.c
        ${VECMAT_MODULE_BENCH_SOURCES}
)
if(VECMAT_USE_F64)
    target_compile_definitions(vecmat_benchmarks PRIVATE VECMAT_USE_F64)
endif()
if(VECMAT_RUNTIME_DISPATCH)
    target_compile_definitions(vecmat_benchmarks PRIVATE VECMAT_RUNTIME_DISPATCH)
endif()

if(MSVC)
    target_link_libraries(vecmat_benchmarks PRIVATE vecmat_static)
else()
    target_link_libraries(vecmat_benchmarks PRIVATE vecmat_static m)
endif()
