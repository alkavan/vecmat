# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause
#
# cmake -DVECMAT_SOURCE_DIR=<src> -P test/run_module_tests.cmake
#
# Outside default vecmat_tests. Loads generic fixtures only.

if(NOT VECMAT_SOURCE_DIR)
    message(FATAL_ERROR "VECMAT_SOURCE_DIR is required")
endif()

set(vecmat_source_dir "${VECMAT_SOURCE_DIR}")
set(fixture_modules_dir "${vecmat_source_dir}/test/module_fixtures/modules")
set(work_dir "${vecmat_source_dir}/build-module-tests")
file(REMOVE_RECURSE "${work_dir}")
file(MAKE_DIRECTORY "${work_dir}")

function(vecmat_configure log_var build_dir)
    execute_process(
        COMMAND ${CMAKE_COMMAND} -S "${vecmat_source_dir}" -B "${build_dir}"
                -DCMAKE_BUILD_TYPE=Release
                -DVECMAT_INSTALL=OFF
                -DVECMAT_BUILD_TESTS=OFF
                ${ARGN}
        RESULT_VARIABLE configure_result
        OUTPUT_VARIABLE configure_stdout
        ERROR_VARIABLE configure_stderr)
    set(configure_log "${configure_stdout}\n${configure_stderr}")
    set(${log_var} "${configure_log}" PARENT_SCOPE)
    set(${log_var}_RESULT "${configure_result}" PARENT_SCOPE)
endfunction()

function(vecmat_expect_ok case_name configure_log configure_result)
    if(NOT configure_result EQUAL 0)
        message(FATAL_ERROR "${case_name} configure failed:\n${configure_log}")
    endif()
endfunction()

function(vecmat_expect_fail case_name configure_log configure_result)
    if(configure_result EQUAL 0)
        message(FATAL_ERROR "${case_name} configure should have failed:\n${configure_log}")
    endif()
endfunction()

function(vecmat_expect_match case_name configure_log pattern)
    if(NOT configure_log MATCHES "${pattern}")
        message(FATAL_ERROR "${case_name} missing /${pattern}/ in:\n${configure_log}")
    endif()
endfunction()

# Path set, modules empty: current loader still loads nothing.
execute_process(
    COMMAND ${CMAKE_COMMAND} -S "${vecmat_source_dir}/test/module_fixtures/path_only"
            -B "${work_dir}/path-only"
            -DCMAKE_BUILD_TYPE=Release
            -DVECMAT_SOURCE_DIR=${vecmat_source_dir}
            -DVECMAT_FIXTURE_MODULES=${fixture_modules_dir}
    RESULT_VARIABLE path_only_configure_result
    OUTPUT_VARIABLE path_only_configure_stdout
    ERROR_VARIABLE path_only_configure_stderr)
if(NOT path_only_configure_result EQUAL 0)
    message(FATAL_ERROR
        "path-only configure failed:\n${path_only_configure_stdout}\n${path_only_configure_stderr}")
endif()
execute_process(
    COMMAND ${CMAKE_COMMAND} --build "${work_dir}/path-only" --config Release
            --target path_only
    RESULT_VARIABLE path_only_build_result
    OUTPUT_VARIABLE path_only_build_stdout
    ERROR_VARIABLE path_only_build_stderr)
if(path_only_build_result EQUAL 0)
    message(FATAL_ERROR
        "path with empty VECMAT_MODULES loaded example/feature")
endif()

# Named unknown module fails.
vecmat_configure(unknown_log "${work_dir}/unknown"
    -DVECMAT_MODULES=example/missing
    "-DVECMAT_MODULES_PATH=${fixture_modules_dir}")
vecmat_expect_fail("unknown" "${unknown_log}" "${unknown_log_RESULT}")
vecmat_expect_match("unknown" "${unknown_log}" "Unknown Vecmat module 'example/missing'")

# Last path component fp16 enables the core width.
vecmat_configure(named_fp16_log "${work_dir}/named-fp16"
    -DVECMAT_MODULES=example/fp16
    "-DVECMAT_MODULES_PATH=${fixture_modules_dir}"
    -DVECMAT_ENABLE_FP16=OFF)
vecmat_expect_ok("named-fp16" "${named_fp16_log}" "${named_fp16_log_RESULT}")

# Consumer add_subdirectory: CMAKE_SOURCE_DIR is the consumer, not Vecmat.
set(consumer_source_dir "${work_dir}/consumer-src")
file(MAKE_DIRECTORY "${consumer_source_dir}")
file(COPY "${vecmat_source_dir}/test/module_fixtures/consumer/" DESTINATION "${consumer_source_dir}")
execute_process(
    COMMAND ${CMAKE_COMMAND} -S "${consumer_source_dir}" -B "${work_dir}/consumer"
            -DCMAKE_BUILD_TYPE=Release
            -DVECMAT_SOURCE_DIR=${vecmat_source_dir}
            -DVECMAT_FIXTURE_MODULES=${fixture_modules_dir}
    RESULT_VARIABLE consumer_configure_result
    OUTPUT_VARIABLE consumer_configure_stdout
    ERROR_VARIABLE consumer_configure_stderr)
set(consumer_configure_log "${consumer_configure_stdout}\n${consumer_configure_stderr}")
if(NOT consumer_configure_result EQUAL 0)
    message(FATAL_ERROR "consumer configure failed:\n${consumer_configure_log}")
endif()

execute_process(
    COMMAND ${CMAKE_COMMAND} --build "${work_dir}/consumer" --config Release --parallel
            --target vecmat_module_consumer
    RESULT_VARIABLE consumer_build_result
    OUTPUT_VARIABLE consumer_build_stdout
    ERROR_VARIABLE consumer_build_stderr)
if(NOT consumer_build_result EQUAL 0)
    message(FATAL_ERROR
        "consumer build failed:\n${consumer_build_stdout}\n${consumer_build_stderr}")
endif()

if(WIN32)
    set(consumer_binary "${work_dir}/consumer/Release/vecmat_module_consumer.exe")
    if(NOT EXISTS "${consumer_binary}")
        set(consumer_binary "${work_dir}/consumer/vecmat_module_consumer.exe")
    endif()
else()
    set(consumer_binary "${work_dir}/consumer/vecmat_module_consumer")
endif()

execute_process(
    COMMAND "${consumer_binary}"
    RESULT_VARIABLE consumer_run_result
    OUTPUT_VARIABLE consumer_run_stdout
    ERROR_VARIABLE consumer_run_stderr)
if(NOT consumer_run_result EQUAL 0)
    message(FATAL_ERROR
        "consumer run failed:\n${consumer_run_stdout}\n${consumer_run_stderr}")
endif()

message(STATUS "Vecmat module integration tests passed")
