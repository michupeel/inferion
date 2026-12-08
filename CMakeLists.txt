cmake_minimum_required(VERSION 3.18)
project(Inferion VERSION 0.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# CUDA architecture: use user-provided value or default to SM86 (RTX 3090)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86")
endif()

message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

# Exclude upstream reference directories from build
list(APPEND CMAKE_IGNORE_PATH "${CMAKE_SOURCE_DIR}/qwengine" "${CMAKE_SOURCE_DIR}/Strata")

# Include paths
include_directories(${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)

# Smoke test
add_executable(sm86_smoke tests/smoke/sm86_smoke.cu)
set_target_properties(sm86_smoke PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# Kernel Lab benchmark (FP16 GEMV vertical slice)
add_executable(kernel_lab_fp16 benchmarks/kernels/kernel_lab_fp16.cu)
set_target_properties(kernel_lab_fp16 PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(kernel_lab_fp16 PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Quantized Kernel Lab benchmark (all formats)
add_executable(kernel_lab_quantized benchmarks/kernels/kernel_lab_quantized.cu)
set_target_properties(kernel_lab_quantized PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(kernel_lab_quantized PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Kernel Lab diagnostic (correctness isolation: sentinel buffers, CPU references,
# both warp and unfused variants for all five quantization formats)
add_executable(kernel_lab_diagnostic benchmarks/kernels/kernel_lab_diagnostic.cu)
set_target_properties(kernel_lab_diagnostic PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(kernel_lab_diagnostic PRIVATE ${CMAKE_SOURCE_DIR}/src)

# CPU tests use CUDA's inline half conversions, with no CUDA runtime linkage.
enable_testing()
function(add_cpu_test target source)
    add_executable(${target} ${source})
    target_compile_definitions(${target} PRIVATE INFERION_CPU_ONLY_KERNELS=1)
    target_include_directories(${target} PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    add_test(NAME ${target} COMMAND ${target})
endfunction()

add_cpu_test(test_quant_standalone tests/quantization/test_quant_standalone.cpp)
add_cpu_test(test_quant_formats tests/quantization/test_quant_formats.cpp)
add_cpu_test(test_q8_0 tests/quantization/test_q8_0.cpp)
add_cpu_test(test_fixture_generators tests/quantization/test_fixture_generators.cpp)
add_cpu_test(test_phase5f_fixtures tests/quantization/test_phase5f_fixtures.cpp)
add_cpu_test(test_ggml_reference tests/quantization/test_ggml_reference.cpp)
add_cpu_test(test_numerical_correctness tests/unit/test_numerical_correctness.cpp)
add_cpu_test(test_half_dot_product tests/quantization/test_half_dot_product.cpp)
add_test(NAME kernel_lab_diagnostic_cpu COMMAND kernel_lab_diagnostic --cpu-only)
add_test(NAME quantized_rounding_audit COMMAND kernel_lab_quantized --cpu-rounding-audit --profile quick)

add_test(NAME quantized_fixture_bytes
    COMMAND ${CMAKE_COMMAND}
        -DBIN_DIR=$<TARGET_FILE_DIR:kernel_lab_diagnostic>
        -DOUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -DEXE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompareQuantizedFixtures.cmake
)

include(cmake/StrataQ4Lite.cmake)
include(cmake/StrataQwen4Gguf.cmake)
include(cmake/StrataMmvq.cmake)
