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

# Quantization format tests (CPU-only, no CUDA required for execution)
add_executable(test_quant_standalone tests/quantization/test_quant_standalone.cpp)
set_target_properties(test_quant_standalone PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(test_quant_standalone PRIVATE 
    ${CMAKE_SOURCE_DIR}/include 
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}
)