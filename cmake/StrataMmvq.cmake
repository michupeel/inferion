# Build the upstream module in place so Git provenance and the original notices
# remain with its sources. This build never touches a production installation.
option(INFERION_STRATA_MMVQ "Build the pinned Strata SM86 quantized backend" OFF)
if(NOT INFERION_STRATA_MMVQ)
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/StrataPinned.cmake")
inferion_require_strata()

# Reject stray headers that could shadow pinned sources during compilation.
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${INFERION_STRATA_SOURCE_DIR}" status --porcelain --untracked-files=all
    -- LICENSE notices engine/include/strata engine/src/kernels/cuda engine/third_party/ggml engine/src/kernels/mmvq_multi_parity.cpp engine/src/kernels/mmvq_il_parity.cpp
    RESULT_VARIABLE checkout_status OUTPUT_VARIABLE checkout_changes OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT checkout_status STREQUAL "0" OR checkout_changes)
    message(FATAL_ERROR "The pinned Strata MMVQ sources and notices must be clean")
endif()

find_package(CUDAToolkit REQUIRED)
set(strata_engine "${INFERION_STRATA_SOURCE_DIR}/engine")
set(strata_cuda "${strata_engine}/src/kernels/cuda")
set(strata_mmvq "${strata_cuda}/native_mmvq.cu")
add_library(inferion_strata_mmvq STATIC
    "${strata_mmvq}"
    "${strata_cuda}/dense_i8_tc.cu"
    "${strata_cuda}/iq_kernels.cu"
    "${strata_cuda}/rdna_mmvq.cu"
    "${strata_cuda}/nvfp4_decode_sm120_absent.cpp"
    "${PROJECT_SOURCE_DIR}/src/upstream/strata_mmvq.cpp"
)
set_source_files_properties("${strata_mmvq}" PROPERTIES COMPILE_OPTIONS "--use_fast_math")
set_target_properties(inferion_strata_mmvq PROPERTIES CUDA_ARCHITECTURES 86 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Static)
target_compile_definitions(inferion_strata_mmvq PRIVATE STRATA_VERIFY_MAX_T=8)
target_include_directories(inferion_strata_mmvq PRIVATE "${strata_engine}/include" "${strata_engine}/third_party/ggml")
target_link_libraries(inferion_strata_mmvq PUBLIC CUDA::cudart_static PRIVATE ${CMAKE_DL_LIBS})

foreach(parity IN ITEMS mmvq_multi mmvq_il)
    add_executable(strata_${parity}_parity "${strata_engine}/src/kernels/${parity}_parity.cpp")
    target_include_directories(strata_${parity}_parity PRIVATE "${strata_engine}/include")
    target_link_libraries(strata_${parity}_parity PRIVATE inferion_strata_mmvq)
endforeach()

add_executable(validate_strata_mmvq "${PROJECT_SOURCE_DIR}/tests/upstream/validate_strata_mmvq.cpp")
target_compile_definitions(validate_strata_mmvq PRIVATE INFERION_CPU_ONLY_KERNELS=1)
target_link_libraries(validate_strata_mmvq PRIVATE inferion_strata_mmvq)
add_test(NAME strata_mmvq_host_contract COMMAND validate_strata_mmvq --cpu-only)
