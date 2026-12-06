# Build the pinned upstream Qwen4 GGUF program without altering its sources.
option(INFERION_ENABLE_STRATA_QWEN4_GGUF "Build pinned Strata Qwen4 GGUF inference for SM86" OFF)
include("${CMAKE_CURRENT_LIST_DIR}/StrataPinned.cmake")

if(INFERION_ENABLE_STRATA_QWEN4_GGUF)
    inferion_require_strata()
    include(ExternalProject)
    set(qwen4_gguf_build "${CMAKE_BINARY_DIR}/strata-qwen4-gguf")
    set(qwen4_gguf_bin "${qwen4_gguf_build}")
    if(CMAKE_CONFIGURATION_TYPES)
        string(APPEND qwen4_gguf_bin "/Release")
    endif()
    ExternalProject_Add(inferion_strata_qwen4_gguf
        SOURCE_DIR "${INFERION_STRATA_SOURCE_DIR}/engine"
        BINARY_DIR "${qwen4_gguf_build}"
        CMAKE_ARGS
            "-DCMAKE_BUILD_TYPE=Release"
            "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}"
            "-DCMAKE_CUDA_FLAGS=${CMAKE_CUDA_FLAGS}"
            "-DCMAKE_CUDA_ARCHITECTURES=86"
            "-DSTRATA_GEOMETRY=q4_lite"
            "-DSTRATA_ENABLE_CUDA=ON"
            "-DSTRATA_BUILD_TESTS=OFF"
            "-DSTRATA_BUILD_INKLING=OFF"
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config Release --target strata --parallel 2
        INSTALL_COMMAND ""
        BUILD_ALWAYS ON
    )
    add_test(NAME strata_qwen4_gguf_geometry
        COMMAND "${qwen4_gguf_bin}/strata${CMAKE_EXECUTABLE_SUFFIX}" --geometry)
    set_tests_properties(strata_qwen4_gguf_geometry PROPERTIES PASS_REGULAR_EXPRESSION "^q4_lite")
    if(WIN32)
        get_filename_component(qwen4_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        set_tests_properties(strata_qwen4_gguf_geometry PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${qwen4_cuda_bin}")
    endif()
endif()
