# An isolated build of Strata's complete Qwen4 engine. No source rewriting,
# downloads, installation steps, model loading, or CUDA execution during build.
option(INFERION_ENABLE_STRATA_Q4LITE "Build pinned Strata Qwen4 inference for SM86" OFF)
include("${CMAKE_CURRENT_LIST_DIR}/StrataPinned.cmake")

if(INFERION_ENABLE_STRATA_Q4LITE)
    inferion_require_strata()
    include(ExternalProject)
    set(q4lite_build "${CMAKE_BINARY_DIR}/strata-q4lite")
    set(q4lite_bin "${q4lite_build}")
    if(CMAKE_CONFIGURATION_TYPES)
        string(APPEND q4lite_bin "/Release")
    endif()
    ExternalProject_Add(inferion_strata_q4lite
        SOURCE_DIR "${INFERION_STRATA_SOURCE_DIR}/engine/src/q4lite"
        BINARY_DIR "${q4lite_build}"
        CMAKE_ARGS
            "-DCMAKE_BUILD_TYPE=Release"
            "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}"
            "-DCMAKE_CUDA_FLAGS=${CMAKE_CUDA_FLAGS}"
            "-DQ4LITE_CUDA_ARCH=86"
            "-DQ4LITE_VENDORED_ZSTD=ON"
            "-DCMAKE_PROJECT_strata_q4lite_INCLUDE=${CMAKE_CURRENT_LIST_DIR}/StrataQ4LiteTests.cmake"
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config Release --target strata-q4-lite strata_q4_codec_test strata_reader_layout_test --parallel 4
        INSTALL_COMMAND ""
        BUILD_ALWAYS ON
    )
    add_test(NAME strata_q4_codec
        COMMAND "${q4lite_bin}/strata_q4_codec_test${CMAKE_EXECUTABLE_SUFFIX}"
                "${INFERION_STRATA_SOURCE_DIR}/engine/tests/q4lite/data/golden_codec.bin")
    add_test(NAME strata_reader_layout
        COMMAND "${q4lite_bin}/strata_reader_layout_test${CMAKE_EXECUTABLE_SUFFIX}")
    add_test(NAME strata_q4lite_version
        COMMAND "${q4lite_bin}/strata-q4-lite${CMAKE_EXECUTABLE_SUFFIX}" --version)
    if(WIN32)
        get_filename_component(q4lite_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        set_tests_properties(strata_q4lite_version PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${q4lite_cuda_bin}")
    endif()
endif()
