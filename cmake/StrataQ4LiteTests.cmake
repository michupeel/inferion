# Loaded by the upstream q4lite project. Register the real upstream host tests
# after q4lite_core is defined, keeping the source checkout unchanged.
function(inferion_add_q4lite_host_tests)
    get_filename_component(engine "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
    add_executable(strata_q4_codec_test
        "${engine}/tests/q4lite/q4_codec_test.cpp"
        "${engine}/src/ling32/ling32_cpu_expert.cpp")
    target_include_directories(strata_q4_codec_test PRIVATE
        "${engine}/src/ling32" "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(strata_q4_codec_test PRIVATE q4lite_core)

    add_executable(strata_reader_layout_test "${engine}/tests/quant/strata_reader_layout_test.cpp")
    target_link_libraries(strata_reader_layout_test PRIVATE q4lite_core)
endfunction()

cmake_language(DEFER CALL inferion_add_q4lite_host_tests)
