foreach(target IN ITEMS test_fixture_generators kernel_lab_diagnostic kernel_lab_quantized)
    execute_process(
        COMMAND "${BIN_DIR}/${target}${EXE_SUFFIX}" --write-fixtures "${OUT_DIR}/${target}-fixtures.bin"
        RESULT_VARIABLE result
    )
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "${target} fixture export failed: ${result}")
    endif()
endforeach()

foreach(target IN ITEMS kernel_lab_diagnostic kernel_lab_quantized)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E compare_files
                "${OUT_DIR}/test_fixture_generators-fixtures.bin" "${OUT_DIR}/${target}-fixtures.bin"
        RESULT_VARIABLE result
    )
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "${target} fixture bytes differ from the CPU test")
    endif()
endforeach()
