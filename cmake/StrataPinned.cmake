include_guard(GLOBAL)

set(INFERION_STRATA_SOURCE_DIR "${CMAKE_SOURCE_DIR}/Strata" CACHE PATH "Pinned Strata checkout")

function(inferion_require_strata)
    find_package(Git REQUIRED)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${INFERION_STRATA_SOURCE_DIR}" rev-parse HEAD
                    OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE status)
    if(NOT status STREQUAL "0" OR NOT revision STREQUAL "a653051aedbb93dd99473d8bbc6ad23461bb65f6")
        message(FATAL_ERROR "Set INFERION_STRATA_SOURCE_DIR to Strata checkout a653051aedbb93dd99473d8bbc6ad23461bb65f6")
    endif()
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${INFERION_STRATA_SOURCE_DIR}" diff --quiet HEAD --
                    RESULT_VARIABLE status)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "Tracked files in the pinned Strata checkout must match HEAD")
    endif()
endfunction()
