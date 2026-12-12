message("Including the following salac's components to the build:")
add_subdirectory(./llvm2llvm)
    message("  llvm2llvm")
add_subdirectory(./llvm2sala)
    message("  llvm2sala")
add_subdirectory(./optimizer)
    message("  optimizer")
add_subdirectory(./sala2sala)
    message("  sala2sala")

if(BUILD_TESTING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME salac-aligned-alloc
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/aligned_alloc.py"
                "$<TARGET_FILE:llvm2sala>" "$<TARGET_FILE:sala2sala>")
        add_test(NAME salac-entry-aware
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/entry_aware/entry_aware.py"
                "$<TARGET_FILE:llvm2sala>")
    endif()
endif()

if(DEFINED BINSALAC_INSTALL_DIR)
    install(PROGRAMS
        "./salac.py"
        DESTINATION "${BINSALAC_INSTALL_DIR}")
    install(FILES
        "./README.md"
        "./LICENSE.txt"
        DESTINATION "${BINSALAC_INSTALL_DIR}")
endif(DEFINED BINSALAC_INSTALL_DIR)
