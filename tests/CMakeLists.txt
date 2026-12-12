include(GoogleTest)

add_executable(hector_tests)
target_link_libraries(hector_tests PRIVATE
    hector_core hector_index hector_storage hector_distance hector_common
    GTest::gtest_main GTest::gmock spdlog::spdlog)
hector_target_defaults(hector_tests)

add_executable(hector_server_tests)
target_link_libraries(hector_server_tests PRIVATE hector_server GTest::gtest_main GTest::gmock spdlog::spdlog)
hector_target_defaults(hector_server_tests)

add_subdirectory(build)
add_subdirectory(common)
add_subdirectory(distance)
add_subdirectory(index)
add_subdirectory(storage)
add_subdirectory(core)
add_subdirectory(server)

gtest_discover_tests(hector_tests)
gtest_discover_tests(hector_server_tests)
