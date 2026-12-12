target_sources(hector_server_tests PRIVATE
    hectord_cli_test.cpp
    proto_convert_test.cpp
    service_integration_test.cpp
    status_convert_test.cpp)

# HectordCliTest 以子进程方式启动 hectord，先保证它已构建。
add_dependencies(hector_server_tests hectord)
target_compile_definitions(hector_server_tests PRIVATE
  "HECTORD_PATH=\"$<TARGET_FILE:hectord>\"")
