# 生成的 gRPC 头只进入普通翻译单元。
add_library(hector_server STATIC hector_service.cpp proto_convert.cpp status_convert.cpp)
target_include_directories(hector_server PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(hector_server
    PUBLIC hector_core hector_common hector_proto
    PRIVATE absl::strings spdlog::spdlog)
hector_target_defaults(hector_server)

add_executable(hectord main.cpp)
target_link_libraries(hectord PRIVATE hector_server absl::flags absl::flags_parse absl::flags_usage spdlog::spdlog)
hector_target_defaults(hectord)
