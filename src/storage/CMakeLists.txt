add_library(hector_storage STATIC)
target_sources(hector_storage
    PUBLIC FILE_SET CXX_MODULES FILES
        storage.cppm
        byte_io.cppm
    PRIVATE
        byte_io_impl.cpp
        file_wal_impl.cpp)
target_link_libraries(hector_storage PUBLIC hector_common
    PRIVATE absl::crc32c absl::strings spdlog::spdlog)
hector_target_defaults(hector_storage)
