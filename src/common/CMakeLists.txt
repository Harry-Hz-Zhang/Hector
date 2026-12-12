add_library(hector_common STATIC)
target_sources(hector_common
    PUBLIC FILE_SET CXX_MODULES FILES
        common.cppm
        bitmap.cppm
        byte_stream.cppm
        types.cppm
    PRIVATE
        bitmap_impl.cpp
        byte_stream_impl.cpp
        concurrent_bitmap_impl.cpp
        row_filter_impl.cpp
        types_impl.cpp)
target_link_libraries(hector_common PUBLIC absl::status absl::statusor)
hector_target_defaults(hector_common)
