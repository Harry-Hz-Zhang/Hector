add_library(hector_distance STATIC)
target_sources(hector_distance
    PUBLIC FILE_SET CXX_MODULES FILES
        distance.cppm
    PRIVATE
        metric_autovec_impl.cpp
        metric_impl.cpp
        metric_neon_impl.cpp)
target_link_libraries(hector_distance PUBLIC hector_common)
hector_target_defaults(hector_distance)
