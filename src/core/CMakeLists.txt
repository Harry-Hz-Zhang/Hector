add_library(hector_core STATIC)
target_sources(hector_core
    PUBLIC FILE_SET CXX_MODULES FILES
        core.cppm
        api.cppm
        columns.cppm
        query.cppm
        table.cppm
        wal_codec.cppm
    PRIVATE
        column_store_impl.cpp
        database_impl.cpp
        engine_impl.cpp
        filter_impl.cpp
        fusion_impl.cpp
        schema_impl.cpp
        snapshot_impl.cpp
        table_impl.cpp
        wal_codec_impl.cpp)
target_link_libraries(hector_core PUBLIC hector_index hector_storage hector_common absl::flat_hash_map
    PRIVATE hector_distance absl::flat_hash_set absl::strings spdlog::spdlog)
hector_target_defaults(hector_core)
