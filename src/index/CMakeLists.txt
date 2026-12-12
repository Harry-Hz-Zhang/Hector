add_library(hector_index STATIC)
target_sources(hector_index
    PUBLIC FILE_SET CXX_MODULES FILES
        index.cppm
        api.cppm
        inverted.cppm
        hnsw/hnsw.cppm
    PRIVATE FILE_SET index_private TYPE CXX_MODULES FILES top_k.cppm hnsw/int8.cppm
    PRIVATE
        flat_index_impl.cpp
        hnsw/hnsw_impl.cpp
        flat_sparse_index_impl.cpp
        inverted_impl.cpp
        index_factory_impl.cpp)
target_link_libraries(hector_index PUBLIC hector_common hector_distance)
hector_target_defaults(hector_index)
