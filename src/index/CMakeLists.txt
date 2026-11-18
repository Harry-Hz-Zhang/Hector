# hector_index：Flat 稠密与稀疏索引、距离函数、索引工厂。只依赖 hector_common。
add_library(hector_index STATIC
  flat_index.cc
  flat_sparse_index.cc
  index_factory.cc
  metric.cc
  metric_autovec.cc
  metric_neon.cc)
target_link_libraries(hector_index PUBLIC hector_common)
hector_target_defaults(hector_index)
