add_executable(hector_bench flat_index_bench.cpp distance_kernel_bench.cpp)
target_link_libraries(hector_bench PRIVATE hector_index hector_distance hector_common benchmark::benchmark_main)
hector_target_defaults(hector_bench)

set(bench_smoke "${CMAKE_CURRENT_SOURCE_DIR}/bench_smoke.cmake")
add_test(NAME BenchSmokeTest.DistanceKernel
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_filter=^BM_DistanceKernel/dim:128/;--benchmark_min_time=1x"
    "-DREQUIRE=kernel:0 +[0-9.]+ ns;kernel:1 +[0-9.]+ ns;kernel:2 +[0-9.]+ ns"
    -P "${bench_smoke}")
add_test(NAME BenchSmokeTest.DistanceKernelCaseCount
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_list_tests=true"
    "-DREQUIRE=BM_DistanceKernel/dim:4096/metric:1/kernel:2"
    "-DCOUNT_REGEX=^BM_DistanceKernel/" -DCOUNT=30 -P "${bench_smoke}")

add_test(NAME BenchSmokeTest.ScriptRejectsEmptyMatch
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_filter=^NoSuchBenchmark$" -P "${bench_smoke}")
set_tests_properties(BenchSmokeTest.ScriptRejectsEmptyMatch PROPERTIES
  PASS_REGULAR_EXPRESSION "bench_smoke: forbidden 'Failed to match'")

add_test(NAME BenchSmokeTest.ScriptRejectsNonZeroExit
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_filter=^BM_DistanceKernel/dim:128/metric:0/kernel:0$;--benchmark_min_time=1x;--benchmark_out=/nonexistent_dir/x.json"
    -P "${bench_smoke}")
set_tests_properties(BenchSmokeTest.ScriptRejectsNonZeroExit PROPERTIES
  PASS_REGULAR_EXPRESSION "bench_smoke: exit code 1")

foreach(kernel IN ITEMS 0 1 2)
  list(APPEND flat_throughput "rows:10000/dim:128/kernel:${kernel}[^\n]*items_per_second")
  list(APPEND flat_cases
    "BM_FlatSearch/rows:10000/dim:128/kernel:${kernel}\n"
    "BM_FlatSearch/rows:100000/dim:128/kernel:${kernel}\n"
    "BM_FlatSearch/rows:100000/dim:768/kernel:${kernel}\n")
endforeach()
add_test(NAME BenchSmokeTest.FlatSearch
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_filter=^BM_FlatSearch/rows:10000/;--benchmark_min_time=1x"
    "-DREQUIRE=${flat_throughput}" -P "${bench_smoke}")
add_test(NAME BenchSmokeTest.FlatSearchCaseCount
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_list_tests=true" "-DREQUIRE=${flat_cases}"
    "-DFORBID=BM_FlatSearch/rows:1000/"
    "-DCOUNT_REGEX=^BM_FlatSearch/" -DCOUNT=9 -P "${bench_smoke}")
add_test(NAME BenchSmokeTest.ListsAllCases
  COMMAND "${CMAKE_COMMAND}" "-DBENCH=$<TARGET_FILE:hector_bench>"
    "-DARGS=--benchmark_list_tests=true"
    "-DCOUNT_REGEX=^BM_" -DCOUNT=39 -P "${bench_smoke}")

add_library(hector_eval_io STATIC)
target_sources(hector_eval_io
    PUBLIC FILE_SET CXX_MODULES FILES eval_io.cppm
    PRIVATE eval_io_impl.cpp)
target_link_libraries(hector_eval_io PUBLIC absl::status absl::statusor)
hector_target_defaults(hector_eval_io)

add_executable(hector_eval_tests eval_io_test.cpp)
target_link_libraries(hector_eval_tests PRIVATE hector_eval_io GTest::gtest_main)
hector_target_defaults(hector_eval_tests)
include(GoogleTest)
gtest_discover_tests(hector_eval_tests)

add_executable(hector_eval hector_eval.cpp)
target_link_libraries(hector_eval PRIVATE hector_eval_io hector_common hector_distance hector_index)
hector_target_defaults(hector_eval)

foreach(case IN ITEMS SynthGtRun Parallel Quant KernelFlag CosineMetric CheckSubcommand RejectsMissingFile)
  add_test(NAME EvalSmokeTest.${case}
    COMMAND "${CMAKE_COMMAND}" "-DEVAL=$<TARGET_FILE:hector_eval>" "-DCASE=${case}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/eval_smoke.cmake")
endforeach()
set_tests_properties(EvalSmokeTest.RejectsMissingFile PROPERTIES
    PASS_REGULAR_EXPRESSION "hector_eval: .*eval_smoke: exit code 1")
