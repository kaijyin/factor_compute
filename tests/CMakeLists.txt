find_package(GTest CONFIG REQUIRED)

add_executable(basic_test basic_test.cpp)
target_link_libraries(basic_test PRIVATE factor_compute)

add_executable(cereal_test cereal_test.cpp)
target_link_libraries(cereal_test PRIVATE factor_compute GTest::gtest_main)

add_executable(rank_red_black_tree_test rank_red_black_tree_test.cpp)
target_link_libraries(
    rank_red_black_tree_test PRIVATE factor_compute GTest::gtest_main)

add_executable(basic_gtest basic_gtest.cpp)
target_link_libraries(basic_gtest PRIVATE factor_compute GTest::gtest_main)

add_executable(vector_buffer_test vector_buffer_test.cpp)
target_link_libraries(vector_buffer_test PRIVATE factor_compute GTest::gtest_main)

add_executable(ts_op_test ts_op_test.cpp)
target_link_libraries(ts_op_test PRIVATE factor_compute GTest::gtest_main)

add_executable(math_test math_test.cpp)
target_link_libraries(math_test PRIVATE factor_compute GTest::gtest_main)

add_executable(ad_op_test ad_op_test.cpp)
target_link_libraries(ad_op_test PRIVATE factor_compute GTest::gtest_main)

add_executable(checkpoint_test checkpoint_test.cpp)
target_link_libraries(checkpoint_test PRIVATE factor_compute GTest::gtest_main)

add_executable(span_api_test span_api_test.cpp)
target_link_libraries(span_api_test PRIVATE factor_compute GTest::gtest_main)

add_executable(factor_graph_test factor_graph_test.cpp)
target_link_libraries(factor_graph_test PRIVATE factor_compute GTest::gtest_main)

add_executable(
    subgraph_partitioner_test
    graph_partition/subgraph_partitioner_test.cpp)
target_link_libraries(
    subgraph_partitioner_test PRIVATE factor_compute GTest::gtest_main)

add_executable(thread_pool_test thread_pool_test.cpp)
target_link_libraries(thread_pool_test PRIVATE factor_compute GTest::gtest_main)

add_executable(simd_kernel_test simd_kernel_test.cpp)
target_link_libraries(simd_kernel_test PRIVATE factor_compute GTest::gtest_main)
