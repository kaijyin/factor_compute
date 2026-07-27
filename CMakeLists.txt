cmake_minimum_required(VERSION 3.23)

# 这个需要放在Project之前
set(CMAKE_C_COMPILER gcc)
set(CMAKE_CXX_COMPILER g++)

# 项目信息
project(FactorTreeProject)


# 代码提示
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 设置默认构建类型为 Release (如果未指定)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# std::span is part of the public FactorTree API.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)

# 通用选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-extra -Wno-maybe-uninitialized -Wno-unused-parameter -Wno-sign-compare -Wno-unused-local-typedefs -Wno-dangling-else -Wno-dev")
# Debug 模式选项
set(CMAKE_CXX_FLAGS_DEBUG "-Og -g")
# Release 模式选项 启动O3+native优化
set(CMAKE_CXX_FLAGS_RELEASE
    "-O3 -DNDEBUG -march=native -mprefer-vector-width=256")

option(FACTOR_OPERATOR_ALWAYS_INLINE
       "Force operator Update methods to inline into Execute" ON)
option(FACTOR_COMPUTE_WITH_ORTOOLS
       "Enable OR-Tools CP-SAT subgraph partitioning" ON)

# Conan 提供所有第三方依赖及其传递依赖（例如 xtensor 所需的 xtl）。
find_package(cereal CONFIG REQUIRED)
find_package(xtensor CONFIG REQUIRED)
find_package(xsimd CONFIG REQUIRED)
if(FACTOR_COMPUTE_WITH_ORTOOLS)
    find_package(ortools CONFIG QUIET)
    if(NOT TARGET ortools::ortools)
        include(FetchContent)

        # Only CP-SAT is needed. Disable unrelated OR-Tools components to
        # shorten the source build and avoid unnecessary dependencies.
        set(BUILD_DEPS ON CACHE BOOL "" FORCE)
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
        set(BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
        set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(BUILD_FLATZINC OFF CACHE BOOL "" FORCE)
        # v9.14's CMake files require MathOpt's generated protobuf targets
        # when the built-in Gurobi dynamic-loader support is present.
        set(BUILD_MATH_OPT ON CACHE BOOL "" FORCE)
        set(USE_COINOR OFF CACHE BOOL "" FORCE)
        # OR-Tools v9.14 documents disabling these two dynamic-loader
        # backends as unsupported, even when only CP-SAT is consumed.
        set(USE_GUROBI ON CACHE BOOL "" FORCE)
        set(USE_HIGHS OFF CACHE BOOL "" FORCE)
        set(USE_PDLP OFF CACHE BOOL "" FORCE)
        set(USE_SCIP OFF CACHE BOOL "" FORCE)
        set(USE_XPRESS ON CACHE BOOL "" FORCE)

        # OR-Tools v9.15 requires CMake 3.24. v9.14 supports the project's
        # CMake 3.23 baseline and provides the CP-SAT APIs used here.
        FetchContent_Declare(
            ortools
            URL
                https://github.com/google/or-tools/archive/refs/tags/v9.14.tar.gz
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(ortools)
    endif()
endif()

# 添加源文件
set(SOURCES
    src/executor.cpp
    src/factor_graph.cpp
    src/factor_tree.cpp
    src/graph_partition/subgraph_partitioner.cpp
    src/utils/factor_utils.cpp
    src/utils/thread_pool.cpp
)
if(FACTOR_COMPUTE_WITH_ORTOOLS)
    list(APPEND SOURCES
        src/graph_partition/cp_sat_subgraph_partitioner.cpp)
else()
    list(APPEND SOURCES
        src/graph_partition/fallback_subgraph_partitioner.cpp)
endif()

add_library(FactorTree STATIC ${SOURCES})
target_compile_features(FactorTree PUBLIC cxx_std_20)
target_include_directories(FactorTree PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/factor_tree>)
target_compile_definitions(FactorTree PUBLIC
    FACTOR_OPERATOR_ALWAYS_INLINE=$<BOOL:${FACTOR_OPERATOR_ALWAYS_INLINE}>)
target_link_libraries(FactorTree PUBLIC cereal::cereal xtensor)
if(FACTOR_COMPUTE_WITH_ORTOOLS)
    target_link_libraries(FactorTree PRIVATE ortools::ortools)
endif()

# 设置位置无关代码，这样静态库可以被链接到共享库中
set_target_properties(FactorTree PROPERTIES POSITION_INDEPENDENT_CODE ON)


# 创建一个包含所有依赖的合并静态库
add_custom_target(FactorTree_merged ALL
    COMMAND ${CMAKE_AR} -x $<TARGET_FILE:FactorTree>
    COMMAND ${CMAKE_AR} -qcs libFactorTree_merged.a *.o
    COMMAND ${CMAKE_COMMAND} -E remove *.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS FactorTree
    COMMENT "Creating merged static library"
)

# 添加选项控制是否构建Python库
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)
option(BUILD_TESTS "Build test programs" ON)
option(BUILD_BENCHMARKS "Build benchmark programs" ON)

if(BUILD_PYTHON_BINDINGS)
    find_package(pybind11 CONFIG REQUIRED)
    # 尝试查找Python解释器，如果没找到则使用默认路径
    find_package(Python COMPONENTS Interpreter QUIET)

    if(NOT Python_FOUND)
        message(STATUS "Python package not found, using default paths")
        # 设置默认Python路径
        set(Python_EXECUTABLE "/usr/bin/python")
    endif()

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")"
        OUTPUT_VARIABLE PYTHON_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
     )

    # 手动设置Python包安装路径
    if(CMAKE_INSTALL_PREFIX STREQUAL "/usr/local" OR CMAKE_INSTALL_PREFIX STREQUAL "/usr")
        # 系统级安装 - 尝试获取系统Python路径，如果失败则使用默认路径
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import site; print(site.getsitepackages()[0])"
            OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE PYTHON_SITE_RESULT
        )
        # 如果获取site-packages失败，使用默认路径
        if(NOT PYTHON_SITE_RESULT EQUAL 0 OR NOT PYTHON_SITE_PACKAGES)
            set(PYTHON_SITE_PACKAGES "/usr/local/lib/python${PYTHON_VERSION}/site-packages")
            message(STATUS "Could not get Python site-packages, using default: ${PYTHON_SITE_PACKAGES}")
        endif()
    else()
        # 用户级或自定义安装 - 构建预计路径
        set(PYTHON_SITE_PACKAGES "${CMAKE_INSTALL_PREFIX}/lib/python${PYTHON_VERSION}/site-packages")
    endif()

    message(STATUS "Python version: ${PYTHON_VERSION}")
    message(STATUS "Python modules will be installed to: ${PYTHON_SITE_PACKAGES}")

    # 尝试静态链接更多库（但不包括 glibc）
    pybind11_add_module(factor_tree_py factor_tree_py/pybind_wrapper.cpp)
    target_link_libraries(factor_tree_py PRIVATE FactorTree )

    # 安装Python模块到指定目录
    install(TARGETS factor_tree_py
        LIBRARY DESTINATION "${PYTHON_SITE_PACKAGES}"
        COMPONENT python)

    # 安装类型存根文件
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/factor_tree_py/factor_tree_py.pyi"
        DESTINATION "${PYTHON_SITE_PACKAGES}"
        COMPONENT python)
else()
    message(STATUS "Python bindings disabled")
endif()

# 安装库文件 - 只安装 FactorTree 共享库
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libFactorTree_merged.a
    DESTINATION lib
    RENAME libFactorTree.a
    COMPONENT lib)

# 安装头文件 - 只安装特定的公开API头文件
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/include/dag_graph.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/executor.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/factor_graph.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/factor_tree.h"
    DESTINATION include/factor_tree
    COMPONENT dev)

# 安装图划分公开头文件
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/include/graph_partition/subgraph_partitioner.h"
    DESTINATION include/factor_tree/graph_partition
    COMPONENT dev)

# 安装基础操作符头文件
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/include/operators/baseoperator.h"
    DESTINATION include/factor_tree/operators
    COMPONENT dev)

# 条件编译测试程序
if(BUILD_TESTS)
    message(STATUS "Building test programs")
    find_package(GTest CONFIG REQUIRED)

    # 自测程序
    add_executable(basic_test tests/basic_test.cpp)
    target_link_libraries(basic_test FactorTree )

    add_executable(cereal_test tests/cereal_test.cpp)
    target_link_libraries(cereal_test FactorTree GTest::gtest_main)

    add_executable(rank_red_black_tree_test tests/rank_red_black_tree_test.cpp)
    target_link_libraries(rank_red_black_tree_test FactorTree GTest::gtest_main)

    add_executable(basic_gtest tests/basic_gtest.cpp)
    target_link_libraries(basic_gtest FactorTree GTest::gtest_main)

    add_executable(xtensor_ptr_test tests/xtensor_ptr_test.cpp)
    target_link_libraries(xtensor_ptr_test FactorTree GTest::gtest_main)

    add_executable(ts_op_test tests/ts_op_test.cpp)
    target_link_libraries(ts_op_test FactorTree GTest::gtest_main)

    add_executable(ts_op_performance_test tests/ts_op_performance_test.cpp)
    target_link_libraries(ts_op_performance_test FactorTree GTest::gtest_main)

    add_executable(math_test tests/math_test.cpp)
    target_link_libraries(math_test FactorTree GTest::gtest_main)

    add_executable(math_performance_test tests/math_performance_test.cpp)
    target_link_libraries(math_performance_test FactorTree GTest::gtest_main)

    add_executable(ad_op_test tests/ad_op_test.cpp)
    target_link_libraries(ad_op_test FactorTree GTest::gtest_main)

    add_executable(checkpoint_test tests/checkpoint_test.cpp)
    target_link_libraries(checkpoint_test FactorTree GTest::gtest_main)

    add_executable(span_api_test tests/span_api_test.cpp)
    target_link_libraries(span_api_test FactorTree GTest::gtest_main)

    add_executable(factor_graph_test tests/factor_graph_test.cpp)
    target_link_libraries(factor_graph_test FactorTree GTest::gtest_main)

    add_executable(subgraph_partitioner_test
        tests/graph_partition/subgraph_partitioner_test.cpp)
    target_link_libraries(subgraph_partitioner_test
        FactorTree GTest::gtest_main)

    add_executable(thread_pool_test tests/thread_pool_test.cpp)
    target_link_libraries(thread_pool_test FactorTree GTest::gtest_main)
else()
    message(STATUS "Test programs disabled")
endif()

if(BUILD_BENCHMARKS)
    message(STATUS "Building benchmark programs")
    add_executable(xtensor_bench benchmark/xtensor_bench.cpp)
    target_link_libraries(xtensor_bench PRIVATE xtensor xsimd)

    add_executable(performance_bench benchmark/performance_bench.cpp)
    target_link_libraries(performance_bench PRIVATE FactorTree)

    add_executable(parallel_execution_bench
                   benchmark/parallel_execution_bench.cpp)
    target_link_libraries(parallel_execution_bench PRIVATE FactorTree)
else()
    message(STATUS "Benchmark programs disabled")
endif()
