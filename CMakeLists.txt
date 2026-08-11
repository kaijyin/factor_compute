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

# std::span is part of the public Executor API.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)

# 通用选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-extra -Wno-maybe-uninitialized -Wno-unused-parameter -Wno-sign-compare -Wno-unused-local-typedefs -Wno-dangling-else -Wno-dev")
# Debug 模式选项
set(CMAKE_CXX_FLAGS_DEBUG "-Og -g")
# Release 模式选项 启动O3+native优化
set(CMAKE_CXX_FLAGS_RELEASE
    "-O3 -DNDEBUG -mprefer-vector-width=256")

option(FACTOR_OPERATOR_ALWAYS_INLINE
       "Force operator Update methods to inline into Execute" ON)
option(FACTOR_COMPUTE_WITH_ORTOOLS
       "Enable OR-Tools CP-SAT subgraph partitioning" ON)
option(FACTOR_COMPUTE_ENABLE_LTO
       "Enable link-time optimization for Release builds" ON)

if(FACTOR_COMPUTE_ENABLE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(
        RESULT FACTOR_COMPUTE_LTO_SUPPORTED
        OUTPUT FACTOR_COMPUTE_LTO_ERROR
        LANGUAGES CXX)
    if(NOT FACTOR_COMPUTE_LTO_SUPPORTED)
        message(FATAL_ERROR
            "Release LTO was requested but is unsupported: "
            "${FACTOR_COMPUTE_LTO_ERROR}")
    endif()
endif()

# Conan only provides non-numeric infrastructure dependencies.
find_package(cereal CONFIG REQUIRED)
if(FACTOR_COMPUTE_WITH_ORTOOLS)
    find_package(ortools CONFIG QUIET)
    if(TARGET ortools::ortools)
        message(STATUS "Using local OR-Tools package for CP-SAT")
    else()
        message(STATUS
            "Local OR-Tools package not found; downloading OR-Tools v9.14")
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

if(FACTOR_COMPUTE_ENABLE_LTO)
    # Initialize the project targets below, but not fetched dependencies, with
    # Release-only LTO.
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

# 添加源文件
set(SOURCES
    src/executor.cpp
    src/executors/parallel_executor.cpp
    src/executors/sequential_executor.cpp
    src/executors/subgraph_executor.cpp
    src/factor_graph.cpp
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

add_library(factor_compute STATIC ${SOURCES})
target_compile_features(factor_compute PUBLIC cxx_std_20)
target_compile_options(factor_compute PUBLIC -march=native)
target_include_directories(factor_compute PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/factor_compute>)
target_compile_definitions(factor_compute PUBLIC
    FACTOR_OPERATOR_ALWAYS_INLINE=$<BOOL:${FACTOR_OPERATOR_ALWAYS_INLINE}>)
target_link_libraries(factor_compute PUBLIC cereal::cereal)
if(FACTOR_COMPUTE_WITH_ORTOOLS)
    target_link_libraries(factor_compute PRIVATE ortools::ortools)
endif()

# 设置位置无关代码，这样静态库可以被链接到共享库中
set_target_properties(factor_compute PROPERTIES POSITION_INDEPENDENT_CODE ON)


# 创建一个包含所有依赖的合并静态库
add_custom_target(factor_compute_merged ALL
    COMMAND ${CMAKE_AR} -x $<TARGET_FILE:factor_compute>
    COMMAND ${CMAKE_AR} -qcs libfactor_compute_merged.a *.o
    COMMAND ${CMAKE_COMMAND} -E remove *.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS factor_compute
    COMMENT "Creating merged static library"
)

# 添加选项控制是否构建Python库
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)
option(BUILD_TESTS "Build test programs" ON)
option(BUILD_BENCHMARKS "Build benchmark programs" ON)

if(BUILD_PYTHON_BINDINGS)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(factor_compute_python factor_compute/pybind_wrapper.cpp)
    set_target_properties(
        factor_compute_python PROPERTIES OUTPUT_NAME factor_compute)
    target_link_libraries(factor_compute_python PRIVATE factor_compute)
else()
    message(STATUS "Python bindings disabled")
endif()

# 条件编译测试程序
if(BUILD_TESTS)
    message(STATUS "Building test programs")
    add_subdirectory(tests)
else()
    message(STATUS "Test programs disabled")
endif()

if(BUILD_BENCHMARKS)
    message(STATUS "Building benchmark programs")
    add_subdirectory(benchmark)
else()
    message(STATUS "Benchmark programs disabled")
endif()
