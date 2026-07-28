if(CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Build benchmark programs with the Release configuration")
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR
        "Benchmarks require a Release build. "
        "Configure with -DCMAKE_BUILD_TYPE=Release.")
endif()

add_executable(xtensor_bench xtensor_bench.cpp)
target_link_libraries(xtensor_bench PRIVATE xtensor xsimd)

add_executable(performance_bench performance_bench.cpp)
target_link_libraries(performance_bench PRIVATE FactorTree)

add_executable(executor_bench executor_bench.cpp)
target_link_libraries(executor_bench PRIVATE FactorTree)

add_executable(batch_bench batch_bench.cpp)
target_link_libraries(batch_bench PRIVATE FactorTree)

add_executable(operator_bench operator_bench.cpp)
target_link_libraries(operator_bench PRIVATE FactorTree)
