if(CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Build benchmark programs with the Release configuration")
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR
        "Benchmarks require a Release build. "
        "Configure with -DCMAKE_BUILD_TYPE=Release.")
endif()

add_executable(simd_kernel_bench simd_kernel_bench.cpp)
target_link_libraries(simd_kernel_bench PRIVATE factor_compute)

add_executable(op_simd_bench op_simd_bench.cpp)
target_link_libraries(op_simd_bench PRIVATE factor_compute)

add_executable(executor_bench executor_bench.cpp)
target_link_libraries(executor_bench PRIVATE factor_compute)

add_executable(operator_bench operator_bench.cpp)
target_link_libraries(operator_bench PRIVATE factor_compute)
