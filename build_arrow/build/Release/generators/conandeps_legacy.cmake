message(STATUS "Conan: Using CMakeDeps conandeps_legacy.cmake aggregator via include()")
message(STATUS "Conan: It is recommended to use explicit find_package() per dependency instead")

find_package(Arrow)
find_package(cereal)
find_package(xtensor)
find_package(xsimd)

set(CONANDEPS_LEGACY  arrow::arrow  cereal::cereal  xtensor  xsimd )