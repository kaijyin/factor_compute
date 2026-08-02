#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

#include "simd/kernel.h"

namespace {
using Clock = std::chrono::steady_clock;

template <typename Operation>
double Measure(Operation operation, int iterations)
{
  const auto start = Clock::now();
  for (int i = 0; i < iterations; ++i) operation();
  return std::chrono::duration<double>(Clock::now() - start).count();
}

template <typename Kernel, typename Scalar>
void Run(std::string_view name, std::size_t size, int iterations,
         Kernel kernel, Scalar scalar)
{
  kernel();
  scalar();
  const double kernel_seconds = Measure(kernel, iterations);
  const double scalar_seconds = Measure(scalar, iterations);
  const double operations = static_cast<double>(size) * iterations;
  std::cout << std::left << std::setw(12) << name << std::right
            << std::setw(14) << kernel_seconds * 1e9 / operations
            << std::setw(14) << scalar_seconds * 1e9 / operations
            << std::setw(12) << scalar_seconds / kernel_seconds << '\n';
}
}  // namespace

int main(int argc, char **argv)
{
  const std::size_t size = argc > 1 ? std::stoull(argv[1]) : 1'000'003;
  const int iterations = argc > 2 ? std::stoi(argv[2]) : 200;
  std::vector<double> left(size), right(size), kernel_result(size), scalar_result(size);
  std::mt19937_64 engine(42);
  std::uniform_real_distribution<double> distribution(-10.0, 10.0);
  for (std::size_t i = 0; i < size; ++i) {
    left[i] = distribution(engine);
    right[i] = distribution(engine);
  }

  std::cout << "backend=" << factor_compute::simd::backend_name()
            << " elements=" << size << " iterations=" << iterations << '\n';
  std::cout << std::left << std::setw(12) << "operation" << std::right
            << std::setw(14) << "kernel ns/el" << std::setw(14)
            << "scalar ns/el" << std::setw(12) << "speedup" << '\n';
  Run("abs", size, iterations,
      [&] { factor_compute::simd::abs(left.data(), kernel_result.data(), size); },
      [&] { for (std::size_t i=0;i<size;++i) scalar_result[i]=std::abs(left[i]); });
  Run("add", size, iterations,
      [&] { factor_compute::simd::add(left.data(), right.data(), kernel_result.data(), size); },
      [&] { for (std::size_t i=0;i<size;++i) scalar_result[i]=left[i]+right[i]; });
  Run("multiply", size, iterations,
      [&] { factor_compute::simd::multiply(left.data(), right.data(), kernel_result.data(), size); },
      [&] { for (std::size_t i=0;i<size;++i) scalar_result[i]=left[i]*right[i]; });
}
