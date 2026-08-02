#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "simd/kernel.h"

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR_BASELINE __attribute__((noinline, optimize("no-tree-vectorize")))
#else
#define SCALAR_BASELINE __attribute__((noinline))
#endif

struct MomentState {
  explicit MomentState(std::size_t size) :
      sum(size, 6.4), square(size, 70.0), cube(size, 2.0), fourth(size, 220.0),
      count(size, 64), output(size)
  {
  }

  std::vector<double> sum;
  std::vector<double> square;
  std::vector<double> cube;
  std::vector<double> fourth;
  std::vector<int> count;
  std::vector<double> output;
};

enum class BinaryOperation { add, subtract, multiply, divide };

template <BinaryOperation Operation>
SCALAR_BASELINE void ScalarBinary(const double *left, const double *right,
                                  double *output, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if constexpr (Operation == BinaryOperation::add)
      output[i] = left[i] + right[i];
    if constexpr (Operation == BinaryOperation::subtract)
      output[i] = left[i] - right[i];
    if constexpr (Operation == BinaryOperation::multiply)
      output[i] = left[i] * right[i];
    if constexpr (Operation == BinaryOperation::divide)
      output[i] = left[i] / right[i];
  }
}

SCALAR_BASELINE void ScalarMeanUpdate(const double *old_value,
                                      const double *new_value,
                                      MomentState &state, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(old_value[i])) {
      state.sum[i] -= old_value[i];
      --state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(new_value[i])) {
      state.sum[i] += new_value[i];
      ++state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    state.output[i] = state.count[i] > 0 ? state.sum[i] / state.count[i] : kNan;
  }
}

SCALAR_BASELINE void ScalarStdUpdate(const double *old_value,
                                     const double *new_value,
                                     MomentState &state, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(old_value[i])) {
      state.sum[i] -= old_value[i];
      state.square[i] -= old_value[i] * old_value[i];
      --state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(new_value[i])) {
      state.sum[i] += new_value[i];
      state.square[i] += new_value[i] * new_value[i];
      ++state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    if (state.count[i] <= 0) {
      state.output[i] = kNan;
      continue;
    }
    const double mean = state.sum[i] / state.count[i];
    state.output[i] =
        std::sqrt((state.square[i] - state.sum[i] * mean) / state.count[i]);
  }
}

SCALAR_BASELINE void ScalarSkewUpdate(const double *old_value,
                                      const double *new_value,
                                      MomentState &state, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(old_value[i])) {
      const double x = old_value[i];
      state.sum[i] -= x;
      state.square[i] -= x * x;
      state.cube[i] -= x * x * x;
      --state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(new_value[i])) {
      const double x = new_value[i];
      state.sum[i] += x;
      state.square[i] += x * x;
      state.cube[i] += x * x * x;
      ++state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    const double inverse_count = 1.0 / state.count[i];
    const double mean = state.sum[i] * inverse_count;
    const double second = state.square[i] * inverse_count;
    const double variance = second - mean * mean;
    const double stddev = std::sqrt(variance);
    const double third = state.cube[i] * inverse_count - 3.0 * mean * second +
        2.0 * mean * mean * mean;
    state.output[i] = third / (stddev * stddev * stddev);
  }
}

SCALAR_BASELINE void ScalarKurtUpdate(const double *old_value,
                                      const double *new_value,
                                      MomentState &state, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(old_value[i])) {
      const double x = old_value[i];
      state.sum[i] -= x;
      state.square[i] -= x * x;
      state.cube[i] -= x * x * x;
      state.fourth[i] -= x * x * x * x;
      --state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(new_value[i])) {
      const double x = new_value[i];
      state.sum[i] += x;
      state.square[i] += x * x;
      state.cube[i] += x * x * x;
      state.fourth[i] += x * x * x * x;
      ++state.count[i];
    }
  }
  for (std::size_t i = 0; i < size; ++i) {
    const double inverse_count = 1.0 / state.count[i];
    const double mean = state.sum[i] * inverse_count;
    const double second = state.square[i] * inverse_count;
    const double variance = second - mean * mean;
    const double fourth = state.fourth[i] * inverse_count -
        4.0 * mean * state.cube[i] * inverse_count +
        6.0 * mean * mean * second - 3.0 * mean * mean * mean * mean;
    state.output[i] = fourth / (variance * variance);
  }
}

SCALAR_BASELINE double ScalarSum(const double *values, std::size_t size)
{
  double sum = 0.0;
  for (std::size_t i = 0; i < size; ++i)
    if (!std::isnan(values[i])) sum += values[i];
  return sum;
}

SCALAR_BASELINE double ScalarMean(const double *values, std::size_t size)
{
  double sum = 0.0;
  std::size_t count = 0;
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(values[i])) {
      sum += values[i];
      ++count;
    }
  }
  return count > 0 ? sum / count : 0.0;
}

SCALAR_BASELINE double ScalarStd(const double *values, std::size_t size)
{
  double sum = 0.0;
  std::size_t count = 0;
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(values[i])) {
      sum += values[i];
      ++count;
    }
  }
  if (count == 0) return 0.0;
  const double mean = sum / count;
  double square_sum = 0.0;
  for (std::size_t i = 0; i < size; ++i) {
    if (!std::isnan(values[i])) {
      const double difference = values[i] - mean;
      square_sum += difference * difference;
    }
  }
  return std::sqrt(square_sum / count);
}

template <typename Operation>
double Measure(Operation operation, std::size_t iterations, std::size_t samples)
{
  for (std::size_t i = 0; i < 20; ++i) operation();
  std::vector<double> timings;
  timings.reserve(samples);
  for (std::size_t sample = 0; sample < samples; ++sample) {
    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) operation();
    timings.push_back(
        std::chrono::duration<double>(Clock::now() - start).count());
  }
  std::sort(timings.begin(), timings.end());
  return timings[timings.size() / 2];
}

void Consume(const double *value)
{
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r"(value) : "memory");
#endif
}

template <typename Scalar, typename Vectorized>
void Run(std::string name, std::size_t size, std::size_t iterations,
         std::size_t samples, Scalar scalar, Vectorized vectorized)
{
  const double scalar_seconds = Measure(scalar, iterations, samples);
  const double simd_seconds = Measure(vectorized, iterations, samples);
  const double operations = static_cast<double>(size) * iterations;
  const double speedup = scalar_seconds / simd_seconds;
  std::cout << std::left << std::setw(12) << name << std::right << std::setw(14)
            << scalar_seconds * 1e9 / operations << std::setw(14)
            << simd_seconds * 1e9 / operations << std::setw(11) << speedup
            << std::setw(9) << (speedup > 1.0 ? "faster" : "slower") << '\n';
}

template <typename Scalar, typename Vectorized, typename Unrolled4>
void RunBinary(std::string name, std::size_t size, std::size_t iterations,
               std::size_t samples, Scalar scalar, Vectorized vectorized,
               Unrolled4 unrolled4)
{
  const double scalar_seconds = Measure(scalar, iterations, samples);
  const double simd_seconds = Measure(vectorized, iterations, samples);
  const double unrolled4_seconds = Measure(unrolled4, iterations, samples);
  const double operations = static_cast<double>(size) * iterations;
  std::cout << std::left << std::setw(12) << name << std::right << std::setw(14)
            << scalar_seconds * 1e9 / operations << std::setw(14)
            << simd_seconds * 1e9 / operations << std::setw(18)
            << unrolled4_seconds * 1e9 / operations << std::setw(14)
            << scalar_seconds / simd_seconds << std::setw(18)
            << scalar_seconds / unrolled4_seconds << std::setw(16)
            << simd_seconds / unrolled4_seconds << '\n';
}

std::size_t ParseSize(const char *value, const char *name)
{
  std::size_t consumed = 0;
  const std::size_t result = std::stoull(value, &consumed);
  if (result == 0 || value[consumed] != '\0')
    throw std::invalid_argument(std::string(name) + " must be positive");
  return result;
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc > 5)
    throw std::invalid_argument(
        "usage: op_simd_bench [stock_count] [iterations] [samples] "
        "[binary-only]");
  const std::size_t size = argc > 1 ? ParseSize(argv[1], "stock_count") : 16384;
  const std::size_t iterations =
      argc > 2 ? ParseSize(argv[2], "iterations") : 2000;
  const std::size_t samples = argc > 3 ? ParseSize(argv[3], "samples") : 3;
  const bool binary_only = argc > 4 && std::string(argv[4]) == "binary-only";
  if (argc > 4 && !binary_only)
    throw std::invalid_argument("fourth argument must be binary-only");

  std::vector<double> old_value(size), new_value(size), values(size);
  for (std::size_t i = 0; i < size; ++i) {
    if (i % 17 == 0) {
      old_value[i] = new_value[i] = values[i] = kNan;
    } else {
      const double x =
          static_cast<double>(static_cast<int>(i % 101) - 50) / 25.0;
      old_value[i] = x;
      new_value[i] = x + 1e-6;
      values[i] = x;
    }
  }

  MomentState scalar_mean(size), simd_mean(size);
  MomentState scalar_std(size), simd_std(size);
  MomentState scalar_skew(size), simd_skew(size);
  MomentState scalar_kurt(size), simd_kurt(size);
  std::vector<double> scalar_binary(size), simd_binary(size),
      unrolled4_binary(size);
  double scalar_reduction = 0.0;
  double simd_reduction = 0.0;

  std::cout << "elements=" << size << " iterations=" << iterations
            << " samples=" << samples << '\n';
  std::cout << "\n# binary arithmetic\n";
  std::cout << std::left << std::setw(12) << "operation" << std::right
            << std::setw(14) << "for ns/el" << std::setw(14) << "simd ns/el"
            << std::setw(18) << "simd+u4 ns/el" << std::setw(14)
            << "simd speedup" << std::setw(18) << "simd+u4 speedup"
            << std::setw(16) << "u4 vs simd" << '\n';

  RunBinary(
      "add", size, iterations, samples,
      [&]
      {
        ScalarBinary<BinaryOperation::add>(old_value.data(), new_value.data(),
                                           scalar_binary.data(), size);
        Consume(scalar_binary.data());
      },
      [&]
      {
        factor_compute::simd::add(old_value.data(), new_value.data(),
                                  simd_binary.data(), size);
        Consume(simd_binary.data());
      },
      [&]
      {
        factor_compute::simd::add_unrolled4(
            old_value.data(), new_value.data(), unrolled4_binary.data(), size);
        Consume(unrolled4_binary.data());
      });

  RunBinary(
      "subtract", size, iterations, samples,
      [&]
      {
        ScalarBinary<BinaryOperation::subtract>(
            old_value.data(), new_value.data(), scalar_binary.data(), size);
        Consume(scalar_binary.data());
      },
      [&]
      {
        factor_compute::simd::subtract(old_value.data(), new_value.data(),
                                       simd_binary.data(), size);
        Consume(simd_binary.data());
      },
      [&]
      {
        factor_compute::simd::subtract_unrolled4(
            old_value.data(), new_value.data(), unrolled4_binary.data(), size);
        Consume(unrolled4_binary.data());
      });

  RunBinary(
      "multiply", size, iterations, samples,
      [&]
      {
        ScalarBinary<BinaryOperation::multiply>(
            old_value.data(), new_value.data(), scalar_binary.data(), size);
        Consume(scalar_binary.data());
      },
      [&]
      {
        factor_compute::simd::multiply(old_value.data(), new_value.data(),
                                       simd_binary.data(), size);
        Consume(simd_binary.data());
      },
      [&]
      {
        factor_compute::simd::multiply_unrolled4(
            old_value.data(), new_value.data(), unrolled4_binary.data(), size);
        Consume(unrolled4_binary.data());
      });

  RunBinary(
      "divide", size, iterations, samples,
      [&]
      {
        ScalarBinary<BinaryOperation::divide>(
            old_value.data(), new_value.data(), scalar_binary.data(), size);
        Consume(scalar_binary.data());
      },
      [&]
      {
        factor_compute::simd::divide(old_value.data(), new_value.data(),
                                     simd_binary.data(), size);
        Consume(simd_binary.data());
      },
      [&]
      {
        factor_compute::simd::divide_unrolled4(
            old_value.data(), new_value.data(), unrolled4_binary.data(), size);
        Consume(unrolled4_binary.data());
      });

  if (binary_only) return 0;

  std::cout << "\n# rolling statistics and reductions\n";
  std::cout << std::left << std::setw(12) << "operation" << std::right
            << std::setw(14) << "scalar ns/el" << std::setw(14) << "simd ns/el"
            << std::setw(11) << "speedup" << std::setw(9) << "result" << '\n';

  Run(
      "ts_mean", size, iterations, samples,
      [&]
      {
        ScalarMeanUpdate(old_value.data(), new_value.data(), scalar_mean, size);
        Consume(scalar_mean.output.data());
      },
      [&]
      {
        factor_compute::simd::nan_subtract_sum_count(
            old_value.data(), simd_mean.sum.data(), simd_mean.count.data(),
            size);
        factor_compute::simd::nan_add_sum_count(new_value.data(),
                                                simd_mean.sum.data(),
                                                simd_mean.count.data(), size);
        factor_compute::simd::mean_from_sum_count(
            simd_mean.sum.data(), simd_mean.count.data(),
            simd_mean.output.data(), size);
        Consume(simd_mean.output.data());
      });

  Run(
      "ts_std", size, iterations, samples,
      [&]
      {
        ScalarStdUpdate(old_value.data(), new_value.data(), scalar_std, size);
        Consume(scalar_std.output.data());
      },
      [&]
      {
        factor_compute::simd::nan_subtract_sum_square_count(
            old_value.data(), simd_std.sum.data(), simd_std.square.data(),
            simd_std.count.data(), size);
        factor_compute::simd::nan_add_sum_square_count(
            new_value.data(), simd_std.sum.data(), simd_std.square.data(),
            simd_std.count.data(), size);
        factor_compute::simd::std_from_sum_square_count(
            simd_std.sum.data(), simd_std.square.data(), simd_std.count.data(),
            simd_std.output.data(), size);
        Consume(simd_std.output.data());
      });

  Run(
      "ts_skew", size, iterations, samples,
      [&]
      {
        ScalarSkewUpdate(old_value.data(), new_value.data(), scalar_skew, size);
        Consume(scalar_skew.output.data());
      },
      [&]
      {
        factor_compute::simd::nan_subtract_sum_cube_count(
            old_value.data(), simd_skew.sum.data(), simd_skew.square.data(),
            simd_skew.cube.data(), simd_skew.count.data(), size);
        factor_compute::simd::nan_add_sum_cube_count(
            new_value.data(), simd_skew.sum.data(), simd_skew.square.data(),
            simd_skew.cube.data(), simd_skew.count.data(), size);
        factor_compute::simd::skew_from_moments(
            simd_skew.sum.data(), simd_skew.square.data(),
            simd_skew.cube.data(), simd_skew.count.data(),
            simd_skew.output.data(), size);
        Consume(simd_skew.output.data());
      });

  Run(
      "ts_kurt", size, iterations, samples,
      [&]
      {
        ScalarKurtUpdate(old_value.data(), new_value.data(), scalar_kurt, size);
        Consume(scalar_kurt.output.data());
      },
      [&]
      {
        factor_compute::simd::nan_subtract_sum_fourth_count(
            old_value.data(), simd_kurt.sum.data(), simd_kurt.square.data(),
            simd_kurt.cube.data(), simd_kurt.fourth.data(),
            simd_kurt.count.data(), size);
        factor_compute::simd::nan_add_sum_fourth_count(
            new_value.data(), simd_kurt.sum.data(), simd_kurt.square.data(),
            simd_kurt.cube.data(), simd_kurt.fourth.data(),
            simd_kurt.count.data(), size);
        factor_compute::simd::kurt_from_moments(
            simd_kurt.sum.data(), simd_kurt.square.data(),
            simd_kurt.cube.data(), simd_kurt.fourth.data(),
            simd_kurt.count.data(), simd_kurt.output.data(), size);
        Consume(simd_kurt.output.data());
      });

  Run(
      "cs_sum", size, iterations, samples,
      [&]
      {
        scalar_reduction = ScalarSum(values.data(), size);
        Consume(&scalar_reduction);
      },
      [&]
      {
        simd_reduction = factor_compute::simd::reduce_sum(values.data(), size);
        Consume(&simd_reduction);
      });
  Run(
      "cs_mean", size, iterations, samples,
      [&]
      {
        scalar_reduction = ScalarMean(values.data(), size);
        Consume(&scalar_reduction);
      },
      [&]
      {
        simd_reduction = factor_compute::simd::reduce_mean(values.data(), size);
        Consume(&simd_reduction);
      });
  Run(
      "cs_std", size, iterations, samples,
      [&]
      {
        scalar_reduction = ScalarStd(values.data(), size);
        Consume(&scalar_reduction);
      },
      [&]
      {
        simd_reduction = factor_compute::simd::reduce_std(values.data(), size);
        Consume(&simd_reduction);
      });
}
