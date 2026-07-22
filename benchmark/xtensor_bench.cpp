#include <xtensor/xmath.hpp>
#include <xtensor/xtensor.hpp>
#include <xsimd/xsimd.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Column = xt::xtensor<double, 1>;
using Batch = xsimd::batch<double>;

constexpr int kSamples = 7;
constexpr int kWarmupIterations = 2;

void ClobberMemory() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

template <typename Operation>
double Measure(Operation operation, int iterations) {
  for (int i = 0; i < kWarmupIterations; ++i) {
    operation();
    ClobberMemory();
  }

  std::vector<double> samples;
  samples.reserve(kSamples);
  for (int sample = 0; sample < kSamples; ++sample) {
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) {
      operation();
      ClobberMemory();
    }
    const auto end = Clock::now();
    const std::chrono::duration<double> elapsed = end - start;
    samples.push_back(elapsed.count());
  }

  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

bool NearlyEqual(double left, double right) {
  const double scale = std::max({1.0, std::abs(left), std::abs(right)});
  return std::abs(left - right) <= 1e-12 * scale;
}

void CheckResults(const Column& expected, const Column& actual,
                  const std::string& name) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (!NearlyEqual(expected(i), actual(i))) {
      throw std::runtime_error(name + " result mismatch at index " +
                               std::to_string(i));
    }
  }
}

template <typename BatchOperation, typename ScalarOperation>
void TransformXsimd(const Column& input, Column& output,
                    BatchOperation batch_operation,
                    ScalarOperation scalar_operation) {
  const std::size_t size = input.size();
  const double* input_data = input.data();
  double* output_data = output.data();
  std::size_t i = 0;
  for (; i + Batch::size <= size; i += Batch::size) {
    const Batch values = Batch::load_unaligned(input_data + i);
    batch_operation(values).store_unaligned(output_data + i);
  }
  for (; i < size; ++i) {
    output_data[i] = scalar_operation(input_data[i]);
  }
}

template <typename BatchOperation, typename ScalarOperation>
void TransformXsimd(const Column& left, const Column& right, Column& output,
                    BatchOperation batch_operation,
                    ScalarOperation scalar_operation) {
  const std::size_t size = left.size();
  const double* left_data = left.data();
  const double* right_data = right.data();
  double* output_data = output.data();
  std::size_t i = 0;
  for (; i + Batch::size <= size; i += Batch::size) {
    const Batch left_values = Batch::load_unaligned(left_data + i);
    const Batch right_values = Batch::load_unaligned(right_data + i);
    batch_operation(left_values, right_values)
        .store_unaligned(output_data + i);
  }
  for (; i < size; ++i) {
    output_data[i] = scalar_operation(left_data[i], right_data[i]);
  }
}

double Checksum(const Column& values) {
  if (values.size() == 0) {
    return 0.0;
  }
  return values(0) + values(values.size() / 2) + values(values.size() - 1);
}

struct Result {
  std::string name;
  double xtensor_seconds;
  double xsimd_seconds;
  double loop_seconds;
  double checksum;
};

template <typename XtensorOperation, typename XsimdOperation,
          typename LoopOperation>
Result RunComparison(const std::string& name, std::size_t element_count,
                     int iterations, Column& xtensor_result,
                     Column& xsimd_result, Column& loop_result,
                     XtensorOperation xtensor_operation,
                     XsimdOperation xsimd_operation,
                     LoopOperation loop_operation) {
  xtensor_operation();
  xsimd_operation();
  loop_operation();
  CheckResults(xtensor_result, xsimd_result, name + " xsimd");
  CheckResults(xtensor_result, loop_result, name + " loop");

  const double xtensor_seconds = Measure(xtensor_operation, iterations);
  const double xsimd_seconds = Measure(xsimd_operation, iterations);
  const double loop_seconds = Measure(loop_operation, iterations);

  // Reading the result makes the stores externally observable to the optimizer.
  const double checksum = Checksum(xtensor_result) + Checksum(xsimd_result) +
                          Checksum(loop_result);
  if (element_count == 0) {
    throw std::invalid_argument("element_count must be positive");
  }
  return {name, xtensor_seconds, xsimd_seconds, loop_seconds, checksum};
}

void PrintResults(const std::vector<Result>& results,
                  std::size_t element_count, int iterations) {
  const double operations = static_cast<double>(element_count) * iterations;
  std::cout << std::left << std::setw(14) << "algorithm" << std::right
            << std::setw(16) << "xtensor ns/el" << std::setw(14)
            << "xsimd ns/el" << std::setw(14) << "loop ns/el"
            << std::setw(12) << "loop/xt" << std::setw(14) << "loop/xsimd"
            << '\n';
  std::cout << std::string(84, '-') << '\n';

  for (const Result& result : results) {
    const double xtensor_ns = result.xtensor_seconds * 1e9 / operations;
    const double xsimd_ns = result.xsimd_seconds * 1e9 / operations;
    const double loop_ns = result.loop_seconds * 1e9 / operations;
    std::cout << std::left << std::setw(14) << result.name << std::right
              << std::fixed << std::setprecision(3) << std::setw(16)
              << xtensor_ns << std::setw(14) << xsimd_ns << std::setw(14)
              << loop_ns << std::setw(12)
              << result.loop_seconds / result.xtensor_seconds
              << std::setw(14)
              << result.loop_seconds / result.xsimd_seconds << '\n';
  }
  std::cout << "A ratio > 1 means the named SIMD implementation is faster "
               "than the loop.\n";

  double checksum = 0.0;
  for (const Result& result : results) {
    checksum += result.checksum;
  }
  std::cout << "checksum: " << std::setprecision(12) << checksum << '\n';
}

std::size_t ParseElementCount(int argc, char** argv) {
  if (argc < 2) {
    return 1U << 20;
  }
  const std::size_t value = std::stoull(argv[1]);
  if (value == 0) {
    throw std::invalid_argument("element count must be positive");
  }
  return value;
}

int ParseIterations(int argc, char** argv) {
  if (argc < 3) {
    return 20;
  }
  const int value = std::stoi(argv[2]);
  if (value <= 0) {
    throw std::invalid_argument("iterations must be positive");
  }
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::size_t element_count = ParseElementCount(argc, argv);
    const int iterations = ParseIterations(argc, argv);

    Column left = Column::from_shape({element_count});
    Column right = Column::from_shape({element_count});
    Column xtensor_result = Column::from_shape({element_count});
    Column xsimd_result = Column::from_shape({element_count});
    Column loop_result = Column::from_shape({element_count});

    for (std::size_t i = 0; i < element_count; ++i) {
      left(i) = 0.001 + static_cast<double>(i % 10000) / 1000.0;
      right(i) = static_cast<double>(i % 4001) / 200.0 - 10.0;
    }

    std::vector<Result> results;
    results.push_back(RunComparison(
        "copy", element_count, iterations, xtensor_result, xsimd_result,
        loop_result,
        [&] { xtensor_result = left; },
        [&] {
          TransformXsimd(left, xsimd_result,
                         [](Batch values) { return values; },
                         [](double value) { return value; });
        },
        [&] {
          for (std::size_t i = 0; i < element_count; ++i) {
            loop_result(i) = left(i);
          }
        }));
    results.push_back(RunComparison(
        "abs", element_count, iterations, xtensor_result, xsimd_result,
        loop_result,
        [&] { xtensor_result = xt::abs(right); },
        [&] {
          TransformXsimd(right, xsimd_result,
                         [](Batch values) { return xsimd::abs(values); },
                         [](double value) { return std::abs(value); });
        },
        [&] {
          for (std::size_t i = 0; i < element_count; ++i) {
            loop_result(i) = std::abs(right(i));
          }
        }));
    results.push_back(RunComparison(
        "add", element_count, iterations, xtensor_result, xsimd_result,
        loop_result,
        [&] { xtensor_result = left + right; },
        [&] {
          TransformXsimd(
              left, right, xsimd_result,
              [](Batch left_values, Batch right_values) {
                return left_values + right_values;
              },
              [](double left_value, double right_value) {
                return left_value + right_value;
              });
        },
        [&] {
          for (std::size_t i = 0; i < element_count; ++i) {
            loop_result(i) = left(i) + right(i);
          }
        }));
    results.push_back(RunComparison(
        "affine", element_count, iterations, xtensor_result, xsimd_result,
        loop_result,
        [&] { xtensor_result = 1.25 * left + 0.75 * right; },
        [&] {
          TransformXsimd(
              left, right, xsimd_result,
              [](Batch left_values, Batch right_values) {
                return 1.25 * left_values + 0.75 * right_values;
              },
              [](double left_value, double right_value) {
                return 1.25 * left_value + 0.75 * right_value;
              });
        },
        [&] {
          for (std::size_t i = 0; i < element_count; ++i) {
            loop_result(i) = 1.25 * left(i) + 0.75 * right(i);
          }
        }));
    results.push_back(RunComparison(
        "log1p", element_count, iterations, xtensor_result, xsimd_result,
        loop_result,
        [&] { xtensor_result = xt::log1p(left); },
        [&] {
          TransformXsimd(left, xsimd_result,
                         [](Batch values) { return xsimd::log1p(values); },
                         [](double value) { return std::log1p(value); });
        },
        [&] {
          for (std::size_t i = 0; i < element_count; ++i) {
            loop_result(i) = std::log1p(left(i));
          }
        }));

    std::cout << "elements: " << element_count
              << ", iterations: " << iterations
#ifdef XTENSOR_USE_XSIMD
              << ", XTENSOR_USE_XSIMD: ON\n";
#else
              << ", XTENSOR_USE_XSIMD: OFF\n";
#endif
    PrintResults(results, element_count, iterations);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
