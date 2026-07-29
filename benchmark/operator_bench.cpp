#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "executor.h"
#include "factor_graph.h"
#include "utils/factor_utils.h"

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kWindow = 100;

struct Config {
  size_t stock_num = 3000;
  size_t iterations = 3000;
  size_t samples = 1;
  size_t warmup_iterations = 0;
};

struct Case {
  std::string name;
  std::string expression;
};

struct Result {
  std::string name;
  size_t field_count;
  double seconds;
  double checksum;
};

void ClobberMemory()
{
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

size_t ParsePositiveSize(const char *value, const std::string &name)
{
  size_t consumed = 0;
  const size_t parsed = std::stoull(value, &consumed);
  if (parsed == 0 || consumed != std::string(value).size()) {
    throw std::invalid_argument(name + " must be a positive integer");
  }
  return parsed;
}

Config ParseConfig(int argc, char **argv)
{
  if (argc > 5) {
    throw std::invalid_argument(
        "usage: operator_bench [stock_num] [iterations] [samples] [warmup]");
  }

  Config config;
  if (argc > 1) {
    config.stock_num = ParsePositiveSize(argv[1], "stock_num");
  }
  if (argc > 2) {
    config.iterations = ParsePositiveSize(argv[2], "iterations");
  }
  if (argc > 3) {
    config.samples = ParsePositiveSize(argv[3], "samples");
  }
  if (argc > 4) {
    config.warmup_iterations = ParsePositiveSize(argv[4], "warmup_iterations");
  }
  return config;
}

void FillColumn(std::span<double> column, const std::string &field,
                size_t field_index)
{
  if (field == "group") {
    for (size_t i = 0; i < column.size(); ++i) {
      column[i] = static_cast<double>(i % 10);
    }
    return;
  }

  for (size_t i = 0; i < column.size(); ++i) {
    const int centered =
        static_cast<int>((i * 37 + field_index * 101) % 2001) - 1000;
    column[i] = 0.1 + static_cast<double>(centered) / 1000.0;
  }
}

std::vector<std::span<const double>> MakeInputSpans(
    const std::vector<std::vector<double>> &columns)
{
  std::vector<std::span<const double>> spans;
  spans.reserve(columns.size());
  for (const std::vector<double> &column : columns) {
    spans.emplace_back(column);
  }
  return spans;
}

double Checksum(std::span<const double> values)
{
  if (values.empty()) {
    return 0.0;
  }
  double checksum = 0.0;
  const size_t indices[] = {0, values.size() / 2, values.size() - 1};
  for (const size_t index : indices) {
    if (std::isfinite(values[index])) {
      checksum += values[index];
    }
  }
  return checksum;
}

double Median(std::vector<double> samples)
{
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

Result RunCase(const Case &benchmark_case, const Config &config)
{
  const std::string normalized_expression =
      factor_compute::FactorUtils::NormalizeExpression(
          benchmark_case.expression);
  const std::vector<std::string> fields =
      factor_compute::FactorUtils::ExtractInputFields(normalized_expression);
  const auto graph =
      factor_compute::BuildFactorGraph(fields, {normalized_expression});

  std::vector<double> samples;
  samples.reserve(config.samples);
  double checksum = 0.0;
  for (size_t sample = 0; sample < config.samples; ++sample) {
    std::unique_ptr<factor_compute::Executor> executor =
        factor_compute::CreateExecutor(
            graph,
            factor_compute::ExecutorConfig{
                .init_args = factor_compute::InitArgs(config.stock_num),
            });

    std::vector<std::vector<double>> columns(
        fields.size(), std::vector<double>(config.stock_num));
    for (size_t field = 0; field < fields.size(); ++field) {
      FillColumn(columns[field], fields[field], field);
    }
    std::vector<double> output(config.stock_num);
    executor->SetInput(MakeInputSpans(columns));
    executor->SetOutput({std::span<double>(output)});

    for (size_t i = 0; i < config.warmup_iterations; ++i) {
      executor->Execute();
      ClobberMemory();
    }

    const auto start = Clock::now();
    for (size_t i = 0; i < config.iterations; ++i) {
      executor->Execute();
      ClobberMemory();
    }
    samples.push_back(
        std::chrono::duration<double>(Clock::now() - start).count());
    checksum += Checksum(output);
  }

  return {benchmark_case.name, fields.size(), Median(std::move(samples)),
          checksum};
}

std::string UnaryWindowExpression(const std::string &operator_name,
                                  size_t window)
{
  return operator_name + "(@open," + std::to_string(window) + ")";
}

std::string BinaryWindowExpression(const std::string &operator_name,
                                   size_t window)
{
  return operator_name + "(@open,@close," + std::to_string(window) + ")";
}

std::string FilterExpression(const std::string &operator_name,
                             const std::string &parameter)
{
  return operator_name + "(@open,@close," + std::to_string(kWindow) + "," +
      parameter + ")";
}

std::vector<Case> BuildCases()
{
  std::vector<Case> cases = {
      {"null", "null(@open)"},
      {"abs", "abs(@open)"},
      {"sign", "sign(@open)"},
      {"log1p", "log1p(@open)"},
      {"symlog1p", "symlog1p(@open)"},
      {"relu", "relu(@open)"},
      {"minus", "minus(@open)"},
      {"inverse", "inverse(@open)"},
      {"sqrt", "sqrt(@open)"},
      {"power2", "power2(@open)"},
      {"power3", "power3(@open)"},
      {"power4", "power4(@open)"},
      {"positive", "positive(@open)"},
      {"negative", "negative(@open)"},
      {"add", "add(@open,@close)"},
      {"subtract", "subtract(@open,@close)"},
      {"multiply", "multiply(@open,@close)"},
      {"divide", "divide(@open,@close)"},
      {"divide2", "divide2(@open,@close)"},
      {"imbalance", "imbalance(@open,@close)"},
      {"mask", "mask(@open,@close)"},
      {"cs_ols_res", "cs_ols_res(@open,@close)"},
      {"combined_log1p_abs", "log1p(abs(@open))"},
      {"combined_sqrt_power2", "sqrt(power2(@open))"},
      {"combined_abs_minus", "abs(minus(@open))"},
      {"combined_symlog1p_relu", "symlog1p(relu(@open))"},
      {"combined_power2_sign", "power2(sign(@open))"},
      {"combined_power3_abs", "power3(abs(@open))"},
      {"combined_power4_symlog1p", "power4(symlog1p(@open))"},
      {"cs_rank", "cs_rank(@open)"},
      {"cs_zscore", "cs_zscore(@open)"},
      {"cs_demean", "cs_demean(@open)"},
      {"cs_mean", "cs_mean(@open)"},
      {"cs_std", "cs_std(@open)"},
      {"cs_sum", "cs_sum(@open)"},
      {"cs_minmax", "cs_minmax(@open)"},
      {"cs_winsorize", "cs_winsorize(@open,3)"},
      {"cs_quantilize", "cs_quantilize(@open,10)"},
      {"cs_group_demean", "cs_group_demean(@data,@group)"},
      {"cs_group_rank", "cs_group_rank(@data,@group)"},
      {"cs_group_minmax", "cs_group_minmax(@data,@group)"},
      {"cs_group_zscore", "cs_group_zscore(@data,@group)"},
      {"cs_group_mean", "cs_group_mean(@data,@group)"},
      {"cs_group_sum", "cs_group_sum(@data,@group)"},
      {"cs_group_std", "cs_group_std(@data,@group)"},
      {"ts_mean", UnaryWindowExpression("ts_mean", kWindow)},
      {"ts_std", UnaryWindowExpression("ts_std", kWindow)},
      {"ts_skew", UnaryWindowExpression("ts_skew", kWindow)},
      {"ts_kurt", UnaryWindowExpression("ts_kurt", kWindow)},
      {"ts_meanstd", UnaryWindowExpression("ts_meanstd", kWindow)},
      {"ts_mom", UnaryWindowExpression("ts_mom", kWindow)},
      {"ts_zscore", UnaryWindowExpression("ts_zscore", kWindow)},
      {"ts_concent", UnaryWindowExpression("ts_concent", kWindow)},
      {"ts_tcorr", UnaryWindowExpression("ts_tcorr", kWindow)},
      {"ts_rawskew", UnaryWindowExpression("ts_rawskew", kWindow)},
      {"ts_rawkurt", UnaryWindowExpression("ts_rawkurt", kWindow)},
      {"ts_minmax", UnaryWindowExpression("ts_minmax", kWindow)},
      {"ts_ywap", BinaryWindowExpression("ts_ywap", kWindow)},
      {"ts_twapywap", BinaryWindowExpression("ts_twapywap", kWindow)},
      {"ts_conv", BinaryWindowExpression("ts_conv", kWindow)},
      {"ts_corr", BinaryWindowExpression("ts_corr", kWindow)},
      {"ts_coskewness", BinaryWindowExpression("ts_coskewness", kWindow)},
      {"ts_ols_alpha", BinaryWindowExpression("ts_ols_alpha", kWindow)},
      {"ts_ols_beta", BinaryWindowExpression("ts_ols_beta", kWindow)},
      {"ts_ols_res_std", BinaryWindowExpression("ts_ols_res_std", kWindow)},
      {"ts_ols_yhat_std", BinaryWindowExpression("ts_ols_yhat_std", kWindow)},
      {"ts_max", UnaryWindowExpression("ts_max", kWindow)},
      {"ts_min", UnaryWindowExpression("ts_min", kWindow)},
      {"ts_topk_mean", FilterExpression("ts_topk_mean", "0.5")},
      {"ts_botk_mean", FilterExpression("ts_botk_mean", "0.5")},
      {"ts_topk_std", FilterExpression("ts_topk_std", "0.5")},
      {"ts_botk_std", FilterExpression("ts_botk_std", "0.5")},
      {"ts_topk_squaremean", FilterExpression("ts_topk_squaremean", "0.5")},
      {"ts_botk_squaremean", FilterExpression("ts_botk_squaremean", "0.5")},
      {"ts_topk_skew", FilterExpression("ts_topk_skew", "0.5")},
      {"ts_botk_skew", FilterExpression("ts_botk_skew", "0.5")},
      {"ts_topk_rawskew", FilterExpression("ts_topk_rawskew", "0.5")},
      {"ts_botk_rawskew", FilterExpression("ts_botk_rawskew", "0.5")},
      {"ts_filter_top_ratio", FilterExpression("ts_filter_top_ratio", "0.2")},
      {"ts_filter_bot_ratio", FilterExpression("ts_filter_bot_ratio", "0.2")},
      {"ts_filter_up", BinaryWindowExpression("ts_filter_up", kWindow)},
      {"ts_filter_down", BinaryWindowExpression("ts_filter_down", kWindow)},
      {"ts_ema", UnaryWindowExpression("ts_ema", kWindow)},
      {"ts_rank", UnaryWindowExpression("ts_rank", kWindow)},
  };

  for (const size_t window : {5, 10, 20, 30, 60, 120, 250}) {
    cases.push_back({"ts_mean_window_" + std::to_string(window),
                     UnaryWindowExpression("ts_mean", window)});
  }
  return cases;
}

void PrintResults(const std::vector<Result> &results, const Config &config)
{
  std::cout << "# stock_num=" << config.stock_num
            << ", iterations=" << config.iterations
            << ", samples=" << config.samples
            << ", warmup=" << config.warmup_iterations << '\n'
            << std::left << std::setw(34) << "case" << std::right
            << std::setw(8) << "fields" << std::setw(16) << "total_ms"
            << std::setw(16) << "ns/execute" << std::setw(16) << "ns/value"
            << std::setw(16) << "checksum" << '\n';
  std::cout << std::string(106, '-') << '\n';

  for (const Result &result : results) {
    const double iteration_count = static_cast<double>(config.iterations);
    const double value_count =
        static_cast<double>(config.stock_num) * iteration_count;
    std::cout << std::left << std::setw(34) << result.name << std::right
              << std::setw(8) << result.field_count << std::fixed
              << std::setprecision(3) << std::setw(16)
              << result.seconds * 1000.0 << std::setw(16)
              << result.seconds * 1e9 / iteration_count << std::setw(16)
              << result.seconds * 1e9 / value_count << std::setprecision(6)
              << std::setw(16) << result.checksum << '\n';
  }
}

int RunCases(const std::vector<Case> &cases, const Config &config)
{
  std::vector<Result> results;
  results.reserve(cases.size());
  for (const Case &benchmark_case : cases) {
    results.push_back(RunCase(benchmark_case, config));
  }
  PrintResults(results, config);
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char **argv)
{
  try {
    return RunCases(BuildCases(), ParseConfig(argc, argv));
  }
  catch (const std::exception &error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
