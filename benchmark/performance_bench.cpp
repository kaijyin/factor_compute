#include "factortree.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using factor_tree::FactorTree;
using factor_tree::InitArgs;
using factor_tree::Input;
using factor_tree::OperatorPtr;
using factor_tree::OperatorType;
using factor_tree::Output;

constexpr size_t kColumnGuardElements = 64;

enum class MemoryMode {
  kContiguousMatrix,
  kFixedColumns,
  kReallocatedColumns,
};

struct Config {
  size_t stock_num = 4096;
  size_t iterations = 1000;
  size_t samples = 7;
  size_t warmup_iterations = 64;
};

struct TreeCase {
  std::string name;
  std::string expression;
  std::vector<std::string> fields;
  size_t operator_count;
};

struct Measurement {
  std::string tree_name;
  MemoryMode memory_mode;
  size_t operator_count;
  size_t field_count;
  double execute_seconds;
  double setup_seconds;
  double end_to_end_seconds;
  double checksum;
};

void ClobberMemory() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

size_t ParsePositiveSize(const char *value, const std::string &name) {
  const size_t parsed = std::stoull(value);
  if (parsed == 0) {
    throw std::invalid_argument(name + " must be positive");
  }
  return parsed;
}

Config ParseConfig(int argc, char **argv) {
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

std::string NestUnary(const std::string &operator_name, size_t count,
                      std::string expression) {
  for (size_t i = 0; i < count; ++i) {
    if (operator_name == "ts_mean") {
      expression = "ts_mean(" + expression + ",5)";
    } else {
      expression = operator_name + "(" + expression + ")";
    }
  }
  return expression;
}

std::string AppendAdds(size_t count, std::string expression) {
  for (size_t i = 1; i <= count; ++i) {
    expression = "add(" + expression + ",@f" + std::to_string(i) + ")";
  }
  return expression;
}

TreeCase MakeTreeCase(std::string name, std::string expression,
                      size_t operator_count) {
  const factor_tree::ParsedExpression parsed =
      FactorTree::ParseExpression(expression);
  return {std::move(name), std::move(expression), parsed.fields,
          operator_count};
}

std::vector<TreeCase> BuildTreeCases() {
  std::vector<TreeCase> cases;
  cases.push_back(MakeTreeCase("1_ts_mean", "ts_mean(@f0,5)", 1));
  cases.push_back(MakeTreeCase("1_ts_std", "ts_std(@f0,5)", 1));
  cases.push_back(MakeTreeCase("1_add", "add(@f0,@f1)", 1));
  cases.push_back(MakeTreeCase("1_multiply", "multiply(@f0,@f1)", 1));
  cases.push_back(MakeTreeCase("1_cs_zscore", "cs_zscore(@f0)", 1));
  cases.push_back(MakeTreeCase("1_cs_mean", "cs_mean(@f0)", 1));
  cases.push_back(MakeTreeCase("1_cs_rank", "cs_rank(@f0)", 1));
  cases.push_back(MakeTreeCase("5_add", AppendAdds(5, "@f0"), 5));
  cases.push_back(MakeTreeCase("5_ts_mean", NestUnary("ts_mean", 5, "@f0"), 5));
  cases.push_back(
      MakeTreeCase("5_cs_zscore", NestUnary("cs_zscore", 5, "@f0"), 5));

  std::string mixed = NestUnary("ts_mean", 5, "@f0");
  mixed = NestUnary("cs_zscore", 5, std::move(mixed));
  mixed = AppendAdds(5, std::move(mixed));
  cases.push_back(MakeTreeCase("15_mixed", std::move(mixed), 15));
  return cases;
}

void FillColumn(std::span<double> column, size_t field, size_t iteration) {
  const double field_offset = static_cast<double>(field + 1) * 0.25;
  const double iteration_offset = static_cast<double>(iteration % 17) * 0.001;
  for (size_t stock = 0; stock < column.size(); ++stock) {
    const double stock_value = static_cast<double>((stock * 37) % 1009) / 101.0;
    column[stock] = field_offset + iteration_offset + stock_value;
  }
}

double Checksum(std::span<const double> values) {
  if (values.empty()) {
    return 0.0;
  }
  const double checksum =
      values.front() + values[values.size() / 2] + values.back();
  return std::isfinite(checksum) ? checksum : 0.0;
}

double Median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

size_t CountComputeNodes(const FactorTree &tree) {
  size_t count = 0;
  for (const OperatorPtr &node : tree.GetExecutionNodes()) {
    if (node->GetType() != OperatorType::Data) {
      ++count;
    }
  }
  return count;
}

std::vector<std::span<const double>>
MakeMatrixSpans(const std::vector<double> &matrix, size_t field_count,
                size_t stock_num) {
  std::vector<std::span<const double>> spans;
  spans.reserve(field_count);
  for (size_t field = 0; field < field_count; ++field) {
    spans.emplace_back(matrix.data() + field * stock_num, stock_num);
  }
  return spans;
}

std::vector<std::span<const double>>
MakeColumnSpans(const std::vector<std::vector<double>> &columns,
                size_t stock_num) {
  std::vector<std::span<const double>> spans;
  spans.reserve(columns.size());
  for (const std::vector<double> &column : columns) {
    spans.push_back(std::span<const double>(column).first(stock_num));
  }
  return spans;
}

std::vector<std::vector<double>> MakeSeparatedColumns(size_t field_count,
                                                      size_t stock_num) {
  if (stock_num > std::numeric_limits<size_t>::max() - kColumnGuardElements) {
    throw std::overflow_error("stock_num is too large");
  }
  std::vector<std::vector<double>> columns;
  columns.reserve(field_count);
  for (size_t field = 0; field < field_count; ++field) {
    columns.emplace_back(stock_num + kColumnGuardElements);
  }
  return columns;
}

void ValidateTreeSize(const FactorTree &tree, const TreeCase &tree_case) {
  const size_t actual_count = CountComputeNodes(tree);
  if (actual_count != tree_case.operator_count) {
    throw std::runtime_error(tree_case.name + " expected " +
                             std::to_string(tree_case.operator_count) +
                             " operator nodes, got " +
                             std::to_string(actual_count));
  }
}

Measurement MeasureFixedMatrix(const TreeCase &tree_case,
                               const Config &config) {
  FactorTree tree{InitArgs(config.stock_num)};
  tree.Build(tree_case.expression, tree_case.fields);
  ValidateTreeSize(tree, tree_case);

  std::vector<double> matrix(tree_case.fields.size() * config.stock_num);
  for (size_t field = 0; field < tree_case.fields.size(); ++field) {
    FillColumn(std::span<double>(matrix).subspan(field * config.stock_num,
                                                 config.stock_num),
               field, 0);
  }
  std::vector<double> output(config.stock_num);
  tree.SetInput(Input(
      MakeMatrixSpans(matrix, tree_case.fields.size(), config.stock_num)));
  tree.SetOutput(Output(std::span<double>(output)));

  for (size_t i = 0; i < config.warmup_iterations; ++i) {
    tree.Execute();
  }

  std::vector<double> samples;
  samples.reserve(config.samples);
  for (size_t sample = 0; sample < config.samples; ++sample) {
    const auto start = Clock::now();
    for (size_t i = 0; i < config.iterations; ++i) {
      tree.Execute();
      ClobberMemory();
    }
    samples.push_back(
        std::chrono::duration<double>(Clock::now() - start).count());
  }

  const double seconds = Median(std::move(samples));
  return {tree_case.name,
          MemoryMode::kContiguousMatrix,
          tree_case.operator_count,
          tree_case.fields.size(),
          seconds,
          0.0,
          seconds,
          Checksum(output)};
}

Measurement MeasureFixedColumns(const TreeCase &tree_case,
                                const Config &config) {
  FactorTree tree{InitArgs(config.stock_num)};
  tree.Build(tree_case.expression, tree_case.fields);
  ValidateTreeSize(tree, tree_case);

  std::vector<std::vector<double>> columns =
      MakeSeparatedColumns(tree_case.fields.size(), config.stock_num);
  for (size_t field = 0; field < columns.size(); ++field) {
    FillColumn(std::span<double>(columns[field]).first(config.stock_num), field,
               0);
  }
  std::vector<double> output(config.stock_num);
  tree.SetInput(Input(MakeColumnSpans(columns, config.stock_num)));
  tree.SetOutput(Output(std::span<double>(output)));

  for (size_t i = 0; i < config.warmup_iterations; ++i) {
    tree.Execute();
  }

  std::vector<double> samples;
  samples.reserve(config.samples);
  for (size_t sample = 0; sample < config.samples; ++sample) {
    const auto start = Clock::now();
    for (size_t i = 0; i < config.iterations; ++i) {
      tree.Execute();
      ClobberMemory();
    }
    samples.push_back(
        std::chrono::duration<double>(Clock::now() - start).count());
  }

  const double seconds = Median(std::move(samples));
  return {tree_case.name,
          MemoryMode::kFixedColumns,
          tree_case.operator_count,
          tree_case.fields.size(),
          seconds,
          0.0,
          seconds,
          Checksum(output)};
}

Measurement MeasureReallocatedColumns(const TreeCase &tree_case,
                                      const Config &config) {
  FactorTree tree{InitArgs(config.stock_num)};
  tree.Build(tree_case.expression, tree_case.fields);
  ValidateTreeSize(tree, tree_case);

  double checksum = 0.0;
  auto run_updates = [&](size_t start_iteration, size_t iteration_count,
                         double *setup_seconds, double *execute_seconds) {
    for (size_t i = 0; i < iteration_count; ++i) {
      const size_t iteration = start_iteration + i;
      const auto setup_start = Clock::now();
      std::vector<std::vector<double>> columns =
          MakeSeparatedColumns(tree_case.fields.size(), config.stock_num);
      for (size_t field = 0; field < columns.size(); ++field) {
        FillColumn(std::span<double>(columns[field]).first(config.stock_num),
                   field, iteration);
      }
      std::vector<double> output(config.stock_num);
      tree.SetInput(Input(MakeColumnSpans(columns, config.stock_num)));
      tree.SetOutput(Output(std::span<double>(output)));
      const auto setup_end = Clock::now();
      *setup_seconds +=
          std::chrono::duration<double>(setup_end - setup_start).count();

      const auto execute_start = Clock::now();
      tree.Execute();
      const auto execute_end = Clock::now();
      *execute_seconds +=
          std::chrono::duration<double>(execute_end - execute_start).count();
      checksum += Checksum(output);
      ClobberMemory();
    }
  };

  double ignored_setup_seconds = 0.0;
  double ignored_execute_seconds = 0.0;
  run_updates(0, config.warmup_iterations, &ignored_setup_seconds,
              &ignored_execute_seconds);

  std::vector<double> setup_samples;
  std::vector<double> execute_samples;
  std::vector<double> total_samples;
  setup_samples.reserve(config.samples);
  execute_samples.reserve(config.samples);
  total_samples.reserve(config.samples);
  for (size_t sample = 0; sample < config.samples; ++sample) {
    double setup_seconds = 0.0;
    double execute_seconds = 0.0;
    const auto total_start = Clock::now();
    run_updates(sample * config.iterations, config.iterations, &setup_seconds,
                &execute_seconds);
    total_samples.push_back(
        std::chrono::duration<double>(Clock::now() - total_start).count());
    setup_samples.push_back(setup_seconds);
    execute_samples.push_back(execute_seconds);
  }

  return {tree_case.name,
          MemoryMode::kReallocatedColumns,
          tree_case.operator_count,
          tree_case.fields.size(),
          Median(std::move(execute_samples)),
          Median(std::move(setup_samples)),
          Median(std::move(total_samples)),
          checksum};
}

std::string MemoryModeName(MemoryMode mode) {
  switch (mode) {
  case MemoryMode::kContiguousMatrix:
    return "fixed_matrix";
  case MemoryMode::kFixedColumns:
    return "fixed_columns";
  case MemoryMode::kReallocatedColumns:
    return "reallocated";
  }
  throw std::invalid_argument("unknown memory mode");
}

void PrintMetadata(const Config &config,
                   const std::vector<TreeCase> &tree_cases) {
  std::cout << "benchmark configuration\n"
            << "  stock_num: " << config.stock_num << '\n'
            << "  iterations: " << config.iterations << '\n'
            << "  samples: " << config.samples << '\n'
            << "  warmup_iterations: " << config.warmup_iterations << '\n'
            << "  memory_modes: fixed_matrix, fixed_columns, reallocated\n"
            << "test cases\n";

  for (const TreeCase &tree_case : tree_cases) {
    std::cout << "  " << tree_case.name << '\n'
              << "    nodes: " << tree_case.operator_count << '\n'
              << "    fields: ";
    for (size_t i = 0; i < tree_case.fields.size(); ++i) {
      if (i != 0) {
        std::cout << ", ";
      }
      std::cout << tree_case.fields[i];
    }
    std::cout << '\n' << "    expression: " << tree_case.expression << '\n';
  }
  std::cout << std::flush;
}

void PrintMeasurements(const std::vector<Measurement> &measurements,
                       const Config &config) {
  std::cout << std::left << std::setw(16) << "tree" << std::setw(15) << "memory"
            << std::right << std::setw(7) << "nodes" << std::setw(8) << "fields"
            << std::setw(14) << "exec ns" << std::setw(14) << "exec/s"
            << std::setw(16) << "M values/s" << std::setw(14) << "setup ns"
            << std::setw(14) << "e2e ns" << std::setw(14) << "e2e/s" << '\n';
  std::cout << std::string(132, '-') << '\n';

  double checksum = 0.0;
  for (const Measurement &measurement : measurements) {
    const double iterations = static_cast<double>(config.iterations);
    const double execute_ns = measurement.execute_seconds * 1e9 / iterations;
    const double setup_ns = measurement.setup_seconds * 1e9 / iterations;
    const double end_to_end_ns =
        measurement.end_to_end_seconds * 1e9 / iterations;
    const double executes_per_second = iterations / measurement.execute_seconds;
    const double end_to_end_per_second =
        iterations / measurement.end_to_end_seconds;
    const double million_values_per_second =
        executes_per_second * static_cast<double>(config.stock_num) / 1e6;

    std::cout << std::left << std::setw(16) << measurement.tree_name
              << std::setw(15) << MemoryModeName(measurement.memory_mode)
              << std::right << std::setw(7) << measurement.operator_count
              << std::setw(8) << measurement.field_count << std::fixed
              << std::setprecision(1) << std::setw(14) << execute_ns
              << std::setprecision(0) << std::setw(14) << executes_per_second
              << std::setprecision(2) << std::setw(16)
              << million_values_per_second << std::setprecision(1)
              << std::setw(14) << setup_ns << std::setw(14) << end_to_end_ns
              << std::setprecision(0) << std::setw(14) << end_to_end_per_second
              << '\n';
    checksum += measurement.checksum;
  }
  std::cout << "checksum: " << std::setprecision(12) << checksum << '\n';
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Config config = ParseConfig(argc, argv);
    const std::vector<TreeCase> tree_cases = BuildTreeCases();
    PrintMetadata(config, tree_cases);

    std::vector<Measurement> measurements;
    measurements.reserve(tree_cases.size() * 3);
    for (const TreeCase &tree_case : tree_cases) {
      measurements.push_back(MeasureFixedMatrix(tree_case, config));
      measurements.push_back(MeasureFixedColumns(tree_case, config));
      measurements.push_back(MeasureReallocatedColumns(tree_case, config));
    }

    PrintMeasurements(measurements, config);
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
