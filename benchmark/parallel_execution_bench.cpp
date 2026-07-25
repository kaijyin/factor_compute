#include "factor_tree.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using factor_compute::FactorTree;
using factor_compute::FactorTreeInput;
using factor_compute::FactorTreeOutput;
using factor_compute::InitArgs;

struct Config {
  size_t iterations = 20;
  size_t samples = 3;
  size_t warmup_iterations = 5;
  std::vector<size_t> thread_counts = {1, 2, 4, 8};
  std::vector<size_t> batch_sizes = {1, 8, 32};
  std::vector<size_t> stock_counts = {256, 2048};
};

struct TreeCase {
  std::string name;
  std::string expression;
  std::vector<std::string> fields;
  size_t node_count;
};

struct Measurement {
  std::string tree_name;
  size_t node_count;
  size_t thread_count;
  size_t batch_size;
  size_t stock_count;
  double average_seconds;
  double checksum;
};

void ClobberMemory() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

size_t ParsePositiveSize(const std::string &value, const std::string &name) {
  if (value.empty() || value.front() < '1' || value.front() > '9') {
    throw std::invalid_argument(name + " must contain positive integers");
  }
  size_t consumed = 0;
  const size_t parsed = std::stoull(value, &consumed);
  if (parsed == 0 || consumed != value.size()) {
    throw std::invalid_argument(name + " must contain positive integers");
  }
  return parsed;
}

std::vector<size_t> ParseSizeList(const char *value, const std::string &name) {
  std::vector<size_t> values;
  std::stringstream input(value);
  std::string token;
  while (std::getline(input, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(name + " contains an empty value");
    }
    values.push_back(ParsePositiveSize(token, name));
  }
  if (values.empty()) {
    throw std::invalid_argument(name + " must not be empty");
  }
  return values;
}

Config ParseConfig(int argc, char **argv) {
  if (argc > 7) {
    throw std::invalid_argument(
        "usage: parallel_execution_bench [iterations] [samples] [warmup] "
        "[threads_csv] [batches_csv] [stocks_csv]");
  }

  Config config;
  if (argc > 1) {
    config.iterations = ParsePositiveSize(argv[1], "iterations");
  }
  if (argc > 2) {
    config.samples = ParsePositiveSize(argv[2], "samples");
  }
  if (argc > 3) {
    config.warmup_iterations = ParsePositiveSize(argv[3], "warmup");
  }
  if (argc > 4) {
    config.thread_counts = ParseSizeList(argv[4], "threads_csv");
  }
  if (argc > 5) {
    config.batch_sizes = ParseSizeList(argv[5], "batches_csv");
  }
  if (argc > 6) {
    config.stock_counts = ParseSizeList(argv[6], "stocks_csv");
  }
  return config;
}

std::string MergeBalanced(std::vector<std::string> branches) {
  while (branches.size() > 1) {
    std::vector<std::string> merged;
    merged.reserve((branches.size() + 1) / 2);
    for (size_t index = 0; index < branches.size(); index += 2) {
      if (index + 1 == branches.size()) {
        merged.push_back(std::move(branches[index]));
      } else {
        merged.push_back("add(" + branches[index] + "," +
                         branches[index + 1] + ")");
      }
    }
    branches = std::move(merged);
  }
  return std::move(branches.front());
}

TreeCase MakeTreeCase(std::string name, std::string expression,
                      size_t node_count) {
  const factor_compute::ParsedExpression parsed =
      FactorTree::ParseExpression(expression);
  return {std::move(name), std::move(expression), parsed.fields, node_count};
}

std::vector<TreeCase> BuildTreeCases() {
  std::vector<TreeCase> cases;

  std::string serial = "@f0";
  for (size_t depth = 0; depth < 24; ++depth) {
    serial = "abs(" + serial + ")";
  }
  cases.push_back(
      MakeTreeCase("serial_chain_24", std::move(serial), 24));

  std::vector<std::string> balanced_branches;
  for (size_t branch = 0; branch < 4; ++branch) {
    std::string expression = "@f" + std::to_string(branch);
    for (size_t depth = 0; depth < 6; ++depth) {
      if (depth % 3 == 0) {
        expression = "multiply(" + expression + ",1.0001)";
      } else if (depth % 3 == 1) {
        expression = "add(" + expression + ",0.01)";
      } else {
        expression = "abs(" + expression + ")";
      }
    }
    balanced_branches.push_back(std::move(expression));
  }
  cases.push_back(
      MakeTreeCase("balanced_4x6",
                   MergeBalanced(std::move(balanced_branches)), 27));

  std::vector<std::string> wide_branches;
  for (size_t branch = 0; branch < 8; ++branch) {
    wide_branches.push_back("cs_zscore(add(@f" + std::to_string(branch) +
                            "," + std::to_string(branch + 1) + "))");
  }
  cases.push_back(
      MakeTreeCase("wide_8_cs_zscore",
                   MergeBalanced(std::move(wide_branches)), 23));
  return cases;
}

size_t CheckedObservationCount(size_t batch_size, size_t stock_count) {
  if (stock_count > std::numeric_limits<size_t>::max() / batch_size) {
    throw std::overflow_error("batch_size * stock_count overflows size_t");
  }
  return batch_size * stock_count;
}

void FillColumn(std::span<double> column, size_t field) {
  for (size_t index = 0; index < column.size(); ++index) {
    column[index] = 1.0 + static_cast<double>(field) * 0.1 +
                    static_cast<double>((index * 37 + field * 13) % 1009) /
                        1009.0;
  }
}

double Checksum(std::span<const double> output) {
  const double value =
      output.front() + output[output.size() / 2] + output.back();
  return std::isfinite(value) ? value : 0.0;
}

Measurement Measure(const TreeCase &tree_case, size_t thread_count,
                    size_t batch_size, size_t stock_count,
                    const Config &config) {
  const size_t observation_count =
      CheckedObservationCount(batch_size, stock_count);
  FactorTree tree(InitArgs(stock_count, batch_size, thread_count));
  tree.Build(tree_case.expression, tree_case.fields);

  std::vector<std::vector<double>> columns(
      tree_case.fields.size(), std::vector<double>(observation_count));
  std::vector<std::span<const double>> input_spans;
  input_spans.reserve(columns.size());
  for (size_t field = 0; field < columns.size(); ++field) {
    FillColumn(columns[field], field);
    input_spans.emplace_back(columns[field]);
  }
  std::vector<double> output(observation_count);
  tree.SetInput(FactorTreeInput(std::move(input_spans)));
  tree.SetOutput(FactorTreeOutput(output));

  for (size_t iteration = 0; iteration < config.warmup_iterations;
       ++iteration) {
    tree.Execute();
  }

  double total_seconds = 0.0;
  for (size_t sample = 0; sample < config.samples; ++sample) {
    const auto start = Clock::now();
    for (size_t iteration = 0; iteration < config.iterations; ++iteration) {
      tree.Execute();
      ClobberMemory();
    }
    total_seconds +=
        std::chrono::duration<double>(Clock::now() - start).count();
  }

  const double execution_count = static_cast<double>(config.samples) *
                                 static_cast<double>(config.iterations);
  return {tree_case.name,
          tree_case.node_count,
          thread_count,
          batch_size,
          stock_count,
          total_seconds / execution_count,
          Checksum(output)};
}

std::string BaselineKey(const Measurement &measurement) {
  return measurement.tree_name + ":" + std::to_string(measurement.batch_size) +
         ":" + std::to_string(measurement.stock_count);
}

void PrintList(const std::string &name, const std::vector<size_t> &values) {
  std::cout << "# " << name << '=';
  for (size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      std::cout << ',';
    }
    std::cout << values[index];
  }
  std::cout << '\n';
}

void PrintMeasurements(const Config &config,
                       const std::vector<Measurement> &measurements) {
  std::unordered_map<std::string, double> baseline_seconds;
  for (const Measurement &measurement : measurements) {
    if (measurement.thread_count == 1) {
      baseline_seconds[BaselineKey(measurement)] = measurement.average_seconds;
    }
  }

  std::cout << "# parallel FactorTree execution benchmark\n"
            << "# hardware_threads=" << std::thread::hardware_concurrency()
            << '\n'
            << "# iterations=" << config.iterations
            << ", samples=" << config.samples
            << ", warmup=" << config.warmup_iterations << '\n'
            << "# throughput_mobs_s counts batch_size * stock_count output "
               "observations per second\n";
  PrintList("thread_counts", config.thread_counts);
  PrintList("batch_sizes", config.batch_sizes);
  PrintList("stock_counts", config.stock_counts);
  std::cout << "tree,nodes,threads,batch_size,stock_count,observations_per_"
               "execute,avg_latency_us,executes_per_s,throughput_mobs_s,"
               "node_values_m_s,speedup_vs_1t,checksum\n";

  for (const Measurement &measurement : measurements) {
    const double observations = static_cast<double>(
        CheckedObservationCount(measurement.batch_size,
                                measurement.stock_count));
    const double executes_per_second = 1.0 / measurement.average_seconds;
    const double throughput_mobs =
        observations * executes_per_second / 1e6;
    const double node_values_m = throughput_mobs * measurement.node_count;
    const auto baseline = baseline_seconds.find(BaselineKey(measurement));
    const double speedup =
        baseline == baseline_seconds.end()
            ? std::numeric_limits<double>::quiet_NaN()
            : baseline->second / measurement.average_seconds;

    std::cout << measurement.tree_name << ',' << measurement.node_count << ','
              << measurement.thread_count << ',' << measurement.batch_size
              << ',' << measurement.stock_count << ',' << std::fixed
              << std::setprecision(0) << observations << std::setprecision(3)
              << ',' << measurement.average_seconds * 1e6 << ','
              << executes_per_second << ',' << throughput_mobs << ','
              << node_values_m << ',' << speedup << ','
              << measurement.checksum << '\n';
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Config config = ParseConfig(argc, argv);
    const std::vector<TreeCase> tree_cases = BuildTreeCases();

    std::vector<Measurement> measurements;
    measurements.reserve(tree_cases.size() * config.stock_counts.size() *
                         config.batch_sizes.size() *
                         config.thread_counts.size());
    for (const TreeCase &tree_case : tree_cases) {
      for (const size_t stock_count : config.stock_counts) {
        for (const size_t batch_size : config.batch_sizes) {
          for (const size_t thread_count : config.thread_counts) {
            measurements.push_back(Measure(tree_case, thread_count, batch_size,
                                           stock_count, config));
          }
        }
      }
    }

    PrintMeasurements(config, measurements);
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
