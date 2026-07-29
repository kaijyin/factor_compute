#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "executor.h"
#include "utils/factor_utils.h"

namespace {

using Clock = std::chrono::steady_clock;
using factor_compute::FactorGraph;
using factor_compute::FactorGraphPtr;
using factor_compute::InitArgs;
using factor_compute::InputColumns;
using factor_compute::OutputColumns;

enum class ExecutionMode {
  kScalarLoop,
  kBatchOnce,
};

struct Config {
  size_t rounds = 100;
  size_t samples = 3;
  size_t warmup_rounds = 2;
  size_t batch_count = 1000;
  size_t stock_count = 5000;
  std::vector<size_t> factor_depths = {1, 8, 32};
};

struct GraphCase {
  std::string name;
  FactorGraphPtr graph;
  size_t node_count;
  size_t factor_depth;
};

struct Measurement {
  std::string case_name;
  std::string mode;
  size_t node_count;
  size_t factor_depth;
  size_t configured_batch_size;
  size_t execute_calls;
  size_t stock_count;
  size_t value_count;
  double seconds_per_round;
  double checksum;
};

void ClobberMemory()
{
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

size_t ParsePositiveSize(const std::string &value, const std::string &name)
{
  size_t consumed = 0;
  const size_t parsed = std::stoull(value, &consumed);
  if (parsed == 0 || consumed != value.size()) {
    throw std::invalid_argument(name + " must be a positive integer");
  }
  return parsed;
}

Config ParseConfig(int argc, char **argv)
{
  if (argc != 1 && argc != 6) {
    throw std::invalid_argument(
        "usage: batch_bench [rounds samples warmup batch_count stock_count]");
  }

  Config config;
  if (argc == 6) {
    config.rounds = ParsePositiveSize(argv[1], "rounds");
    config.samples = ParsePositiveSize(argv[2], "samples");
    config.warmup_rounds = ParsePositiveSize(argv[3], "warmup");
    config.batch_count = ParsePositiveSize(argv[4], "batch_count");
    config.stock_count = ParsePositiveSize(argv[5], "stock_count");
  }
  return config;
}

size_t CheckedMultiply(size_t left, size_t right,
                       const std::string &description)
{
  if (left > std::numeric_limits<size_t>::max() / right) {
    throw std::overflow_error(description + " overflows size_t");
  }
  return left * right;
}

std::string BuildFactorExpression(size_t depth)
{
  std::string expression = "@f0";
  for (size_t level = 0; level < depth; ++level) {
    switch (level % 3) {
      case 0:
        expression = "multiply(" + expression + ",1.0001)";
        break;
      case 1:
        expression = "add(" + expression + ",0.01)";
        break;
      case 2:
        expression = "abs(" + expression + ")";
        break;
    }
  }
  return expression;
}

GraphCase BuildGraphCase(size_t factor_depth)
{
  const std::string expression = BuildFactorExpression(factor_depth);
  auto graph = factor_compute::BuildFactorGraph({"f0"}, {expression});
  const size_t node_count = graph->GetNodeCount();
  return {
      .name = "depth_" + std::to_string(factor_depth),
      .graph = std::move(graph),
      .node_count = node_count,
      .factor_depth = factor_depth,
  };
}

void FillInput(std::span<double> values)
{
  for (size_t index = 0; index < values.size(); ++index) {
    values[index] = 1.0 + static_cast<double>((index * 37) % 1009) / 1009.0;
  }
}

double Checksum(std::span<const double> values)
{
  if (values.empty()) {
    return 0.0;
  }
  return values.front() + values[values.size() / 2] + values.back();
}

double Median(std::vector<double> samples)
{
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void ExecuteScalarRound(factor_compute::Executor &executor,
                        std::span<const double> input, std::span<double> output,
                        size_t stock_count, size_t batch_count)
{
  for (size_t batch = 0; batch < batch_count; ++batch) {
    const size_t offset = batch * stock_count;
    executor.SetInput(InputColumns{input.subspan(offset, stock_count)});
    executor.SetOutput(OutputColumns{output.subspan(offset, stock_count)});
    executor.Execute();
  }
}

void ExecuteBatchRound(factor_compute::Executor &executor,
                       std::span<const double> input, std::span<double> output)
{
  executor.SetInput(InputColumns{input});
  executor.SetOutput(OutputColumns{output});
  executor.Execute();
}

Measurement Measure(const GraphCase &graph_case, ExecutionMode mode,
                    std::span<const double> input, std::span<double> output,
                    const Config &config)
{
  const size_t executor_stock_count = mode == ExecutionMode::kScalarLoop
      ? config.stock_count
      : config.stock_count * config.batch_count;
  InitArgs init_args(executor_stock_count, 1);
  init_args.batch_per_day = config.batch_count;
  std::unique_ptr<factor_compute::Executor> executor =
      factor_compute::CreateExecutor(
          graph_case.graph,
          factor_compute::ExecutorConfig{
              .init_args = init_args,
              .strategy = factor_compute::ExecutorStrategy::kSequential,
          });

  const auto execute_round = [&]()
  {
    if (mode == ExecutionMode::kScalarLoop) {
      ExecuteScalarRound(*executor, input, output, config.stock_count,
                         config.batch_count);
    } else {
      ExecuteBatchRound(*executor, input, output);
    }
  };

  for (size_t warmup = 0; warmup < config.warmup_rounds; ++warmup) {
    execute_round();
    ClobberMemory();
  }

  std::vector<double> samples;
  samples.reserve(config.samples);
  for (size_t sample = 0; sample < config.samples; ++sample) {
    const auto start = Clock::now();
    for (size_t round = 0; round < config.rounds; ++round) {
      execute_round();
      ClobberMemory();
    }
    const double elapsed =
        std::chrono::duration<double>(Clock::now() - start).count();
    samples.push_back(elapsed / static_cast<double>(config.rounds));
  }

  return {
      .case_name = graph_case.name,
      .mode = mode == ExecutionMode::kScalarLoop ? "scalar_loop" : "batch_once",
      .node_count = graph_case.node_count,
      .factor_depth = graph_case.factor_depth,
      .configured_batch_size = executor_batch_size,
      .execute_calls =
          mode == ExecutionMode::kScalarLoop ? config.batch_count : 1,
      .stock_count = config.stock_count,
      .value_count = input.size(),
      .seconds_per_round = Median(std::move(samples)),
      .checksum = Checksum(output),
  };
}

void PrintHeader(const Config &config)
{
  std::cout << "# batch benchmark\n"
            << "# hardware_threads=" << std::thread::hardware_concurrency()
            << '\n'
            << "# rounds=" << config.rounds << ", samples=" << config.samples
            << ", warmup=" << config.warmup_rounds
            << ", batch_count=" << config.batch_count
            << ", stock_count=" << config.stock_count << '\n'
            << "case,mode,nodes,factor_depth,configured_batch_size,"
               "execute_calls,stock_count,value_count,ns_per_round,"
               "ns_per_value,speedup_vs_scalar_loop,checksum\n"
            << std::flush;
}

void PrintMeasurement(const Measurement &measurement,
                      double scalar_loop_seconds)
{
  const double nanoseconds = measurement.seconds_per_round * 1e9;
  std::cout << measurement.case_name << ',' << measurement.mode << ','
            << measurement.node_count << ',' << measurement.factor_depth << ','
            << measurement.configured_batch_size << ','
            << measurement.execute_calls << ',' << measurement.stock_count
            << ',' << measurement.value_count << ',' << std::fixed
            << std::setprecision(3) << nanoseconds << ','
            << nanoseconds / static_cast<double>(measurement.value_count) << ','
            << scalar_loop_seconds / measurement.seconds_per_round << ','
            << std::setprecision(12) << measurement.checksum << '\n'
            << std::flush;
}

void RunBenchmarks(const Config &config)
{
  const size_t value_count = CheckedMultiply(
      config.batch_count, config.stock_count, "batch_count * stock_count");
  std::vector<double> input(value_count);
  std::vector<double> scalar_output(value_count);
  std::vector<double> batch_output(value_count);
  FillInput(input);

  PrintHeader(config);
  for (const size_t factor_depth : config.factor_depths) {
    const GraphCase graph_case = BuildGraphCase(factor_depth);
    const Measurement scalar = Measure(graph_case, ExecutionMode::kScalarLoop,
                                       input, scalar_output, config);
    const Measurement batch = Measure(graph_case, ExecutionMode::kBatchOnce,
                                      input, batch_output, config);
    if (scalar.checksum != batch.checksum) {
      throw std::runtime_error(
          "scalar loop and batch execution checksums differ");
    }
    PrintMeasurement(scalar, scalar.seconds_per_round);
    PrintMeasurement(batch, scalar.seconds_per_round);
  }
}

}  // namespace

int main(int argc, char **argv)
{
  try {
    const Config config = ParseConfig(argc, argv);
    RunBenchmarks(config);
    return EXIT_SUCCESS;
  }
  catch (const std::exception &error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
