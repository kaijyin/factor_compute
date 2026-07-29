#include "executor.h"
#include "utils/factor_utils.h"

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

namespace {

using Clock = std::chrono::steady_clock;
using factor_compute::DagGraph;
using factor_compute::Executor;
using factor_compute::InitArgs;
using factor_compute::InitArgsPtr;
using factor_compute::InputColumns;
using factor_compute::OutputColumns;

constexpr size_t kGraphDepth = 8;
constexpr size_t kFieldCount = 8;

enum class ExecutorKind {
  kSequential,
  kParallel,
  kSubgraph,
};

enum class GraphShape {
  kIndependentFactors,
  kBranchedFactor,
};

struct BenchmarkCase {
  std::string name;
  GraphShape graph_shape;
  size_t thread_count;
  size_t stock_count;
  size_t factor_count;
};

struct Config {
  size_t iterations = 500;
  size_t samples = 3;
  size_t warmup_iterations = 3;
  std::vector<BenchmarkCase> cases = {
      {
          .name = "sequential_advantage",
          .graph_shape = GraphShape::kIndependentFactors,
          .thread_count = 2,
          .stock_count = 5000,
          .factor_count = 1,
      },
      {
          .name = "parallel_advantage",
          .graph_shape = GraphShape::kBranchedFactor,
          .thread_count = 2,
          .stock_count = 500000,
          .factor_count = 1,
      },
      {
          .name = "subgraph_advantage",
          .graph_shape = GraphShape::kIndependentFactors,
          .thread_count = 2,
          .stock_count = 500,
          .factor_count = 1000,
      },
      {
          .name = "branched_single_stock",
          .graph_shape = GraphShape::kBranchedFactor,
          .thread_count = 2,
          .stock_count = 1,
          .factor_count = 1,
      },
      {
          .name = "independent_many_factors_single_stock",
          .graph_shape = GraphShape::kIndependentFactors,
          .thread_count = 2,
          .stock_count = 1,
          .factor_count = 10000,
      },
  };
};

struct GraphCase {
  std::string name;
  std::shared_ptr<const DagGraph> graph;
  size_t node_count;
  size_t factor_count;
};

struct Measurement {
  std::string case_name;
  std::string graph_name;
  std::string executor_name;
  size_t node_count;
  size_t factor_count;
  size_t thread_count;
  size_t stock_count;
  double seconds_per_execute;
  double checksum;
};

void ClobberMemory() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

size_t ParsePositiveSize(const std::string &value, const std::string &name) {
  size_t consumed = 0;
  const size_t parsed = std::stoull(value, &consumed);
  if (parsed == 0 || consumed != value.size()) {
    throw std::invalid_argument(name + " must contain positive integers");
  }
  return parsed;
}

Config ParseConfig(int argc, char **argv) {
  if (argc != 1 && argc != 3 && argc != 7) {
    throw std::invalid_argument(
        "usage: executor_bench [--case case_name | iterations samples warmup "
        "threads stock_count factor_count]");
  }

  Config config;
  if (argc == 3) {
    if (std::string(argv[1]) != "--case") {
      throw std::invalid_argument(
          "two-argument mode requires --case case_name");
    }
    const std::string case_name = argv[2];
    const auto selected_case =
        std::find_if(config.cases.begin(), config.cases.end(),
                     [&case_name](const BenchmarkCase &benchmark_case) {
                       return benchmark_case.name == case_name;
                     });
    if (selected_case == config.cases.end()) {
      throw std::invalid_argument("unknown benchmark case: " + case_name);
    }
    config.cases = {*selected_case};
  } else if (argc == 7) {
    config.iterations = ParsePositiveSize(argv[1], "iterations");
    config.samples = ParsePositiveSize(argv[2], "samples");
    config.warmup_iterations = ParsePositiveSize(argv[3], "warmup");
    config.cases = {{
        .name = "custom",
        .graph_shape = GraphShape::kIndependentFactors,
        .thread_count = ParsePositiveSize(argv[4], "threads"),
        .stock_count = ParsePositiveSize(argv[5], "stock_count"),
        .factor_count = ParsePositiveSize(argv[6], "factor_count"),
    }};
  }
  return config;
}

size_t CheckedMultiply(size_t left, size_t right,
                       const std::string &description) {
  if (left > std::numeric_limits<size_t>::max() / right) {
    throw std::overflow_error(description + " overflows size_t");
  }
  return left * right;
}

std::vector<std::string> BuildFields() {
  std::vector<std::string> fields;
  fields.reserve(kFieldCount);
  for (size_t field = 0; field < kFieldCount; ++field) {
    fields.push_back("f" + std::to_string(field));
  }
  return fields;
}

std::string ExtendFactorExpression(std::string expression) {
  for (size_t depth = 0; depth < kGraphDepth; ++depth) {
    switch (depth % 3) {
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

std::string BuildFactorExpression(size_t factor) {
  return ExtendFactorExpression("add(@f" +
                                std::to_string(factor % kFieldCount) + "," +
                                std::to_string(factor + 1) + ")");
}

GraphCase BuildGraphCase(size_t factor_count, GraphShape graph_shape) {
  const std::vector<std::string> fields = BuildFields();
  std::vector<std::string> expressions;
  std::string shape_name = "independent";
  if (graph_shape == GraphShape::kBranchedFactor) {
    const std::string left = ExtendFactorExpression("add(@f0,1)");
    const std::string right = ExtendFactorExpression("add(@f1,2)");
    expressions.push_back("add(" + left + "," + right + ")");
    shape_name = "branched";
  } else {
    expressions.reserve(factor_count);
    for (size_t factor = 0; factor < factor_count; ++factor) {
      expressions.push_back(BuildFactorExpression(factor));
    }
  }

  auto graph = std::make_shared<const DagGraph>(
      factor_compute::FactorUtils::BuildDagGraph(fields, expressions));
  return {
      .name = shape_name + "_factors_" + std::to_string(factor_count) +
              "_depth_" + std::to_string(kGraphDepth),
      .graph = graph,
      .node_count = graph->GetNodes().size(),
      .factor_count = expressions.size(),
  };
}

std::string ExecutorName(ExecutorKind kind) {
  switch (kind) {
  case ExecutorKind::kSequential:
    return "sequential";
  case ExecutorKind::kParallel:
    return "parallel";
  case ExecutorKind::kSubgraph:
    return "subgraph";
  }
  throw std::invalid_argument("unknown executor kind");
}

std::unique_ptr<Executor> MakeExecutor(ExecutorKind kind,
                                       const InitArgsPtr &init_args,
                                       size_t thread_count) {
  switch (kind) {
  case ExecutorKind::kSequential:
    return std::make_unique<factor_compute::SequentialExecutor>(init_args);
  case ExecutorKind::kParallel:
    return std::make_unique<factor_compute::ParallelExecutor>(init_args,
                                                              thread_count);
  case ExecutorKind::kSubgraph:
    return std::make_unique<factor_compute::SubgraphExecutor>(
        init_args, thread_count,
        factor_compute::SubgraphPartitionOptions{
            .partition_count = thread_count,
            .solver_time_limit_seconds = 0.0,
        });
  }
  throw std::invalid_argument("unknown executor kind");
}

void FillColumn(std::span<double> column, size_t field) {
  for (size_t index = 0; index < column.size(); ++index) {
    column[index] =
        1.0 + static_cast<double>(field) * 0.1 +
        static_cast<double>((index * 37 + field * 13) % 1009) / 1009.0;
  }
}

double Checksum(const std::vector<std::vector<double>> &outputs) {
  double checksum = 0.0;
  for (const std::vector<double> &output : outputs) {
    if (!output.empty()) {
      checksum += output.front() + output[output.size() / 2] + output.back();
    }
  }
  return std::isfinite(checksum) ? checksum : 0.0;
}

double Median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

Measurement Measure(const GraphCase &graph_case, ExecutorKind executor_kind,
                    size_t thread_count, size_t stock_count,
                    const Config &config, const std::string &case_name) {
  const auto init_args = std::make_shared<InitArgs>(stock_count, thread_count);
  std::unique_ptr<Executor> executor =
      MakeExecutor(executor_kind, init_args, thread_count);
  executor->Build(graph_case.graph);

  std::vector<std::vector<double>> inputs(graph_case.graph->GetFields().size(),
                                          std::vector<double>(stock_count));
  InputColumns input_columns;
  input_columns.reserve(inputs.size());
  for (size_t field = 0; field < inputs.size(); ++field) {
    FillColumn(inputs[field], field);
    input_columns.emplace_back(inputs[field]);
  }

  std::vector<std::vector<double>> outputs(graph_case.factor_count,
                                           std::vector<double>(stock_count));
  OutputColumns output_columns;
  output_columns.reserve(outputs.size());
  for (std::vector<double> &output : outputs) {
    output_columns.emplace_back(output);
  }

  executor->SetInput(input_columns);
  executor->SetOutput(output_columns);
  for (size_t iteration = 0; iteration < config.warmup_iterations;
       ++iteration) {
    executor->Execute();
    ClobberMemory();
  }

  std::vector<double> samples;
  samples.reserve(config.samples);
  for (size_t sample = 0; sample < config.samples; ++sample) {
    const auto start = Clock::now();
    for (size_t iteration = 0; iteration < config.iterations; ++iteration) {
      executor->Execute();
      ClobberMemory();
    }
    const double elapsed_seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    samples.push_back(elapsed_seconds / static_cast<double>(config.iterations));
  }

  return {
      .case_name = case_name,
      .graph_name = graph_case.name,
      .executor_name = ExecutorName(executor_kind),
      .node_count = graph_case.node_count,
      .factor_count = graph_case.factor_count,
      .thread_count = thread_count,
      .stock_count = stock_count,
      .seconds_per_execute = Median(std::move(samples)),
      .checksum = Checksum(outputs),
  };
}

void PrintHeader(const Config &config) {
  std::cout << "# executor benchmark\n"
            << "# hardware_threads=" << std::thread::hardware_concurrency()
            << '\n'
            << "# iterations=" << config.iterations
            << ", samples=" << config.samples
            << ", warmup=" << config.warmup_iterations
            << ", graph_depth=" << kGraphDepth << '\n';
  for (const BenchmarkCase &benchmark_case : config.cases) {
    std::cout << "# case=" << benchmark_case.name
              << ", threads=" << benchmark_case.thread_count
              << ", stock_count=" << benchmark_case.stock_count
              << ", factors=" << benchmark_case.factor_count << '\n';
  }
  std::cout << "case,graph,executor,nodes,factors,threads,stock_count,"
               "values_per_execute,ns_per_execute,ns_per_value,"
               "speedup_vs_sequential,checksum\n"
            << std::flush;
}

void PrintMeasurement(const Measurement &measurement,
                      double sequential_seconds) {
  const size_t values_per_execute =
      CheckedMultiply(measurement.stock_count, measurement.factor_count,
                      "stock_count * factor_count");
  const double nanoseconds = measurement.seconds_per_execute * 1e9;
  const double speedup = sequential_seconds / measurement.seconds_per_execute;

  std::cout << measurement.case_name << ',' << measurement.graph_name << ','
            << measurement.executor_name << ',' << measurement.node_count << ','
            << measurement.factor_count << ',' << measurement.thread_count
            << ',' << measurement.stock_count << ',' << values_per_execute
            << ',' << std::fixed << std::setprecision(3) << nanoseconds << ','
            << nanoseconds / static_cast<double>(values_per_execute) << ','
            << speedup << ',' << std::setprecision(12) << measurement.checksum
            << '\n'
            << std::flush;
}

void RunBenchmarks(const Config &config) {
  PrintHeader(config);
  for (const BenchmarkCase &benchmark_case : config.cases) {
    const GraphCase graph_case =
        BuildGraphCase(benchmark_case.factor_count, benchmark_case.graph_shape);
    const Measurement sequential = Measure(
        graph_case, ExecutorKind::kSequential, benchmark_case.thread_count,
        benchmark_case.stock_count, config, benchmark_case.name);
    PrintMeasurement(sequential, sequential.seconds_per_execute);

    const Measurement parallel = Measure(
        graph_case, ExecutorKind::kParallel, benchmark_case.thread_count,
        benchmark_case.stock_count, config, benchmark_case.name);
    PrintMeasurement(parallel, sequential.seconds_per_execute);

    const Measurement subgraph = Measure(
        graph_case, ExecutorKind::kSubgraph, benchmark_case.thread_count,
        benchmark_case.stock_count, config, benchmark_case.name);
    PrintMeasurement(subgraph, sequential.seconds_per_execute);
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Config config = ParseConfig(argc, argv);
    RunBenchmarks(config);
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
