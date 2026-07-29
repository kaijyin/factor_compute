#ifndef FACTOR_COMPUTE_EXECUTOR_H_
#define FACTOR_COMPUTE_EXECUTOR_H_

#include <cereal/archives/binary.hpp>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "factor_graph.h"
#include "graph_partition/subgraph_partitioner.h"
#include "operators/baseoperator.h"

namespace factor_compute {

using InputColumns = std::vector<std::span<const double>>;
using OutputColumns = std::vector<std::span<double>>;

struct ExecutorConfig;

// Owns the runtime operators created from a logical DAG and its execution plan.
class Executor {
public:
  explicit Executor(InitArgsPtr init_args);
  virtual ~Executor() = default;

  static std::unique_ptr<Executor> Create(
      std::shared_ptr<const FactorGraph> graph, const ExecutorConfig &config);

  virtual void SetInput(const InputColumns &columns) = 0;
  virtual void SetOutput(const OutputColumns &columns) = 0;
  virtual void Execute() = 0;
  virtual void OnDayBegin() = 0;
  virtual void OnDayEnd() = 0;
  virtual void ExpandStockNumber(size_t stock_num) = 0;

  void SaveCheckpoint(const std::string &filepath) const;
  void LoadCheckpoint(const std::string &filepath);

  size_t GetOutputColumnSize() const;
  size_t GetOutputSize() const;
  const std::vector<std::string> &GetFields() const;
  std::vector<std::string> GetFactorExpressions() const;
  const FactorGraph &GetGraph() const;

private:
  virtual void Build(std::shared_ptr<const FactorGraph> graph) = 0;
  virtual void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const = 0;
  virtual void LoadCheckpointFromArchive(
      cereal::BinaryInputArchive &archive) = 0;
  void SetGraph(std::shared_ptr<const FactorGraph> graph);

  InitArgsPtr init_args_;
  std::shared_ptr<const FactorGraph> graph_;
};

enum class ExecutorStrategy {
  kAuto,
  kSequential,
  kParallel,
  kSubgraph,
};

struct ExecutorConfig {
  InitArgs init_args;
  ExecutorStrategy strategy = ExecutorStrategy::kAuto;
  std::optional<SubgraphPartitionOptions> subgraph_partition_options;
};

std::unique_ptr<Executor> CreateExecutor(
    std::shared_ptr<const FactorGraph> graph, const ExecutorConfig &config);

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_EXECUTOR_H_
