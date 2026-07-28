#ifndef FACTOR_COMPUTE_EXECUTOR_H_
#define FACTOR_COMPUTE_EXECUTOR_H_

#include "dag_graph.h"
#include "graph_partition/subgraph_partitioner.h"
#include "operators/baseoperator.h"

#include <cereal/archives/binary.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace factor_compute {

using InputColumns = std::vector<std::span<const double>>;
using OutputColumns = std::vector<std::span<double>>;

// Owns the runtime operators created from a logical DAG and its execution plan.
class Executor {
public:
  virtual ~Executor() = default;

  virtual void Build(std::shared_ptr<const DagGraph> graph) = 0;
  virtual void SetInput(const InputColumns &columns) = 0;
  virtual void SetOutput(const OutputColumns &columns) = 0;
  virtual void Execute() = 0;
  virtual void OnDayBegin() = 0;
  virtual void OnDayEnd() = 0;
  virtual void SaveCheckpoint(cereal::BinaryOutputArchive &archive) const = 0;
  virtual void LoadCheckpoint(cereal::BinaryInputArchive &archive) = 0;
  virtual void ExpandStockNumber(size_t stock_num) = 0;
};

// Executes nodes synchronously in their topological order.
class SequentialExecutor final : public Executor {
public:
  SequentialExecutor();
  explicit SequentialExecutor(InitArgsPtr init_args);
  ~SequentialExecutor() override;

  void Build(std::shared_ptr<const DagGraph> graph) override;
  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void SaveCheckpoint(cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpoint(cereal::BinaryInputArchive &archive) override;
  void ExpandStockNumber(size_t stock_num) override;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Executes ready nodes concurrently and waits for the whole DAG to finish.
class ParallelExecutor final : public Executor {
public:
  explicit ParallelExecutor(size_t thread_num);
  ParallelExecutor(InitArgsPtr init_args, size_t thread_num);
  ~ParallelExecutor() override;

  ParallelExecutor(const ParallelExecutor &) = delete;
  ParallelExecutor &operator=(const ParallelExecutor &) = delete;

  void Build(std::shared_ptr<const DagGraph> graph) override;
  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void SaveCheckpoint(cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpoint(cereal::BinaryInputArchive &archive) override;
  void ExpandStockNumber(size_t stock_num) override;
  size_t GetThreadNum() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Partitions factors evenly, creates one independent DAG per partition, and
// executes each partition sequentially on the thread pool.
class SubgraphExecutor final : public Executor {
public:
  SubgraphExecutor(InitArgsPtr init_args, size_t thread_num);
  SubgraphExecutor(InitArgsPtr init_args, size_t thread_num,
                   SubgraphPartitionOptions partition_options);
  ~SubgraphExecutor() override;

  SubgraphExecutor(const SubgraphExecutor &) = delete;
  SubgraphExecutor &operator=(const SubgraphExecutor &) = delete;

  void Build(std::shared_ptr<const DagGraph> graph) override;
  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void SaveCheckpoint(cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpoint(cereal::BinaryInputArchive &archive) override;
  void ExpandStockNumber(size_t stock_num) override;
  size_t GetThreadNum() const;
  SubgraphPartitionResult GetPartitionResult() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Uses graph parallelism when multiple worker threads are configured.
std::unique_ptr<Executor> CreateDefaultExecutor(InitArgsPtr init_args);
std::unique_ptr<Executor> CreateDefaultExecutor(const InitArgs &init_args);

// Multi-factor execution uses independent static subgraphs when multiple
// worker threads are configured.
std::unique_ptr<Executor> CreateFactorGraphExecutor(InitArgsPtr init_args);
std::unique_ptr<Executor>
CreateFactorGraphExecutor(InitArgsPtr init_args,
                          SubgraphPartitionOptions partition_options);

} // namespace factor_compute

#endif // FACTOR_COMPUTE_EXECUTOR_H_
