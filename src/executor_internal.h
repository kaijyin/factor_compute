#ifndef FACTOR_COMPUTE_SRC_EXECUTOR_INTERNAL_H_
#define FACTOR_COMPUTE_SRC_EXECUTOR_INTERNAL_H_

#include <cstddef>
#include <memory>

#include "executor.h"

namespace factor_compute {

class SequentialExecutor final : public Executor {
public:
  SequentialExecutor();
  explicit SequentialExecutor(InitArgsPtr init_args);
  ~SequentialExecutor() override;

  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void ExpandStockNumber(size_t stock_num) override;

private:
  void Build(std::shared_ptr<const FactorGraph> graph) override;
  void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpointFromArchive(cereal::BinaryInputArchive &archive) override;

  class Impl;
  std::unique_ptr<Impl> impl_;
};

class ParallelExecutor final : public Executor {
public:
  explicit ParallelExecutor(size_t thread_num);
  ParallelExecutor(InitArgsPtr init_args, size_t thread_num);
  ~ParallelExecutor() override;

  ParallelExecutor(const ParallelExecutor &) = delete;
  ParallelExecutor &operator=(const ParallelExecutor &) = delete;

  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void ExpandStockNumber(size_t stock_num) override;
  size_t GetThreadNum() const;

private:
  void Build(std::shared_ptr<const FactorGraph> graph) override;
  void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpointFromArchive(cereal::BinaryInputArchive &archive) override;

  class Impl;
  std::unique_ptr<Impl> impl_;
};

class SubgraphExecutor final : public Executor {
public:
  SubgraphExecutor(InitArgsPtr init_args, size_t thread_num);
  SubgraphExecutor(InitArgsPtr init_args, size_t thread_num,
                   SubgraphPartitionOptions partition_options);
  ~SubgraphExecutor() override;

  SubgraphExecutor(const SubgraphExecutor &) = delete;
  SubgraphExecutor &operator=(const SubgraphExecutor &) = delete;

  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void ExpandStockNumber(size_t stock_num) override;
  size_t GetThreadNum() const;
  SubgraphPartitionResult GetPartitionResult() const;

private:
  void Build(std::shared_ptr<const FactorGraph> graph) override;
  void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpointFromArchive(cereal::BinaryInputArchive &archive) override;

  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_SRC_EXECUTOR_INTERNAL_H_
