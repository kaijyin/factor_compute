#ifndef FACTOR_COMPUTE_EXECUTORS_SUBGRAPH_EXECUTOR_H_
#define FACTOR_COMPUTE_EXECUTORS_SUBGRAPH_EXECUTOR_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "executor.h"
#include "executors/executor_runtime.h"

namespace factor_compute {

class SubgraphExecutor final : public Executor {
public:
  SubgraphExecutor(FactorGraphPtr graph, InitArgsPtr init_args,
                   size_t thread_num);
  SubgraphExecutor(FactorGraphPtr graph, InitArgsPtr init_args,
                   size_t thread_num,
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
  using RuntimeGraph = executors_internal::RuntimeGraph;

  void Build() override;
  void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpointFromArchive(cereal::BinaryInputArchive &archive) override;

  struct alignas(64) WorkerState {
    RuntimeGraph *graph = nullptr;
    std::atomic<uint64_t> requested_epoch{0};
    std::atomic<uint64_t> completed_epoch{0};
  };

  uint64_t WaitForRequest(WorkerState &state, uint64_t observed_epoch) const;
  void WorkerLoop(WorkerState &state);
  void StartWorkers();
  void StopWorkers();
  void WaitForCompletion(WorkerState &state, uint64_t epoch) const;

  InitArgsPtr executor_init_args_;
  size_t thread_num_;
  SubgraphPartitionOptions partition_options_;
  SubgraphPartitionResult partition_result_;
  std::vector<RuntimeGraph> runtime_graphs_;
  std::vector<std::unique_ptr<WorkerState>> worker_states_;
  std::vector<std::thread> workers_;
  std::atomic<bool> stopping_{false};
  uint64_t execute_epoch_ = 0;
  size_t field_count_ = 0;
  size_t factor_count_ = 0;
  bool built_ = false;
};

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_EXECUTORS_SUBGRAPH_EXECUTOR_H_
