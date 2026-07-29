#ifndef FACTOR_COMPUTE_EXECUTORS_PARALLEL_EXECUTOR_H_
#define FACTOR_COMPUTE_EXECUTORS_PARALLEL_EXECUTOR_H_

#include <atomic>
#include <vector>

#include "executor.h"
#include "executors/executor_runtime.h"
#include "utils/thread_pool.h"

namespace factor_compute {

class ParallelExecutor final : public Executor {
public:
  ParallelExecutor(FactorGraphPtr graph, InitArgsPtr init_args,
                   size_t thread_num);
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
  void Build() override;
  void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpointFromArchive(cereal::BinaryInputArchive &archive) override;

  InitArgsPtr executor_init_args_;
  ThreadPool thread_pool_;
  executors_internal::RuntimeGraph runtime_graph_;
  std::vector<std::vector<size_t>> dependents_;
  std::vector<size_t> dependency_counts_;
  std::vector<size_t> ready_nodes_;
  std::vector<std::atomic<size_t>> remaining_dependencies_;
  bool built_ = false;
};

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_EXECUTORS_PARALLEL_EXECUTOR_H_
