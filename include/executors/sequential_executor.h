#ifndef FACTOR_COMPUTE_EXECUTORS_SEQUENTIAL_EXECUTOR_H_
#define FACTOR_COMPUTE_EXECUTORS_SEQUENTIAL_EXECUTOR_H_

#include "executor.h"
#include "executors/executor_runtime.h"

namespace factor_compute {

class SequentialExecutor final : public Executor {
public:
  SequentialExecutor(FactorGraphPtr graph, InitArgsPtr init_args);
  ~SequentialExecutor() override;

  void SetInput(const InputColumns &columns) override;
  void SetOutput(const OutputColumns &columns) override;
  void Execute() override;
  void OnDayBegin() override;
  void OnDayEnd() override;
  void ExpandStockNumber(size_t stock_num) override;

private:
  void Build() override;
  void SaveCheckpointToArchive(
      cereal::BinaryOutputArchive &archive) const override;
  void LoadCheckpointFromArchive(cereal::BinaryInputArchive &archive) override;

  InitArgsPtr executor_init_args_;
  executors_internal::RuntimeGraph runtime_graph_;
  bool built_ = false;
};

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_EXECUTORS_SEQUENTIAL_EXECUTOR_H_
