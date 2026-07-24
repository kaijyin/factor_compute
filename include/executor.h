#ifndef FACTOR_COMPUTE_EXECUTOR_H_
#define FACTOR_COMPUTE_EXECUTOR_H_

#include "operators/baseoperator.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace factor_compute {

// Execution policy for an operator DAG. Build() prepares an execution plan;
// Execute() only runs that plan.
class Executor {
public:
  virtual ~Executor() = default;

  virtual void Build(const std::vector<OperatorPtr> &execution_nodes) = 0;
  virtual void Execute() = 0;
};

// Executes nodes synchronously in their topological order.
class SequentialExecutor final : public Executor {
public:
  void Build(const std::vector<OperatorPtr> &execution_nodes) override;
  void Execute() override;

private:
  std::vector<OperatorPtr> execution_nodes_;
  bool built_ = false;
};

// Executes ready nodes concurrently and waits for the whole DAG to finish.
class ThreadPoolExecutor final : public Executor {
public:
  explicit ThreadPoolExecutor(size_t thread_num);
  ~ThreadPoolExecutor() override;

  ThreadPoolExecutor(const ThreadPoolExecutor &) = delete;
  ThreadPoolExecutor &operator=(const ThreadPoolExecutor &) = delete;

  void Build(const std::vector<OperatorPtr> &execution_nodes) override;
  void Execute() override;
  size_t GetThreadNum() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Batch execution favors graph parallelism; live execution avoids scheduling
// overhead and runs synchronously.
std::unique_ptr<Executor> CreateDefaultExecutor(const InitArgs &init_args);

} // namespace factor_compute

#endif // FACTOR_COMPUTE_EXECUTOR_H_
