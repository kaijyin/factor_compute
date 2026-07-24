#include "executor.h"

#include "utils/thread_pool.h"

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace factor_compute {

class ThreadPoolExecutor::Impl {
public:
  explicit Impl(size_t thread_num) : thread_pool(thread_num) {}

  ThreadPool thread_pool;
  std::vector<OperatorPtr> execution_nodes;
  std::vector<std::vector<size_t>> dependents;
  std::vector<size_t> dependency_counts;
  std::vector<size_t> ready_nodes;
  std::vector<std::atomic<size_t>> remaining_dependencies;
  bool built = false;
};

void SequentialExecutor::Build(
    const std::vector<OperatorPtr> &execution_nodes) {
  execution_nodes_ = execution_nodes;
  built_ = true;
}

void SequentialExecutor::Execute() {
  if (!built_) {
    throw std::runtime_error("executor is not built");
  }
  for (const OperatorPtr &node : execution_nodes_) {
    node->Execute();
  }
}

ThreadPoolExecutor::ThreadPoolExecutor(size_t thread_num)
    : impl_(std::make_unique<Impl>(thread_num)) {}

ThreadPoolExecutor::~ThreadPoolExecutor() = default;

void ThreadPoolExecutor::Build(
    const std::vector<OperatorPtr> &execution_nodes) {
  std::unordered_map<const BaseOperator *, size_t> node_indices;
  node_indices.reserve(execution_nodes.size());
  for (size_t index = 0; index < execution_nodes.size(); ++index) {
    node_indices.emplace(execution_nodes[index].get(), index);
  }

  std::vector<std::vector<size_t>> dependents(execution_nodes.size());
  std::vector<size_t> dependency_counts(execution_nodes.size(), 0);
  for (size_t parent_index = 0; parent_index < execution_nodes.size();
       ++parent_index) {
    std::vector<OperatorPtr> children;
    execution_nodes[parent_index]->GetChildren(children);
    std::unordered_set<size_t> unique_children;
    for (const OperatorPtr &child : children) {
      const auto child_index = node_indices.find(child.get());
      if (child_index == node_indices.end() ||
          !unique_children.insert(child_index->second).second) {
        continue;
      }
      dependents[child_index->second].push_back(parent_index);
      ++dependency_counts[parent_index];
    }
  }

  impl_->execution_nodes = execution_nodes;
  impl_->dependents = std::move(dependents);
  impl_->dependency_counts = std::move(dependency_counts);
  impl_->ready_nodes.clear();
  impl_->ready_nodes.reserve(execution_nodes.size());
  for (size_t index = 0; index < execution_nodes.size(); ++index) {
    if (impl_->dependency_counts[index] == 0) {
      impl_->ready_nodes.push_back(index);
    }
  }
  impl_->remaining_dependencies =
      std::vector<std::atomic<size_t>>(execution_nodes.size());
  impl_->built = true;
}

void ThreadPoolExecutor::Execute() {
  if (!impl_->built) {
    throw std::runtime_error("executor is not built");
  }
  if (impl_->execution_nodes.empty()) {
    return;
  }

  for (size_t index = 0; index < impl_->execution_nodes.size(); ++index) {
    impl_->remaining_dependencies[index].store(
        impl_->dependency_counts[index], std::memory_order_relaxed);
  }

  std::function<void(size_t)> submit;
  submit = [&](size_t index) {
    impl_->thread_pool.SubmitVoid([&, index]() {
      impl_->execution_nodes[index]->Execute();
      for (const size_t dependent : impl_->dependents[index]) {
        if (impl_->remaining_dependencies[dependent].fetch_sub(
                1, std::memory_order_acq_rel) == 1) {
          submit(dependent);
        }
      }
    });
  };

  for (const size_t index : impl_->ready_nodes) {
    submit(index);
  }
  impl_->thread_pool.WaitAll();
}

size_t ThreadPoolExecutor::GetThreadNum() const {
  return impl_->thread_pool.GetThreadNum();
}

std::unique_ptr<Executor> CreateDefaultExecutor(const InitArgs &init_args) {
  if (init_args.batch_size > 1) {
    return std::make_unique<ThreadPoolExecutor>(init_args.thread_num);
  }
  return std::make_unique<SequentialExecutor>();
}

} // namespace factor_compute
