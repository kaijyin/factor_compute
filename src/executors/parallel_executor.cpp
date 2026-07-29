#include "executors/parallel_executor.h"

#include <cassert>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace factor_compute {
namespace {

using executors_internal::BindRuntimeOutputs;
using executors_internal::BuildRuntimeGraph;
using executors_internal::ExecuteRuntimeNode;
using executors_internal::ExpandRuntimeGraph;
using executors_internal::LoadRuntimeGraph;
using executors_internal::OnRuntimeDayBegin;
using executors_internal::OnRuntimeDayEnd;
using executors_internal::SaveRuntimeGraph;
using executors_internal::SetRuntimeInput;

}  // namespace

ParallelExecutor::ParallelExecutor(FactorGraphPtr graph, InitArgsPtr init_args,
                                   size_t thread_num) :
    Executor(std::move(graph), init_args),
    executor_init_args_(std::move(init_args)), thread_pool_(thread_num)
{
}

ParallelExecutor::~ParallelExecutor() = default;

void ParallelExecutor::Build()
{
  runtime_graph_ = BuildRuntimeGraph(GetGraph(), executor_init_args_);
  const size_t execution_node_count = runtime_graph_.execution_nodes.size();
  std::unordered_map<FactorNodeId, size_t> node_indices;
  node_indices.reserve(execution_node_count);
  for (size_t index = 0; index < execution_node_count; ++index) {
    node_indices.emplace(runtime_graph_.execution_node_ids[index], index);
  }

  std::vector<std::vector<size_t>> dependents(execution_node_count);
  std::vector<size_t> dependency_counts(execution_node_count, 0);
  for (size_t parent_index = 0; parent_index < execution_node_count;
       ++parent_index) {
    const FactorNodeId parent_id =
        runtime_graph_.execution_node_ids[parent_index];
    std::unordered_set<size_t> unique_dependencies;
    for (const FactorNodeId dependency :
         runtime_graph_.input_dependencies[parent_id]) {
      const auto child_index = node_indices.find(dependency);
      if (child_index == node_indices.end() ||
          !unique_dependencies.insert(child_index->second).second) {
        continue;
      }
      dependents[child_index->second].push_back(parent_index);
      ++dependency_counts[parent_index];
    }
  }

  dependents_ = std::move(dependents);
  dependency_counts_ = std::move(dependency_counts);
  ready_nodes_.clear();
  ready_nodes_.reserve(execution_node_count);
  for (size_t index = 0; index < execution_node_count; ++index) {
    if (dependency_counts_[index] == 0) {
      ready_nodes_.push_back(index);
    }
  }
  remaining_dependencies_ =
      std::vector<std::atomic<size_t>>(execution_node_count);
  built_ = true;
}

void ParallelExecutor::SetInput(const InputColumns &columns)
{
  assert(built_);
  SetRuntimeInput(runtime_graph_, columns);
}

void ParallelExecutor::SetOutput(const OutputColumns &columns)
{
  assert(built_);
  BindRuntimeOutputs(runtime_graph_, columns);
}

void ParallelExecutor::Execute()
{
  assert(built_);

  for (size_t index = 0; index < runtime_graph_.execution_nodes.size();
       ++index) {
    remaining_dependencies_[index].store(dependency_counts_[index],
                                         std::memory_order_relaxed);
  }

  std::function<void(size_t)> submit;
  submit = [&](size_t index)
  {
    thread_pool_.SubmitVoid(
        [&, index]()
        {
          ExecuteRuntimeNode(runtime_graph_, index);
          for (const size_t dependent : dependents_[index]) {
            if (remaining_dependencies_[dependent].fetch_sub(
                    1, std::memory_order_acq_rel) == 1) {
              submit(dependent);
            }
          }
        });
  };

  for (const size_t index : ready_nodes_) {
    submit(index);
  }
  thread_pool_.WaitAll();
}

void ParallelExecutor::OnDayBegin()
{
  assert(built_);
  OnRuntimeDayBegin(runtime_graph_);
}

void ParallelExecutor::OnDayEnd()
{
  assert(built_);
  OnRuntimeDayEnd(runtime_graph_);
}

void ParallelExecutor::SaveCheckpointToArchive(
    cereal::BinaryOutputArchive &archive) const
{
  SaveRuntimeGraph(runtime_graph_, archive);
}

void ParallelExecutor::LoadCheckpointFromArchive(
    cereal::BinaryInputArchive &archive)
{
  LoadRuntimeGraph(runtime_graph_, archive);
}

void ParallelExecutor::ExpandStockNumber(size_t stock_num)
{
  executor_init_args_->stock_num = stock_num;
  ExpandRuntimeGraph(runtime_graph_, stock_num);
}

size_t ParallelExecutor::GetThreadNum() const
{
  return thread_pool_.GetThreadNum();
}

}  // namespace factor_compute
