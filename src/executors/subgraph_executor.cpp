#include "executors/subgraph_executor.h"

#include <algorithm>
#include <cassert>
#include <functional>
#include <stdexcept>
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

uint64_t SubgraphExecutor::WaitForRequest(
    WorkerState &state, uint64_t observed_epoch) const
{
  uint64_t requested_epoch =
      state.requested_epoch.load(std::memory_order_acquire);
  while (requested_epoch == observed_epoch &&
         !stopping_.load(std::memory_order_acquire)) {
    state.requested_epoch.wait(observed_epoch, std::memory_order_acquire);
    requested_epoch = state.requested_epoch.load(std::memory_order_acquire);
  }
  return requested_epoch;
}

void SubgraphExecutor::WorkerLoop(WorkerState &state)
{
  uint64_t observed_epoch = 0;
  while (true) {
    const uint64_t requested_epoch = WaitForRequest(state, observed_epoch);
    if (stopping_.load(std::memory_order_acquire)) {
      return;
    }

    RuntimeGraph &graph = *state.graph;
    for (size_t index = 0; index < graph.execution_nodes.size(); ++index) {
      ExecuteRuntimeNode(graph, index);
    }

    state.completed_epoch.store(requested_epoch, std::memory_order_release);
    observed_epoch = requested_epoch;
  }
}

void SubgraphExecutor::StartWorkers()
{
  execute_epoch_ = 0;
  stopping_.store(false, std::memory_order_release);
  worker_states_.clear();
  worker_states_.reserve(runtime_graphs_.size());
  for (RuntimeGraph &graph : runtime_graphs_) {
    auto state = std::make_unique<WorkerState>();
    state->graph = &graph;
    worker_states_.push_back(std::move(state));
  }

  workers_.clear();
  workers_.reserve(worker_states_.size());
  try {
    for (const std::unique_ptr<WorkerState> &state : worker_states_) {
      workers_.emplace_back(&SubgraphExecutor::WorkerLoop, this,
                            std::ref(*state));
    }
  }
  catch (...) {
    StopWorkers();
    throw;
  }
}

void SubgraphExecutor::StopWorkers()
{
  if (workers_.empty()) {
    worker_states_.clear();
    return;
  }

  stopping_.store(true, std::memory_order_release);
  for (const std::unique_ptr<WorkerState> &state : worker_states_) {
    state->requested_epoch.fetch_add(1, std::memory_order_release);
    state->requested_epoch.notify_one();
  }
  for (std::thread &worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
  workers_.clear();
  worker_states_.clear();
}

void SubgraphExecutor::WaitForCompletion(
    WorkerState &state, uint64_t epoch) const
{
  while (state.completed_epoch.load(std::memory_order_acquire) < epoch) {
  }
}

SubgraphExecutor::SubgraphExecutor(FactorGraphPtr graph, InitArgsPtr init_args,
                                   size_t thread_num) :
    SubgraphExecutor(std::move(graph), std::move(init_args), thread_num,
                     SubgraphPartitionOptions{
                         .partition_count = thread_num,
                     })
{
}

SubgraphExecutor::SubgraphExecutor(FactorGraphPtr graph, InitArgsPtr init_args,
                                   size_t thread_num,
                                   SubgraphPartitionOptions partition_options) :
    Executor(std::move(graph), init_args),
    executor_init_args_(std::move(init_args)), thread_num_(thread_num),
    partition_options_(partition_options)
{
}

SubgraphExecutor::~SubgraphExecutor() { StopWorkers(); }

void SubgraphExecutor::Build()
{
  const FactorGraph &graph = GetGraph();
  built_ = false;
  StopWorkers();
  partition_options_.partition_count =
      std::min({partition_options_.partition_count, thread_num_,
                graph.GetFactorCount()});
  partition_result_ = OptimizeSubgraphPartition(graph, partition_options_);
  const FactorPartitions &partitions = partition_result_.partitions;

  runtime_graphs_.clear();
  runtime_graphs_.reserve(partitions.size());
  for (const std::vector<size_t> &partition : partitions) {
    runtime_graphs_.push_back(
        BuildRuntimeGraph(graph, partition, executor_init_args_));
  }
  field_count_ = graph.GetFields().size();
  factor_count_ = graph.GetFactorCount();
  StartWorkers();
  built_ = true;
}

void SubgraphExecutor::SetInput(const InputColumns &columns)
{
  assert(built_);
  if (columns.size() != field_count_) {
    throw std::invalid_argument(
        "input column count does not match FactorGraph");
  }
  for (RuntimeGraph &graph : runtime_graphs_) {
    SetRuntimeInput(graph, columns);
  }
}

void SubgraphExecutor::SetOutput(const OutputColumns &columns)
{
  assert(built_);
  if (columns.size() != factor_count_) {
    throw std::invalid_argument(
        "output column count does not match FactorGraph");
  }
  for (RuntimeGraph &graph : runtime_graphs_) {
    BindRuntimeOutputs(graph, columns);
  }
}

void SubgraphExecutor::Execute()
{
  assert(built_);
  const uint64_t epoch = ++execute_epoch_;
  for (const std::unique_ptr<WorkerState> &state : worker_states_) {
    state->requested_epoch.store(epoch, std::memory_order_release);
    state->requested_epoch.notify_one();
  }
  for (const std::unique_ptr<WorkerState> &state : worker_states_) {
    WaitForCompletion(*state, epoch);
  }
}

void SubgraphExecutor::OnDayBegin()
{
  assert(built_);
  for (RuntimeGraph &graph : runtime_graphs_) {
    OnRuntimeDayBegin(graph);
  }
}

void SubgraphExecutor::OnDayEnd()
{
  assert(built_);
  for (RuntimeGraph &graph : runtime_graphs_) {
    OnRuntimeDayEnd(graph);
  }
}

void SubgraphExecutor::SaveCheckpointToArchive(
    cereal::BinaryOutputArchive &archive) const
{
  for (const RuntimeGraph &graph : runtime_graphs_) {
    SaveRuntimeGraph(graph, archive);
  }
}

void SubgraphExecutor::LoadCheckpointFromArchive(
    cereal::BinaryInputArchive &archive)
{
  for (RuntimeGraph &graph : runtime_graphs_) {
    LoadRuntimeGraph(graph, archive);
  }
}

void SubgraphExecutor::ExpandStockNumber(size_t stock_num)
{
  executor_init_args_->stock_num = stock_num;
  for (RuntimeGraph &graph : runtime_graphs_) {
    ExpandRuntimeGraph(graph, stock_num);
  }
}

size_t SubgraphExecutor::GetThreadNum() const { return thread_num_; }

SubgraphPartitionResult SubgraphExecutor::GetPartitionResult() const
{
  return partition_result_;
}

}  // namespace factor_compute
