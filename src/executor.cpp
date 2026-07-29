#include "executor.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "operators/op_factory.h"
#include "utils/buffer.h"
#include "utils/factor_utils.h"
#include "utils/thread_pool.h"

namespace factor_compute {
namespace {

struct RuntimeInputBinding {
  size_t column_index;
  FactorNodeId node_id;
};

struct RuntimeGraph {
  InitArgsPtr init_args;
  std::vector<OperatorPtr> runtime_nodes;
  std::vector<OperatorType> node_types;
  std::vector<Buffer> output_buffers;
  std::vector<ConstColumn> results;
  std::vector<Column> bound_outputs;
  std::vector<OpInput> node_inputs;
  std::vector<OpOutput> node_outputs;
  std::vector<OperatorPtr> execution_nodes;
  std::vector<FactorNodeId> execution_node_ids;
  std::vector<std::vector<FactorNodeId>> input_dependencies;
  std::vector<std::vector<FactorNodeId>> output_dependents;
  std::vector<FactorNodeId> root_ids;
  std::vector<RuntimeInputBinding> input_bindings;
  std::vector<size_t> factor_indices;
  size_t input_column_count = 0;
  size_t factor_count = 0;
};

void BindRuntimeNodeInput(RuntimeGraph &graph, FactorNodeId node_id)
{
  std::vector<ConstColumn> input_columns;
  input_columns.reserve(graph.input_dependencies[node_id].size());
  for (const FactorNodeId dependency : graph.input_dependencies[node_id]) {
    input_columns.push_back(graph.results[dependency]);
  }
  graph.node_inputs[node_id].Set(input_columns);
}

void BindRuntimeNodeOutput(RuntimeGraph &graph, FactorNodeId node_id)
{
  Column output = graph.bound_outputs[node_id];
  if (output.empty()) {
    output = graph.output_buffers[node_id].Get();
  }
  graph.node_outputs[node_id].Set(output);
}

void BindRuntimeNode(RuntimeGraph &graph, FactorNodeId node_id)
{
  BindRuntimeNodeInput(graph, node_id);
  BindRuntimeNodeOutput(graph, node_id);
}

void BindRuntimeDependents(RuntimeGraph &graph, FactorNodeId node_id)
{
  for (const FactorNodeId dependent : graph.output_dependents[node_id]) {
    if (graph.runtime_nodes[dependent] == nullptr) {
      continue;
    }
    BindRuntimeNodeInput(graph, dependent);
  }
}

RuntimeGraph BuildRuntimeGraph(const FactorGraph &graph,
                               const std::vector<size_t> &factor_indices,
                               const InitArgsPtr &init_args)
{
  RuntimeGraph runtime_graph;
  runtime_graph.init_args = init_args;
  runtime_graph.factor_count = graph.GetFactorCount();
  runtime_graph.factor_indices = factor_indices;
  runtime_graph.root_ids.reserve(factor_indices.size());

  const std::vector<FactorNode> &nodes = graph.GetNodes();
  const std::vector<FactorNodeId> &factor_roots = graph.GetFactorRoots();
  std::vector<OperatorPtr> runtime_nodes(nodes.size());
  runtime_graph.output_buffers.resize(nodes.size());
  runtime_graph.results.resize(nodes.size());
  runtime_graph.bound_outputs.resize(nodes.size());
  runtime_graph.node_inputs.resize(nodes.size());
  runtime_graph.node_outputs.resize(nodes.size());
  runtime_graph.node_types.reserve(nodes.size());
  for (const FactorNode &node : nodes) {
    runtime_graph.node_types.push_back(node.operator_type);
  }
  std::function<OperatorPtr(FactorNodeId)> materialize =
      [&](FactorNodeId node_id) -> OperatorPtr
  {
    if (node_id >= nodes.size()) {
      throw std::invalid_argument("FactorGraph node index is out of range");
    }
    if (runtime_nodes[node_id] != nullptr) {
      return runtime_nodes[node_id];
    }

    const FactorNode &node = nodes[node_id];
    std::vector<Arg> arguments;
    arguments.reserve(node.arguments.size());
    for (const FactorArgument &argument : node.arguments) {
      if (const auto *dependency = std::get_if<FactorNodeId>(&argument)) {
        materialize(*dependency);
        arguments.emplace_back(OperatorInput{});
      } else if (const auto *integer = std::get_if<int>(&argument)) {
        arguments.emplace_back(*integer);
      } else if (const auto *number = std::get_if<double>(&argument)) {
        arguments.emplace_back(*number);
      } else if (const auto *text = std::get_if<std::string>(&argument)) {
        arguments.emplace_back(*text);
      }
    }
    OperatorPtr op = OperatorFactory::Create(std::move(arguments),
                                             OpInitArgs{.config = init_args},
                                             node.operator_type);
    runtime_nodes[node_id] = op;
    if (node.operator_type != OperatorType::Data) {
      runtime_graph.output_buffers[node_id].Resize(init_args->stock_num);
      const Column output = runtime_graph.output_buffers[node_id].Get();
      runtime_graph.results[node_id] = output;
    }
    return op;
  };

  std::vector<bool> visited(nodes.size(), false);
  std::function<void(FactorNodeId)> collect_execution_nodes =
      [&](FactorNodeId node_id)
  {
    if (visited[node_id]) {
      return;
    }
    visited[node_id] = true;
    for (const FactorNodeId dependency : nodes[node_id].input_dependencies) {
      collect_execution_nodes(dependency);
    }
    if (nodes[node_id].is_executable) {
      runtime_graph.execution_node_ids.push_back(node_id);
    }
  };

  for (const size_t factor_index : factor_indices) {
    if (factor_index >= factor_roots.size()) {
      throw std::invalid_argument("FactorGraph factor index is out of range");
    }
    const FactorNodeId root_id = factor_roots[factor_index];
    materialize(root_id);
    runtime_graph.root_ids.push_back(root_id);
    collect_execution_nodes(root_id);
  }

  std::unordered_map<std::string, FactorNodeId> input_node_ids;
  for (FactorNodeId node_id = 0; node_id < nodes.size(); ++node_id) {
    if (runtime_nodes[node_id] == nullptr ||
        nodes[node_id].operator_type != OperatorType::Data ||
        nodes[node_id].arguments.size() != 1) {
      continue;
    }
    const auto *field =
        std::get_if<std::string>(&nodes[node_id].arguments.front());
    if (field == nullptr) {
      throw std::invalid_argument(
          "FactorGraph data node has invalid arguments");
    }
    input_node_ids.emplace(*field, node_id);
  }

  runtime_graph.input_column_count = graph.GetFields().size();
  runtime_graph.input_bindings.reserve(input_node_ids.size());
  for (size_t column_index = 0; column_index < graph.GetFields().size();
       ++column_index) {
    const std::string &field = graph.GetFields()[column_index];
    const auto input = input_node_ids.find(field);
    if (input != input_node_ids.end()) {
      runtime_graph.input_bindings.push_back({
          .column_index = column_index,
          .node_id = input->second,
      });
    }
  }
  runtime_graph.runtime_nodes = std::move(runtime_nodes);
  runtime_graph.input_dependencies.resize(nodes.size());
  runtime_graph.output_dependents.resize(nodes.size());
  for (FactorNodeId node_id = 0; node_id < nodes.size(); ++node_id) {
    runtime_graph.input_dependencies[node_id] =
        nodes[node_id].input_dependencies;
    for (const FactorNodeId dependency : nodes[node_id].input_dependencies) {
      runtime_graph.output_dependents[dependency].push_back(node_id);
    }
  }
  runtime_graph.execution_nodes.reserve(
      runtime_graph.execution_node_ids.size());
  for (const FactorNodeId node_id : runtime_graph.execution_node_ids) {
    runtime_graph.execution_nodes.push_back(
        runtime_graph.runtime_nodes[node_id]);
    BindRuntimeNode(runtime_graph, node_id);
  }
  return runtime_graph;
}

RuntimeGraph BuildRuntimeGraph(const FactorGraph &graph,
                               const InitArgsPtr &init_args)
{
  std::vector<size_t> factor_indices(graph.GetFactorCount());
  for (size_t index = 0; index < factor_indices.size(); ++index) {
    factor_indices[index] = index;
  }
  return BuildRuntimeGraph(graph, factor_indices, init_args);
}

void SetRuntimeInput(RuntimeGraph &graph, const InputColumns &columns)
{
  if (columns.size() != graph.input_column_count) {
    throw std::invalid_argument(
        "input column count does not match FactorGraph");
  }
  for (const ConstColumn column : columns) {
    if (column.size() != graph.init_args->stock_num) {
      throw std::invalid_argument("input column size must equal stock_num");
    }
  }
  for (const RuntimeInputBinding &binding : graph.input_bindings) {
    graph.results[binding.node_id] = columns[binding.column_index];
    BindRuntimeDependents(graph, binding.node_id);
  }
}

void BindRuntimeOutputs(RuntimeGraph &graph, const OutputColumns &columns)
{
  if (columns.size() != graph.factor_count) {
    throw std::invalid_argument(
        "output column count must equal factor expression count");
  }
  for (const Column column : columns) {
    if (column.size() != graph.init_args->stock_num) {
      throw std::invalid_argument("output column size must equal stock_num");
    }
  }
  for (size_t local_factor = 0; local_factor < graph.root_ids.size();
       ++local_factor) {
    const size_t factor_index = graph.factor_indices[local_factor];
    const FactorNodeId root_id = graph.root_ids[local_factor];
    const Column output = columns.at(factor_index);
    graph.bound_outputs[root_id] = output;
    graph.results[root_id] = output;
    BindRuntimeNodeOutput(graph, root_id);
    BindRuntimeDependents(graph, root_id);
  }
}

void ExecuteRuntimeNode(RuntimeGraph &graph, size_t execution_index)
{
  const FactorNodeId node_id = graph.execution_node_ids[execution_index];
  graph.execution_nodes[execution_index]->Update(graph.node_inputs[node_id],
                                                 graph.node_outputs[node_id]);
}

void OnRuntimeDayBegin(RuntimeGraph &graph)
{
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->OnDayBegin();
  }
}

void OnRuntimeDayEnd(RuntimeGraph &graph)
{
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->OnDayEnd();
  }
}

void SaveRuntimeGraph(const RuntimeGraph &graph,
                      cereal::BinaryOutputArchive &archive)
{
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->SaveCheckpoint(archive);
  }
}

void LoadRuntimeGraph(RuntimeGraph &graph, cereal::BinaryInputArchive &archive)
{
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->LoadCheckpoint(archive);
  }
}

void ExpandRuntimeGraph(RuntimeGraph &graph, size_t stock_num)
{
  for (FactorNodeId node_id = 0; node_id < graph.runtime_nodes.size();
       ++node_id) {
    const OperatorPtr &node = graph.runtime_nodes[node_id];
    if (node == nullptr) {
      continue;
    }
    node->ExpandStockNumber(stock_num);
    if (graph.node_types[node_id] == OperatorType::Data) {
      graph.results[node_id] = {};
      continue;
    }

    graph.output_buffers[node_id].Resize(stock_num);
    Column output = graph.bound_outputs[node_id];
    if (output.size() != stock_num) {
      graph.bound_outputs[node_id] = {};
      output = graph.output_buffers[node_id].Get();
    }
    graph.results[node_id] = output;
  }
  for (const FactorNodeId node_id : graph.execution_node_ids) {
    BindRuntimeNode(graph, node_id);
  }
}

}  // namespace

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

Executor::Executor(InitArgsPtr init_args) : init_args_(std::move(init_args))
{
  FactorUtils::ValidateInitArgs(*init_args_);
}

void Executor::SetGraph(std::shared_ptr<const FactorGraph> graph)
{
  if (graph == nullptr || graph->GetFactorCount() == 0) {
    throw std::invalid_argument("executor requires at least one factor");
  }
  graph_ = std::move(graph);
}

std::unique_ptr<Executor> Executor::Create(
    std::shared_ptr<const FactorGraph> graph, const ExecutorConfig &config)
{
  if (graph == nullptr || graph->GetFactorCount() == 0) {
    throw std::invalid_argument("executor requires at least one factor");
  }
  auto init_args = std::make_shared<InitArgs>(config.init_args);
  FactorUtils::ValidateInitArgs(*init_args);

  ExecutorStrategy strategy = config.strategy;
  if (strategy == ExecutorStrategy::kAuto) {
    if (init_args->thread_num == 1) {
      strategy = ExecutorStrategy::kSequential;
    } else if (graph->GetFactorCount() == 1) {
      strategy = ExecutorStrategy::kParallel;
    } else {
      strategy = ExecutorStrategy::kSubgraph;
    }
  }

  std::unique_ptr<Executor> executor;
  switch (strategy) {
    case ExecutorStrategy::kAuto:
      throw std::logic_error("auto executor strategy was not resolved");
    case ExecutorStrategy::kSequential:
      executor = std::make_unique<SequentialExecutor>(init_args);
      break;
    case ExecutorStrategy::kParallel:
      executor =
          std::make_unique<ParallelExecutor>(init_args, init_args->thread_num);
      break;
    case ExecutorStrategy::kSubgraph:
      if (config.subgraph_partition_options.has_value()) {
        executor = std::make_unique<SubgraphExecutor>(
            init_args, init_args->thread_num,
            *config.subgraph_partition_options);
      } else {
        executor = std::make_unique<SubgraphExecutor>(init_args,
                                                      init_args->thread_num);
      }
      break;
  }
  executor->SetGraph(graph);
  executor->Build(std::move(graph));
  return executor;
}

void Executor::SaveCheckpoint(const std::string &filepath) const
{
  std::ofstream output(filepath, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to open checkpoint for writing");
  }
  cereal::BinaryOutputArchive archive(output);
  archive(init_args_->stock_num, graph_->GetFactorCount());
  SaveCheckpointToArchive(archive);
}

void Executor::LoadCheckpoint(const std::string &filepath)
{
  std::ifstream input(filepath, std::ios::binary);
  if (!input) {
    throw std::runtime_error("failed to open checkpoint for reading");
  }
  cereal::BinaryInputArchive archive(input);
  size_t checkpoint_stock_num = 0;
  size_t checkpoint_factor_count = 0;
  archive(checkpoint_stock_num, checkpoint_factor_count);
  if (checkpoint_factor_count != graph_->GetFactorCount()) {
    throw std::runtime_error("checkpoint factor count does not match graph");
  }
  if (checkpoint_stock_num > init_args_->stock_num) {
    throw std::runtime_error(
        "checkpoint stock count exceeds configured stock count");
  }
  LoadCheckpointFromArchive(archive);
  if (checkpoint_stock_num < init_args_->stock_num) {
    ExpandStockNumber(init_args_->stock_num);
  }
}

size_t Executor::GetOutputColumnSize() const { return init_args_->stock_num; }

size_t Executor::GetOutputSize() const
{
  return graph_->GetFactorCount() * GetOutputColumnSize();
}

const std::vector<std::string> &Executor::GetFields() const
{
  return graph_->GetFields();
}

std::vector<std::string> Executor::GetFactorExpressions() const
{
  return graph_->GetFactorExpressions();
}

const FactorGraph &Executor::GetGraph() const { return *graph_; }

class SequentialExecutor::Impl {
public:
  explicit Impl(InitArgsPtr init_args) : init_args(std::move(init_args)) {}

  InitArgsPtr init_args;
  RuntimeGraph runtime_graph;
  bool built = false;
};

SequentialExecutor::SequentialExecutor(InitArgsPtr init_args) :
    Executor(init_args), impl_(std::make_unique<Impl>(std::move(init_args)))
{
}

SequentialExecutor::SequentialExecutor() :
    SequentialExecutor(std::make_shared<InitArgs>(1))
{
}

SequentialExecutor::~SequentialExecutor() = default;

void SequentialExecutor::Build(std::shared_ptr<const FactorGraph> graph)
{
  impl_->runtime_graph = BuildRuntimeGraph(*graph, impl_->init_args);
  impl_->built = true;
}

void SequentialExecutor::SetInput(const InputColumns &columns)
{
  assert(impl_->built);
  SetRuntimeInput(impl_->runtime_graph, columns);
}

void SequentialExecutor::SetOutput(const OutputColumns &columns)
{
  assert(impl_->built);
  BindRuntimeOutputs(impl_->runtime_graph, columns);
}

void SequentialExecutor::Execute()
{
  assert(impl_->built);
  for (size_t index = 0; index < impl_->runtime_graph.execution_nodes.size();
       ++index) {
    ExecuteRuntimeNode(impl_->runtime_graph, index);
  }
}

void SequentialExecutor::OnDayBegin()
{
  assert(impl_->built);
  OnRuntimeDayBegin(impl_->runtime_graph);
}

void SequentialExecutor::OnDayEnd()
{
  assert(impl_->built);
  OnRuntimeDayEnd(impl_->runtime_graph);
}

void SequentialExecutor::SaveCheckpointToArchive(
    cereal::BinaryOutputArchive &archive) const
{
  SaveRuntimeGraph(impl_->runtime_graph, archive);
}

void SequentialExecutor::LoadCheckpointFromArchive(
    cereal::BinaryInputArchive &archive)
{
  LoadRuntimeGraph(impl_->runtime_graph, archive);
}

void SequentialExecutor::ExpandStockNumber(size_t stock_num)
{
  impl_->init_args->stock_num = stock_num;
  ExpandRuntimeGraph(impl_->runtime_graph, stock_num);
}

class ParallelExecutor::Impl {
public:
  Impl(InitArgsPtr init_args, size_t thread_num) :
      init_args(std::move(init_args)), thread_pool(thread_num)
  {
  }

  InitArgsPtr init_args;
  ThreadPool thread_pool;
  RuntimeGraph runtime_graph;
  std::vector<std::vector<size_t>> dependents;
  std::vector<size_t> dependency_counts;
  std::vector<size_t> ready_nodes;
  std::vector<std::atomic<size_t>> remaining_dependencies;
  bool built = false;
};

ParallelExecutor::ParallelExecutor(InitArgsPtr init_args, size_t thread_num) :
    Executor(init_args),
    impl_(std::make_unique<Impl>(std::move(init_args), thread_num))
{
}

ParallelExecutor::ParallelExecutor(size_t thread_num) :
    ParallelExecutor(std::make_shared<InitArgs>(1, thread_num), thread_num)
{
}

ParallelExecutor::~ParallelExecutor() = default;

void ParallelExecutor::Build(std::shared_ptr<const FactorGraph> graph)
{
  impl_->runtime_graph = BuildRuntimeGraph(*graph, impl_->init_args);
  const size_t execution_node_count =
      impl_->runtime_graph.execution_nodes.size();
  std::unordered_map<FactorNodeId, size_t> node_indices;
  node_indices.reserve(execution_node_count);
  for (size_t index = 0; index < execution_node_count; ++index) {
    node_indices.emplace(impl_->runtime_graph.execution_node_ids[index], index);
  }

  std::vector<std::vector<size_t>> dependents(execution_node_count);
  std::vector<size_t> dependency_counts(execution_node_count, 0);
  for (size_t parent_index = 0; parent_index < execution_node_count;
       ++parent_index) {
    const FactorNodeId parent_id =
        impl_->runtime_graph.execution_node_ids[parent_index];
    std::unordered_set<size_t> unique_dependencies;
    for (const FactorNodeId dependency :
         impl_->runtime_graph.input_dependencies[parent_id]) {
      const auto child_index = node_indices.find(dependency);
      if (child_index == node_indices.end() ||
          !unique_dependencies.insert(child_index->second).second) {
        continue;
      }
      dependents[child_index->second].push_back(parent_index);
      ++dependency_counts[parent_index];
    }
  }

  impl_->dependents = std::move(dependents);
  impl_->dependency_counts = std::move(dependency_counts);
  impl_->ready_nodes.clear();
  impl_->ready_nodes.reserve(execution_node_count);
  for (size_t index = 0; index < execution_node_count; ++index) {
    if (impl_->dependency_counts[index] == 0) {
      impl_->ready_nodes.push_back(index);
    }
  }
  impl_->remaining_dependencies =
      std::vector<std::atomic<size_t>>(execution_node_count);
  impl_->built = true;
}

void ParallelExecutor::SetInput(const InputColumns &columns)
{
  assert(impl_->built);
  SetRuntimeInput(impl_->runtime_graph, columns);
}

void ParallelExecutor::SetOutput(const OutputColumns &columns)
{
  assert(impl_->built);
  BindRuntimeOutputs(impl_->runtime_graph, columns);
}

void ParallelExecutor::Execute()
{
  assert(impl_->built);

  for (size_t index = 0; index < impl_->runtime_graph.execution_nodes.size();
       ++index) {
    impl_->remaining_dependencies[index].store(impl_->dependency_counts[index],
                                               std::memory_order_relaxed);
  }

  std::function<void(size_t)> submit;
  submit = [&](size_t index)
  {
    impl_->thread_pool.SubmitVoid(
        [&, index]()
        {
          ExecuteRuntimeNode(impl_->runtime_graph, index);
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

void ParallelExecutor::OnDayBegin()
{
  assert(impl_->built);
  OnRuntimeDayBegin(impl_->runtime_graph);
}

void ParallelExecutor::OnDayEnd()
{
  assert(impl_->built);
  OnRuntimeDayEnd(impl_->runtime_graph);
}

void ParallelExecutor::SaveCheckpointToArchive(
    cereal::BinaryOutputArchive &archive) const
{
  SaveRuntimeGraph(impl_->runtime_graph, archive);
}

void ParallelExecutor::LoadCheckpointFromArchive(
    cereal::BinaryInputArchive &archive)
{
  LoadRuntimeGraph(impl_->runtime_graph, archive);
}

void ParallelExecutor::ExpandStockNumber(size_t stock_num)
{
  impl_->init_args->stock_num = stock_num;
  ExpandRuntimeGraph(impl_->runtime_graph, stock_num);
}

size_t ParallelExecutor::GetThreadNum() const
{
  return impl_->thread_pool.GetThreadNum();
}

class SubgraphExecutor::Impl {
public:
  Impl(InitArgsPtr init_args, size_t thread_num,
       SubgraphPartitionOptions partition_options) :
      init_args(std::move(init_args)), thread_num(thread_num),
      partition_options(partition_options)
  {
  }

  ~Impl() { StopWorkers(); }

  struct alignas(64) WorkerState {
    RuntimeGraph *graph = nullptr;
    std::atomic<uint64_t> requested_epoch{0};
    std::atomic<uint64_t> completed_epoch{0};
  };

  uint64_t WaitForRequest(WorkerState &state, uint64_t observed_epoch) const
  {
    uint64_t requested_epoch =
        state.requested_epoch.load(std::memory_order_acquire);
    while (requested_epoch == observed_epoch &&
           !stopping.load(std::memory_order_acquire)) {
      state.requested_epoch.wait(observed_epoch, std::memory_order_acquire);
      requested_epoch = state.requested_epoch.load(std::memory_order_acquire);
    }
    return requested_epoch;
  }

  void WorkerLoop(WorkerState &state)
  {
    uint64_t observed_epoch = 0;
    while (true) {
      const uint64_t requested_epoch = WaitForRequest(state, observed_epoch);
      if (stopping.load(std::memory_order_acquire)) {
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

  void StartWorkers()
  {
    execute_epoch = 0;
    stopping.store(false, std::memory_order_release);
    worker_states.clear();
    worker_states.reserve(runtime_graphs.size());
    for (RuntimeGraph &graph : runtime_graphs) {
      auto state = std::make_unique<WorkerState>();
      state->graph = &graph;
      worker_states.push_back(std::move(state));
    }

    workers.clear();
    workers.reserve(worker_states.size());
    try {
      for (const std::unique_ptr<WorkerState> &state : worker_states) {
        workers.emplace_back(&Impl::WorkerLoop, this, std::ref(*state));
      }
    }
    catch (...) {
      StopWorkers();
      throw;
    }
  }

  void StopWorkers()
  {
    if (workers.empty()) {
      worker_states.clear();
      return;
    }

    stopping.store(true, std::memory_order_release);
    for (const std::unique_ptr<WorkerState> &state : worker_states) {
      state->requested_epoch.fetch_add(1, std::memory_order_release);
      state->requested_epoch.notify_one();
    }
    for (std::thread &worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
    workers.clear();
    worker_states.clear();
  }

  void WaitForCompletion(WorkerState &state, uint64_t epoch) const
  {
    while (state.completed_epoch.load(std::memory_order_acquire) < epoch) {
    }
  }

  InitArgsPtr init_args;
  size_t thread_num;
  SubgraphPartitionOptions partition_options;
  SubgraphPartitionResult partition_result;
  std::vector<RuntimeGraph> runtime_graphs;
  std::vector<std::unique_ptr<WorkerState>> worker_states;
  std::vector<std::thread> workers;
  std::atomic<bool> stopping{false};
  uint64_t execute_epoch = 0;
  size_t field_count = 0;
  size_t factor_count = 0;
  bool built = false;
};

SubgraphExecutor::SubgraphExecutor(InitArgsPtr init_args, size_t thread_num) :
    SubgraphExecutor(std::move(init_args), thread_num,
                     SubgraphPartitionOptions{
                         .partition_count = thread_num,
                     })
{
}

SubgraphExecutor::SubgraphExecutor(InitArgsPtr init_args, size_t thread_num,
                                   SubgraphPartitionOptions partition_options) :
    Executor(init_args),
    impl_(std::make_unique<Impl>(std::move(init_args), thread_num,
                                 partition_options))
{
}

SubgraphExecutor::~SubgraphExecutor() = default;

void SubgraphExecutor::Build(std::shared_ptr<const FactorGraph> graph)
{
  if (graph == nullptr || graph->GetFactorCount() == 0) {
    throw std::invalid_argument(
        "SubgraphExecutor requires at least one factor");
  }
  impl_->built = false;
  impl_->StopWorkers();
  impl_->partition_options.partition_count =
      std::min({impl_->partition_options.partition_count, impl_->thread_num,
                graph->GetFactorCount()});
  impl_->partition_result =
      OptimizeSubgraphPartition(*graph, impl_->partition_options);
  const FactorPartitions &partitions = impl_->partition_result.partitions;

  impl_->runtime_graphs.clear();
  impl_->runtime_graphs.reserve(partitions.size());
  for (const std::vector<size_t> &partition : partitions) {
    impl_->runtime_graphs.push_back(
        BuildRuntimeGraph(*graph, partition, impl_->init_args));
  }
  impl_->field_count = graph->GetFields().size();
  impl_->factor_count = graph->GetFactorCount();
  impl_->StartWorkers();
  impl_->built = true;
}

void SubgraphExecutor::SetInput(const InputColumns &columns)
{
  assert(impl_->built);
  if (columns.size() != impl_->field_count) {
    throw std::invalid_argument(
        "input column count does not match FactorGraph");
  }
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    SetRuntimeInput(graph, columns);
  }
}

void SubgraphExecutor::SetOutput(const OutputColumns &columns)
{
  assert(impl_->built);
  if (columns.size() != impl_->factor_count) {
    throw std::invalid_argument(
        "output column count does not match FactorGraph");
  }
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    BindRuntimeOutputs(graph, columns);
  }
}

void SubgraphExecutor::Execute()
{
  assert(impl_->built);
  const uint64_t epoch = ++impl_->execute_epoch;
  for (const std::unique_ptr<Impl::WorkerState> &state : impl_->worker_states) {
    state->requested_epoch.store(epoch, std::memory_order_release);
    state->requested_epoch.notify_one();
  }
  for (const std::unique_ptr<Impl::WorkerState> &state : impl_->worker_states) {
    impl_->WaitForCompletion(*state, epoch);
  }
}

void SubgraphExecutor::OnDayBegin()
{
  assert(impl_->built);
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    OnRuntimeDayBegin(graph);
  }
}

void SubgraphExecutor::OnDayEnd()
{
  assert(impl_->built);
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    OnRuntimeDayEnd(graph);
  }
}

void SubgraphExecutor::SaveCheckpointToArchive(
    cereal::BinaryOutputArchive &archive) const
{
  for (const RuntimeGraph &graph : impl_->runtime_graphs) {
    SaveRuntimeGraph(graph, archive);
  }
}

void SubgraphExecutor::LoadCheckpointFromArchive(
    cereal::BinaryInputArchive &archive)
{
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    LoadRuntimeGraph(graph, archive);
  }
}

void SubgraphExecutor::ExpandStockNumber(size_t stock_num)
{
  impl_->init_args->stock_num = stock_num;
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    ExpandRuntimeGraph(graph, stock_num);
  }
}

size_t SubgraphExecutor::GetThreadNum() const { return impl_->thread_num; }

SubgraphPartitionResult SubgraphExecutor::GetPartitionResult() const
{
  return impl_->partition_result;
}

std::unique_ptr<Executor> CreateExecutor(
    std::shared_ptr<const FactorGraph> graph, const ExecutorConfig &config)
{
  return Executor::Create(std::move(graph), config);
}

}  // namespace factor_compute
