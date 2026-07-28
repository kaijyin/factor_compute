#include "executor.h"

#include "operators/op_factor.h"
#include "utils/buffer.h"
#include "utils/factor_utils.h"
#include "utils/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace factor_compute {
namespace {

struct RuntimeGraph {
  std::vector<OperatorPtr> runtime_nodes;
  std::vector<OperatorType> node_types;
  std::vector<Buffer> output_buffers;
  std::vector<ConstColumn> results;
  std::vector<Column> bound_outputs;
  std::vector<OperatorPtr> execution_nodes;
  std::vector<DagNodeId> execution_node_ids;
  std::vector<std::vector<DagNodeId>> dependencies;
  std::vector<DagNodeId> root_ids;
  std::vector<DagNodeId> input_node_ids;
  std::vector<size_t> factor_indices;
};

RuntimeGraph BuildRuntimeGraph(const DagGraph &graph,
                               const std::vector<size_t> &factor_indices,
                               const InitArgsPtr &init_args) {
  RuntimeGraph runtime_graph;
  runtime_graph.factor_indices = factor_indices;
  runtime_graph.root_ids.reserve(factor_indices.size());

  const std::vector<DagNode> &nodes = graph.GetNodes();
  std::vector<OperatorPtr> runtime_nodes(nodes.size());
  runtime_graph.output_buffers.resize(nodes.size());
  runtime_graph.results.resize(nodes.size());
  runtime_graph.bound_outputs.resize(nodes.size());
  runtime_graph.node_types.reserve(nodes.size());
  for (const DagNode &node : nodes) {
    runtime_graph.node_types.push_back(node.operator_type);
  }
  std::function<OperatorPtr(DagNodeId)> materialize =
      [&](DagNodeId node_id) -> OperatorPtr {
    if (node_id >= nodes.size()) {
      throw std::invalid_argument("DagGraph node index is out of range");
    }
    if (runtime_nodes[node_id] != nullptr) {
      return runtime_nodes[node_id];
    }

    const DagNode &node = nodes[node_id];
    std::vector<Arg> arguments;
    arguments.reserve(node.arguments.size());
    for (const DagArgument &argument : node.arguments) {
      if (const auto *dependency = std::get_if<DagNodeId>(&argument)) {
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
    OperatorPtr op = OperatorFactor::Create(std::move(arguments),
                                            OpInitArgs{.config = init_args},
                                            node.operator_type);
    runtime_nodes[node_id] = op;
    if (node.operator_type != OperatorType::Data) {
      runtime_graph.output_buffers[node_id].Resize(init_args->stock_num);
      const Column output = runtime_graph.output_buffers[node_id].Get();
      op->BindOutput(output);
      if (node.operator_type == OperatorType::Constant) {
        op->Update();
      }
      runtime_graph.results[node_id] = output;
    }
    return op;
  };

  std::vector<bool> visited(nodes.size(), false);
  std::function<void(DagNodeId)> collect_execution_nodes =
      [&](DagNodeId node_id) {
        if (visited[node_id]) {
          return;
        }
        visited[node_id] = true;
        for (const DagNodeId dependency : nodes[node_id].dependencies) {
          collect_execution_nodes(dependency);
        }
        if (nodes[node_id].is_executable) {
          runtime_graph.execution_node_ids.push_back(node_id);
        }
      };

  for (const size_t factor_index : factor_indices) {
    if (factor_index >= graph.GetFactorRoots().size()) {
      throw std::invalid_argument("DagGraph factor index is out of range");
    }
    const DagNodeId root_id = graph.GetFactorRoots()[factor_index];
    materialize(root_id);
    runtime_graph.root_ids.push_back(root_id);
    collect_execution_nodes(root_id);
  }

  std::unordered_map<std::string, DagNodeId> input_node_ids;
  for (DagNodeId node_id = 0; node_id < nodes.size(); ++node_id) {
    if (runtime_nodes[node_id] == nullptr ||
        nodes[node_id].operator_type != OperatorType::Data ||
        nodes[node_id].arguments.size() != 1) {
      continue;
    }
    const auto *field =
        std::get_if<std::string>(&nodes[node_id].arguments.front());
    if (field == nullptr) {
      throw std::invalid_argument("DagGraph data node has invalid arguments");
    }
    input_node_ids.emplace(*field, node_id);
  }

  runtime_graph.input_node_ids.reserve(graph.GetFields().size());
  for (const std::string &field : graph.GetFields()) {
    const auto input = input_node_ids.find(field);
    runtime_graph.input_node_ids.push_back(
        input == input_node_ids.end() ? kInvalidDagNodeId : input->second);
  }
  runtime_graph.runtime_nodes = std::move(runtime_nodes);
  runtime_graph.dependencies.resize(nodes.size());
  for (DagNodeId node_id = 0; node_id < nodes.size(); ++node_id) {
    runtime_graph.dependencies[node_id] = nodes[node_id].dependencies;
  }
  runtime_graph.execution_nodes.reserve(
      runtime_graph.execution_node_ids.size());
  for (const DagNodeId node_id : runtime_graph.execution_node_ids) {
    runtime_graph.execution_nodes.push_back(
        runtime_graph.runtime_nodes[node_id]);
  }
  return runtime_graph;
}

RuntimeGraph BuildRuntimeGraph(const DagGraph &graph,
                               const InitArgsPtr &init_args) {
  std::vector<size_t> factor_indices(graph.GetFactorCount());
  for (size_t index = 0; index < factor_indices.size(); ++index) {
    factor_indices[index] = index;
  }
  return BuildRuntimeGraph(graph, factor_indices, init_args);
}

void SetRuntimeInput(RuntimeGraph &graph, const InputColumns &columns) {
  if (columns.size() != graph.input_node_ids.size()) {
    throw std::invalid_argument("input column count does not match DagGraph");
  }
  for (size_t field = 0; field < columns.size(); ++field) {
    const DagNodeId node_id = graph.input_node_ids[field];
    if (node_id == kInvalidDagNodeId) {
      continue;
    }
    const Column output = graph.bound_outputs[node_id];
    if (output.empty()) {
      graph.results[node_id] = columns[field];
    } else {
      if (columns[field].data() != output.data()) {
        std::copy(columns[field].begin(), columns[field].end(), output.begin());
      }
      graph.results[node_id] = output;
    }
  }
}

void BindRuntimeOutputs(RuntimeGraph &graph, const OutputColumns &columns) {
  for (size_t local_factor = 0; local_factor < graph.root_ids.size();
       ++local_factor) {
    const size_t factor_index = graph.factor_indices[local_factor];
    const DagNodeId root_id = graph.root_ids[local_factor];
    const Column output = columns.at(factor_index);
    graph.bound_outputs[root_id] = output;
    if (graph.node_types[root_id] == OperatorType::Data) {
      const ConstColumn input = graph.results[root_id];
      if (!input.empty() && input.data() != output.data()) {
        std::copy(input.begin(), input.end(), output.begin());
      }
    } else {
      graph.runtime_nodes[root_id]->BindOutput(output);
      if (graph.node_types[root_id] == OperatorType::Constant) {
        graph.runtime_nodes[root_id]->Update();
      }
    }
    graph.results[root_id] = output;
  }
}

void ExecuteRuntimeNode(RuntimeGraph &graph, size_t execution_index) {
  const DagNodeId node_id = graph.execution_node_ids[execution_index];
  std::vector<ConstColumn> inputs;
  inputs.reserve(graph.dependencies[node_id].size());
  for (const DagNodeId dependency : graph.dependencies[node_id]) {
    inputs.push_back(graph.results[dependency]);
  }
  graph.execution_nodes[execution_index]->BindInput(inputs);
  graph.execution_nodes[execution_index]->Update();
}

void OnRuntimeDayBegin(RuntimeGraph &graph) {
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->OnDayBegin();
  }
}

void OnRuntimeDayEnd(RuntimeGraph &graph) {
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->OnDayEnd();
  }
}

void SaveRuntimeGraph(const RuntimeGraph &graph,
                      cereal::BinaryOutputArchive &archive) {
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->SaveCheckpoint(archive);
  }
}

void LoadRuntimeGraph(RuntimeGraph &graph,
                      cereal::BinaryInputArchive &archive) {
  for (const OperatorPtr &node : graph.execution_nodes) {
    node->LoadCheckpoint(archive);
  }
}

void ExpandRuntimeGraph(RuntimeGraph &graph, size_t stock_num) {
  for (DagNodeId node_id = 0; node_id < graph.runtime_nodes.size(); ++node_id) {
    const OperatorPtr &node = graph.runtime_nodes[node_id];
    if (node == nullptr) {
      continue;
    }
    node->ExpandStockNumber(stock_num);
    if (graph.node_types[node_id] == OperatorType::Data) {
      if (graph.bound_outputs[node_id].size() != stock_num) {
        graph.bound_outputs[node_id] = {};
        graph.results[node_id] = {};
      }
      continue;
    }

    graph.output_buffers[node_id].Resize(stock_num);
    if (graph.bound_outputs[node_id].size() == stock_num) {
      node->BindOutput(graph.bound_outputs[node_id]);
      if (graph.node_types[node_id] == OperatorType::Constant) {
        node->Update();
      }
      graph.results[node_id] = graph.bound_outputs[node_id];
    } else {
      graph.bound_outputs[node_id] = {};
      const Column output = graph.output_buffers[node_id].Get();
      node->BindOutput(output);
      if (graph.node_types[node_id] == OperatorType::Constant) {
        node->Update();
      }
      graph.results[node_id] = output;
    }
  }
}

} // namespace

class SequentialExecutor::Impl {
public:
  explicit Impl(InitArgsPtr init_args) : init_args(std::move(init_args)) {}

  InitArgsPtr init_args;
  RuntimeGraph runtime_graph;
  bool built = false;
};

SequentialExecutor::SequentialExecutor(InitArgsPtr init_args)
    : impl_(std::make_unique<Impl>(std::move(init_args))) {}

SequentialExecutor::SequentialExecutor()
    : SequentialExecutor(std::make_shared<InitArgs>(1)) {}

SequentialExecutor::~SequentialExecutor() = default;

void SequentialExecutor::Build(std::shared_ptr<const DagGraph> graph) {
  impl_->runtime_graph = BuildRuntimeGraph(*graph, impl_->init_args);
  impl_->built = true;
}

void SequentialExecutor::SetInput(const InputColumns &columns) {
  assert(impl_->built);
  SetRuntimeInput(impl_->runtime_graph, columns);
}

void SequentialExecutor::SetOutput(const OutputColumns &columns) {
  assert(impl_->built);
  BindRuntimeOutputs(impl_->runtime_graph, columns);
}

void SequentialExecutor::Execute() {
  assert(impl_->built);
  for (size_t index = 0; index < impl_->runtime_graph.execution_nodes.size();
       ++index) {
    ExecuteRuntimeNode(impl_->runtime_graph, index);
  }
}

void SequentialExecutor::OnDayBegin() {
  assert(impl_->built);
  OnRuntimeDayBegin(impl_->runtime_graph);
}

void SequentialExecutor::OnDayEnd() {
  assert(impl_->built);
  OnRuntimeDayEnd(impl_->runtime_graph);
}

void SequentialExecutor::SaveCheckpoint(
    cereal::BinaryOutputArchive &archive) const {
  SaveRuntimeGraph(impl_->runtime_graph, archive);
}

void SequentialExecutor::LoadCheckpoint(cereal::BinaryInputArchive &archive) {
  LoadRuntimeGraph(impl_->runtime_graph, archive);
}

void SequentialExecutor::ExpandStockNumber(size_t stock_num) {
  impl_->init_args->stock_num = stock_num;
  ExpandRuntimeGraph(impl_->runtime_graph, stock_num);
}

class ParallelExecutor::Impl {
public:
  Impl(InitArgsPtr init_args, size_t thread_num)
      : init_args(std::move(init_args)), thread_pool(thread_num) {}

  InitArgsPtr init_args;
  ThreadPool thread_pool;
  RuntimeGraph runtime_graph;
  std::vector<std::vector<size_t>> dependents;
  std::vector<size_t> dependency_counts;
  std::vector<size_t> ready_nodes;
  std::vector<std::atomic<size_t>> remaining_dependencies;
  bool built = false;
};

ParallelExecutor::ParallelExecutor(InitArgsPtr init_args, size_t thread_num)
    : impl_(std::make_unique<Impl>(std::move(init_args), thread_num)) {}

ParallelExecutor::ParallelExecutor(size_t thread_num)
    : ParallelExecutor(std::make_shared<InitArgs>(1, thread_num), thread_num) {}

ParallelExecutor::~ParallelExecutor() = default;

void ParallelExecutor::Build(std::shared_ptr<const DagGraph> graph) {
  impl_->runtime_graph = BuildRuntimeGraph(*graph, impl_->init_args);
  const size_t execution_node_count =
      impl_->runtime_graph.execution_nodes.size();
  std::unordered_map<DagNodeId, size_t> node_indices;
  node_indices.reserve(execution_node_count);
  for (size_t index = 0; index < execution_node_count; ++index) {
    node_indices.emplace(impl_->runtime_graph.execution_node_ids[index], index);
  }

  std::vector<std::vector<size_t>> dependents(execution_node_count);
  std::vector<size_t> dependency_counts(execution_node_count, 0);
  for (size_t parent_index = 0; parent_index < execution_node_count;
       ++parent_index) {
    const DagNodeId parent_id =
        impl_->runtime_graph.execution_node_ids[parent_index];
    std::unordered_set<size_t> unique_dependencies;
    for (const DagNodeId dependency :
         impl_->runtime_graph.dependencies[parent_id]) {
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

void ParallelExecutor::SetInput(const InputColumns &columns) {
  assert(impl_->built);
  SetRuntimeInput(impl_->runtime_graph, columns);
}

void ParallelExecutor::SetOutput(const OutputColumns &columns) {
  assert(impl_->built);
  BindRuntimeOutputs(impl_->runtime_graph, columns);
}

void ParallelExecutor::Execute() {
  assert(impl_->built);

  for (size_t index = 0; index < impl_->runtime_graph.execution_nodes.size();
       ++index) {
    impl_->remaining_dependencies[index].store(impl_->dependency_counts[index],
                                               std::memory_order_relaxed);
  }

  std::function<void(size_t)> submit;
  submit = [&](size_t index) {
    impl_->thread_pool.SubmitVoid([&, index]() {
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

void ParallelExecutor::OnDayBegin() {
  assert(impl_->built);
  OnRuntimeDayBegin(impl_->runtime_graph);
}

void ParallelExecutor::OnDayEnd() {
  assert(impl_->built);
  OnRuntimeDayEnd(impl_->runtime_graph);
}

void ParallelExecutor::SaveCheckpoint(
    cereal::BinaryOutputArchive &archive) const {
  SaveRuntimeGraph(impl_->runtime_graph, archive);
}

void ParallelExecutor::LoadCheckpoint(cereal::BinaryInputArchive &archive) {
  LoadRuntimeGraph(impl_->runtime_graph, archive);
}

void ParallelExecutor::ExpandStockNumber(size_t stock_num) {
  impl_->init_args->stock_num = stock_num;
  ExpandRuntimeGraph(impl_->runtime_graph, stock_num);
}

size_t ParallelExecutor::GetThreadNum() const {
  return impl_->thread_pool.GetThreadNum();
}

class SubgraphExecutor::Impl {
public:
  Impl(InitArgsPtr init_args, size_t thread_num,
       SubgraphPartitionOptions partition_options)
      : init_args(std::move(init_args)), thread_pool(thread_num),
        partition_options(partition_options) {}

  InitArgsPtr init_args;
  ThreadPool thread_pool;
  SubgraphPartitionOptions partition_options;
  SubgraphPartitionResult partition_result;
  std::vector<RuntimeGraph> runtime_graphs;
  size_t field_count = 0;
  size_t factor_count = 0;
  bool built = false;
};

SubgraphExecutor::SubgraphExecutor(InitArgsPtr init_args, size_t thread_num)
    : SubgraphExecutor(std::move(init_args), thread_num,
                       SubgraphPartitionOptions{
                           .partition_count = thread_num,
                       }) {}

SubgraphExecutor::SubgraphExecutor(InitArgsPtr init_args, size_t thread_num,
                                   SubgraphPartitionOptions partition_options)
    : impl_(std::make_unique<Impl>(std::move(init_args), thread_num,
                                   partition_options)) {}

SubgraphExecutor::~SubgraphExecutor() = default;

void SubgraphExecutor::Build(std::shared_ptr<const DagGraph> graph) {
  if (graph == nullptr || graph->GetFactorCount() == 0) {
    throw std::invalid_argument(
        "SubgraphExecutor requires at least one factor");
  }
  impl_->partition_options.partition_count =
      std::min({impl_->partition_options.partition_count,
                impl_->thread_pool.GetThreadNum(), graph->GetFactorCount()});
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
  impl_->built = true;
}

void SubgraphExecutor::SetInput(const InputColumns &columns) {
  assert(impl_->built);
  if (columns.size() != impl_->field_count) {
    throw std::invalid_argument("input column count does not match DagGraph");
  }
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    SetRuntimeInput(graph, columns);
  }
}

void SubgraphExecutor::SetOutput(const OutputColumns &columns) {
  assert(impl_->built);
  if (columns.size() != impl_->factor_count) {
    throw std::invalid_argument("output column count does not match DagGraph");
  }
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    BindRuntimeOutputs(graph, columns);
  }
}

void SubgraphExecutor::Execute() {
  assert(impl_->built);
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    impl_->thread_pool.SubmitVoid([&graph]() {
      for (size_t index = 0; index < graph.execution_nodes.size(); ++index) {
        ExecuteRuntimeNode(graph, index);
      }
    });
  }
  impl_->thread_pool.WaitAll();
}

void SubgraphExecutor::OnDayBegin() {
  assert(impl_->built);
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    OnRuntimeDayBegin(graph);
  }
}

void SubgraphExecutor::OnDayEnd() {
  assert(impl_->built);
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    OnRuntimeDayEnd(graph);
  }
}

void SubgraphExecutor::SaveCheckpoint(
    cereal::BinaryOutputArchive &archive) const {
  for (const RuntimeGraph &graph : impl_->runtime_graphs) {
    SaveRuntimeGraph(graph, archive);
  }
}

void SubgraphExecutor::LoadCheckpoint(cereal::BinaryInputArchive &archive) {
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    LoadRuntimeGraph(graph, archive);
  }
}

void SubgraphExecutor::ExpandStockNumber(size_t stock_num) {
  impl_->init_args->stock_num = stock_num;
  for (RuntimeGraph &graph : impl_->runtime_graphs) {
    ExpandRuntimeGraph(graph, stock_num);
  }
}

size_t SubgraphExecutor::GetThreadNum() const {
  return impl_->thread_pool.GetThreadNum();
}

SubgraphPartitionResult SubgraphExecutor::GetPartitionResult() const {
  return impl_->partition_result;
}

std::unique_ptr<Executor> CreateDefaultExecutor(InitArgsPtr init_args) {
  if (init_args->thread_num > 1) {
    return std::make_unique<ParallelExecutor>(init_args, init_args->thread_num);
  }
  return std::make_unique<SequentialExecutor>(std::move(init_args));
}

std::unique_ptr<Executor> CreateDefaultExecutor(const InitArgs &init_args) {
  return CreateDefaultExecutor(std::make_shared<InitArgs>(init_args));
}

std::unique_ptr<Executor> CreateFactorGraphExecutor(InitArgsPtr init_args) {
  if (init_args->thread_num > 1) {
    return std::make_unique<SubgraphExecutor>(init_args, init_args->thread_num);
  }
  return std::make_unique<SequentialExecutor>(std::move(init_args));
}

std::unique_ptr<Executor>
CreateFactorGraphExecutor(InitArgsPtr init_args,
                          SubgraphPartitionOptions partition_options) {
  if (init_args->thread_num > 1) {
    return std::make_unique<SubgraphExecutor>(init_args, init_args->thread_num,
                                              partition_options);
  }
  return std::make_unique<SequentialExecutor>(std::move(init_args));
}

} // namespace factor_compute
