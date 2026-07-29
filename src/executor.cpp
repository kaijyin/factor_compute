#include "executor.h"

#include "executors/executor_runtime.h"
#include "executors/parallel_executor.h"
#include "executors/sequential_executor.h"
#include "executors/subgraph_executor.h"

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
namespace executors_internal {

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

}  // namespace executors_internal

Executor::Executor(FactorGraphPtr graph, InitArgsPtr init_args) :
    init_args_(std::move(init_args)), graph_(std::move(graph))
{
  if (graph_ == nullptr || graph_->GetFactorCount() == 0) {
    throw std::invalid_argument("executor requires at least one factor");
  }
  FactorUtils::ValidateInitArgs(*init_args_);
}

std::unique_ptr<Executor> Executor::Create(FactorGraphPtr graph,
                                           const ExecutorConfig &config)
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
      executor = std::make_unique<SequentialExecutor>(graph, init_args);
      break;
    case ExecutorStrategy::kParallel:
      executor = std::make_unique<ParallelExecutor>(graph, init_args,
                                                    init_args->thread_num);
      break;
    case ExecutorStrategy::kSubgraph:
      if (config.subgraph_partition_options.has_value()) {
        executor = std::make_unique<SubgraphExecutor>(
            graph, init_args, init_args->thread_num,
            *config.subgraph_partition_options);
      } else {
        executor = std::make_unique<SubgraphExecutor>(graph, init_args,
                                                      init_args->thread_num);
      }
      break;
  }
  executor->Build();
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

std::unique_ptr<Executor> CreateExecutor(FactorGraphPtr graph,
                                         const ExecutorConfig &config)
{
  return Executor::Create(std::move(graph), config);
}

}  // namespace factor_compute
