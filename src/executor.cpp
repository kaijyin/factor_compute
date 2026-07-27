#include "executor.h"

#include "operators/data.h"
#include "operators/op_factor.h"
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
  std::vector<OperatorPtr> execution_nodes;
  std::vector<OperatorPtr> roots;
  std::vector<OperatorPtr> input_operators;
  std::vector<size_t> factor_indices;
};

RuntimeGraph BuildRuntimeGraph(const DagGraph& graph,
                               const std::vector<size_t>& factor_indices,
                               const InitArgsPtr& init_args) {
  RuntimeGraph runtime_graph;
  runtime_graph.factor_indices = factor_indices;
  runtime_graph.roots.reserve(factor_indices.size());

  const std::vector<DagNode>& nodes = graph.GetNodes();
  std::vector<OperatorPtr> runtime_nodes(nodes.size());
  std::function<OperatorPtr(DagNodeId)> materialize =
      [&](DagNodeId node_id) -> OperatorPtr {
    if (node_id >= nodes.size()) {
      throw std::invalid_argument("DagGraph node index is out of range");
    }
    if (runtime_nodes[node_id] != nullptr) {
      return runtime_nodes[node_id];
    }

    const DagNode& node = nodes[node_id];
    std::vector<Arg> arguments;
    arguments.reserve(node.arguments.size());
    for (const DagArgument& argument : node.arguments) {
      if (const auto* dependency = std::get_if<DagNodeId>(&argument)) {
        arguments.emplace_back(materialize(*dependency));
      } else if (const auto* integer = std::get_if<int>(&argument)) {
        arguments.emplace_back(*integer);
      } else if (const auto* number = std::get_if<double>(&argument)) {
        arguments.emplace_back(*number);
      } else if (const auto* text = std::get_if<std::string>(&argument)) {
        arguments.emplace_back(*text);
      }
    }
    OperatorPtr op = OperatorFactor::Create(
        std::move(arguments), OpInitArgs{.config = init_args},
        node.operator_type);
    if (op->IsCombinedOp()) {
      op->BuildFromExpression(FactorUtils::CreateOperatorFromExpression);
    }
    runtime_nodes[node_id] = op;
    return op;
  };

  for (const size_t factor_index : factor_indices) {
    if (factor_index >= graph.GetFactorRoots().size()) {
      throw std::invalid_argument("DagGraph factor index is out of range");
    }
    runtime_graph.roots.push_back(
        materialize(graph.GetFactorRoots()[factor_index]));
  }

  std::unordered_map<std::string, OperatorPtr> input_operators;
  for (DagNodeId node_id = 0; node_id < nodes.size(); ++node_id) {
    if (runtime_nodes[node_id] == nullptr ||
        nodes[node_id].operator_type != OperatorType::Data ||
        nodes[node_id].arguments.size() != 1) {
      continue;
    }
    const auto* field =
        std::get_if<std::string>(&nodes[node_id].arguments.front());
    if (field == nullptr) {
      throw std::invalid_argument("DagGraph data node has invalid arguments");
    }
    input_operators.emplace(*field, runtime_nodes[node_id]);
  }

  runtime_graph.input_operators.reserve(graph.GetFields().size());
  for (const std::string& field : graph.GetFields()) {
    const auto input = input_operators.find(field);
    runtime_graph.input_operators.push_back(
        input == input_operators.end() ? nullptr : input->second);
  }
  runtime_graph.execution_nodes =
      FactorUtils::CollectExecutionNodes(runtime_graph.roots);
  return runtime_graph;
}

RuntimeGraph BuildRuntimeGraph(const DagGraph& graph,
                               const InitArgsPtr& init_args) {
  std::vector<size_t> factor_indices(graph.GetFactorCount());
  for (size_t index = 0; index < factor_indices.size(); ++index) {
    factor_indices[index] = index;
  }
  return BuildRuntimeGraph(graph, factor_indices, init_args);
}

void SetRuntimeInput(RuntimeGraph& graph, const InputColumns& columns) {
  if (columns.size() != graph.input_operators.size()) {
    throw std::invalid_argument("input column count does not match DagGraph");
  }
  for (size_t field = 0; field < columns.size(); ++field) {
    if (graph.input_operators[field] != nullptr) {
      std::static_pointer_cast<DataOp>(graph.input_operators[field])
          ->SetInput(columns[field]);
    }
  }
}

void BindRuntimeOutputs(RuntimeGraph& graph, const OutputColumns& columns) {
  for (size_t local_factor = 0; local_factor < graph.roots.size();
       ++local_factor) {
    const size_t factor_index = graph.factor_indices[local_factor];
    graph.roots[local_factor]->BindOutput(columns.at(factor_index));
  }
}

void OnRuntimeDayBegin(RuntimeGraph& graph) {
  for (const OperatorPtr& root : graph.roots) {
    root->OnDayBegin();
  }
}

void OnRuntimeDayEnd(RuntimeGraph& graph) {
  for (const OperatorPtr& root : graph.roots) {
    root->OnDayEnd();
  }
}

std::vector<OperatorPtr> IndexRoots(
    const std::vector<RuntimeGraph>& runtime_graphs, size_t factor_count) {
  std::vector<OperatorPtr> roots(factor_count);
  for (const RuntimeGraph& graph : runtime_graphs) {
    for (size_t local_factor = 0; local_factor < graph.roots.size();
         ++local_factor) {
      roots[graph.factor_indices[local_factor]] = graph.roots[local_factor];
    }
  }
  return roots;
}

void SaveRoots(const std::vector<OperatorPtr>& roots,
               cereal::BinaryOutputArchive& archive) {
  for (const OperatorPtr& root : roots) {
    root->SaveCheckpoint(archive);
  }
}

void LoadRoots(const std::vector<OperatorPtr>& roots,
               cereal::BinaryInputArchive& archive) {
  for (const OperatorPtr& root : roots) {
    root->LoadCheckpoint(archive);
  }
}

void ExpandRoots(const std::vector<OperatorPtr>& roots, size_t stock_num) {
  for (const OperatorPtr& root : roots) {
    root->ExpandStockNumber(stock_num);
  }
}

}  // namespace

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

void SequentialExecutor::SetInput(const InputColumns& columns) {
  assert(impl_->built);
  SetRuntimeInput(impl_->runtime_graph, columns);
}

void SequentialExecutor::SetOutput(const OutputColumns& columns) {
  assert(impl_->built);
  BindRuntimeOutputs(impl_->runtime_graph, columns);
}

void SequentialExecutor::Execute() {
  assert(impl_->built);
  for (const OperatorPtr& node : impl_->runtime_graph.execution_nodes) {
    node->Execute();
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
    cereal::BinaryOutputArchive& archive) const {
  SaveRoots(impl_->runtime_graph.roots, archive);
}

void SequentialExecutor::LoadCheckpoint(
    cereal::BinaryInputArchive& archive) {
  LoadRoots(impl_->runtime_graph.roots, archive);
}

void SequentialExecutor::ExpandStockNumber(size_t stock_num) {
  ExpandRoots(impl_->runtime_graph.roots, stock_num);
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
    : ParallelExecutor(
          std::make_shared<InitArgs>(1, 1, thread_num), thread_num) {}

ParallelExecutor::~ParallelExecutor() = default;

void ParallelExecutor::Build(std::shared_ptr<const DagGraph> graph) {
  impl_->runtime_graph = BuildRuntimeGraph(*graph, impl_->init_args);
  const std::vector<OperatorPtr>& execution_nodes =
      impl_->runtime_graph.execution_nodes;
  std::unordered_map<const BaseOperator*, size_t> node_indices;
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
    for (const OperatorPtr& child : children) {
      const auto child_index = node_indices.find(child.get());
      if (child_index == node_indices.end() ||
          !unique_children.insert(child_index->second).second) {
        continue;
      }
      dependents[child_index->second].push_back(parent_index);
      ++dependency_counts[parent_index];
    }
  }

  impl_->runtime_graph.execution_nodes = execution_nodes;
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

void ParallelExecutor::SetInput(const InputColumns& columns) {
  assert(impl_->built);
  SetRuntimeInput(impl_->runtime_graph, columns);
}

void ParallelExecutor::SetOutput(const OutputColumns& columns) {
  assert(impl_->built);
  BindRuntimeOutputs(impl_->runtime_graph, columns);
}

void ParallelExecutor::Execute() {
  assert(impl_->built);

  for (size_t index = 0; index < impl_->runtime_graph.execution_nodes.size();
       ++index) {
    impl_->remaining_dependencies[index].store(
        impl_->dependency_counts[index], std::memory_order_relaxed);
  }

  std::function<void(size_t)> submit;
  submit = [&](size_t index) {
    impl_->thread_pool.SubmitVoid([&, index]() {
      impl_->runtime_graph.execution_nodes[index]->Execute();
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
    cereal::BinaryOutputArchive& archive) const {
  SaveRoots(impl_->runtime_graph.roots, archive);
}

void ParallelExecutor::LoadCheckpoint(
    cereal::BinaryInputArchive& archive) {
  LoadRoots(impl_->runtime_graph.roots, archive);
}

void ParallelExecutor::ExpandStockNumber(size_t stock_num) {
  ExpandRoots(impl_->runtime_graph.roots, stock_num);
}

size_t ParallelExecutor::GetThreadNum() const {
  return impl_->thread_pool.GetThreadNum();
}

class SubgraphExecutor::Impl {
 public:
  Impl(InitArgsPtr init_args, size_t thread_num,
       SubgraphPartitionOptions partition_options)
      : init_args(std::move(init_args)),
        thread_pool(thread_num),
        partition_options(partition_options) {}

  InitArgsPtr init_args;
  ThreadPool thread_pool;
  SubgraphPartitionOptions partition_options;
  SubgraphPartitionResult partition_result;
  std::vector<RuntimeGraph> runtime_graphs;
  std::vector<OperatorPtr> roots;
  size_t field_count = 0;
  bool built = false;
};

SubgraphExecutor::SubgraphExecutor(InitArgsPtr init_args, size_t thread_num)
    : SubgraphExecutor(std::move(init_args), thread_num,
                       SubgraphPartitionOptions{
                           .partition_count = thread_num,
                       }) {}

SubgraphExecutor::SubgraphExecutor(
    InitArgsPtr init_args, size_t thread_num,
    SubgraphPartitionOptions partition_options)
    : impl_(std::make_unique<Impl>(
          std::move(init_args), thread_num, partition_options)) {}

SubgraphExecutor::~SubgraphExecutor() = default;

void SubgraphExecutor::Build(std::shared_ptr<const DagGraph> graph) {
  if (graph == nullptr || graph->GetFactorCount() == 0) {
    throw std::invalid_argument(
        "SubgraphExecutor requires at least one factor");
  }
  impl_->partition_options.partition_count =
      std::min({impl_->partition_options.partition_count,
                impl_->thread_pool.GetThreadNum(),
                graph->GetFactorCount()});
  impl_->partition_result =
      OptimizeSubgraphPartition(*graph, impl_->partition_options);
  const FactorPartitions& partitions =
      impl_->partition_result.partitions;

  impl_->runtime_graphs.clear();
  impl_->runtime_graphs.reserve(partitions.size());
  for (const std::vector<size_t>& partition : partitions) {
    impl_->runtime_graphs.push_back(
        BuildRuntimeGraph(*graph, partition, impl_->init_args));
  }
  impl_->roots =
      IndexRoots(impl_->runtime_graphs, graph->GetFactorCount());
  impl_->field_count = graph->GetFields().size();
  impl_->built = true;
}

void SubgraphExecutor::SetInput(const InputColumns& columns) {
  assert(impl_->built);
  if (columns.size() != impl_->field_count) {
    throw std::invalid_argument("input column count does not match DagGraph");
  }
  for (RuntimeGraph& graph : impl_->runtime_graphs) {
    SetRuntimeInput(graph, columns);
  }
}

void SubgraphExecutor::SetOutput(const OutputColumns& columns) {
  assert(impl_->built);
  if (columns.size() != impl_->roots.size()) {
    throw std::invalid_argument("output column count does not match DagGraph");
  }
  for (RuntimeGraph& graph : impl_->runtime_graphs) {
    BindRuntimeOutputs(graph, columns);
  }
}

void SubgraphExecutor::Execute() {
  assert(impl_->built);
  for (RuntimeGraph& graph : impl_->runtime_graphs) {
    impl_->thread_pool.SubmitVoid([&graph]() {
      for (const OperatorPtr& node : graph.execution_nodes) {
        node->Execute();
      }
    });
  }
  impl_->thread_pool.WaitAll();
}

void SubgraphExecutor::OnDayBegin() {
  assert(impl_->built);
  for (RuntimeGraph& graph : impl_->runtime_graphs) {
    OnRuntimeDayBegin(graph);
  }
}

void SubgraphExecutor::OnDayEnd() {
  assert(impl_->built);
  for (RuntimeGraph& graph : impl_->runtime_graphs) {
    OnRuntimeDayEnd(graph);
  }
}

void SubgraphExecutor::SaveCheckpoint(
    cereal::BinaryOutputArchive& archive) const {
  SaveRoots(impl_->roots, archive);
}

void SubgraphExecutor::LoadCheckpoint(cereal::BinaryInputArchive& archive) {
  LoadRoots(impl_->roots, archive);
}

void SubgraphExecutor::ExpandStockNumber(size_t stock_num) {
  ExpandRoots(impl_->roots, stock_num);
}

size_t SubgraphExecutor::GetThreadNum() const {
  return impl_->thread_pool.GetThreadNum();
}

SubgraphPartitionResult SubgraphExecutor::GetPartitionResult() const {
  return impl_->partition_result;
}

std::unique_ptr<Executor> CreateDefaultExecutor(InitArgsPtr init_args) {
  if (init_args->batch_size > 1) {
    return std::make_unique<ParallelExecutor>(init_args,
                                              init_args->thread_num);
  }
  return std::make_unique<SequentialExecutor>(std::move(init_args));
}

std::unique_ptr<Executor> CreateDefaultExecutor(const InitArgs& init_args) {
  return CreateDefaultExecutor(std::make_shared<InitArgs>(init_args));
}

std::unique_ptr<Executor> CreateFactorGraphExecutor(InitArgsPtr init_args) {
  if (init_args->batch_size > 1 && init_args->thread_num > 1) {
    return std::make_unique<SubgraphExecutor>(init_args,
                                              init_args->thread_num);
  }
  return std::make_unique<SequentialExecutor>(std::move(init_args));
}

std::unique_ptr<Executor> CreateFactorGraphExecutor(
    InitArgsPtr init_args, SubgraphPartitionOptions partition_options) {
  if (init_args->batch_size > 1 && init_args->thread_num > 1) {
    return std::make_unique<SubgraphExecutor>(init_args,
                                              init_args->thread_num,
                                              partition_options);
  }
  return std::make_unique<SequentialExecutor>(std::move(init_args));
}

}  // namespace factor_compute
