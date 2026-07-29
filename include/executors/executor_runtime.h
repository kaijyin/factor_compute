#ifndef FACTOR_COMPUTE_EXECUTORS_EXECUTOR_RUNTIME_H_
#define FACTOR_COMPUTE_EXECUTORS_EXECUTOR_RUNTIME_H_

#include <cstddef>
#include <vector>

#include "executor.h"
#include "utils/buffer.h"

namespace factor_compute::executors_internal {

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

RuntimeGraph BuildRuntimeGraph(const FactorGraph &graph,
                               const InitArgsPtr &init_args);
RuntimeGraph BuildRuntimeGraph(const FactorGraph &graph,
                               const std::vector<size_t> &factor_indices,
                               const InitArgsPtr &init_args);
void SetRuntimeInput(RuntimeGraph &graph, const InputColumns &columns);
void BindRuntimeOutputs(RuntimeGraph &graph, const OutputColumns &columns);
void ExecuteRuntimeNode(RuntimeGraph &graph, size_t index);
void OnRuntimeDayBegin(RuntimeGraph &graph);
void OnRuntimeDayEnd(RuntimeGraph &graph);
void SaveRuntimeGraph(const RuntimeGraph &graph,
                      cereal::BinaryOutputArchive &archive);
void LoadRuntimeGraph(RuntimeGraph &graph,
                      cereal::BinaryInputArchive &archive);
void ExpandRuntimeGraph(RuntimeGraph &graph, size_t stock_num);

}  // namespace factor_compute::executors_internal

#endif  // FACTOR_COMPUTE_EXECUTORS_EXECUTOR_RUNTIME_H_
