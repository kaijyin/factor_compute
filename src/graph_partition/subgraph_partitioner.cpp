#include "graph_partition/subgraph_partitioner.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "subgraph_partitioner_internal.h"

namespace factor_compute {
namespace {

int64_t CheckedAdd(int64_t left, int64_t right)
{
  if (right > 0 && left > std::numeric_limits<int64_t>::max() - right) {
    throw std::overflow_error("subgraph load exceeds int64_t");
  }
  return left + right;
}

}  // namespace

namespace internal {

FactorNodeUsage BuildFactorNodeUsage(const FactorGraph &graph)
{
  const std::vector<FactorNodeId> &factor_roots = graph.GetFactorRoots();
  if (factor_roots.size() != graph.GetFactorCount()) {
    throw std::invalid_argument(
        "FactorGraph factor root count does not match factor count");
  }

  const std::vector<FactorNode> &nodes = graph.GetNodes();
  FactorNodeUsage usage;
  usage.factor_nodes.resize(graph.GetFactorCount());
  usage.node_factors.resize(nodes.size());

  for (const FactorNode &node : nodes) {
    if (node.estimated_cost < 0) {
      throw std::invalid_argument("FactorGraph node cost must not be negative");
    }
    if (node.is_executable) {
      usage.global_load = CheckedAdd(usage.global_load, node.estimated_cost);
    }
    for (const FactorNodeId dependency : node.input_dependencies) {
      if (dependency >= nodes.size()) {
        throw std::invalid_argument(
            "FactorGraph dependency index is out of range");
      }
    }
  }

  for (size_t factor = 0; factor < graph.GetFactorCount(); ++factor) {
    const FactorNodeId root = factor_roots[factor];
    if (root >= nodes.size()) {
      throw std::invalid_argument("FactorGraph factor root is out of range");
    }

    std::vector<bool> visited(nodes.size(), false);
    std::vector<FactorNodeId> pending{root};
    while (!pending.empty()) {
      const FactorNodeId node_id = pending.back();
      pending.pop_back();
      if (visited[node_id]) {
        continue;
      }
      visited[node_id] = true;
      const FactorNode &node = nodes[node_id];
      if (node.is_executable && node.estimated_cost > 0) {
        usage.factor_nodes[factor].push_back(node_id);
        usage.node_factors[node_id].push_back(factor);
      }
      pending.insert(pending.end(), node.input_dependencies.begin(),
                     node.input_dependencies.end());
    }
  }
  return usage;
}

void EvaluatePartition(const FactorGraph &graph, const FactorNodeUsage &usage,
                       SubgraphPartitionResult &result)
{
  result.max_partition_load = 0;
  result.total_partition_load = 0;
  const std::vector<FactorNode> &nodes = graph.GetNodes();
  std::vector<int> node_marks(nodes.size(), -1);

  for (size_t partition = 0; partition < result.partitions.size();
       ++partition) {
    int64_t load = 0;
    for (const size_t factor : result.partitions[partition]) {
      if (factor >= graph.GetFactorCount()) {
        throw std::invalid_argument("partition factor index is out of range");
      }
      for (const FactorNodeId node_id : usage.factor_nodes[factor]) {
        if (node_marks[node_id] == static_cast<int>(partition)) {
          continue;
        }
        node_marks[node_id] = static_cast<int>(partition);
        load = CheckedAdd(load, nodes[node_id].estimated_cost);
      }
    }
    result.max_partition_load = std::max(result.max_partition_load, load);
    result.total_partition_load = CheckedAdd(result.total_partition_load, load);
  }
}

}  // namespace internal

SubgraphPartitionResult CreateEqualSubgraphPartition(const FactorGraph &graph,
                                                     size_t partition_count)
{
  if (graph.GetFactorCount() == 0) {
    throw std::invalid_argument(
        "subgraph partitioning requires at least one factor");
  }
  if (partition_count == 0) {
    throw std::invalid_argument("partition_count must be positive");
  }
  partition_count = std::min(partition_count, graph.GetFactorCount());

  SubgraphPartitionResult result;
  result.partitions.resize(partition_count);
  for (size_t factor = 0; factor < graph.GetFactorCount(); ++factor) {
    result.partitions[factor % partition_count].push_back(factor);
  }
  const internal::FactorNodeUsage usage = internal::BuildFactorNodeUsage(graph);
  internal::EvaluatePartition(graph, usage, result);
  return result;
}

SubgraphPartitionResult OptimizeSubgraphPartition(
    const FactorGraph &graph, const SubgraphPartitionOptions &options)
{
  SubgraphPartitionResult fallback =
      CreateEqualSubgraphPartition(graph, options.partition_count);
  if (!std::isfinite(options.solver_time_limit_seconds)) {
    throw std::invalid_argument("solver_time_limit_seconds must be finite");
  }
  if (options.solver_time_limit_seconds <= 0.0) {
    return fallback;
  }
  if (options.solver_worker_count <= 0) {
    throw std::invalid_argument("solver_worker_count must be positive");
  }

  SubgraphPartitionOptions normalized_options = options;
  normalized_options.partition_count = fallback.partitions.size();
  const internal::FactorNodeUsage usage = internal::BuildFactorNodeUsage(graph);
  return internal::RunPartitionOptimizer(graph, normalized_options, usage,
                                         std::move(fallback));
}

}  // namespace factor_compute
