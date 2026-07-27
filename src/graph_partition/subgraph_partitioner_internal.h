#ifndef FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_INTERNAL_H_
#define FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_INTERNAL_H_

#include "graph_partition/subgraph_partitioner.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace factor_compute::internal {

struct FactorNodeUsage {
  std::vector<std::vector<DagNodeId>> factor_nodes;
  std::vector<std::vector<size_t>> node_factors;
  int64_t global_load = 0;
};

FactorNodeUsage BuildFactorNodeUsage(const DagGraph& graph);

void EvaluatePartition(const DagGraph& graph, const FactorNodeUsage& usage,
                       SubgraphPartitionResult& result);

SubgraphPartitionResult RunPartitionOptimizer(
    const DagGraph& graph, const SubgraphPartitionOptions& options,
    const FactorNodeUsage& usage, SubgraphPartitionResult fallback);

}  // namespace factor_compute::internal

#endif  // FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_INTERNAL_H_
