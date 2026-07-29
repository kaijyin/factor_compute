#ifndef FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_INTERNAL_H_
#define FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_INTERNAL_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "graph_partition/subgraph_partitioner.h"

namespace factor_compute::internal {

struct FactorNodeUsage {
  std::vector<std::vector<FactorNodeId>> factor_nodes;
  std::vector<std::vector<size_t>> node_factors;
  int64_t global_load = 0;
};

FactorNodeUsage BuildFactorNodeUsage(const FactorGraph &graph);

void EvaluatePartition(const FactorGraph &graph, const FactorNodeUsage &usage,
                       SubgraphPartitionResult &result);

SubgraphPartitionResult RunPartitionOptimizer(
    const FactorGraph &graph, const SubgraphPartitionOptions &options,
    const FactorNodeUsage &usage, SubgraphPartitionResult fallback);

}  // namespace factor_compute::internal

#endif  // FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_INTERNAL_H_
