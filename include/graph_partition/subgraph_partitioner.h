#ifndef FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_H_
#define FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "factor_graph.h"

namespace factor_compute {

using FactorPartitions = std::vector<std::vector<size_t>>;

struct SubgraphPartitionOptions {
  size_t partition_count = 1;
  double solver_time_limit_seconds = 1.0;
  int solver_worker_count = 1;
};

struct SubgraphPartitionResult {
  FactorPartitions partitions;
  int64_t max_partition_load = 0;
  int64_t total_partition_load = 0;
  bool used_cp_sat = false;
  bool is_optimal = false;
};

// Produces a deterministic round-robin partition whose factor counts differ
// by at most one.
SubgraphPartitionResult CreateEqualSubgraphPartition(const FactorGraph &graph,
                                                     size_t partition_count);

// Uses the equal partition as a solution hint and fallback. When OR-Tools is
// not compiled in, this function always returns the equal partition.
SubgraphPartitionResult OptimizeSubgraphPartition(
    const FactorGraph &graph, const SubgraphPartitionOptions &options);

bool HasCpSatSubgraphPartitioner();

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_GRAPH_PARTITION_SUBGRAPH_PARTITIONER_H_
