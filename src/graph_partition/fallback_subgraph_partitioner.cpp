#include "subgraph_partitioner_internal.h"

#include <utility>

namespace factor_compute {
namespace internal {

SubgraphPartitionResult RunPartitionOptimizer(
    const DagGraph&, const SubgraphPartitionOptions&,
    const FactorNodeUsage&, SubgraphPartitionResult fallback) {
  return fallback;
}

}  // namespace internal

bool HasCpSatSubgraphPartitioner() { return false; }

}  // namespace factor_compute
