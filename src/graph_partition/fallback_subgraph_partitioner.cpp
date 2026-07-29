#include <utility>

#include "subgraph_partitioner_internal.h"

namespace factor_compute {
namespace internal {

SubgraphPartitionResult RunPartitionOptimizer(const FactorGraph &,
                                              const SubgraphPartitionOptions &,
                                              const FactorNodeUsage &,
                                              SubgraphPartitionResult fallback)
{
  return fallback;
}

}  // namespace internal

bool HasCpSatSubgraphPartitioner() { return false; }

}  // namespace factor_compute
