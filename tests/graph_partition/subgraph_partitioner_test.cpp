#include "graph_partition/subgraph_partitioner.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace factor_compute {
namespace {

struct PartitionObjective {
  int64_t max_load;
  int64_t total_load;

  bool operator==(const PartitionObjective &) const = default;
  bool operator<(const PartitionObjective &other) const
  {
    return std::pair(max_load, total_load) <
        std::pair(other.max_load, other.total_load);
  }
};

FactorGraph MakeGraph(
    std::vector<FactorNode> nodes,
    const std::vector<std::vector<FactorNodeId>> &factor_inputs)
{
  std::vector<FactorNodeId> factor_roots;
  factor_roots.reserve(factor_inputs.size());
  for (size_t factor = 0; factor < factor_inputs.size(); ++factor) {
    factor_roots.push_back(nodes.size());
    nodes.push_back(FactorNode{
        .input_dependencies = factor_inputs[factor],
        .estimated_cost = 0,
        .is_executable = false,
    });
  }
  return FactorGraph({}, std::move(nodes), std::move(factor_roots));
}

FactorGraph MakeSharedNodeGraph()
{
  std::vector<FactorNode> nodes = {
      FactorNode{
          .input_dependencies = {},
          .estimated_cost = 10,
          .is_executable = true,
      },
      FactorNode{
          .input_dependencies = {},
          .estimated_cost = 10,
          .is_executable = true,
      },
  };
  return MakeGraph(std::move(nodes), {{0}, {0}, {1}, {1}});
}

PartitionObjective Evaluate(const FactorGraph &graph,
                            const FactorPartitions &partitions)
{
  PartitionObjective objective{0, 0};
  const std::vector<FactorNode> &nodes = graph.GetNodes();
  const std::vector<FactorNodeId> &factor_roots = graph.GetFactorRoots();
  for (const std::vector<size_t> &partition : partitions) {
    std::vector<bool> visited(nodes.size(), false);
    std::vector<FactorNodeId> pending;
    for (const size_t factor : partition) {
      pending.push_back(factor_roots.at(factor));
    }

    int64_t load = 0;
    while (!pending.empty()) {
      const FactorNodeId node_id = pending.back();
      pending.pop_back();
      if (visited[node_id]) {
        continue;
      }
      visited[node_id] = true;
      const FactorNode &node = nodes[node_id];
      if (node.is_executable) {
        load += node.estimated_cost;
      }
      pending.insert(pending.end(), node.input_dependencies.begin(),
                     node.input_dependencies.end());
    }
    objective.max_load = std::max(objective.max_load, load);
    objective.total_load += load;
  }
  return objective;
}

PartitionObjective BruteForceOptimum(const FactorGraph &graph,
                                     size_t partition_count)
{
  FactorPartitions partitions(partition_count);
  PartitionObjective best{
      std::numeric_limits<int64_t>::max(),
      std::numeric_limits<int64_t>::max(),
  };
  std::function<void(size_t)> assign = [&](size_t factor)
  {
    if (factor == graph.GetFactorCount()) {
      best = std::min(best, Evaluate(graph, partitions));
      return;
    }
    for (size_t partition = 0; partition < partition_count; ++partition) {
      partitions[partition].push_back(factor);
      assign(factor + 1);
      partitions[partition].pop_back();
    }
  };
  assign(0);
  return best;
}

void ExpectValidPartition(const SubgraphPartitionResult &result,
                          size_t factor_count, size_t partition_count)
{
  ASSERT_EQ(result.partitions.size(), partition_count);
  std::vector<int> occurrences(factor_count, 0);
  for (const std::vector<size_t> &partition : result.partitions) {
    for (const size_t factor : partition) {
      ASSERT_LT(factor, factor_count);
      ++occurrences[factor];
    }
  }
  EXPECT_TRUE(std::all_of(occurrences.begin(), occurrences.end(),
                          [](int count) { return count == 1; }));
}

FactorGraph MakeRandomGraph(uint32_t seed, size_t node_count,
                            size_t factor_count)
{
  std::mt19937 generator(seed);
  std::uniform_int_distribution<int64_t> cost_distribution(1, 20);
  std::bernoulli_distribution dependency_distribution(0.18);
  std::bernoulli_distribution factor_input_distribution(0.28);

  std::vector<FactorNode> nodes;
  nodes.reserve(node_count + factor_count);
  for (FactorNodeId node = 0; node < node_count; ++node) {
    std::vector<FactorNodeId> input_dependencies;
    for (FactorNodeId candidate = 0; candidate < node; ++candidate) {
      if (dependency_distribution(generator)) {
        input_dependencies.push_back(candidate);
      }
    }
    nodes.push_back(FactorNode{
        .input_dependencies = std::move(input_dependencies),
        .estimated_cost = cost_distribution(generator),
        .is_executable = true,
    });
  }

  std::vector<std::vector<FactorNodeId>> factor_inputs(factor_count);
  for (size_t factor = 0; factor < factor_count; ++factor) {
    for (FactorNodeId node = 0; node < node_count; ++node) {
      if (factor_input_distribution(generator)) {
        factor_inputs[factor].push_back(node);
      }
    }
    if (factor_inputs[factor].empty()) {
      factor_inputs[factor].push_back(factor % node_count);
    }
  }
  return MakeGraph(std::move(nodes), factor_inputs);
}

TEST(SubgraphPartitionerTest, EqualPartitionIsDeterministic)
{
  const FactorGraph graph = MakeSharedNodeGraph();
  const SubgraphPartitionResult result = CreateEqualSubgraphPartition(graph, 2);

  EXPECT_EQ(result.partitions, (FactorPartitions{{0, 2}, {1, 3}}));
  EXPECT_EQ(result.max_partition_load, 20);
  EXPECT_EQ(result.total_partition_load, 40);
  EXPECT_FALSE(result.used_cp_sat);
}

TEST(SubgraphPartitionerTest, SingleFactorCapsPartitionCount)
{
  const FactorGraph graph = MakeGraph({FactorNode{
                                          .input_dependencies = {},
                                          .estimated_cost = 7,
                                          .is_executable = true,
                                      }},
                                      {{0}});
  const SubgraphPartitionResult result = CreateEqualSubgraphPartition(graph, 8);

  EXPECT_EQ(result.partitions, (FactorPartitions{{0}}));
  EXPECT_EQ(result.max_partition_load, 7);
  EXPECT_EQ(result.total_partition_load, 7);
}

TEST(SubgraphPartitionerTest, MultiLevelDagCountsEachNodeOncePerPartition)
{
  const FactorGraph graph = MakeGraph(
      {
          FactorNode{
              .input_dependencies = {},
              .estimated_cost = 2,
              .is_executable = true,
          },
          FactorNode{
              .input_dependencies = {0},
              .estimated_cost = 3,
              .is_executable = true,
          },
          FactorNode{
              .input_dependencies = {0},
              .estimated_cost = 5,
              .is_executable = true,
          },
      },
      {{1, 2}, {1}});

  const SubgraphPartitionResult together =
      CreateEqualSubgraphPartition(graph, 1);
  EXPECT_EQ(together.max_partition_load, 10);
  EXPECT_EQ(together.total_partition_load, 10);

  const SubgraphPartitionResult separated =
      CreateEqualSubgraphPartition(graph, 2);
  EXPECT_EQ(separated.max_partition_load, 10);
  EXPECT_EQ(separated.total_partition_load, 15);
}

TEST(SubgraphPartitionerTest, IgnoresZeroCostAndNonExecutableNodes)
{
  const FactorGraph graph = MakeGraph(
      {
          FactorNode{
              .input_dependencies = {},
              .estimated_cost = 0,
              .is_executable = true,
          },
          FactorNode{
              .input_dependencies = {},
              .estimated_cost = 100,
              .is_executable = false,
          },
          FactorNode{
              .input_dependencies = {0, 1},
              .estimated_cost = 6,
              .is_executable = true,
          },
      },
      {{2}});

  const SubgraphPartitionResult result = CreateEqualSubgraphPartition(graph, 1);
  EXPECT_EQ(result.max_partition_load, 6);
  EXPECT_EQ(result.total_partition_load, 6);
}

TEST(SubgraphPartitionerTest, RejectsInvalidInputs)
{
  EXPECT_THROW(CreateEqualSubgraphPartition(FactorGraph({}, {}, {}), 1),
               std::invalid_argument);
  EXPECT_THROW(CreateEqualSubgraphPartition(MakeSharedNodeGraph(), 0),
               std::invalid_argument);

  const FactorGraph negative_cost = MakeGraph({FactorNode{
                                                  .input_dependencies = {},
                                                  .estimated_cost = -1,
                                                  .is_executable = true,
                                              }},
                                              {{0}});
  EXPECT_THROW(CreateEqualSubgraphPartition(negative_cost, 1),
               std::invalid_argument);

  const FactorGraph bad_dependency = MakeGraph({FactorNode{
                                                   .input_dependencies = {99},
                                                   .estimated_cost = 1,
                                                   .is_executable = true,
                                               }},
                                               {{0}});
  EXPECT_THROW(CreateEqualSubgraphPartition(bad_dependency, 1),
               std::invalid_argument);

  const FactorGraph bad_root =
      FactorGraph({}, {FactorNode{.estimated_cost = 1}}, {99});
  EXPECT_THROW(CreateEqualSubgraphPartition(bad_root, 1),
               std::invalid_argument);

  const FactorGraph overflowing_load = MakeGraph(
      {
          FactorNode{
              .estimated_cost = std::numeric_limits<int64_t>::max(),
          },
          FactorNode{
              .estimated_cost = 1,
          },
      },
      {{0, 1}});
  EXPECT_THROW(CreateEqualSubgraphPartition(overflowing_load, 1),
               std::overflow_error);
}

TEST(SubgraphPartitionerTest, ZeroTimeLimitUsesEqualPartition)
{
  const FactorGraph graph = MakeSharedNodeGraph();
  const SubgraphPartitionResult result =
      OptimizeSubgraphPartition(graph,
                                SubgraphPartitionOptions{
                                    .partition_count = 2,
                                    .solver_time_limit_seconds = 0.0,
                                    .solver_worker_count = 1,
                                });

  EXPECT_EQ(result.partitions, (FactorPartitions{{0, 2}, {1, 3}}));
  EXPECT_FALSE(result.used_cp_sat);
}

TEST(SubgraphPartitionerTest, RejectsInvalidSolverWorkerCount)
{
  EXPECT_THROW(OptimizeSubgraphPartition(MakeSharedNodeGraph(),
                                         SubgraphPartitionOptions{
                                             .partition_count = 2,
                                             .solver_time_limit_seconds = 1.0,
                                             .solver_worker_count = 0,
                                         }),
               std::invalid_argument);

  EXPECT_THROW(OptimizeSubgraphPartition(
                   MakeSharedNodeGraph(),
                   SubgraphPartitionOptions{
                       .partition_count = 2,
                       .solver_time_limit_seconds =
                           std::numeric_limits<double>::quiet_NaN(),
                       .solver_worker_count = 1,
                   }),
               std::invalid_argument);
}

TEST(SubgraphPartitionerTest, CpSatGroupsSharedNodes)
{
  if (!HasCpSatSubgraphPartitioner()) {
    GTEST_SKIP() << "OR-Tools support is disabled";
  }

  const FactorGraph graph = MakeSharedNodeGraph();
  const SubgraphPartitionResult result =
      OptimizeSubgraphPartition(graph,
                                SubgraphPartitionOptions{
                                    .partition_count = 2,
                                    .solver_time_limit_seconds = 1.0,
                                    .solver_worker_count = 1,
                                });

  EXPECT_TRUE(result.used_cp_sat);
  EXPECT_TRUE(result.is_optimal);
  EXPECT_EQ(result.max_partition_load, 10);
  EXPECT_EQ(result.total_partition_load, 20);
  ExpectValidPartition(result, 4, 2);
}

TEST(SubgraphPartitionerTest, CpSatUsesTotalLoadAsTieBreaker)
{
  if (!HasCpSatSubgraphPartitioner()) {
    GTEST_SKIP() << "OR-Tools support is disabled";
  }

  // The best maximum load is 17. Among solutions with that maximum, total
  // load can be either 26 or 27.
  const FactorGraph graph = MakeGraph(
      {
          FactorNode{.estimated_cost = 1},
          FactorNode{.estimated_cost = 6},
          FactorNode{.estimated_cost = 1},
          FactorNode{.estimated_cost = 1},
          FactorNode{.estimated_cost = 8},
          FactorNode{.estimated_cost = 2},
      },
      {
          {0, 1, 5},
          {1, 2},
          {0, 1, 2, 3, 4},
      });

  const SubgraphPartitionResult result =
      OptimizeSubgraphPartition(graph,
                                SubgraphPartitionOptions{
                                    .partition_count = 2,
                                    .solver_time_limit_seconds = 1.0,
                                    .solver_worker_count = 1,
                                });

  EXPECT_TRUE(result.is_optimal);
  EXPECT_EQ(result.max_partition_load, 17);
  EXPECT_EQ(result.total_partition_load, 26);
  EXPECT_EQ(Evaluate(graph, result.partitions), (PartitionObjective{17, 26}));
}

TEST(SubgraphPartitionerTest, CpSatMatchesBruteForceOnWeightedThreeWayDag)
{
  if (!HasCpSatSubgraphPartitioner()) {
    GTEST_SKIP() << "OR-Tools support is disabled";
  }

  const FactorGraph graph = MakeRandomGraph(20260727, 10, 7);
  const PartitionObjective optimum = BruteForceOptimum(graph, 3);
  const SubgraphPartitionResult result =
      OptimizeSubgraphPartition(graph,
                                SubgraphPartitionOptions{
                                    .partition_count = 3,
                                    .solver_time_limit_seconds = 2.0,
                                    .solver_worker_count = 1,
                                });

  EXPECT_TRUE(result.is_optimal);
  EXPECT_EQ(Evaluate(graph, result.partitions), optimum);
  EXPECT_EQ(result.max_partition_load, optimum.max_load);
  EXPECT_EQ(result.total_partition_load, optimum.total_load);
  ExpectValidPartition(result, graph.GetFactorCount(), 3);
}

TEST(SubgraphPartitionerTest, CpSatMatchesBruteForceAcrossRandomSmallDags)
{
  if (!HasCpSatSubgraphPartitioner()) {
    GTEST_SKIP() << "OR-Tools support is disabled";
  }

  for (uint32_t seed = 0; seed < 12; ++seed) {
    SCOPED_TRACE(seed);
    const FactorGraph graph = MakeRandomGraph(seed, 9, 7);
    const PartitionObjective optimum = BruteForceOptimum(graph, 3);
    const SubgraphPartitionResult result =
        OptimizeSubgraphPartition(graph,
                                  SubgraphPartitionOptions{
                                      .partition_count = 3,
                                      .solver_time_limit_seconds = 2.0,
                                      .solver_worker_count = 1,
                                  });

    ASSERT_TRUE(result.is_optimal);
    EXPECT_EQ(Evaluate(graph, result.partitions), optimum);
    ExpectValidPartition(result, graph.GetFactorCount(), 3);
  }
}

TEST(SubgraphPartitionerTest, TimeLimitedLargeDagReturnsValidNonWorsePlan)
{
  if (!HasCpSatSubgraphPartitioner()) {
    GTEST_SKIP() << "OR-Tools support is disabled";
  }

  const FactorGraph graph = MakeRandomGraph(42, 80, 200);
  const SubgraphPartitionResult equal = CreateEqualSubgraphPartition(graph, 8);
  const auto start = std::chrono::steady_clock::now();
  const SubgraphPartitionResult result =
      OptimizeSubgraphPartition(graph,
                                SubgraphPartitionOptions{
                                    .partition_count = 8,
                                    .solver_time_limit_seconds = 0.05,
                                    .solver_worker_count = 1,
                                });
  const auto elapsed = std::chrono::steady_clock::now() - start;

  ExpectValidPartition(result, graph.GetFactorCount(), 8);
  EXPECT_LE(std::pair(result.max_partition_load, result.total_partition_load),
            std::pair(equal.max_partition_load, equal.total_partition_load));
  EXPECT_LT(elapsed, std::chrono::seconds(5));
}

}  // namespace
}  // namespace factor_compute
