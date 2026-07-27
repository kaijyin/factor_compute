#include "subgraph_partitioner_internal.h"

#include "ortools/sat/cp_model.h"
#include "ortools/sat/cp_model_solver.h"
#include "ortools/sat/model.h"
#include "ortools/sat/sat_parameters.pb.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace factor_compute {
namespace internal {
namespace {

bool CanMultiply(int64_t left, int64_t right) {
  return left == 0 ||
         right <= std::numeric_limits<int64_t>::max() / left;
}

}  // namespace

SubgraphPartitionResult RunPartitionOptimizer(
    const DagGraph& graph, const SubgraphPartitionOptions& options,
    const FactorNodeUsage& usage, SubgraphPartitionResult fallback) {
  namespace sat = operations_research::sat;

  sat::CpModelBuilder model;
  const size_t factor_count = graph.GetFactorCount();
  const size_t partition_count = options.partition_count;

  std::vector<std::vector<sat::BoolVar>> assignments(
      factor_count, std::vector<sat::BoolVar>(partition_count));
  for (size_t factor = 0; factor < factor_count; ++factor) {
    for (size_t partition = 0; partition < partition_count; ++partition) {
      assignments[factor][partition] = model.NewBoolVar();
    }
    model.AddExactlyOne(assignments[factor]);
  }

  std::vector<sat::IntVar> partition_loads;
  partition_loads.reserve(partition_count);
  for (size_t partition = 0; partition < partition_count; ++partition) {
    std::vector<sat::BoolVar> load_variables;
    std::vector<int64_t> load_coefficients;
    for (DagNodeId node_id = 0; node_id < graph.GetNodes().size();
         ++node_id) {
      const std::vector<size_t>& factors = usage.node_factors[node_id];
      if (factors.empty()) {
        continue;
      }
      sat::BoolVar node_use = model.NewBoolVar();
      for (const size_t factor : factors) {
        model.AddImplication(assignments[factor][partition], node_use);
      }
      std::vector<sat::BoolVar> reverse_or;
      reverse_or.reserve(factors.size() + 1);
      reverse_or.push_back(node_use.Not());
      for (const size_t factor : factors) {
        reverse_or.push_back(assignments[factor][partition]);
      }
      model.AddBoolOr(reverse_or);
      load_variables.push_back(node_use);
      load_coefficients.push_back(
          graph.GetNodes()[node_id].estimated_cost);
    }

    sat::IntVar load =
        model.NewIntVar(operations_research::Domain(0, usage.global_load));
    model.AddEquality(
        load,
        sat::LinearExpr::WeightedSum(load_variables, load_coefficients));
    partition_loads.push_back(load);
  }

  sat::IntVar max_load =
      model.NewIntVar(operations_research::Domain(0, usage.global_load));
  for (const sat::IntVar load : partition_loads) {
    model.AddLessOrEqual(load, max_load);
  }

  int64_t total_load_upper = 0;
  bool weighted_objective_fits =
      CanMultiply(usage.global_load,
                  static_cast<int64_t>(partition_count));
  if (weighted_objective_fits) {
    total_load_upper =
        usage.global_load * static_cast<int64_t>(partition_count);
    weighted_objective_fits =
        total_load_upper < std::numeric_limits<int64_t>::max();
  }
  if (weighted_objective_fits) {
    const int64_t max_load_multiplier = total_load_upper + 1;
    weighted_objective_fits =
        usage.global_load <=
        (std::numeric_limits<int64_t>::max() - total_load_upper) /
            max_load_multiplier;
  }
  if (weighted_objective_fits) {
    const int64_t max_load_multiplier = total_load_upper + 1;
    sat::LinearExpr objective =
        sat::LinearExpr::Term(max_load, max_load_multiplier);
    objective += sat::LinearExpr::Sum(partition_loads);
    model.Minimize(objective);
  } else {
    model.Minimize(max_load);
  }

  for (size_t partition = 0; partition < fallback.partitions.size();
       ++partition) {
    for (const size_t factor : fallback.partitions[partition]) {
      for (size_t candidate = 0; candidate < partition_count; ++candidate) {
        model.AddHint(assignments[factor][candidate],
                      candidate == partition);
      }
    }
  }
  model.AddEquality(assignments[0][0], 1);

  sat::SatParameters parameters;
  parameters.set_max_time_in_seconds(options.solver_time_limit_seconds);
  parameters.set_num_search_workers(options.solver_worker_count);
  parameters.set_log_search_progress(false);

  sat::Model solver_model;
  solver_model.Add(sat::NewSatParameters(parameters));
  const sat::CpSolverResponse response =
      sat::SolveCpModel(model.Build(), &solver_model);
  if (response.status() != sat::CpSolverStatus::OPTIMAL &&
      response.status() != sat::CpSolverStatus::FEASIBLE) {
    return fallback;
  }

  SubgraphPartitionResult result;
  result.partitions.resize(partition_count);
  for (size_t factor = 0; factor < factor_count; ++factor) {
    for (size_t partition = 0; partition < partition_count; ++partition) {
      if (sat::SolutionBooleanValue(
              response, assignments[factor][partition])) {
        result.partitions[partition].push_back(factor);
        break;
      }
    }
  }
  result.used_cp_sat = true;
  result.is_optimal = response.status() == sat::CpSolverStatus::OPTIMAL;
  EvaluatePartition(graph, usage, result);
  if (result.max_partition_load > fallback.max_partition_load ||
      (result.max_partition_load == fallback.max_partition_load &&
       result.total_partition_load > fallback.total_partition_load)) {
    return fallback;
  }
  return result;
}

}  // namespace internal

bool HasCpSatSubgraphPartitioner() { return true; }

}  // namespace factor_compute
