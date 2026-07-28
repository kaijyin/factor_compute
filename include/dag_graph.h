#ifndef FACTOR_COMPUTE_DAG_GRAPH_H_
#define FACTOR_COMPUTE_DAG_GRAPH_H_

#include "operators/baseoperator.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace factor_compute {

using DagNodeId = size_t;
inline constexpr DagNodeId kInvalidDagNodeId =
    std::numeric_limits<DagNodeId>::max();

using DagArgument = std::variant<DagNodeId, int, double, std::string>;

struct DagNode {
  OperatorType operator_type = OperatorType::Constant;
  std::vector<DagArgument> arguments;
  std::vector<DagNodeId> dependencies;
  int64_t estimated_cost = 1;
  bool is_executable = true;
};

// Immutable logical description of a factor DAG.
class DagGraph final {
public:
  DagGraph(std::vector<std::string> fields, std::vector<DagNode> nodes = {},
           std::vector<DagNodeId> factor_roots = {})
      : fields_(std::move(fields)), nodes_(std::move(nodes)),
        factor_roots_(std::move(factor_roots)) {}

  const std::vector<std::string> &GetFields() const { return fields_; }
  size_t GetFactorCount() const { return factor_roots_.size(); }
  const std::vector<DagNode> &GetNodes() const { return nodes_; }
  const std::vector<DagNodeId> &GetFactorRoots() const { return factor_roots_; }
  std::vector<std::string> GetFactorExpressions() const;

private:
  std::string BuildExpression(DagNodeId node_id) const;

  std::vector<std::string> fields_;
  std::vector<DagNode> nodes_;
  std::vector<DagNodeId> factor_roots_;
};

} // namespace factor_compute

#endif // FACTOR_COMPUTE_DAG_GRAPH_H_
