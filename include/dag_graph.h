#ifndef FACTOR_COMPUTE_DAG_GRAPH_H_
#define FACTOR_COMPUTE_DAG_GRAPH_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace factor_compute {

using DagNodeId = size_t;
inline constexpr DagNodeId kInvalidDagNodeId =
    std::numeric_limits<DagNodeId>::max();

struct DagNode {
  std::string normalized_expression;
  std::vector<DagNodeId> dependencies;
  int64_t estimated_cost = 1;
  bool is_executable = true;
};

// Immutable logical description of a factor DAG. Expressions must be expanded
// and normalized before the graph is passed to an Executor.
class DagGraph final {
 public:
  DagGraph(std::vector<std::string> fields,
           std::vector<std::string> factor_expressions,
           std::vector<DagNode> nodes = {},
           std::vector<DagNodeId> factor_roots = {})
      : fields_(std::move(fields)),
        factor_expressions_(std::move(factor_expressions)),
        nodes_(std::move(nodes)),
        factor_roots_(std::move(factor_roots)) {}

  const std::vector<std::string>& GetFields() const { return fields_; }
  const std::vector<std::string>& GetFactorExpressions() const {
    return factor_expressions_;
  }
  size_t GetFactorCount() const { return factor_expressions_.size(); }
  const std::vector<DagNode>& GetNodes() const { return nodes_; }
  const std::vector<DagNodeId>& GetFactorRoots() const {
    return factor_roots_;
  }

 private:
  std::vector<std::string> fields_;
  std::vector<std::string> factor_expressions_;
  std::vector<DagNode> nodes_;
  std::vector<DagNodeId> factor_roots_;
};

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_DAG_GRAPH_H_
