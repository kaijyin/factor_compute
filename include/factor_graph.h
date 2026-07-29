#ifndef FACTOR_COMPUTE_FACTOR_GRAPH_H_
#define FACTOR_COMPUTE_FACTOR_GRAPH_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "operators/baseoperator.h"

namespace factor_compute {

using FactorNodeId = size_t;
inline constexpr FactorNodeId kInvalidFactorNodeId =
    std::numeric_limits<FactorNodeId>::max();

using FactorArgument = std::variant<FactorNodeId, int, double, std::string>;

struct FactorNode {
  OperatorType operator_type = OperatorType::Constant;
  std::vector<FactorArgument> arguments;
  std::vector<FactorNodeId> input_dependencies;
  int64_t estimated_cost = 1;
  bool is_executable = true;
};

// Immutable logical description of a group of factor expressions.
class FactorGraph final {
public:
  FactorGraph(std::vector<std::string> fields,
              std::vector<FactorNode> nodes = {},
              std::vector<FactorNodeId> factor_roots = {}) :
      fields_(std::move(fields)), nodes_(std::move(nodes)),
      factor_roots_(std::move(factor_roots))
  {
  }

  static std::shared_ptr<FactorGraph> Build(
      const std::vector<std::string> &fields,
      const std::vector<std::string> &factor_expressions,
      const std::map<std::string, std::string> &nicknames = {});

  const std::vector<std::string> &GetFields() const { return fields_; }
  const std::vector<FactorNode> &GetNodes() const { return nodes_; }
  const std::vector<FactorNodeId> &GetFactorRoots() const
  {
    return factor_roots_;
  }
  size_t GetFactorCount() const { return factor_roots_.size(); }
  size_t GetNodeCount() const { return nodes_.size(); }
  std::vector<std::string> GetFactorExpressions() const;

private:
  std::string BuildExpression(FactorNodeId node_id) const;

  std::vector<std::string> fields_;
  std::vector<FactorNode> nodes_;
  std::vector<FactorNodeId> factor_roots_;
};

using FactorGraphPtr = std::shared_ptr<const FactorGraph>;

// Compiles expressions and returns their immutable logical graph.
std::shared_ptr<FactorGraph> BuildFactorGraph(
    const std::vector<std::string> &fields,
    const std::vector<std::string> &factor_expressions,
    const std::map<std::string, std::string> &nicknames = {});

}  // namespace factor_compute

#endif  // FACTOR_COMPUTE_FACTOR_GRAPH_H_
