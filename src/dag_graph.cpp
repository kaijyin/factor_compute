#include "dag_graph.h"

#include "operators/op_factory.h"

#include <array>
#include <charconv>
#include <stdexcept>
#include <string>
#include <vector>

namespace factor_compute {
namespace {

std::string FormatDouble(double value) {
  std::array<char, 32> buffer;
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    throw std::runtime_error("failed to format DAG constant");
  }
  return std::string(buffer.data(), end);
}

} // namespace

std::string DagGraph::BuildExpression(DagNodeId node_id) const {
  if (node_id >= nodes_.size()) {
    throw std::out_of_range("DagGraph node index is out of range");
  }
  const DagNode &node = nodes_[node_id];
  if (node.operator_type == OperatorType::Data) {
    if (node.arguments.size() != 1 ||
        !std::holds_alternative<std::string>(node.arguments[0])) {
      throw std::logic_error("data node has invalid arguments");
    }
    return "@" + std::get<std::string>(node.arguments[0]);
  }
  if (node.operator_type == OperatorType::Constant) {
    if (node.arguments.size() != 1 ||
        !std::holds_alternative<double>(node.arguments[0])) {
      throw std::logic_error("constant node has invalid arguments");
    }
    return FormatDouble(std::get<double>(node.arguments[0]));
  }

  std::string expression = OperatorFactory::OpToStr(node.operator_type) + "(";
  for (size_t index = 0; index < node.arguments.size(); ++index) {
    if (index != 0) {
      expression += ",";
    }
    const DagArgument &argument = node.arguments[index];
    if (const auto *dependency = std::get_if<DagNodeId>(&argument)) {
      expression += BuildExpression(*dependency);
    } else if (const auto *integer = std::get_if<int>(&argument)) {
      expression += std::to_string(*integer);
    } else if (const auto *number = std::get_if<double>(&argument)) {
      expression += FormatDouble(*number);
    } else if (const auto *text = std::get_if<std::string>(&argument)) {
      expression += *text;
    }
  }
  expression += ")";
  return expression;
}

std::vector<std::string> DagGraph::GetFactorExpressions() const {
  std::vector<std::string> expressions;
  expressions.reserve(factor_roots_.size());
  for (const DagNodeId root : factor_roots_) {
    expressions.push_back(BuildExpression(root));
  }
  return expressions;
}

} // namespace factor_compute
