#include "factor_graph.h"

#include <array>
#include <charconv>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "operators/op_factory.h"
#include "utils/factor_utils.h"

namespace factor_compute {
namespace {

std::string FormatDouble(double value)
{
  std::array<char, 32> buffer;
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    throw std::runtime_error("failed to format factor constant");
  }
  return std::string(buffer.data(), end);
}

}  // namespace

std::string FactorGraph::BuildExpression(FactorNodeId node_id) const
{
  if (node_id >= nodes_.size()) {
    throw std::out_of_range("FactorGraph node index is out of range");
  }
  const FactorNode &node = nodes_[node_id];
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
    const FactorArgument &argument = node.arguments[index];
    if (const auto *dependency = std::get_if<FactorNodeId>(&argument)) {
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

std::vector<std::string> FactorGraph::GetFactorExpressions() const
{
  std::vector<std::string> expressions;
  expressions.reserve(factor_roots_.size());
  for (const FactorNodeId root : factor_roots_) {
    expressions.push_back(BuildExpression(root));
  }
  return expressions;
}

std::shared_ptr<FactorGraph> FactorGraph::Build(
    const std::vector<std::string> &fields,
    const std::vector<std::string> &factor_expressions,
    const std::map<std::string, std::string> &nicknames)
{
  FactorUtils::ValidateFields(fields);
  if (factor_expressions.empty()) {
    throw std::invalid_argument("factor_expressions must not be empty");
  }

  std::vector<std::string> normalized_factor_expressions;
  normalized_factor_expressions.reserve(factor_expressions.size());
  for (const std::string &factor_expression : factor_expressions) {
    if (factor_expression.empty()) {
      throw std::invalid_argument("factor expression must not be empty");
    }
    const std::string expanded =
        FactorUtils::ExpandExpression(factor_expression, fields, nicknames);
    normalized_factor_expressions.push_back(
        FactorUtils::NormalizeExpression(expanded));
  }

  auto graph = std::make_shared<FactorGraph>(
      FactorUtils::CompileFactorGraph(fields, normalized_factor_expressions));
  const std::vector<FactorNodeId> &factor_roots = graph->GetFactorRoots();
  const std::vector<FactorNode> &nodes = graph->GetNodes();
  std::unordered_set<FactorNodeId> unique_factor_roots;
  for (size_t factor = 0; factor < factor_roots.size(); ++factor) {
    if (!unique_factor_roots.insert(factor_roots[factor]).second) {
      throw std::invalid_argument("duplicate factor expression: " +
                                  normalized_factor_expressions[factor]);
    }
  }

  const std::unordered_set<std::string> field_names(fields.begin(),
                                                    fields.end());
  for (const FactorNode &node : nodes) {
    if (node.operator_type != OperatorType::Data ||
        node.arguments.size() != 1) {
      continue;
    }
    const auto *field = std::get_if<std::string>(&node.arguments.front());
    if (field == nullptr || !field_names.contains(*field)) {
      throw std::invalid_argument(
          "missing field in BuildFactorGraph(): " +
          (field == nullptr ? std::string("<invalid>") : *field));
    }
  }
  return graph;
}

std::shared_ptr<FactorGraph> BuildFactorGraph(
    const std::vector<std::string> &fields,
    const std::vector<std::string> &factor_expressions,
    const std::map<std::string, std::string> &nicknames)
{
  return FactorGraph::Build(fields, factor_expressions, nicknames);
}

}  // namespace factor_compute
