#include "factor_graph.h"

#include "operators/data.h"
#include "utils/factor_utils.h"

#include <cereal/archives/binary.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace factor_compute {
namespace {

size_t CheckedMultiply(size_t left, size_t right,
                       const std::string &description) {
  if (right != 0 && left > std::numeric_limits<size_t>::max() / right) {
    throw std::overflow_error(description + " overflows size_t");
  }
  return left * right;
}

} // namespace

FactorGraph::FactorGraph(const InitArgs &init_args)
    : init_args_(std::make_shared<InitArgs>(init_args)) {
  FactorUtils::ValidateInitArgs(*init_args_);
}

void FactorGraph::Build(const std::vector<std::string> &fields,
                        const std::vector<std::string> &factor_expressions,
                        const std::map<std::string, std::string> &nicknames) {
  FactorUtils::ValidateFields(fields);
  if (factor_expressions.empty()) {
    throw std::invalid_argument("factor_expressions must not be empty");
  }

  OpExprMap expression_map;
  std::vector<OperatorPtr> roots;
  std::vector<std::string> normalized_expressions;
  std::unordered_set<std::string> unique_factor_expressions;
  roots.reserve(factor_expressions.size());
  normalized_expressions.reserve(factor_expressions.size());

  OperatorId next_op_id = 0;
  for (const std::string &factor_expression : factor_expressions) {
    if (factor_expression.empty()) {
      throw std::invalid_argument("factor expression must not be empty");
    }
    const std::string expanded =
        FactorUtils::ExpandExpression(factor_expression, fields, nicknames);
    const std::string normalized = FactorUtils::NormalizeExpression(expanded);
    auto [root, updated_expression_map] = FactorUtils::FromExpression(
        normalized, init_args_, next_op_id, expression_map);
    const std::string root_expression = root->ToString();
    if (!unique_factor_expressions.insert(root_expression).second) {
      throw std::invalid_argument("duplicate factor expression: " +
                                  root_expression);
    }
    roots.push_back(std::move(root));
    normalized_expressions.push_back(root_expression);
    expression_map = std::move(updated_expression_map);
  }

  const std::unordered_set<std::string> field_names(fields.begin(),
                                                    fields.end());
  for (const auto &[name, op] : expression_map) {
    if (op->IsInputDataOp() && !field_names.contains(name.substr(1))) {
      throw std::invalid_argument("missing field in Build(): " +
                                  name.substr(1));
    }
  }

  std::vector<OperatorPtr> input_operators;
  input_operators.reserve(fields.size());
  for (const std::string &field : fields) {
    const auto input = expression_map.find("@" + field);
    input_operators.push_back(input == expression_map.end() ? nullptr
                                                            : input->second);
  }

  expression_map_ = std::move(expression_map);
  fields_ = fields;
  factor_expressions_ = factor_expressions;
  normalized_expressions_ = std::move(normalized_expressions);
  roots_ = std::move(roots);
  input_operators_ = std::move(input_operators);
  execution_nodes_ = FactorUtils::CollectExecutionNodes(roots_);
  built_ = true;
  input_set_ = false;
  output_set_ = false;
}

void FactorGraph::SetInput(FactorGraphInput input) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  const auto &columns = input.GetColumns();
  if (columns.size() != fields_.size()) {
    throw std::invalid_argument("input field count does not match Build()");
  }

  const size_t factor_size = CheckedMultiply(
      init_args_->batch_size, init_args_->stock_num, "batch_size * stock_num");
  for (size_t index = 0; index < columns.size(); ++index) {
    if (columns[index].size() != factor_size) {
      throw std::invalid_argument("input column size mismatch for field: " +
                                  fields_[index]);
    }
  }

  for (size_t field = 0; field < fields_.size(); ++field) {
    if (input_operators_[field] != nullptr) {
      std::static_pointer_cast<DataOp>(input_operators_[field])
          ->SetInput(columns[field]);
    }
  }
  input_set_ = true;
}

void FactorGraph::SetOutput(FactorGraphOutput output) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  const auto &columns = output.GetColumns();
  if (columns.size() != roots_.size()) {
    throw std::invalid_argument(
        "output column count must equal factor expression count");
  }
  const size_t factor_size = GetOutputColumnSize();
  for (size_t factor = 0; factor < columns.size(); ++factor) {
    if (columns[factor].size() != factor_size) {
      throw std::invalid_argument(
          "output column size mismatch for factor index: " +
          std::to_string(factor));
    }
  }
  for (size_t factor = 0; factor < columns.size(); ++factor) {
    roots_[factor]->BindOutput(columns[factor]);
  }
  output_set_ = true;
}

void FactorGraph::Execute() {
  assert(built_);
  assert(input_set_);
  assert(output_set_);

  for (const OperatorPtr &node : execution_nodes_) {
    node->Execute();
  }
}

void FactorGraph::OnDayBegin() {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  std::unordered_set<const BaseOperator *> visited;
  for (const OperatorPtr &root : roots_) {
    if (visited.insert(root.get()).second) {
      root->OnDayBegin();
    }
  }
}

void FactorGraph::OnDayEnd() {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  std::unordered_set<const BaseOperator *> visited;
  for (const OperatorPtr &root : roots_) {
    if (visited.insert(root.get()).second) {
      root->OnDayEnd();
    }
  }
}

void FactorGraph::SaveCheckpoint(const std::string &filepath) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  std::ofstream output(filepath, std::ios::binary);
  ::cereal::BinaryOutputArchive archive(output);
  archive(init_args_->stock_num, roots_.size());
  for (const OperatorPtr &root : roots_) {
    root->SaveCheckpoint(archive);
  }
}

void FactorGraph::LoadCheckpoint(const std::string &filepath) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  std::ifstream input(filepath, std::ios::binary);
  ::cereal::BinaryInputArchive archive(input);
  size_t checkpoint_stock_num = 0;
  size_t checkpoint_root_count = 0;
  archive(checkpoint_stock_num, checkpoint_root_count);
  if (checkpoint_root_count != roots_.size()) {
    throw std::runtime_error("checkpoint factor count does not match graph");
  }
  if (checkpoint_stock_num > init_args_->stock_num) {
    throw std::runtime_error(
        "checkpoint stock count exceeds configured stock count");
  }
  for (const OperatorPtr &root : roots_) {
    root->LoadCheckpoint(archive);
  }
  if (checkpoint_stock_num < init_args_->stock_num) {
    for (const OperatorPtr &root : roots_) {
      root->ExpandStockNumber(init_args_->stock_num);
    }
  }
}

size_t FactorGraph::GetOutputSize() const {
  return CheckedMultiply(roots_.size(), GetOutputColumnSize(),
                         "factor_count * batch_size * stock_num");
}

size_t FactorGraph::GetOutputColumnSize() const {
  return CheckedMultiply(init_args_->batch_size, init_args_->stock_num,
                         "batch_size * stock_num");
}

} // namespace factor_compute
