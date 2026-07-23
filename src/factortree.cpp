#include "factortree.h"

#include "operators/data.h"
#include "utils/factor_utils.h"

#include <cereal/archives/binary.hpp>

#include <cassert>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace factor_compute {

FactorTree::FactorTree(const InitArgs &init_args)
    : root_(nullptr), init_args_(std::make_shared<InitArgs>(init_args)) {
  FactorUtils::ValidateInitArgs(*init_args_);
}

FactorTree::~FactorTree() {
  if (root_) {
    root_ = nullptr;
  }
}

void FactorTree::Build(const std::string &expression,
                       const std::vector<std::string> &fields) {
  if (expression.empty()) {
    throw std::invalid_argument("expression must not be empty");
  }
  FactorUtils::ValidateFields(fields);

  const std::string converted_expression =
      FactorUtils::NormalizeExpression(expression);
  OperatorId next_op_id = 0;
  auto [root, expression_map] = FactorUtils::FromExpression(
      converted_expression, init_args_, next_op_id, OpExprMap());

  const std::unordered_set<std::string> field_names(fields.begin(),
                                                    fields.end());
  for (const auto &[name, op] : expression_map) {
    if (op->IsInputDataOp() && !field_names.contains(name.substr(1))) {
      throw std::invalid_argument("missing field in Build(): " +
                                  name.substr(1));
    }
  }

  expression_ = expression;
  root_ = std::move(root);
  expr_map_ = std::move(expression_map);
  fields_ = fields;
  input_operators_.clear();
  input_operators_.reserve(fields_.size());
  for (const std::string &field : fields_) {
    const auto input = expr_map_.find("@" + field);
    input_operators_.push_back(input == expr_map_.end() ? nullptr
                                                       : input->second);
  }
  execution_nodes_ = FactorUtils::CollectExecutionNodes({root_});
  built_ = true;
  input_set_ = false;
  output_set_ = false;
}

void FactorTree::SetInput(FactorTreeInput input) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }

  const auto &columns = input.GetColumns();
  if (columns.size() != fields_.size()) {
    throw std::invalid_argument("input field count does not match Build()");
  }

  if (init_args_->stock_num >
      std::numeric_limits<size_t>::max() / init_args_->batch_size) {
    throw std::overflow_error("batch_size * stock_num overflows size_t");
  }
  const size_t expected_size = init_args_->batch_size * init_args_->stock_num;
  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i].size() != expected_size) {
      throw std::invalid_argument("input column size mismatch for field: " +
                                  fields_[i]);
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

void FactorTree::SetOutput(FactorTreeOutput output) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }
  if (output.GetValues().size() != GetOutputSize()) {
    throw std::invalid_argument(
        "output size must equal batch_size * stock_num");
  }

  root_->BindOutput(output.GetValues());
  output_set_ = true;
}

void FactorTree::Execute() {
  assert(built_);
  assert(input_set_);
  assert(output_set_);

  for (const OperatorPtr &node : execution_nodes_) {
    node->Execute();
  }
}

void FactorTree::SaveCheckpoint(const std::string &filename) {
  if (!root_) {
    throw std::runtime_error("FactorTree is not initialized.");
  }
  std::ofstream output(filename, std::ios::binary);
  ::cereal::BinaryOutputArchive archive(output);
  archive(init_args_->stock_num);
  root_->SaveCheckpoint(archive);
}

void FactorTree::LoadCheckpoint(const std::string &filename) {
  if (!root_) {
    throw std::runtime_error("FactorTree is not initialized.");
  }
  std::ifstream input(filename, std::ios::binary);
  ::cereal::BinaryInputArchive archive(input);
  size_t checkpoint_stock_num = 0;
  archive(checkpoint_stock_num);
  root_->LoadCheckpoint(archive);
  if (checkpoint_stock_num < init_args_->stock_num) {
    root_->ExpandStockNumber(init_args_->stock_num);
  }
}

ParsedExpression FactorTree::ParseExpression(const std::string &expression) {
  OperatorId next_op_id = 0;
  const std::string normalized_expression =
      FactorUtils::NormalizeExpression(expression);
  auto [root, expression_map] = FactorUtils::FromExpression(
      normalized_expression, std::make_shared<InitArgs>(1), next_op_id,
      OpExprMap());
  return ParsedExpression{
      .normalized_expression = root->ToString(),
      .fields = FactorUtils::ExtractInputFields(root->ToString()),
  };
}

} // namespace factor_compute
