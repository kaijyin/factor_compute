#include "factor_tree.h"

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
    : init_args_(std::make_shared<InitArgs>(init_args)),
      executor_(CreateDefaultExecutor(init_args_)) {
  FactorUtils::ValidateInitArgs(*init_args_);
}

FactorTree::~FactorTree() = default;

void FactorTree::Build(const std::string &expression,
                       const std::vector<std::string> &fields) {
  if (expression.empty()) {
    throw std::invalid_argument("expression must not be empty");
  }
  FactorUtils::ValidateFields(fields);

  const std::string converted_expression =
      FactorUtils::NormalizeExpression(expression);
  auto graph = std::make_shared<const DagGraph>(
      FactorUtils::BuildDagGraph(fields, {converted_expression}));
  const std::unordered_set<std::string> field_names(fields.begin(),
                                                    fields.end());
  for (const DagNode& node : graph->GetNodes()) {
    if (node.operator_type != OperatorType::Data ||
        node.arguments.size() != 1) {
      continue;
    }
    const auto* field = std::get_if<std::string>(&node.arguments.front());
    if (field == nullptr || !field_names.contains(*field)) {
      throw std::invalid_argument(
          "missing field in Build(): " +
          (field == nullptr ? std::string("<invalid>") : *field));
    }
  }

  executor_->Build(graph);

  graph_ = std::move(graph);
  fields_ = fields;
  normalized_expression_ = converted_expression;
  built_ = true;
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

  executor_->SetInput(columns);
}

void FactorTree::SetOutput(FactorTreeOutput output) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }
  if (output.GetValues().size() != GetOutputSize()) {
    throw std::invalid_argument(
        "output size must equal batch_size * stock_num");
  }

  executor_->SetOutput({output.GetValues()});
}

void FactorTree::Execute() {
  assert(built_);

  executor_->Execute();
}

std::string FactorTree::ToString() const {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }
  return normalized_expression_;
}

void FactorTree::OnDayBegin() {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }
  executor_->OnDayBegin();
}

void FactorTree::OnDayEnd() {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }
  executor_->OnDayEnd();
}

void FactorTree::SaveCheckpoint(const std::string &filename) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not initialized.");
  }
  std::ofstream output(filename, std::ios::binary);
  ::cereal::BinaryOutputArchive archive(output);
  archive(init_args_->stock_num);
  executor_->SaveCheckpoint(archive);
}

void FactorTree::LoadCheckpoint(const std::string &filename) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not initialized.");
  }
  std::ifstream input(filename, std::ios::binary);
  ::cereal::BinaryInputArchive archive(input);
  size_t checkpoint_stock_num = 0;
  archive(checkpoint_stock_num);
  executor_->LoadCheckpoint(archive);
  if (checkpoint_stock_num < init_args_->stock_num) {
    executor_->ExpandStockNumber(init_args_->stock_num);
  }
}

ParsedExpression FactorTree::ParseExpression(const std::string &expression) {
  const std::string normalized_expression =
      FactorUtils::NormalizeExpression(expression);
  static_cast<void>(
      FactorUtils::BuildDagGraph({}, {normalized_expression}));
  return ParsedExpression{
      .normalized_expression = normalized_expression,
      .fields = FactorUtils::ExtractInputFields(normalized_expression),
  };
}

} // namespace factor_compute
