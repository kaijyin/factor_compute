#include "factor_graph.h"

#include "utils/factor_utils.h"

#include <cereal/archives/binary.hpp>

#include <cassert>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace factor_compute {

FactorGraph::FactorGraph(const InitArgs &init_args)
    : FactorGraph(init_args, SubgraphPartitionOptions()) {}

FactorGraph::FactorGraph(const InitArgs &init_args,
                         SubgraphPartitionOptions partition_options)
    : init_args_(std::make_shared<InitArgs>(init_args)),
      executor_(
          CreateFactorGraphExecutor(init_args_, partition_options)) {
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
  std::vector<std::string> normalized_factor_expressions;
  std::vector<OperatorPtr> logical_roots;
  std::unordered_set<std::string> unique_factor_expressions;
  normalized_factor_expressions.reserve(factor_expressions.size());
  logical_roots.reserve(factor_expressions.size());

  for (const std::string &factor_expression : factor_expressions) {
    if (factor_expression.empty()) {
      throw std::invalid_argument("factor expression must not be empty");
    }
    const std::string expanded =
        FactorUtils::ExpandExpression(factor_expression, fields, nicknames);
    const std::string normalized = FactorUtils::NormalizeExpression(expanded);
    auto [root, updated_expression_map] = FactorUtils::FromExpression(
        normalized, init_args_, expression_map);
    const std::string root_expression = root->ToString();
    if (!unique_factor_expressions.insert(root_expression).second) {
      throw std::invalid_argument("duplicate factor expression: " +
                                  root_expression);
    }
    normalized_factor_expressions.push_back(root_expression);
    logical_roots.push_back(std::move(root));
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

  auto graph = std::make_shared<const DagGraph>(FactorUtils::BuildDagGraph(
      fields, normalized_factor_expressions, logical_roots));
  executor_->Build(graph);

  fields_ = fields;
  factor_expressions_ = factor_expressions;
  graph_ = std::move(graph);
  built_ = true;
}

void FactorGraph::SetInput(FactorGraphInput input) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  const auto &columns = input.GetColumns();
  if (columns.size() != fields_.size()) {
    throw std::invalid_argument("input field count does not match Build()");
  }

  const size_t factor_size =
      init_args_->batch_size * init_args_->stock_num;
  for (size_t index = 0; index < columns.size(); ++index) {
    if (columns[index].size() != factor_size) {
      throw std::invalid_argument("input column size mismatch for field: " +
                                  fields_[index]);
    }
  }

  executor_->SetInput(columns);
}

void FactorGraph::SetOutput(FactorGraphOutput output) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  const auto &columns = output.GetColumns();
  if (columns.size() != factor_expressions_.size()) {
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
  executor_->SetOutput(columns);
}

void FactorGraph::Execute() {
  assert(built_);

  executor_->Execute();
}

void FactorGraph::OnDayBegin() {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  executor_->OnDayBegin();
}

void FactorGraph::OnDayEnd() {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  executor_->OnDayEnd();
}

void FactorGraph::SaveCheckpoint(const std::string &filepath) {
  if (!built_) {
    throw std::runtime_error("FactorGraph is not built");
  }
  std::ofstream output(filepath, std::ios::binary);
  ::cereal::BinaryOutputArchive archive(output);
  archive(init_args_->stock_num, factor_expressions_.size());
  executor_->SaveCheckpoint(archive);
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
  if (checkpoint_root_count != factor_expressions_.size()) {
    throw std::runtime_error("checkpoint factor count does not match graph");
  }
  if (checkpoint_stock_num > init_args_->stock_num) {
    throw std::runtime_error(
        "checkpoint stock count exceeds configured stock count");
  }
  executor_->LoadCheckpoint(archive);
  if (checkpoint_stock_num < init_args_->stock_num) {
    executor_->ExpandStockNumber(init_args_->stock_num);
  }
}

size_t FactorGraph::GetOutputSize() const {
  return factor_expressions_.size() * GetOutputColumnSize();
}

size_t FactorGraph::GetOutputColumnSize() const {
  return init_args_->batch_size * init_args_->stock_num;
}

} // namespace factor_compute
