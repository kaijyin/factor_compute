#pragma once
#include "operators/baseoperator.h"
#include "utils/thread_pool.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace factor_compute {

struct ParsedExpression {
  std::string normalized_expression;
  std::vector<std::string> fields;
};

// Non-owning column-major input. Column order must match the fields passed to
// FactorTree::Build(). Each column contains batch_size * stock_num values.
class FactorTreeInput {
public:
  FactorTreeInput() = default;
  explicit FactorTreeInput(std::vector<std::span<const double>> columns)
      : columns_(std::move(columns)) {}

  const std::vector<std::span<const double>> &GetColumns() const {
    return columns_;
  }

private:
  std::vector<std::span<const double>> columns_;
};

// Non-owning output for one factor in batch-major order.
class FactorTreeOutput {
public:
  FactorTreeOutput() = default;
  explicit FactorTreeOutput(std::span<double> values) : values_(values) {}

  std::span<double> GetValues() const { return values_; }

private:
  std::span<double> values_;
};

class FactorTree {
public:
  explicit FactorTree(const InitArgs &init_args);
  explicit FactorTree(size_t stock_num) : FactorTree(InitArgs(stock_num)) {}
  FactorTree(const std::string &expression, const InitArgs &init_args)
      : FactorTree(init_args) {
    const ParsedExpression parsed = ParseExpression(expression);
    Build(expression, parsed.fields);
  }
  ~FactorTree();

  void Build(const std::string &expression,
             const std::vector<std::string> &fields);

  void SetInput(FactorTreeInput input);
  void SetOutput(FactorTreeOutput output);
  void Execute();

  std::string ToString() const { return root_->ToString(); }

  const std::vector<std::string> &GetFields() const { return fields_; }
  const std::vector<OperatorPtr> &GetExecutionNodes() const {
    return execution_nodes_;
  }
  size_t GetOutputSize() const {
    return init_args_->batch_size * init_args_->stock_num;
  }

  void OnDayBegin() { root_->OnDayBegin(); }
  void OnDayEnd() { root_->OnDayEnd(); }

  void SaveCheckpoint(const std::string &filename);
  void LoadCheckpoint(const std::string &filename);

  static ParsedExpression ParseExpression(const std::string &expression);

private:
  std::string expression_;
  OperatorPtr root_;
  OpExprMap expr_map_;
  InitArgsPtr init_args_;
  ThreadPool thread_pool_;
  std::vector<std::string> fields_;
  std::vector<OperatorPtr> input_operators_;
  std::vector<OperatorPtr> execution_nodes_;
  bool built_ = false;
  bool input_set_ = false;
  bool output_set_ = false;
};

} // namespace factor_compute
