#pragma once
#include "operators/baseoperator.h"

#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace factor_tree {

struct ParsedExpression {
  std::string normalized_expression;
  std::vector<std::string> fields;
};

// Non-owning column-major input. Column order must match the fields passed to
// FactorTree::Build(). Each column contains batch_size * stock_num values.
class Input {
public:
  Input() = default;
  explicit Input(std::vector<std::span<const double>> columns)
      : columns_(std::move(columns)) {}

  const std::vector<std::span<const double>> &GetColumns() const {
    return columns_;
  }

private:
  std::vector<std::span<const double>> columns_;
};

// Non-owning output for one factor. Values use batch-major order.
class Output {
public:
  Output() = default;
  explicit Output(std::span<double> values) : values_(values) {}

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

  void SetInput(Input input);
  void SetOutput(Output output);
  void Execute();
  void BatchExecute();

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

  template <class Archive> void serialize(Archive &ar) {
    if (!root_) {
      throw std::runtime_error("FactorTree is not initialized.");
    }
    // 必须先按照之前的顺序建树，再expand
    if constexpr (typename Archive::is_loading()) {
      size_t checkpoint_nstock = 0;
      ar(checkpoint_nstock);
      root_->LoadCheckpoint(ar);
      //   如果是load操作，则需要检查是否需要扩展股票数量
      if (checkpoint_nstock < init_args_->stock_num) {
        root_->ExpandStockNumber(init_args_->stock_num);
      }
    } else {
      ar(init_args_->stock_num);
      root_->SaveCheckpoint(ar);
    }
  }

  static ParsedExpression ParseExpression(const std::string &expression);

private:
  struct InputBinding {
    BaseOperator *op;
    ConstColumn source;
  };

  size_t next_req_idx_;
  std::string expression_;
  OperatorPtr root_;
  OpExprMap expr_map_;
  OperatorId next_op_id_; //   global operator id
  InitArgsPtr init_args_;
  std::vector<std::string> fields_;
  std::vector<OperatorPtr> input_operators_;
  std::vector<OperatorPtr> execution_nodes_;
  std::vector<std::vector<InputBinding>> input_bindings_;
  std::vector<Column> output_bindings_;
  bool built_ = false;
  bool input_set_ = false;
  bool output_set_ = false;
};

} // namespace factor_tree
