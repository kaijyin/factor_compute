#pragma once
#include "operators/baseoperator.h"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>
#include <xtensor/xtensor.hpp>

namespace factor_tree {
class FactorTree {
public:
  explicit FactorTree(const InitArgs &init_args);
  ~FactorTree();

  void CreateTree(const std::string &expression);

  ColumnPtr
  Update(const std::unordered_map<std::string, ColumnPtr> &data);

  Column Update(const std::unordered_map<std::string, Column> &data);

  std::string ToString() const { return root_->ToString(); }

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
      if (checkpoint_nstock < init_args_->nstock) {
        root_->ExpandStockNumber(init_args_->nstock);
      }
    } else {
      ar(init_args_->nstock);
      root_->SaveCheckpoint(ar);
    }
  }

  static std::string ParseExpression(const std::string &expression);

  static std::vector<std::string> GetInputNames(const std::string &expression);

private:
  size_t next_req_idx_;
  std::string expression_;
  OperatorPtr root_;
  OpExprMap expr_map_;
  OperatorId next_op_id_; //   global operator id
  InitArgsPtr init_args_;
};

} // namespace factor_tree
