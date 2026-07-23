#pragma once

#include "operators/baseoperator.h"
#include "utils/thread_pool.h"

#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace factor_compute {

// Non-owning field columns. Column order must match the fields passed to
// FactorGraph::Build().
class FactorGraphInput {
public:
  FactorGraphInput() = default;
  explicit FactorGraphInput(std::vector<std::span<const double>> columns)
      : columns_(std::move(columns)) {}

  const std::vector<std::span<const double>> &GetColumns() const {
    return columns_;
  }

private:
  std::vector<std::span<const double>> columns_;
};

// Non-owning factor columns. Column order must match factor_expressions passed
// to FactorGraph::Build().
class FactorGraphOutput {
public:
  FactorGraphOutput() = default;
  explicit FactorGraphOutput(std::vector<std::span<double>> columns)
      : columns_(std::move(columns)) {}

  const std::vector<std::span<double>> &GetColumns() const { return columns_; }

private:
  std::vector<std::span<double>> columns_;
};

// Executes multiple factor expressions as one graph. Each output column
// contains batch_size * stock_num values in batch-major order.
class FactorGraph {
public:
  explicit FactorGraph(const InitArgs &init_args);

  void Build(const std::vector<std::string> &fields,
             const std::vector<std::string> &factor_expressions,
             const std::map<std::string, std::string> &nicknames = {});

  void SetInput(FactorGraphInput input);
  void SetOutput(FactorGraphOutput output);
  void Execute();

  void OnDayBegin();
  void OnDayEnd();

  void SaveCheckpoint(const std::string &filepath);
  void LoadCheckpoint(const std::string &filepath);

  size_t GetOutputColumnSize() const;
  size_t GetOutputSize() const;
  const std::vector<std::string> &GetFields() const { return fields_; }
  const std::vector<std::string> &GetFactorExpressions() const {
    return factor_expressions_;
  }
  const std::vector<OperatorPtr> &GetExecutionNodes() const {
    return execution_nodes_;
  }

private:
  InitArgsPtr init_args_;
  ThreadPool thread_pool_;
  OpExprMap expression_map_;
  std::vector<std::string> fields_;
  std::vector<std::string> factor_expressions_;
  std::vector<std::string> normalized_expressions_;
  std::vector<OperatorPtr> roots_;
  std::vector<OperatorPtr> input_operators_;
  std::vector<OperatorPtr> execution_nodes_;
  bool built_ = false;
  bool input_set_ = false;
  bool output_set_ = false;
};

} // namespace factor_compute
