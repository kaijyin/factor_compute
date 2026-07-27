#pragma once

#include "executor.h"
#include "operators/baseoperator.h"

#include <cstddef>
#include <map>
#include <memory>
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
  FactorGraph(const InitArgs &init_args,
              SubgraphPartitionOptions partition_options);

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
private:
  InitArgsPtr init_args_;
  std::unique_ptr<Executor> executor_;
  std::shared_ptr<const DagGraph> graph_;
  std::vector<std::string> fields_;
  std::vector<std::string> factor_expressions_;
  bool built_ = false;
};

} // namespace factor_compute
