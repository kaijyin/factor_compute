#pragma once

#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "executor.h"
#include "factor_graph.h"
#include "utils/factor_utils.h"

namespace factor_compute {

struct TestParsedExpression {
  std::string normalized_expression;
  std::vector<std::string> fields;
};

class TestExecutorInput {
public:
  TestExecutorInput() = default;
  explicit TestExecutorInput(InputColumns columns) :
      columns_(std::move(columns))
  {
  }

  const InputColumns &GetColumns() const { return columns_; }

private:
  InputColumns columns_;
};

class TestExecutorOutput {
public:
  TestExecutorOutput() = default;
  explicit TestExecutorOutput(std::span<double> values) : values_(values) {}

  std::span<double> GetValues() const { return values_; }

private:
  std::span<double> values_;
};

// Test-only single-factor adapter used to preserve operator coverage.
class TestExecutorAdapter {
public:
  explicit TestExecutorAdapter(const InitArgs &init_args) :
      init_args_(init_args)
  {
  }
  explicit TestExecutorAdapter(size_t stock_num) :
      TestExecutorAdapter(InitArgs(stock_num))
  {
  }
  TestExecutorAdapter(const std::string &expression,
                      const InitArgs &init_args) :
      TestExecutorAdapter(init_args)
  {
    const TestParsedExpression parsed = ParseExpression(expression);
    Build(expression, parsed.fields);
  }

  void Build(const std::string &expression,
             const std::vector<std::string> &fields)
  {
    graph_ = BuildFactorGraph(fields, {expression});
    executor_ = CreateExecutor(graph_, ExecutorConfig{.init_args = init_args_});
  }

  void SetInput(TestExecutorInput input)
  {
    executor_->SetInput(input.GetColumns());
  }

  void SetOutput(TestExecutorOutput output)
  {
    executor_->SetOutput({output.GetValues()});
  }

  void Execute() { executor_->Execute(); }
  void OnDayBegin() { executor_->OnDayBegin(); }
  void OnDayEnd() { executor_->OnDayEnd(); }

  void SaveCheckpoint(const std::string &filename)
  {
    executor_->SaveCheckpoint(filename);
  }

  void LoadCheckpoint(const std::string &filename)
  {
    executor_->LoadCheckpoint(filename);
  }

  std::string ToString() const
  {
    return graph_->GetFactorExpressions().front();
  }

  const std::vector<std::string> &GetFields() const
  {
    return graph_->GetFields();
  }

  size_t GetOutputSize() const { return executor_->GetOutputColumnSize(); }

  static TestParsedExpression ParseExpression(const std::string &expression)
  {
    const std::string normalized_expression =
        FactorUtils::NormalizeExpression(expression);
    static_cast<void>(
        FactorUtils::CompileFactorGraph({}, {normalized_expression}));
    return {
        .normalized_expression = normalized_expression,
        .fields = FactorUtils::ExtractInputFields(normalized_expression),
    };
  }

private:
  InitArgs init_args_;
  std::shared_ptr<const FactorGraph> graph_;
  std::unique_ptr<Executor> executor_;
};

}  // namespace factor_compute
