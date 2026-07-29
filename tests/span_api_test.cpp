#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "executor_test_adapter.h"
#include "utils/factor_utils.h"

namespace factor_compute {
namespace {

TEST(SpanApiTest, ParseExpressionReturnsNormalizedExpressionAndFields)
{
  const TestParsedExpression parsed = TestExecutorAdapter::ParseExpression(
      "add(@open,add(@close,add(@open,@volume)))");

  EXPECT_EQ(parsed.normalized_expression,
            "add(@open,add(@close,add(@open,@volume)))");
  EXPECT_EQ(parsed.fields,
            (std::vector<std::string>{"open", "close", "volume"}));
}

TEST(SpanApiTest, CollectsUniqueNodesInPostOrder)
{
  const FactorGraph graph = FactorUtils::CompileFactorGraph(
      {"open", "close"},
      {FactorUtils::NormalizeExpression("@open + (@close * @open)")});

  EXPECT_EQ(graph.GetNodes().size(), 4);
  ASSERT_EQ(graph.GetFactorRoots().size(), 1);
  EXPECT_EQ(graph.GetFactorExpressions(),
            (std::vector<std::string>{"add(@open,multiply(@close,@open))"}));
}

TEST(SpanApiTest, ExcludesOnlyInputNodesFromExecutionOrder)
{
  const FactorGraph graph = FactorUtils::CompileFactorGraph(
      {"open"}, {FactorUtils::NormalizeExpression("1 + @open")});

  size_t executable_count = 0;
  for (const FactorNode &node : graph.GetNodes()) {
    executable_count += node.is_executable ? 1 : 0;
  }
  EXPECT_EQ(executable_count, 2);
  EXPECT_EQ(graph.GetFactorExpressions(),
            (std::vector<std::string>{"add(1,@open)"}));
}

TEST(SpanApiTest, GeneratesLoweredExpressionFromDag)
{
  TestExecutorAdapter tree(2);
  tree.Build("divide2(@open,@close)", {"open", "close"});

  EXPECT_EQ(tree.ToString(), "subtract(symlog1p(@open),symlog1p(@close))");
}

TEST(SpanApiTest, UsesBuildFieldOrder)
{
  InitArgs args(3);
  TestExecutorAdapter tree(args);
  tree.Build("@open + @close", {"close", "open"});

  std::vector<double> close = {10.0, 20.0, 30.0};
  std::vector<double> open = {1.0, 2.0, 3.0};
  std::vector<double> result(3, 0.0);

  tree.SetInput(TestExecutorInput(
      {std::span<const double>(close), std::span<const double>(open)}));
  tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{11.0, 22.0, 33.0}));
}

TEST(SpanApiTest, ExecuteProcessesOneCrossSection)
{
  InitArgs args(2);
  TestExecutorAdapter tree(args);
  tree.Build("@open + 1", {"open"});

  std::vector<double> open = {1.0, 2.0};
  std::vector<double> result(2, -1.0);

  tree.SetInput(TestExecutorInput({std::span<const double>(open)}));
  tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{2.0, 3.0}));
}

TEST(SpanApiTest, AdvancesStateForEachExecute)
{
  InitArgs args(2);
  TestExecutorAdapter tree(args);
  tree.Build("ts_diff(@open, 1)", {"open"});

  const std::vector<std::vector<double>> inputs = {
      {1.0, 10.0}, {3.0, 13.0}, {8.0, 20.0}};
  std::vector<double> result(2, 0.0);
  for (size_t execute = 0; execute < inputs.size(); ++execute) {
    tree.SetInput(
        TestExecutorInput({std::span<const double>(inputs[execute])}));
    tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
    tree.Execute();
    if (execute == 0) {
      EXPECT_TRUE(std::isnan(result[0]));
      EXPECT_TRUE(std::isnan(result[1]));
    } else if (execute == 1) {
      EXPECT_DOUBLE_EQ(result[0], 2.0);
      EXPECT_DOUBLE_EQ(result[1], 3.0);
    } else {
      EXPECT_DOUBLE_EQ(result[0], 5.0);
      EXPECT_DOUBLE_EQ(result[1], 7.0);
    }
  }
}

TEST(SpanApiTest, CrossSectionOperatorUsesOneSection)
{
  InitArgs args(2);
  TestExecutorAdapter tree(args);
  tree.Build("cs_demean(@open)", {"open"});

  std::vector<double> open = {1.0, 3.0};
  std::vector<double> result(2, 0.0);

  tree.SetInput(TestExecutorInput({std::span<const double>(open)}));
  tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{-1.0, 1.0}));
}

TEST(SpanApiTest, ExecutesTernaryOperator)
{
  InitArgs args(2);
  TestExecutorAdapter tree(args);
  tree.Build("if(@condition,@left,@right)", {"condition", "left", "right"});

  std::vector<double> condition = {1.0, -1.0};
  std::vector<double> left = {10.0, 20.0};
  std::vector<double> right = {100.0, 200.0};
  std::vector<double> result(2, 0.0);

  tree.SetInput(TestExecutorInput({std::span<const double>(condition),
                                   std::span<const double>(left),
                                   std::span<const double>(right)}));
  tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{10.0, 200.0}));
}

TEST(SpanApiTest, PreservesNestedStatefulOperatorOrder)
{
  InitArgs args(1);
  TestExecutorAdapter tree(args);
  tree.Build("ts_diff(ts_diff(@open,1),1)", {"open"});

  std::vector<double> result(1, 0.0);
  const std::vector<double> values = {1.0, 3.0, 8.0};
  for (size_t execute = 0; execute < values.size(); ++execute) {
    const std::array<double, 1> input = {values[execute]};
    tree.SetInput(TestExecutorInput({std::span<const double>(input)}));
    tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
    tree.Execute();
    if (execute < 2) {
      EXPECT_TRUE(std::isnan(result[0]));
    } else {
      EXPECT_DOUBLE_EQ(result[0], 3.0);
    }
  }
}

TEST(SpanApiTest, ValidatesInputAndOutputSizes)
{
  InitArgs args(2);
  TestExecutorAdapter tree(args);
  tree.Build("null(@open)", {"open"});

  std::vector<double> short_input(1, 0.0);
  EXPECT_THROW(
      tree.SetInput(TestExecutorInput({std::span<const double>(short_input)})),
      std::invalid_argument);

  std::vector<double> input(2, 0.0);
  std::vector<double> short_output(1, 0.0);
  tree.SetInput(TestExecutorInput({std::span<const double>(input)}));
  EXPECT_THROW(
      tree.SetOutput(TestExecutorOutput(std::span<double>(short_output))),
      std::invalid_argument);
}

TEST(SpanApiTest, ValidatesBuildFields)
{
  TestExecutorAdapter tree(2);

  EXPECT_THROW(tree.Build("@open + @close", {"open"}), std::invalid_argument);
  EXPECT_THROW(tree.Build("null(@open)", {"open", "open"}),
               std::invalid_argument);
}

TEST(SpanApiTest, ConstantRootWritesExternalOutput)
{
  TestExecutorAdapter tree(3);
  tree.Build("2.5", {});

  std::vector<double> result(3, 0.0);
  tree.SetInput(TestExecutorInput());
  tree.SetOutput(TestExecutorOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{2.5, 2.5, 2.5}));
}

}  // namespace
}  // namespace factor_compute
