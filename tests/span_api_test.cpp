#include "factor_tree.h"
#include "utils/factor_utils.h"

#include <cmath>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace factor_compute {
namespace {

TEST(SpanApiTest, ParseExpressionReturnsNormalizedExpressionAndFields) {
  const ParsedExpression parsed =
      FactorTree::ParseExpression("add(@open,add(@close,add(@open,@volume)))");

  EXPECT_EQ(parsed.normalized_expression,
            "add(@open,add(@close,add(@open,@volume)))");
  EXPECT_EQ(parsed.fields,
            (std::vector<std::string>{"open", "close", "volume"}));
}

TEST(SpanApiTest, CollectsUniqueNodesInPostOrder) {
  auto [root, expression_map] = FactorUtils::CreateOperatorFromExpression(
      FactorUtils::NormalizeExpression("@open + (@close * @open)"),
      std::make_shared<InitArgs>(3), OpExprMap());
  static_cast<void>(expression_map);

  std::vector<std::string> nodes;
  for (const OperatorPtr &node :
       FactorUtils::CollectExecutionNodes({root})) {
    nodes.push_back(node->ToString());
  }

  EXPECT_EQ(nodes,
            (std::vector<std::string>{"multiply(@close,@open)",
                                      "add(@open,multiply(@close,@open))"}));
}

TEST(SpanApiTest, ExcludesPrecomputedNodesFromExecutionOrder) {
  auto [root, expression_map] = FactorUtils::CreateOperatorFromExpression(
      FactorUtils::NormalizeExpression("1 + @open"),
      std::make_shared<InitArgs>(3), OpExprMap());
  static_cast<void>(expression_map);

  const std::vector<OperatorPtr> nodes =
      FactorUtils::CollectExecutionNodes({root});

  ASSERT_EQ(nodes.size(), 1);
  EXPECT_EQ(nodes.front()->ToString(), "add(1,@open)");
}

TEST(SpanApiTest, UsesBuildFieldOrder) {
  InitArgs args(3, 2, 1);
  FactorTree tree(args);
  tree.Build("@open + @close", {"close", "open"});

  std::vector<double> close = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  std::vector<double> open = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<double> result(6, 0.0);

  tree.SetInput(FactorTreeInput(
      {std::span<const double>(close), std::span<const double>(open)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{11.0, 22.0, 33.0, 44.0, 55.0, 66.0}));
}

TEST(SpanApiTest, ExecuteProcessesAllBatches) {
  InitArgs args(2, 2, 1);
  FactorTree tree(args);
  tree.Build("@open + 1", {"open"});

  std::vector<double> open = {1.0, 2.0, 10.0, 20.0};
  std::vector<double> result(4, -1.0);

  tree.SetInput(FactorTreeInput({std::span<const double>(open)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{2.0, 3.0, 11.0, 21.0}));
}

TEST(SpanApiTest, AdvancesStateForEachBatch) {
  InitArgs args(2, 3, 1);
  FactorTree tree(args);
  tree.Build("ts_diff(@open, 1)", {"open"});

  std::vector<double> open = {
      1.0, 10.0, 3.0, 13.0, 8.0, 20.0,
  };
  std::vector<double> result(6, 0.0);

  tree.SetInput(FactorTreeInput({std::span<const double>(open)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_TRUE(std::isnan(result[0]));
  EXPECT_TRUE(std::isnan(result[1]));
  EXPECT_DOUBLE_EQ(result[2], 2.0);
  EXPECT_DOUBLE_EQ(result[3], 3.0);
  EXPECT_DOUBLE_EQ(result[4], 5.0);
  EXPECT_DOUBLE_EQ(result[5], 7.0);
}

TEST(SpanApiTest, KeepsCrossSectionsSeparatedAcrossBatches) {
  InitArgs args(2, 2, 1);
  FactorTree tree(args);
  tree.Build("cs_demean(@open)", {"open"});

  std::vector<double> open = {1.0, 3.0, 10.0, 14.0};
  std::vector<double> result(4, 0.0);

  tree.SetInput(FactorTreeInput({std::span<const double>(open)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{-1.0, 1.0, -2.0, 2.0}));
}

TEST(SpanApiTest, ExecutesTernaryOperatorForEveryBatch) {
  InitArgs args(2, 2, 1);
  FactorTree tree(args);
  tree.Build("if(@condition,@left,@right)", {"condition", "left", "right"});

  std::vector<double> condition = {1.0, -1.0, -1.0, 1.0};
  std::vector<double> left = {10.0, 20.0, 30.0, 40.0};
  std::vector<double> right = {100.0, 200.0, 300.0, 400.0};
  std::vector<double> result(4, 0.0);

  tree.SetInput(FactorTreeInput({std::span<const double>(condition),
                                 std::span<const double>(left),
                                 std::span<const double>(right)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{10.0, 200.0, 300.0, 40.0}));
}

TEST(SpanApiTest, PreservesNestedStatefulOperatorOrder) {
  InitArgs args(1, 3, 1);
  FactorTree tree(args);
  tree.Build("ts_diff(ts_diff(@open,1),1)", {"open"});

  std::vector<double> open = {1.0, 3.0, 8.0};
  std::vector<double> result(3, 0.0);

  tree.SetInput(FactorTreeInput({std::span<const double>(open)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_TRUE(std::isnan(result[0]));
  EXPECT_TRUE(std::isnan(result[1]));
  EXPECT_DOUBLE_EQ(result[2], 3.0);
}

TEST(SpanApiTest, ValidatesInputAndOutputSizes) {
  InitArgs args(2, 2, 1);
  FactorTree tree(args);
  tree.Build("@open", {"open"});

  std::vector<double> short_input(3, 0.0);
  EXPECT_THROW(
      tree.SetInput(FactorTreeInput({std::span<const double>(short_input)})),
      std::invalid_argument);

  std::vector<double> input(4, 0.0);
  std::vector<double> short_output(3, 0.0);
  tree.SetInput(FactorTreeInput({std::span<const double>(input)}));
  EXPECT_THROW(
      tree.SetOutput(FactorTreeOutput(std::span<double>(short_output))),
      std::invalid_argument);
}

TEST(SpanApiTest, ValidatesBuildFields) {
  FactorTree tree(2);

  EXPECT_THROW(tree.Build("@open + @close", {"open"}), std::invalid_argument);
  EXPECT_THROW(tree.Build("@open", {"open", "open"}), std::invalid_argument);
}

TEST(SpanApiTest, DoesNotValidatePassthroughOutputAliasing) {
  FactorTree tree(3);
  tree.Build("@open", {"open"});

  std::vector<double> input = {1.0, 2.0, 3.0};
  tree.SetInput(FactorTreeInput({std::span<const double>(input)}));
  tree.SetOutput(FactorTreeOutput(std::span<double>(input)));
  EXPECT_NO_THROW(tree.Execute());

  std::vector<double> separate_output(3, 0.0);
  tree.SetOutput(FactorTreeOutput(std::span<double>(separate_output)));
  EXPECT_NO_THROW(tree.Execute());
}

TEST(SpanApiTest, ConstantRootWritesExternalOutput) {
  FactorTree tree(3);
  tree.Build("2.5", {});

  std::vector<double> result(3, 0.0);
  tree.SetInput(FactorTreeInput());
  tree.SetOutput(FactorTreeOutput(std::span<double>(result)));
  tree.Execute();

  EXPECT_EQ(result, (std::vector<double>{2.5, 2.5, 2.5}));
}

} // namespace
} // namespace factor_compute
