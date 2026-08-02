#include <algorithm>
#include <gtest/gtest.h>
#include <stdexcept>

#include "executor_test_adapter.h"
#include "test_utils.h"
#include "utils/ringbuffer.h"
using namespace factor_compute;
TEST(Basic, BasicAssertions)
{
  // Expect two strings not to be equal.
  EXPECT_STRNE("hello", "world");
  // Expect equality.
  EXPECT_EQ(7 * 6, 42);
}

TEST(Basic, BasicTreeTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "add( relu(@open) , ts_mean( @close,3 ))";

  BuildTree(tree, expression);

  expression.erase(std::remove(expression.begin(), expression.end(), ' '),
                   expression.end());
  //   std::cout << "TestExecutorAdapter: " << tree.ToString() << std::endl;
  EXPECT_EQ(tree.ToString(), expression);
}
TEST(Basic, Ringbuffer)
{
  RingBuffer buffer(5, 5);

  // 生成测试数据
  auto data = generate_2d_tensor(100, 5, 10);

  // 将数据推入 RingBuffer
  for (int i = 0; i < 5; ++i) {
    buffer.push(test_support::view(data, i, test_support::all()));
  }

  // 获取 RingBuffer 的第 0 行数据
  auto row = buffer.data(0);

  for (int i = 0; i < 5; ++i) {
    // 检查数据是否正确
    EXPECT_EQ(row[i], data(0, i));
  }

  EXPECT_EQ(row.data(), buffer.data().data())
      << "data() returns a pointer to the data in the RingBuffer";
}

TEST(Basic, ErrorTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "ts_mean";
  try {
    BuildTree(tree, expression);
  }
  catch (const std::exception &e) {
    ASSERT_EQ(e.what(), std::string("expression parse error,unexpected token"));
  }
}

TEST(Basic, BasicConvertTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "relu(@open)+(ts_mean( @close,3 ) *100)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "add(relu(@open),multiply(ts_mean(@close,3),100))");
}

TEST(Basic, BasicConvertTest2)
{
  TestExecutorAdapter tree(5);
  std::string expression = "(relu(@open)*(ts_mean( @close,3 ) -100))";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "multiply(relu(@open),subtract(ts_mean(@close,3),100))");
}

TEST(Basic, NestedExpression)
{
  TestExecutorAdapter tree(5);
  std::string expression =
      "relu(@open) + ts_mean(@close,3) * 100 - @volume / 2";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "subtract(add(relu(@open),multiply(ts_mean(@close,"
            "3),100)),divide(@volume,2))");
}

TEST(Basic, PrecedenceTest)
{
  TestExecutorAdapter tree(5);
  // 乘法优先于加法
  std::string expression = "@open + @close * @volume";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "add(@open,multiply(@close,@volume))");
}

TEST(Basic, ParenthesesTest)
{
  TestExecutorAdapter tree(5);
  // 括号改变计算优先级
  std::string expression = "(@open + @close) * @volume";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "multiply(add(@open,@close),@volume)");
}

TEST(Basic, NegativeNumberTest)
{
  TestExecutorAdapter tree(5);
  // 测试负数常量
  std::string expression = "@open  -10.5";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "subtract(@open,10.5)");
}

TEST(Basic, NegationOperatorTest)
{
  TestExecutorAdapter tree(5);
  // 测试求负操作
  std::string expression = "-(@open + @close)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "minus(add(@open,@close))");
}

TEST(Basic, ComplexExpressionTest)
{
  TestExecutorAdapter tree(5);
  // 复杂表达式组合
  std::string expression =
      "(relu(@open) + 2) * (-ts_mean(@close,3) / (@volume - 5))";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "multiply(add(relu(@open),2),divide(minus(ts_"
            "mean(@close,3)),subtract(@volume,5)))");
}

TEST(Basic, MultipleOperatorsTest)
{
  TestExecutorAdapter tree(5);
  // 连续多个相同优先级操作符
  std::string expression = "@open + @close - @volume + @high";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "add(subtract(add(@open,@close),@volume),@high)");
}

TEST(Basic, InvalidExpressionTest)
{
  TestExecutorAdapter tree(5);
  // 测试语法错误的表达式
  std::string expression = "relu(@open) +";

  EXPECT_THROW(
      {
        try {
          BuildTree(tree, expression);
        }
        catch (const std::exception &e) {
          EXPECT_TRUE(std::string(e.what()).find("expression parse error") !=
                      std::string::npos);
          throw;
        }
      },
      std::exception);
}

TEST(Basic, MismatchedParenthesesTest)
{
  TestExecutorAdapter tree(5);
  // 测试不匹配的括号
  std::string expression = "(relu(@open) + @close";

  EXPECT_THROW(
      {
        try {
          BuildTree(tree, expression);
        }
        catch (const std::exception &e) {
          EXPECT_TRUE(std::string(e.what()).find("expression parse error") !=
                      std::string::npos);
          throw;
        }
      },
      std::exception);
}

TEST(Basic, FunctionCallInInfixTest)
{
  TestExecutorAdapter tree(5);
  // 函数调用内部使用中缀表达式
  std::string expression = "ts_mean(@open + @close, 3)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "ts_mean(add(@open,@close),3)");
}

TEST(Basic, NestedFunctionCallTest)
{
  TestExecutorAdapter tree(5);
  // 嵌套函数调用与中缀表达式混合
  std::string expression = "ts_mean(ts_std(@open, 5) * 2, 3)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "ts_mean(multiply(ts_std(@open,5),2),3)");
}

TEST(Basic, OperatorAssociativityTest)
{
  TestExecutorAdapter tree(5);
  // 测试运算符的左结合性
  std::string expression = "@open + @close + @volume";

  BuildTree(tree, expression);
  // 检查结果是否符合预期的左结合
  std::string result = tree.ToString();
  ASSERT_EQ(result, "add(add(@open,@close),@volume)");
}

TEST(Basic, ComplexArithmeticTest)
{
  TestExecutorAdapter tree(5);
  // 复杂算术表达式
  std::string expression = "@open * @close / (@high - @low) + 5 * (-@volume)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "add(divide(multiply(@open,@close),subtract(@high,"
            "@low)),multiply(5,minus(@volume)))");
}

// 测试深层嵌套的括号和运算符组合
TEST(Basic, DeepNestedExpressionsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression =
      "((((@open + @close) * @volume) - 10) / (@high + (@low * 2)))";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "divide(subtract(multiply(add(@open,@close),@"
            "volume),10),add(@high,multiply(@low,2)))");
}

// 测试连续多层函数嵌套
TEST(Basic, MultiLayerFunctionNestingTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "ts_mean(ts_std(ts_delay(abs(@close), 2), 5), 3)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "ts_mean(ts_std(ts_delay(abs(@close),2),5),3)");
}

// 测试组合多种操作符的复杂表达式
TEST(Basic, ComplexOperatorCombinationsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression =
      "@open * (-(@close - @volume)) + ts_mean(@high / "
      "@low, 5) * (-2.5) / (@volume + 0.01)";

  BuildTree(tree, expression);
  ASSERT_EQ(
      tree.ToString(),
      "add(multiply(@open,minus(subtract(@close,@volume))),divide(multiply(ts_"
      "mean(divide(@high,@low),5),-2.5),add(@volume,0.01)))");
}

// 测试函数调用中使用复杂表达式作为多个参数
TEST(Basic, ComplexFunctionArgumentsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression =
      "ts_corr((@open + @close) / 2, @volume * @high / @low, 10)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "ts_corr(divide(add(@open,@close),2),divide("
            "multiply(@volume,@high),@low),10)");
}

// 测试连续的一元操作符
TEST(Basic, ConsecutiveUnaryOperatorsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "-(-(-@open))";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "minus(minus(minus(@open)))");
}

// 测试多个一元操作符与其他运算符的组合
TEST(Basic, MixedUnaryBinaryOperatorsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "(-@open) * (-@close) + (-(@volume / @high))";

  BuildTree(tree, expression);
  ASSERT_EQ(
      tree.ToString(),
      "add(multiply(minus(@open),minus(@close)),minus(divide(@volume,@high)))");
}

// 测试各种数字格式
TEST(Basic, VariousNumberFormatsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "@open * 0.001 + @close / 1000 - @volume * (-0.5)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "subtract(add(multiply(@open,0.001),divide(@"
            "close,1000)),multiply(@volume,-0.5))");
}

// 测试超长复杂表达式
TEST(Basic, ExtremelyComplexExpressionTest)
{
  TestExecutorAdapter tree(5);
  std::string expression =
      "(ts_mean(@open, 5) + ts_std(@close, 10)) * (ts_delay(@high, 2) - "
      "ts_delay(@low, 3)) / "
      "(ts_sum(@volume, 20) * 0.01 + 1) - (-ts_corr(@open, @close, 30)) * 2";

  BuildTree(tree, expression);
  ASSERT_EQ(
      tree.ToString(),
      "subtract(divide(multiply(add(ts_mean(@open,5),ts_std(@close,10)),"
      "subtract(ts_delay(@high,2),ts_delay(@low,3))),add(multiply(ts_sum(@"
      "volume,20),0.01),1)),multiply(minus(ts_corr(@open,@close,30)),2))");
}

// 测试中缀表达式内的函数参数省略逗号的处理
TEST(Basic, FunctionArgumentSeparationTest)
{
  TestExecutorAdapter tree(5);
  // 故意在函数参数之间省略逗号，应该抛出异常
  std::string expression = "ts_mean(@open @close, 3)";

  EXPECT_THROW({ BuildTree(tree, expression); }, std::exception);
}

// 测试中缀表达式中的运算符优先级和结合性
TEST(Basic, OperatorPrecedenceAndAssociativityTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "@open + @close * @volume / @high - @low * 2";

  BuildTree(tree, expression);
  // 期望： (@open + ((@close * @volume) / @high)) - (@low * #2)
  ASSERT_EQ(tree.ToString(),
            "subtract(add(@open,divide(multiply(@close,@"
            "volume),@high)),multiply(@low,2))");
}

// 测试极端嵌套多重括号
TEST(Basic, ExtremeBracketNestingTest)
{
  TestExecutorAdapter tree(5);
  std::string expression = "(((((@open + @close)))))";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(), "add(@open,@close)");
}

// 测试算术表达式内的边界情况
TEST(Basic, ArithmeticEdgeCasesTest)
{
  TestExecutorAdapter tree(5);
  // 测试多个运算符之间没有空格的情况
  std::string expression = "@open+@close*@volume/@high-@low*2";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "subtract(add(@open,divide(multiply(@close,@"
            "volume),@high)),multiply(@low,2))");
}

// 测试解析带有多个参数的复杂函数调用
TEST(Basic, ComplexFunctionWithMultipleArgsTest)
{
  TestExecutorAdapter tree(5);
  std::string expression =
      "ts_corr(@open + @close, @high - @low, 10) * ts_mean(@volume / 100, 20)";

  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "multiply(ts_corr(add(@open,@close),subtract(@high,@low),10),ts_"
            "mean(divide(@volume,100),20))");
}

// 辅助函数：比较两个向量是否包含相同的元素（不考虑顺序）
bool CompareVectors(const std::vector<std::string> &v1,
                    const std::vector<std::string> &v2)
{
  if (v1.size() != v2.size()) return false;

  std::vector<std::string> sorted1 = v1;
  std::vector<std::string> sorted2 = v2;
  std::sort(sorted1.begin(), sorted1.end());
  std::sort(sorted2.begin(), sorted2.end());

  return std::equal(sorted1.begin(), sorted1.end(), sorted2.begin());
}

// 测试简单表达式中的单个输入
TEST(Basic, SingleInput)
{
  std::string expression = "@close";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  ASSERT_EQ(input_names.size(), 1);
  EXPECT_EQ(input_names[0], "close");
}

// 测试带算子的单输入表达式
TEST(Basic, SingleInputWithOperator)
{
  std::string expression = "relu(@open)";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  ASSERT_EQ(input_names.size(), 1);
  EXPECT_EQ(input_names[0], "open");
}

// 测试有多个不同输入的表达式
TEST(Basic, MultipleInputs)
{
  std::string expression = "add(@open, @close)";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"open", "close"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
}

// 测试带有重复输入的表达式
TEST(Basic, DuplicateInputs)
{
  std::string expression = "add(@close, multiply(@close, 2))";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  // 应该只返回唯一的输入名称
  ASSERT_EQ(input_names.size(), 1);
  EXPECT_EQ(input_names[0], "close");
}

// 测试复杂数学表达式
TEST(Basic, ComplexMathExpression)
{
  std::string expression = "@open + @close * @volume / (@high - @low)";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"open", "close", "volume", "high",
                                       "low"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
}

// 测试非常复杂的表达式
TEST(Basic, VeryComplexExpression)
{
  std::string expression =
      "(ts_mean(@open, 5) + ts_std(@close, 10)) * "
      "(ts_delay(@high, 2) - ts_delay(@low, 3)) / "
      "(ts_sum(@volume, 20) * 0.01 + ts_corr(@vwap, @turnover, 15))";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"open",   "close", "high",    "low",
                                       "volume", "vwap",  "turnover"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
}

// 测试无输入的表达式
TEST(Basic, NoInputs)
{
  std::string expression = "100";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  EXPECT_TRUE(input_names.empty());
}

// 测试括号和运算符优先级
TEST(Basic, BracketsAndPrecedence)
{
  std::string expression = "((@open + @close) * (@high - @low)) / 2";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"open", "close", "high", "low"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
}

// 测试一元操作符
TEST(Basic, UnaryOperators)
{
  std::string expression = "-(@open) + abs(@close)";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"open", "close"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
}

TEST(Basic, UnaryOperatorsWithFunction)
{
  std::string expression =
      "ts_zscore(divide(ts_rs(ts_ret(@close,30),89),add("
      "ts_wave(@close,89),0.001)),10000)";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"close"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
  std::cout << factor_compute::TestExecutorAdapter::ParseExpression(expression)
                   .normalized_expression
            << std::endl;
  TestExecutorAdapter tree(5);
  BuildTree(tree, expression);
  std::cout << tree.ToString() << std::endl;
}

// 测试 > 和 < 在同一表达式中混用的错误检查
TEST(Basic, ComparisonMixError)
{
  TestExecutorAdapter tree(5);

  // 测试在同一表达式中混用 > 和 < - 应该抛出错误
  std::string expression1 = "@close > @open < @volume";
  EXPECT_THROW({ BuildTree(tree, expression1); }, std::runtime_error);

  // 测试在同一表达式中混用 < 和 > - 应该抛出错误
  std::string expression2 = "@close < @open > @volume";
  EXPECT_THROW({ BuildTree(tree, expression2); }, std::runtime_error);
}

// 测试比较运算符与算术运算符混用（应该是允许的）
TEST(Basic, ComparisonArithmeticMixAllowed)
{
  TestExecutorAdapter tree(5);

  // 测试 > 与 + 混用 - 应该是允许的
  std::string expression1 = "@close > @open + @volume";
  BuildTree(tree, expression1);
  ASSERT_EQ(tree.ToString(), "greater(@close,add(@open,@volume))");

  // 测试 < 与 * 混用 - 应该是允许的
  std::string expression2 = "@close < @open * @volume";
  BuildTree(tree, expression2);
  ASSERT_EQ(tree.ToString(), "less(@close,multiply(@open,@volume))");

  // 测试 + 与 > 混用 - 应该是允许的
  std::string expression3 = "@close + @open > @volume";
  BuildTree(tree, expression3);
  ASSERT_EQ(tree.ToString(), "greater(add(@close,@open),@volume)");

  // 测试复杂的算术与比较混用
  std::string expression4 = "@close * 2 + @open > @volume / 3";
  BuildTree(tree, expression4);
  ASSERT_EQ(tree.ToString(),
            "greater(add(multiply(@close,2),@open),divide(@volume,3))");
}

// 测试在函数参数中使用比较运算符
TEST(Basic, ComparisonInFunctionArguments)
{
  TestExecutorAdapter tree(5);

  // 在函数的不同参数中使用比较运算符是允许的
  std::string expression =
      "if(@close > @open, @volume, if(@high < @low, 1, 0))";
  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "if(greater(@close,@open),@volume,if(less(@high,@low),1,0))");
}

// 测试 CTA 因子表达式（修正版）
TEST(Basic, CTAFactorExpressionCorrected)
{
  TestExecutorAdapter tree(5);

  // CTA 因子：使用比较运算符结合算术运算符
  std::string expression =
      "if(@close > ts_max(@close, 20) * 1.02, if(@volume > ts_mean(@volume, "
      "20), 1, 0), if(@close < ts_min(@close, 20) * 0.98, if(@volume > "
      "ts_mean(@volume, 20), -1, 0), 0))";

  BuildTree(tree, expression);
  ASSERT_EQ(
      tree.ToString(),
      "if(greater(@close,multiply(ts_max(@close,20),1.02)),if(greater(@volume,"
      "ts_mean(@volume,20)),1,0),if(less(@close,multiply(ts_min(@close,20),0."
      "98)),if(greater(@volume,ts_mean(@volume,20)),-1,0),0))");
}

// 测试算术运算符的正确组合（不涉及比较运算符）
TEST(Basic, ArithmeticOnlyExpressions)
{
  TestExecutorAdapter tree(5);

  // 纯算术运算符表达式应该正常工作
  std::string expression = "@open + @close * @volume / @high - @low";
  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "subtract(add(@open,divide(multiply(@close,@volume),@high)),@low)");
}

// 测试比较运算符的正确组合（不涉及算术运算符）
TEST(Basic, ComparisonOnlyExpressions)
{
  TestExecutorAdapter tree(5);

  // 只使用比较运算符
  std::string expression1 = "@close > @open";
  BuildTree(tree, expression1);
  ASSERT_EQ(tree.ToString(), "greater(@close,@open)");

  std::string expression2 = "@volume < ts_mean(@volume, 10)";
  BuildTree(tree, expression2);
  ASSERT_EQ(tree.ToString(), "less(@volume,ts_mean(@volume,10))");
}

// 测试使用括号分隔的复杂表达式
TEST(Basic, ComplexExpressionWithProperSeparation)
{
  TestExecutorAdapter tree(5);

  // 使用括号正确分隔不同类型的运算符
  std::string expression =
      "if((@close > @open), (@high + @low), (@volume * 2))";
  BuildTree(tree, expression);
  ASSERT_EQ(tree.ToString(),
            "if(greater(@close,@open),add(@high,@low),multiply(@volume,2))");
}

// 测试输入字段提取（包含混合运算符）
TEST(Basic, InputExtractionWithMixedOperators)
{
  std::string expression =
      "if(@close > @open + @high, @volume * @amount, @low - @vwap)";
  auto input_names = TestExecutorAdapter::ParseExpression(expression).fields;

  std::vector<std::string> expected = {"close",  "open", "high", "volume",
                                       "amount", "low",  "vwap"};
  EXPECT_TRUE(CompareVectors(input_names, expected));
}
