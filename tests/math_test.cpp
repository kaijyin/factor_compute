#include <gtest/gtest.h>
#include <unordered_map>

#include "executor_test_adapter.h"
#include "test_utils.h"

using namespace factor_compute;
size_t nstock = 20;
size_t timestamp = 10000;
size_t num_nan = 1000;

// Test for ReluOp
TEST(Relu, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "relu(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        test_support::maximum(test_support::view(open, i, test_support::all()), 0.0);
    expected = test_support::where(test_support::isnan(test_support::view(open, i, test_support::all())),
                         std::numeric_limits<double>::quiet_NaN(), expected);
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for IfOp
TEST(If, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "if(@open,@close,@volume)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix volume =
      generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto open_row = test_support::view(open, i, test_support::all());
    auto close_row = test_support::view(close, i, test_support::all());
    auto volume_row = test_support::view(volume, i, test_support::all());

    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(open_row[j])) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      } else if (open_row[j] < 0.0) {
        expected[j] = volume_row[j];
      } else {
        expected[j] = close_row[j];
      }
    }

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

TEST(Constant, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "add(@open,-1.5)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::view(open, i, test_support::all()) - 1.5;

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for GreaterOp
TEST(Greater, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "greater(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::greater(
        test_support::view(open, i, test_support::all()), test_support::view(close, i, test_support::all()));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        EXPECT_EQ(output[j], expected[j])
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for LessOp
TEST(Less, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "less(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        test_support::less(test_support::view(open, i, test_support::all()), test_support::view(close, i, test_support::all()));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        EXPECT_EQ(output[j], expected[j])
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for AddOp
TEST(Add, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "add(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        test_support::view(open, i, test_support::all()) + test_support::view(close, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for SubtractOp
TEST(Subtract, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "subtract(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        test_support::view(open, i, test_support::all()) - test_support::view(close, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for MultiplyOp
TEST(Multiply, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "multiply(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        test_support::view(open, i, test_support::all()) * test_support::view(close, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for DivideOp
TEST(Divide, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "divide(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        test_support::view(open, i, test_support::all()) / test_support::view(close, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Divide2Op
TEST(Divide2, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "divide2(@open,@close)";
  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    auto open_row = test_support::view(open, i, test_support::all());
    auto close_row = test_support::view(close, i, test_support::all());

    std::vector<double> expected =
        test_support::full_like(open_row, std::numeric_limits<double>::quiet_NaN());

    for (size_t j = 0; j < nstock; j++) {
      double x = open_row[j];
      double y = close_row[j];

      if (!std::isnan(x) && !std::isnan(y)) {
        // 计算 symlog1p(x) - symlog1p(y)
        double symlog1p_x =
            std::log1p(std::abs(x)) * (x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0));
        double symlog1p_y =
            std::log1p(std::abs(y)) * (y > 0 ? 1.0 : (y < 0 ? -1.0 : 0.0));
        expected[j] = symlog1p_x - symlog1p_y;
      }
    }

    // 验证输出和预期结果
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for AbsOp
TEST(Abs, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "abs(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::abs(test_support::view(open, i, test_support::all()));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Log1pOp
TEST(Log1p, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "log1p(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::log1p(test_support::view(open, i, test_support::all()));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for SqrtOp
TEST(Sqrt, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "sqrt(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::sqrt(test_support::view(open, i, test_support::all()));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Expm1Op
TEST(Expm1, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "expm1(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::expm1(test_support::view(open, i, test_support::all()));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for MinusOp
TEST(Minus, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "minus(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = -test_support::view(open, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Power2Op
TEST(Power2, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "power2(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::pow(test_support::view(open, i, test_support::all()), 2);

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Power3Op
TEST(Power3, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "power3(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::pow(test_support::view(open, i, test_support::all()), 3);

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Power4Op
TEST(Power4, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "power4(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::pow(test_support::view(open, i, test_support::all()), 4);

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for PositiveOp
TEST(Positive, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "positive(@open)";
  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    std::vector<double> expected = test_support::view(open, i, test_support::all());
    for (auto &v : expected) {
      if (v < 0) {
        v = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证输出和预期结果
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for NegativeOp
TEST(Negative, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "negative(@open)";
  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    std::vector<double> expected = test_support::view(open, i, test_support::all());
    for (auto &v : expected) {
      if (v > 0) {
        v = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证输出和预期结果
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}
// Test for NullOp
TEST(Null, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "null(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected = test_support::view(open, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for InverseOp
TEST(Inverse, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "inverse(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    std::vector<double> expected = test_support::view(open, i, test_support::all());
    for (auto &v : expected) {
      if (v == 0 || std::isnan(v)) {
        v = std::numeric_limits<double>::quiet_NaN();
      } else {
        v = 1.0 / v;
      }
    }

    // 验证输出和预期结果
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsZscoreOp
TEST(CsZscore, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_zscore(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate mean and standard deviation
    auto row = test_support::view(open, i, test_support::all());
    double mean = test_support::nanmean(row)();
    double stddev = test_support::nanstd(row)();

    std::vector<double> expected = (row - mean) / stddev;

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsDemeanOp
TEST(CsDemean, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_demean(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the mean
    auto row = test_support::view(open, i, test_support::all());
    double mean = test_support::nanmean(row)();

    auto expected = row - mean;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsMeanOp
TEST(CsMean, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_mean(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the mean
    auto row = test_support::view(open, i, test_support::all());
    double mean = test_support::nanmean(row)();

    // Create expected result - all non-NaN values are replaced with the mean
    std::vector<double> expected = row;
    auto not_nan_mask = !test_support::isnan(row);
    expected = test_support::where(not_nan_mask, mean, expected);

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsStdOp
TEST(CsStd, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_std(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the standard deviation
    auto row = test_support::view(open, i, test_support::all());
    double stddev = test_support::nanstd(row)();

    // Create expected result - all non-NaN values are replaced with the std
    std::vector<double> expected = row;
    auto not_nan_mask = !test_support::isnan(row);
    expected = test_support::where(not_nan_mask, stddev, expected);

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsSumOp
TEST(CsSum, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_sum(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate sum manually
    auto row = test_support::view(open, i, test_support::all());
    double sum = 0.0;

    // Compute sum of non-NaN values
    for (auto val : row) {
      if (!std::isnan(val)) {
        sum += val;
      }
    }

    // Create expected result - all non-NaN values are replaced with the sum
    std::vector<double> expected = row;
    auto not_nan_mask = !test_support::isnan(row);
    expected = test_support::where(not_nan_mask, sum, expected);

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsMinMaxOp
TEST(CsMinMax, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_minmax(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the position values manually
    auto row = test_support::view(open, i, test_support::all());
    auto not_nan_mask = !test_support::isnan(row);

    // Create expected result
    std::vector<double> expected = row;

    // Calculate min-max only if we have valid data
    if (test_support::any(not_nan_mask)) {
      // Create vector of valid values
      std::vector<double> valid_values;
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(row[j])) {
          valid_values.push_back(row[j]);
        }
      }

      // Find min and max values
      double min_val =
          *std::min_element(valid_values.begin(), valid_values.end());
      double max_val =
          *std::max_element(valid_values.begin(), valid_values.end());

      // Apply min-max scaling
      if (min_val != max_val) {
        for (size_t j = 0; j < nstock; j++) {
          if (!std::isnan(row[j])) {
            expected[j] = (row[j] - min_val) / (max_val - min_val);
          }
        }
      } else {
        // If all values are the same, set to 0.5
        for (size_t j = 0; j < nstock; j++) {
          if (!std::isnan(row[j])) {
            expected[j] = 0.5;
          }
        }
      }
    }

    // Verify results
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsWinsorizeOp
TEST(CsWinsorize, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_winsorize(@open,2.0)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate winsorized values manually
    auto row = test_support::view(open, i, test_support::all());
    auto not_nan_mask = !test_support::isnan(row);

    // Create expected result
    std::vector<double> expected = row;

    // Calculate bounds only if we have valid data
    if (test_support::any(not_nan_mask)) {
      // Calculate mean and standard deviation
      double mean = test_support::nanmean(row)();
      double stddev = test_support::nanstd(row)();

      // Calculate upper and lower bounds (2.0 standard deviations)
      double upper_bound = mean + 2.0 * stddev;
      double lower_bound = mean - 2.0 * stddev;

      // Apply winsorizing
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(row[j])) {
          if (row[j] > upper_bound) {
            expected[j] = upper_bound;
          } else if (row[j] < lower_bound) {
            expected[j] = lower_bound;
          }
          // If within bounds, keep original value
        }
      }
    }

    // Verify results
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsRankOp
TEST(CsRank, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_rank(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto row = test_support::view(open, i, test_support::all());

    // Verify basic properties of the rank transformation
    bool has_valid_data = false;
    double min_rank = 1.0;
    double max_rank = -1.0;

    for (size_t j = 0; j < nstock; j++) {
      // Check that NaN inputs result in NaN outputs
      if (std::isnan(row[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "NaN inputs should result in NaN outputs at row " << i
            << ", column " << j;
      } else {
        has_valid_data = true;
        // Track min and max rank values
        if (!std::isnan(output[j])) {
          min_rank = std::min(min_rank, output[j]);
          max_rank = std::max(max_rank, output[j]);
        }
      }
    }

    // Only check range if we have valid data
    if (has_valid_data) {
      // Check that ranks are within the [-0.5, 0.5] range
      EXPECT_NEAR(min_rank, -0.5, 1e-10)
          << "Minimum rank should be close to -0.5 at row " << i;
      EXPECT_NEAR(max_rank, 0.5, 1e-10)
          << "Maximum rank should be close to 0.5 at row " << i;

      // Check that relative ordering is preserved
      for (size_t j = 0; j < nstock; j++) {
        for (size_t k = j + 1; k < nstock; k++) {
          if (!std::isnan(row[j]) && !std::isnan(row[k])) {
            if (row[j] < row[k]) {
              EXPECT_LT(output[j], output[k])
                  << "Rank ordering not preserved at row " << i
                  << " for columns " << j << " and " << k;
            } else if (row[j] > row[k]) {
              EXPECT_GT(output[j], output[k])
                  << "Rank ordering not preserved at row " << i
                  << " for columns " << j << " and " << k;
            } else {  // Equal values
              EXPECT_NEAR(output[j], output[k], 1e-10)
                  << "Equal values should have equal ranks at row " << i
                  << " for columns " << j << " and " << k;
            }
          }
        }
      }
    }
  }
}

// Test for Imbalance
TEST(Imbalance, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "imbalance(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    std::vector<double> expected =
        (test_support::view(open, i, test_support::all()) - test_support::view(close, i, test_support::all())) /
        (test_support::abs(test_support::view(open, i, test_support::all())) +
         test_support::abs(test_support::view(close, i, test_support::all())));

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsOLSRes
TEST(CsOLSRes, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_ols_res(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Get the row data for this iteration
    auto x_row = test_support::view(open, i, test_support::all());
    auto y_row = test_support::view(close, i, test_support::all());

    // For manual verification, calculate expected OLS residuals
    double x_sum = 0.0, y_sum = 0.0, xy_sum = 0.0, x_sq_sum = 0.0;
    int valid_count = 0;

    // First pass: count valid entries and calculate sums
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(x_row[j]) && !std::isnan(y_row[j])) {
        x_sum += x_row[j];
        y_sum += y_row[j];
        xy_sum += x_row[j] * y_row[j];
        x_sq_sum += x_row[j] * x_row[j];
        valid_count++;
      }
    }

    // If there are valid entries, verify OLS residuals
    if (valid_count > 1) {
      // Calculate OLS parameters
      double x_mean = x_sum / valid_count;
      double y_mean = y_sum / valid_count;
      double numerator = xy_sum - valid_count * x_mean * y_mean;
      double denominator = x_sq_sum - valid_count * x_mean * x_mean;

      // Avoid division by zero
      double beta =
          (std::abs(denominator) > 1e-10) ? numerator / denominator : 0.0;
      double alpha = y_mean - beta * x_mean;

      // Check residuals for valid entries
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(x_row[j]) && !std::isnan(y_row[j])) {
          double expected = y_row[j] - alpha - beta * x_row[j];
          EXPECT_NEAR(output[j], expected, 1e-10)
              << "Residual mismatch at row " << i << ", column " << j;
        } else {
          // If either input is NaN, the output should be NaN
          EXPECT_TRUE(std::isnan(output[j]))
              << "NaN inputs should result in NaN output at row " << i
              << ",column " << j;
        }
      }
    }
  }
}

// Test for CsGroupDemean
TEST(CsGroupDemean, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_demean(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Find unique valid groups using hash set for O(n) complexity
    std::unordered_set<double> valid_groups;
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        valid_groups.insert(group);
      }
    }

    // Process each group
    for (double group : valid_groups) {
      // Calculate mean for current group
      double sum = 0.0;
      size_t count = 0;
      for (size_t j = 0; j < group_data.size(); ++j) {
        if (group_data[j] == group && !std::isnan(x_data[j])) {
          sum += x_data[j];
          count++;
        }
      }

      if (count > 0) {
        double mean = sum / count;
        // Demean values in current group
        for (size_t j = 0; j < group_data.size(); ++j) {
          if (group_data[j] == group && !std::isnan(x_data[j])) {
            expected[j] = x_data[j] - mean;
          }
        }
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsGroupRankOp
TEST(CsGroupRank, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_rank(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Collect valid values and organize by group
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        if (!std::isnan(x_data[j])) {
          group_values[group].emplace_back(x_data[j], j);
        }
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (!values.empty()) {
        // Sort values
        std::sort(values.begin(), values.end());

        // Calculate ranks
        size_t current_rank = 0;
        double prev_value = values[0].first;

        for (size_t j = 0; j < values.size(); ++j) {
          if (values[j].first != prev_value) {
            current_rank = j;
            prev_value = values[j].first;
          }

          // Calculate normalized rank [-0.5, 0.5]
          double normalized_rank =
              (static_cast<double>(current_rank) / (values.size() - 1)) - 0.5;
          expected[values[j].second] = normalized_rank;
        }
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsGroupMinMaxOp
TEST(CsGroupMinMax, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_minmax(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Collect valid values and organize by group
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        if (!std::isnan(x_data[j])) {
          group_values[group].emplace_back(x_data[j], j);
        }
      }
    }

    // Process each group's values for min-max scaling
    for (auto &[group, values] : group_values) {
      if (values.size() <= 1) {
        // Handle single value case
        for (const auto &[_, index] : values) {
          expected[index] = 0.0;
        }
        continue;
      }

      // Find min and max for the current group
      double min_val = std::numeric_limits<double>::max();
      double max_val = std::numeric_limits<double>::lowest();

      for (const auto &[value, _] : values) {
        min_val = std::min(min_val, value);
        max_val = std::max(max_val, value);
      }

      // Apply min-max scaling to [0, 1]
      double range = max_val - min_val;
      if (range > 0) {
        for (const auto &[value, index] : values) {
          expected[index] = (value - min_val) / range;
        }
      } else {
        // All values are the same
        double position = 0.5;  // Middle position
        for (const auto &[_, index] : values) {
          expected[index] = position;
        }
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsGroupZscoreOp
TEST(CsGroupZscore, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_zscore(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Collect valid values and organize by group
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        if (!std::isnan(x_data[j])) {
          group_values[group].emplace_back(x_data[j], j);
        }
      }
    }

    // Process each group's values for z-score normalization
    for (auto &[group, values] : group_values) {
      if (values.size() <= 1) {
        // Handle single value case
        for (const auto &[_, index] : values) {
          expected[index] = 0.0;
        }
        continue;
      }

      // Calculate mean for the group
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }
      double mean = sum / values.size();

      // Calculate standard deviation
      double sum_sq_diff = 0.0;
      for (const auto &[value, _] : values) {
        double diff = value - mean;
        sum_sq_diff += diff * diff;
      }
      double stddev = std::sqrt(sum_sq_diff / values.size());

      // Apply z-score normalization
      if (stddev > 0) {
        for (const auto &[value, index] : values) {
          expected[index] = (value - mean) / stddev;
        }
      } else {
        // All values are the same, stddev is 0
        for (const auto &[_, index] : values) {
          expected[index] = 0.0;
        }
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsGroupMeanOp
TEST(CsGroupMean, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_mean(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Collect valid values and organize by group
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        if (!std::isnan(x_data[j])) {
          group_values[group].emplace_back(x_data[j], j);
        }
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.empty()) {
        continue;
      }

      // Calculate mean for the group
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }
      double mean = sum / values.size();

      // Fill all elements in this group with the mean value
      for (const auto &[_, index] : values) {
        expected[index] = mean;
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsGroupSumOp
TEST(CsGroupSum, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_sum(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Collect valid values and organize by group
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        if (!std::isnan(x_data[j])) {
          group_values[group].emplace_back(x_data[j], j);
        }
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.empty()) {
        continue;
      }

      // Calculate sum for the group
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }

      // Fill all elements in this group with the sum value
      for (const auto &[_, index] : values) {
        expected[index] = sum;
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsGroupStdOp
TEST(CsGroupStd, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_group_std(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto group_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(),
              std::numeric_limits<double>::quiet_NaN());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Collect valid values and organize by group
    for (size_t j = 0; j < group_data.size(); ++j) {
      double group = group_data[j];
      if (group >= 0 && !std::isnan(group)) {
        if (!std::isnan(x_data[j])) {
          group_values[group].emplace_back(x_data[j], j);
        }
      }
    }

    // Process each group's values for standard deviation calculation
    for (auto &[group, values] : group_values) {
      if (values.size() <= 1) {
        // Handle single value case
        for (const auto &[_, index] : values) {
          expected[index] = 0.0;
        }
        continue;
      }

      // Calculate mean for the group first
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }
      double mean = sum / values.size();

      // Calculate standard deviation
      double sum_sq_diff = 0.0;
      for (const auto &[value, _] : values) {
        double diff = value - mean;
        sum_sq_diff += diff * diff;
      }
      double stddev = std::sqrt(sum_sq_diff / values.size());

      // Fill all elements in this group with the stddev value
      for (const auto &[_, index] : values) {
        expected[index] = stddev;
      }
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsMaskOp
TEST(CsMask, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "mask(@open,@close)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto x_data = test_support::view(open, i, test_support::all());
    auto mask_data = test_support::view(close, i, test_support::all());

    // Calculate expected result
    std::vector<double> expected = x_data;

    // Apply mask condition: if mask_value <= 0 or is NaN, set result to NaN
    for (size_t j = 0; j < mask_data.size(); ++j) {
      double mask_value = mask_data[j];
      if (mask_value <= 0.0 || std::isnan(mask_value)) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
      // Otherwise, keep the original x_data value
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for Symlog1pOp
TEST(Symlog1p, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "symlog1p(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto input_data_row = test_support::view(open, i, test_support::all());

    // Calculate expected result: log1p(abs(x))*sign(x)
    // Initialize with NaN values to ensure proper NaN handling
    std::vector<double> expected =
        test_support::full_like(input_data_row, std::numeric_limits<double>::quiet_NaN());

    for (size_t j = 0; j < input_data_row.size(); ++j) {
      double x = input_data_row[j];
      if (!std::isnan(x)) {
        // Compute sign of the input
        double sign_x = (x > 0) ? 1.0 : ((x < 0) ? -1.0 : 0.0);

        // Compute log1p(abs(x))*sign(x)
        expected[j] = std::log1p(std::abs(x)) * sign_x;
      }
      // Otherwise keep as NaN
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for SignOp
TEST(Sign, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "sign(@open)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto input_data_row = test_support::view(open, i, test_support::all());

    // Calculate expected result: sign(x)
    // Initialize with NaN values to ensure proper NaN handling
    std::vector<double> expected =
        test_support::full_like(input_data_row, std::numeric_limits<double>::quiet_NaN());

    for (size_t j = 0; j < input_data_row.size(); ++j) {
      double x = input_data_row[j];
      if (!std::isnan(x)) {
        // Compute sign of the input
        expected[j] = (x > 0) ? 1.0 : ((x < 0) ? -1.0 : 0.0);
      }
      // Otherwise keep as NaN
    }

    // Verify output matches expected result
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double tolerance = 1e-10;
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}

// Test for CsQuantilizeOp
TEST(CsQuantilize, MathTest)
{
  // Test with default 10 bins
  {
    TestExecutorAdapter tree(nstock);
    std::string expression = "cs_quantilize(@open,10)";
    BuildTree(tree, expression);

    TestMatrix open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto input_data_row = test_support::view(open, i, test_support::all());

      // Calculate expected result for quantilization with 10 bins
      std::vector<double> expected = test_support::full_like(
          input_data_row, std::numeric_limits<double>::quiet_NaN());

      // Collect non-NaN values and their indices
      std::vector<std::pair<double, size_t>> values_with_indices;
      for (size_t j = 0; j < input_data_row.size(); ++j) {
        if (!std::isnan(input_data_row[j])) {
          values_with_indices.emplace_back(input_data_row[j], j);
        }
      }

      if (!values_with_indices.empty()) {
        // Sort values for quantile calculation
        std::sort(values_with_indices.begin(), values_with_indices.end(),
                  [](const auto &a, const auto &b)
                  { return a.first < b.first; });

        // Calculate bin size for 10 bins
        size_t total_values = values_with_indices.size();
        double bin_size = static_cast<double>(total_values) / 10;

        // Assign bin values (0 to 9)
        for (size_t j = 0; j < total_values; ++j) {
          int bin = static_cast<int>(j / bin_size);
          if (bin >= 10) bin = 9;  // Ensure bin is within range
          expected[values_with_indices[j].second] = static_cast<double>(bin);
        }
      }

      // Verify output matches expected result
      for (size_t j = 0; j < nstock; j++) {
        if (std::isnan(expected[j])) {
          EXPECT_TRUE(std::isnan(output[j]))
              << "Failed at row " << i << ", column " << j;
        } else {
          double tolerance = 1e-10;
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Failed at row " << i << ", column " << j
              << ", input=" << input_data_row[j];
        }
      }
    }
  }
}

// Test for purely constant values
TEST(ConstantOnly, MathTest)
{
  TestExecutorAdapter tree(nstock);
  double constant_value = 3.14;
  std::string expression = std::to_string(constant_value);
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 验证所有输出都是常量值
    for (size_t j = 0; j < nstock; j++) {
      EXPECT_DOUBLE_EQ(output[j], constant_value)
          << "Failed at row " << i << ", column " << j;
    }
  }
}

// Test for constant with different arithmetic operations
TEST(ConstantArithmetic, MathTest)
{
  // 测试各种算术操作与常量的组合
  struct TestCase {
    std::string op;
    double constant;
    std::function<double(double, double)> expected_fn;
  };

  std::vector<TestCase> test_cases = {
      {"add", 2.5, [](double x, double c) { return x + c; }},
      {"subtract", 1.5, [](double x, double c) { return x - c; }},
      {"multiply", 3.0, [](double x, double c) { return x * c; }},
      {"divide", 2.0, [](double x, double c) { return x / c; }},
  };

  for (const auto &test_case : test_cases) {
    TestExecutorAdapter tree(nstock);
    std::string expression =
        test_case.op + "(@open," + std::to_string(test_case.constant) + ")";
    BuildTree(tree, expression);

    TestMatrix open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto row = test_support::view(open, i, test_support::all());

      for (size_t j = 0; j < nstock; j++) {
        if (std::isnan(row[j])) {
          EXPECT_TRUE(std::isnan(output[j]))
              << "Failed for op " << test_case.op << " at row " << i
              << ", column " << j;
        } else {
          double expected = test_case.expected_fn(row[j], test_case.constant);
          EXPECT_NEAR(output[j], expected, 1e-10)
              << "Failed for op " << test_case.op << " at row " << i
              << ", column " << j;
        }
      }
    }
  }
}

// Test for special constant values
TEST(SpecialConstants, MathTest)
{
  // 测试各种特殊常量值
  std::vector<double> special_constants = {
      0.0,  // 零
      1.0,  // 单位值
      -1.0,  // 负单位值
      1e6,  // 大正数
      -1e6,  // 大负数
      1e-6,  // 接近零的正数
      -1e-6  // 接近零的负数
  };

  for (double constant : special_constants) {
    TestExecutorAdapter tree(nstock);
    std::string expression = "multiply(@open," + std::to_string(constant) + ")";
    BuildTree(tree, expression);

    TestMatrix open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto row = test_support::view(open, i, test_support::all());

      for (size_t j = 0; j < nstock; j++) {
        if (std::isnan(row[j])) {
          EXPECT_TRUE(std::isnan(output[j]))
              << "Failed for constant " << constant << " at row " << i
              << ", column " << j;
        } else {
          double expected = row[j] * constant;
          EXPECT_NEAR(output[j], expected, 1e-10)
              << "Failed for constant " << constant << " at row " << i
              << ", column " << j;
        }
      }
    }
  }
}

// Test for constant in complex expressions
TEST(ComplexConstantExpressions, MathTest)
{
  std::vector<std::pair<std::string, std::function<double(double)>>>
      test_expressions = {{"add(multiply(@open,2.0),5.0)",
                           [](double x) { return x * 2.0 + 5.0; }},
                          {"subtract(3.0,divide(@open,2.0))",
                           [](double x) { return 3.0 - (x / 2.0); }},
                          {"relu(subtract(@open,1.5))",
                           [](double x) { return std::max(0.0, x - 1.5); }},
                          {"multiply(add(@open,1.0),subtract(3.0,@open))",
                           [](double x) { return (x + 1.0) * (3.0 - x); }}};

  for (const auto &test_case : test_expressions) {
    TestExecutorAdapter tree(nstock);
    BuildTree(tree, test_case.first);

    TestMatrix open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto row = test_support::view(open, i, test_support::all());

      for (size_t j = 0; j < nstock; j++) {
        if (std::isnan(row[j])) {
          EXPECT_TRUE(std::isnan(output[j]))
              << "Failed for expression " << test_case.first << " at row " << i
              << ", column " << j;
        } else {
          double expected = test_case.second(row[j]);
          EXPECT_NEAR(output[j], expected, 1e-10)
              << "Failed for expression " << test_case.first << " at row " << i
              << ", column " << j;
        }
      }
    }
  }
}

// Test for multiple constants in same expression
TEST(MultipleConstants, MathTest)
{
  TestExecutorAdapter tree(nstock);
  // 表达式: 2.5 * @open + 3.7
  std::string expression = "add(multiply(@open,2.5),3.7)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto row = test_support::view(open, i, test_support::all());

    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(row[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Failed at row " << i << ", column " << j;
      } else {
        double expected = row[j] * 2.5 + 3.7;
        EXPECT_NEAR(output[j], expected, 1e-10)
            << "Failed at row " << i << ", column " << j;
      }
    }
  }
}
