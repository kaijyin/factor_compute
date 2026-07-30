#include <gtest/gtest.h>
#include <unordered_map>
#include <xtensor/xmath.hpp>
#include <xtensor/xtensor.hpp>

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        xt::maximum(xt::view(open, i, xt::all()), 0.0);
    expected = xt::where(xt::isnan(xt::view(open, i, xt::all())),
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> volume =
      generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())},
        {"volume", xt::view(volume, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto open_row = xt::view(open, i, xt::all());
    auto close_row = xt::view(close, i, xt::all());
    auto volume_row = xt::view(volume, i, xt::all());

    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::view(open, i, xt::all()) - 1.5;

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::greater(
        xt::view(open, i, xt::all()), xt::view(close, i, xt::all()));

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        xt::less(xt::view(open, i, xt::all()), xt::view(close, i, xt::all()));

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        xt::view(open, i, xt::all()) + xt::view(close, i, xt::all());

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        xt::view(open, i, xt::all()) - xt::view(close, i, xt::all());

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        xt::view(open, i, xt::all()) * xt::view(close, i, xt::all());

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        xt::view(open, i, xt::all()) / xt::view(close, i, xt::all());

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
TEST(Abs, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "abs(@open)";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::abs(xt::view(open, i, xt::all()));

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::log1p(xt::view(open, i, xt::all()));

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::sqrt(xt::view(open, i, xt::all()));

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
TEST(Power2, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "power2(@open)";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::pow(xt::view(open, i, xt::all()), 2);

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
TEST(Positive, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "positive(@open)";
  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    xt::xtensor<double, 1> expected = xt::view(open, i, xt::all());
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
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    xt::xtensor<double, 1> expected = xt::view(open, i, xt::all());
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected = xt::view(open, i, xt::all());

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // 计算预期结果
    xt::xtensor<double, 1> expected = xt::view(open, i, xt::all());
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate mean and standard deviation
    auto row = xt::view(open, i, xt::all());
    double mean = xt::nanmean(row)();
    double stddev = xt::nanstd(row)();

    xt::xtensor<double, 1> expected = (row - mean) / stddev;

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the mean
    auto row = xt::view(open, i, xt::all());
    double mean = xt::nanmean(row)();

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the mean
    auto row = xt::view(open, i, xt::all());
    double mean = xt::nanmean(row)();

    // Create expected result - all non-NaN values are replaced with the mean
    xt::xtensor<double, 1> expected = row;
    auto not_nan_mask = !xt::isnan(row);
    expected = xt::where(not_nan_mask, mean, expected);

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate the standard deviation
    auto row = xt::view(open, i, xt::all());
    double stddev = xt::nanstd(row)();

    // Create expected result - all non-NaN values are replaced with the std
    xt::xtensor<double, 1> expected = row;
    auto not_nan_mask = !xt::isnan(row);
    expected = xt::where(not_nan_mask, stddev, expected);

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Calculate sum manually
    auto row = xt::view(open, i, xt::all());
    double sum = 0.0;

    // Compute sum of non-NaN values
    for (auto val : row) {
      if (!std::isnan(val)) {
        sum += val;
      }
    }

    // Create expected result - all non-NaN values are replaced with the sum
    xt::xtensor<double, 1> expected = row;
    auto not_nan_mask = !xt::isnan(row);
    expected = xt::where(not_nan_mask, sum, expected);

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
TEST(CsRank, MathTest)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "cs_rank(@open)";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto row = xt::view(open, i, xt::all());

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    xt::xtensor<double, 1> expected =
        (xt::view(open, i, xt::all()) - xt::view(close, i, xt::all())) /
        (xt::abs(xt::view(open, i, xt::all())) +
         xt::abs(xt::view(close, i, xt::all())));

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
TEST(ConstantOnly, MathTest)
{
  TestExecutorAdapter tree(nstock);
  double constant_value = 3.14;
  std::string expression = std::to_string(constant_value);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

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

    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto row = xt::view(open, i, xt::all());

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

    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto row = xt::view(open, i, xt::all());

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

    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};

      auto output = ExecuteTree(tree, input_data);
      auto row = xt::view(open, i, xt::all());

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < 5; i++) {  // 只测试前几行，提高效率
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
    auto row = xt::view(open, i, xt::all());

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
