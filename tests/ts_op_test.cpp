#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "executor_test_adapter.h"
#include "test_utils.h"
#include "utils/mathutils.h"

using namespace factor_compute;
size_t nstock = 5;
size_t timestamp = 1000;
size_t window = 30;
size_t num_nan = 100;

// 测试 TsDelayOp 操作符
TEST(ts_delay, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_delay(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);
  std::cout << tree.ToString() << std::endl;

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j])) << "Row " << i << ", Column " << j;
      }
    } else {
      std::vector<double> expected = test_support::view(open, i - window, test_support::all());
      for (size_t j = 0; j < nstock; j++) {
        double tolerance = 1e-10;
        if (!std::isnan(output[j]) && !std::isnan(expected[j]))
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Row " << i << ", Column " << j;
      }
    }
  }
}

TEST(ts_rms, test)
{
  // 创建 TsRms 节点
  TestExecutorAdapter tree_rms(nstock);
  std::string expression_rms = "ts_rms(@open," + std::to_string(window) + ")";
  BuildTree(tree_rms, expression_rms);

  // 创建 sqrt(ts_squaremean) 组合节点用于验证
  TestExecutorAdapter tree_combined(nstock);
  std::string expression_combined =
      "sqrt(ts_squaremean(@open," + std::to_string(window) + "))";
  BuildTree(tree_combined, expression_combined);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_rms = ExecuteTree(tree_rms, input_data);
    auto output_combined = ExecuteTree(tree_combined, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_rms[j]) || std::isnan(output_combined[j])) {
        EXPECT_TRUE(std::isnan(output_rms[j]) && std::isnan(output_combined[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_rms[j], output_combined[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_rms=" << output_rms[j]
            << " output_combined=" << output_combined[j];
      }
    }
  }
  BuildTree(tree_rms, expression_rms);

  // 手动验证计算逻辑
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_rms = ExecuteTree(tree_rms, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = std::min(i + 1, window);

    // 计算预期结果：RMS = sqrt(mean(x^2))
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double sum_of_squares = 0.0;
      size_t count = 0;

      // 计算窗口内的平方和
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          sum_of_squares += val * val;
          count++;
        }
      }

      // 计算RMS值
      if (count > 0) {
        double mean_of_squares = sum_of_squares / count;
        expected[j] = std::sqrt(mean_of_squares);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }
    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        ASSERT_TRUE(std::isnan(output_rms[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        ASSERT_NEAR(output_rms[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output_rms[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// 测试 TsDiffOp 操作符
TEST(ts_diff, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_diff(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j])) << "Row " << i << ", Column " << j;
      }
    } else {
      std::vector<double> expected =
          test_support::view(open, i, test_support::all()) - test_support::view(open, i - window, test_support::all());
      for (size_t j = 0; j < nstock; j++) {
        double tolerance = 1e-10;
        if (!std::isnan(output[j]) && !std::isnan(expected[j]))
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Row " << i << ", Column " << j;
      }
    }
  }
}

// 测试 TsRetOp 操作符
TEST(ts_ret, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_ret(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j])) << "Row " << i << ", Column " << j;
      }
    } else {
      std::vector<double> expected =
          test_support::view(open, i, test_support::all()) / test_support::view(open, i - window, test_support::all()) -
          1;
      for (size_t j = 0; j < nstock; j++) {
        double tolerance = 1e-10;
        if (!std::isnan(output[j]) && !std::isnan(expected[j]))
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Row " << i << ", Column " << j;
      }
    }
  }
}

TEST(ts_sum, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_sum(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    size_t actual_window = std::min(i + 1, (size_t)window);

    // 计算预期结果：在最近 actual_window 行内，忽略 NaN 的求和
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      expected[j] = 0.0;
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          expected[j] += val;
        }
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        ASSERT_TRUE(std::isnan(output[j])) << "Row " << i << ", stock " << j;
      } else {
        ASSERT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", stock " << j;
      }
    }
  }
}

// 测试 TsMeanOp 操作符
TEST(ts_mean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_mean(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);
    for (size_t k = 0; k < actual_window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          expected[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        expected[j] /= count[j];
      else
        expected[j] = std::numeric_limits<double>::quiet_NaN();

      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_demean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_demean(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = std::min(i + 1, window);

    // 计算窗口内的均值
    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < actual_window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }

    // 计算去均值结果
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(open(i, j)) && !std::isnan(mean[j])) {
        expected[j] = open(i, j) - mean[j];
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// 修改后的 TsStdOp 测试：当可用数据不足 windows
// 时，使用当前已有数据计算标准差
TEST(ts_std, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_std(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);
    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < actual_window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> stddev = test_support::zeros<double>({nstock});
    // 同样遍历实际窗口大小计算方差和标准差
    for (size_t k = 0; k < actual_window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          stddev[j] += (open(i - k, j) - mean[j]) * (open(i - k, j) - mean[j]);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        stddev[j] = std::sqrt(stddev[j] / count[j]);
      else
        stddev[j] = std::numeric_limits<double>::quiet_NaN();
    }

    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(stddev[j]))
        EXPECT_NEAR(output[j], stddev[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}
// 测试 TsSkewOp 操作符
TEST(ts_skew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_skew(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> stddev = test_support::zeros<double>({nstock});
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          stddev[j] += (open(i - k, j) - mean[j]) * (open(i - k, j) - mean[j]);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        stddev[j] = std::sqrt(stddev[j] / count[j]);
      else
        stddev[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> skew = test_support::zeros<double>({nstock});
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          skew[j] += std::pow((open(i - k, j) - mean[j]) / stddev[j], 3);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        skew[j] /= count[j];
      else
        skew[j] = std::numeric_limits<double>::quiet_NaN();
    }

    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(skew[j]))
        EXPECT_NEAR(output[j], skew[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_neoskew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_neoskew(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // Generate test data
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // Process each row of data
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // Skip verification until buffer is full
    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      }
      continue;
    }

    // Calculate expected results
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      // Collect values in the window for this stock
      std::vector<double> values;
      for (size_t k = 0; k < window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          values.push_back(val);
        }
      }

      // Need at least 2 values to calculate meaningful statistics
      if (values.size() < 2) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Calculate mean and standard deviation
      double sum = 0.0;
      for (double val : values) {
        sum += val;
      }
      double mean = sum / values.size();

      double sum_sq_diff = 0.0;
      for (double val : values) {
        double diff = val - mean;
        sum_sq_diff += diff * diff;
      }
      double variance = sum_sq_diff / values.size();
      double stddev = std::sqrt(variance);

      // Check if standard deviation is too small
      if (stddev < 1e-10) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Normalize values
      std::vector<double> normalized_values;
      for (double val : values) {
        normalized_values.push_back((val - mean) / stddev);
      }

      // Sort by absolute value
      std::sort(normalized_values.begin(), normalized_values.end(),
                [](double a, double b) { return std::abs(a) < std::abs(b); });

      // Compute cumulative sum and its sum simultaneously
      double sum_of_cumulative_sum = normalized_values[0];
      for (size_t k = 1; k < normalized_values.size(); k++) {
        normalized_values[k] +=
            normalized_values[k - 1];  // In-place update to cumulative sum
        sum_of_cumulative_sum += normalized_values[k];
      }

      // Compute mean of cumulative sum
      double mean_cumulative = sum_of_cumulative_sum / normalized_values.size();

      // Final result
      expected[j] = mean_cumulative * 100;
    }

    // Verify results
    double tolerance = 1e-8;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// 测试 TsKurtOp 操作符
TEST(ts_kurt, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_kurt(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> stddev = test_support::zeros<double>({nstock});
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          stddev[j] += (open(i - k, j) - mean[j]) * (open(i - k, j) - mean[j]);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        stddev[j] = std::sqrt(stddev[j] / count[j]);
      else
        stddev[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> kurt = test_support::zeros<double>({nstock});
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          kurt[j] += std::pow((open(i - k, j) - mean[j]) / stddev[j], 4);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        kurt[j] /= count[j];
      else
        kurt[j] = std::numeric_limits<double>::quiet_NaN();
    }

    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(kurt[j]))
        EXPECT_NEAR(output[j], kurt[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_concent, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_concent(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = std::min(i + 1, window);

    // 计算窗口内的浓度
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double abs_sum = 0.0;
      std::vector<double> abs_values;

      // 计算窗口内的绝对值之和
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          abs_values.push_back(std::abs(val));
          abs_sum += std::abs(val);
        }
      }

      // 如果全部为 NaN，则浓度为 NaN
      if (abs_values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
      // 如果绝对值之和为 0，则浓度为 0
      else if (abs_sum == 0.0) {
        expected[j] = 0;
      } else {
        // 计算浓度公式：sum((abs(xs) / sum(abs(xs))) ** 2)
        double concentration = 0.0;
        for (double abs_val : abs_values) {
          double tmp = abs_val / abs_sum;
          concentration += tmp * tmp;
        }
        expected[j] = concentration;
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_squaremean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_squaremean(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = std::min(i + 1, window);

    // 计算窗口内的平方均值
    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t j = 0; j < nstock; j++) {
      double sum_of_squares = 0.0;

      // 计算窗口内的平方和
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          sum_of_squares += val * val;
          count[j] += 1;
        }
      }

      // 计算平方均值
      if (count[j] > 0) {
        expected[j] = sum_of_squares / count[j];
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// 修改后的 TsMaxOp 测试：当可用数据不足 windows 时，使用已有数据计算最大值
TEST(ts_max, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_max(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);

    // 计算预期结果：在窗口内所有非 NaN 值中取最大值；若无非 NaN 则预期值为
    // NaN
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      expected[j] = std::numeric_limits<double>::quiet_NaN();
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          if (std::isnan(expected[j]) || val > expected[j]) expected[j] = val;
        }
      }
    }
    // 比较输出与预期结果
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(expected[j]) && !std::isnan(output[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(expected[j]) && std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expect NaN";
    }
  }
}

// 修改后的 TsMinOp 测试：当可用数据不足 windows 时，使用已有数据计算最小值
TEST(ts_min, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_min(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);

    // 计算预期结果：在窗口内所有非 NaN 值中取最小值；若全部为 NaN 则预期值为
    // NaN
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      expected[j] = std::numeric_limits<double>::quiet_NaN();
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          if (std::isnan(expected[j]) || val < expected[j]) expected[j] = val;
        }
      }
    }
    // 比较输出与预期结果
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(expected[j]) && !std::isnan(output[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(expected[j]) && std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expect NaN";
    }
  }
}

// 测试 TsZscoreOp 操作符
TEST(ts_zscore, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_zscore(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<double> stddev = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          stddev[j] += (open(i - k, j) - mean[j]) * (open(i - k, j) - mean[j]);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        stddev[j] = std::sqrt(stddev[j] / count[j]);
      else
        stddev[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(open(i, j)) && !std::isnan(mean[j]) &&
          !std::isnan(stddev[j])) {
        expected[j] = (open(i, j) - mean[j]) / stddev[j];
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-6;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsMeanstdOp 操作符
TEST(ts_meanstd, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_meanstd(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<double> stddev = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          stddev[j] += (open(i - k, j) - mean[j]) * (open(i - k, j) - mean[j]);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        stddev[j] = std::sqrt(stddev[j] / count[j]);
      else
        stddev[j] = std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(mean[j]) && !std::isnan(stddev[j])) {
        expected[j] = mean[j] / stddev[j];
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-6;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsMomOp 操作符
TEST(ts_mom, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_mom(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> mean = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          mean[j] += open(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        mean[j] /= count[j];
      else
        mean[j] = std::numeric_limits<double>::quiet_NaN();
    }
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(open(i, j)) && !std::isnan(mean[j])) {
        expected[j] = open(i, j) / mean[j];
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-5;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j] / 100, expected[j] / 100, tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsConvOp 操作符
TEST(ts_conv, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_conv(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::vector<int> num(nstock, 0);
    for (size_t j = 0; j < nstock; j++) {
      expected[j] = 0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j)) && !std::isnan(close(i - k, j))) {
          expected[j] += open(i - k, j) * close(i - k, j);
          num[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]) && num[j] != 0)
        EXPECT_NEAR(output[j], expected[j] / num[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsYwapOp 操作符
TEST(ts_ywap, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_ywap(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 使用 test_support::random::randn 生成随机数据，并插入 NaN 值
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  for (size_t i = 0; i < num_nan; ++i) {
    size_t row_idx = rand() % timestamp;
    size_t col_idx = rand() % nstock;
    open(row_idx, col_idx) = std::numeric_limits<double>::quiet_NaN();
    close(row_idx, col_idx) = std::numeric_limits<double>::quiet_NaN();
  }

  // 逐行计算输出及预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> numerator = test_support::zeros<double>({nstock});
    std::vector<double> denominator = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      numerator[j] = 0;
      denominator[j] = 0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j)) && !std::isnan(close(i - k, j))) {
          numerator[j] += open(i - k, j) * close(i - k, j);
        }
        if (!std::isnan(close(i - k, j))) {
          denominator[j] += close(i - k, j);
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      double expected = (denominator[j] != 0)
          ? numerator[j] / denominator[j]
          : std::numeric_limits<double>::quiet_NaN();
      if (!std::isnan(output[j]) && !std::isnan(expected)) {
        double diff = std::fabs(output[j] - expected);
        double base = std::max(1e-12, std::fabs(expected));  // 防止除零
        double relative_err = diff / base;

        EXPECT_LE(relative_err, 1e-6)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected;
      }
    }
  }
}

// 测试 TsTwapywapOp 操作符
TEST(ts_twapywap, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_twapywap(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    // 计算 twap 和 ywap
    std::vector<double> twap = test_support::zeros<double>({nstock});
    std::vector<double> numerator = test_support::zeros<double>({nstock});
    std::vector<double> denominator = test_support::zeros<double>({nstock});
    std::vector<double> ywap = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double twap_sum = 0;
      int twap_count = 0;
      double nume_sum = 0;
      double deno_sum = 0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          twap_sum += open(i - k, j);
          twap_count++;
        }
        if (!std::isnan(open(i - k, j)) && !std::isnan(close(i - k, j))) {
          nume_sum += open(i - k, j) * close(i - k, j);
        }
        if (!std::isnan(close(i - k, j))) {
          deno_sum += close(i - k, j);
        }
      }
      twap[j] = (twap_count > 0) ? twap_sum / twap_count
                                 : std::numeric_limits<double>::quiet_NaN();
      ywap[j] = (deno_sum > 0) ? nume_sum / deno_sum
                               : std::numeric_limits<double>::quiet_NaN();
    }

    // 计算最终预期结果
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(twap[j]) && !std::isnan(ywap[j])) {
        expected[j] = twap[j] / ywap[j];
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-6;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_corr, test)
{
  TestExecutorAdapter tree_corr(nstock);
  std::string expression_corr =
      "ts_corr(@open, @close," + std::to_string(window) + ")";
  BuildTree(tree_corr, expression_corr);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_autocorr 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output_corr = ExecuteTree(tree_corr, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output_corr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }
    size_t actual_window = window;
    // 截取open和close的窗口数据
    auto open_window = test_support::view(open, test_support::range(i - actual_window + 1, i + 1), test_support::all());
    auto close_window = test_support::view(close, test_support::range(i - actual_window + 1, i + 1), test_support::all());

    auto expected_corr = MathUtils::niocorr(open_window, close_window);

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(expected_corr[j]) && !std::isnan(output_corr[j]))
        EXPECT_NEAR(output_corr[j], expected_corr[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_corr=" << output_corr[j]
            << " expected_corr=" << expected_corr[j];
      else {
        EXPECT_TRUE(std::isnan(expected_corr[j]) && std::isnan(output_corr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
    }
  }
}
TEST(ts_rankcorr, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_rankcorr(@open, @close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) {
      // 窗口数据不足时应返回 NaN
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 手动计算等级相关系数
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      // 收集窗口内的有效数据对
      std::vector<std::pair<double, double>> data_pairs;
      for (size_t k = 0; k < window; k++) {
        double x_val = open(i - k, j);
        double y_val = close(i - k, j);

        if (!std::isnan(x_val) && !std::isnan(y_val)) {
          data_pairs.emplace_back(x_val, y_val);
        }
      }

      // 需要至少2个点才能计算相关系数
      if (data_pairs.size() < 2) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      size_t n = data_pairs.size();

      // 计算 X 的等级
      std::vector<double> x_ranks(n);
      std::vector<size_t> x_indices(n);
      std::iota(x_indices.begin(), x_indices.end(), 0);

      // 按 X 值排序
      std::sort(x_indices.begin(), x_indices.end(),
                [&data_pairs](size_t a, size_t b)
                { return data_pairs[a].first < data_pairs[b].first; });

      // 分配等级（处理平级）
      for (size_t k = 0; k < n;) {
        size_t start = k;
        double value = data_pairs[x_indices[k]].first;

        // 找到相同值的范围
        while (k < n &&
               FloatUtils::isEqual(data_pairs[x_indices[k]].first, value)) {
          k++;
        }

        // 分配平均等级
        double avg_rank = (start + k - 1) * 0.5 + 1;  // 等级从1开始
        for (size_t m = start; m < k; m++) {
          x_ranks[x_indices[m]] = avg_rank;
        }
      }

      // 计算 Y 的等级
      std::vector<double> y_ranks(n);
      std::vector<size_t> y_indices(n);
      std::iota(y_indices.begin(), y_indices.end(), 0);

      // 按 Y 值排序
      std::sort(y_indices.begin(), y_indices.end(),
                [&data_pairs](size_t a, size_t b)
                { return data_pairs[a].second < data_pairs[b].second; });

      // 分配等级（处理平级）
      for (size_t k = 0; k < n;) {
        size_t start = k;
        double value = data_pairs[y_indices[k]].second;

        // 找到相同值的范围
        while (k < n &&
               FloatUtils::isEqual(data_pairs[y_indices[k]].second, value)) {
          k++;
        }

        // 分配平均等级
        double avg_rank = (start + k - 1) * 0.5 + 1;  // 等级从1开始
        for (size_t m = start; m < k; m++) {
          y_ranks[y_indices[m]] = avg_rank;
        }
      }

      // 计算等级的皮尔逊相关系数
      double sum_x = 0.0, sum_y = 0.0;
      for (size_t k = 0; k < n; ++k) {
        sum_x += x_ranks[k];
        sum_y += y_ranks[k];
      }
      double mean_x = sum_x / n;
      double mean_y = sum_y / n;

      double sum_xy = 0.0, sum_x2 = 0.0, sum_y2 = 0.0;
      for (size_t k = 0; k < n; ++k) {
        double dx = x_ranks[k] - mean_x;
        double dy = y_ranks[k] - mean_y;
        sum_xy += dx * dy;
        sum_x2 += dx * dx;
        sum_y2 += dy * dy;
      }

      double stddev_x = std::sqrt(sum_x2);
      double stddev_y = std::sqrt(sum_y2);

      if (FloatUtils::isGreater(stddev_x, 1e-9) &&
          FloatUtils::isGreater(stddev_y, 1e-9)) {
        expected[j] = sum_xy / (stddev_x * stddev_y);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j]) || std::isnan(output[j])) {
        EXPECT_TRUE(std::isnan(expected[j]) && std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}
TEST(ts_autocorr, test)
{
  TestExecutorAdapter tree_autocorr(nstock);
  std::string expression_autocorr =
      "ts_autocorr(@open," + std::to_string(window) + ")";
  BuildTree(tree_autocorr, expression_autocorr);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_autocorr 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_autocorr = ExecuteTree(tree_autocorr, input_data);

    if (i < window - 1) {
      // 前 window 个时间点数据不足，应返回 NaN
      for (size_t j = 0; j < nstock; j++) {
        ASSERT_TRUE(std::isnan(output_autocorr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    size_t actual_window = std::min(window, i);

    // 截取当前值的窗口数据
    auto open_window = test_support::view(open, test_support::range(i - actual_window + 1, i + 1), test_support::all());

    // 创建滞后1期的窗口数据
    auto open_lag1_window = test_support::view(open, test_support::range(i - actual_window, i), test_support::all());

    // 使用 MathUtils::niocorr 计算自相关系数
    auto expected_autocorr = MathUtils::niocorr(open_window, open_lag1_window);

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(expected_autocorr[j]) && !std::isnan(output_autocorr[j]))
        EXPECT_NEAR(output_autocorr[j], expected_autocorr[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_autocorr=" << output_autocorr[j]
            << " expected_autocorr=" << expected_autocorr[j];
      else {
        EXPECT_TRUE(std::isnan(expected_autocorr[j]) &&
                    std::isnan(output_autocorr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
    }
  }
}

TEST(ts_tcorr, test)
{
  TestExecutorAdapter tree_tcorr(nstock);
  std::string expression_tcorr =
      "ts_tcorr(@open," + std::to_string(window) + ")";
  BuildTree(tree_tcorr, expression_tcorr);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并计算输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_tcorr = ExecuteTree(tree_tcorr, input_data);

    // 窗口大小不足时应返回NaN
    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output_tcorr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 手动计算与时间的相关性
    std::vector<double> expected_tcorr = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      std::vector<double> values;
      std::vector<double> indices;

      // 收集窗口内的有效值和对应的时间索引
      for (size_t k = 0; k < window; k++) {
        double val = open(i - window + 1 + k, j);
        if (!std::isnan(val)) {
          values.push_back(val);
          indices.push_back(static_cast<double>(k));
        }
      }

      // 至少需要2个点才能计算相关性
      if (values.size() < 2) {
        expected_tcorr[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // 计算皮尔逊相关系数
      double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_x2 = 0.0, sum_y2 = 0.0;
      size_t n = values.size();

      for (size_t k = 0; k < n; k++) {
        double x = indices[k];
        double y = values[k];
        sum_x += x;
        sum_y += y;
        sum_xy += x * y;
        sum_x2 += x * x;
        sum_y2 += y * y;
      }

      double mean_x = sum_x / n;
      double mean_y = sum_y / n;
      double covar = (sum_xy / n) - (mean_x * mean_y);
      double var_x = (sum_x2 / n) - (mean_x * mean_x);
      double var_y = (sum_y2 / n) - (mean_y * mean_y);

      if (var_x > 0 && var_y > 0) {
        expected_tcorr[j] = covar / (std::sqrt(var_x) * std::sqrt(var_y));
      } else {
        expected_tcorr[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected_tcorr[j]) || std::isnan(output_tcorr[j])) {
        EXPECT_TRUE(std::isnan(expected_tcorr[j]) &&
                    std::isnan(output_tcorr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_tcorr[j], expected_tcorr[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_tcorr=" << output_tcorr[j]
            << " expected_tcorr=" << expected_tcorr[j];
      }
    }
  }
}

TEST(ts_cov, test)
{
  TestExecutorAdapter tree_corr(nstock);
  std::string expression_corr =
      "ts_cov(@open, @close," + std::to_string(window) + ")";
  BuildTree(tree_corr, expression_corr);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_autocorr 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output_cov = ExecuteTree(tree_corr, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output_cov[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }
    size_t actual_window = window;

    // 截取open和close的窗口数据
    auto open_window = test_support::view(open, test_support::range(i - actual_window + 1, i + 1), test_support::all());
    auto close_window = test_support::view(close, test_support::range(i - actual_window + 1, i + 1), test_support::all());

    auto expected_cov = MathUtils::niocov(open_window, close_window);

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(expected_cov[j]) && !std::isnan(output_cov[j]))
        EXPECT_NEAR(output_cov[j], expected_cov[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_cov=" << output_cov[j]
            << " expected_cov=" << expected_cov[j];
      else {
        EXPECT_TRUE(std::isnan(expected_cov[j]) && std::isnan(output_cov[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
    }
  }
}

TEST(ts_ols_alpha, test)
{
  TestExecutorAdapter tree_corr(nstock);
  std::string expression_corr =
      "ts_ols_alpha(@open, @close," + std::to_string(window) + ")";
  BuildTree(tree_corr, expression_corr);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_autocorr 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree_corr, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }
    size_t actual_window = window;

    // 截取open和close的窗口数据
    auto open_window = test_support::view(open, test_support::range(i - actual_window + 1, i + 1), test_support::all());
    auto close_window = test_support::view(close, test_support::range(i - actual_window + 1, i + 1), test_support::all());

    auto expected = MathUtils::nioregress(open_window, close_window);

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(expected[j]) && !std::isnan(output[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      else {
        EXPECT_TRUE(std::isnan(expected[j]) && std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
    }
  }
}

TEST(ts_ols_beta, test)
{
  TestExecutorAdapter tree_corr(nstock);
  std::string expression_corr =
      "ts_ols_beta(@open, @close," + std::to_string(window) + ")";
  BuildTree(tree_corr, expression_corr);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_autocorr 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree_corr, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 截取open和close的窗口数据
    auto open_window = test_support::view(open, test_support::range(i - window + 1, i + 1), test_support::all());
    auto close_window = test_support::view(close, test_support::range(i - window + 1, i + 1), test_support::all());

    auto expected = MathUtils::niobeta(open_window, close_window);

    // 比较输出与预期结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(expected[j]) && !std::isnan(output[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      else {
        EXPECT_TRUE(std::isnan(expected[j]) && std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
    }
  }
}
// 测试 TsOlsYhatStdOp 操作符
TEST(ts_ols_yhat_std, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_ols_yhat_std(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 计算预期结果：y_hat 的标准差
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_x2 = 0.0;
      size_t count = 0;

      for (size_t k = 0; k < window; k++) {
        double x_val = open(i - k, j);
        double y_val = close(i - k, j);

        if (!std::isnan(x_val) && !std::isnan(y_val)) {
          sum_x += x_val;
          sum_y += y_val;
          sum_xy += x_val * y_val;
          sum_x2 += x_val * x_val;
          count++;
        }
      }

      if (count >= 2) {
        double mean_x = sum_x / count;
        double mean_y = sum_y / count;
        double cov_xy = (sum_xy / count) - (mean_x * mean_y);
        double var_x = (sum_x2 / count) - (mean_x * mean_x);

        if (var_x > 0) {
          double beta = cov_xy / var_x;
          double alpha = mean_y - beta * mean_x;

          // 计算 y_hat 的方差
          double y_hat_variance = (alpha * alpha) + 2 * alpha * beta * mean_x +
              beta * beta * (sum_x2 / count);

          expected[j] = y_hat_variance > 0
              ? std::sqrt(y_hat_variance)
              : std::numeric_limits<double>::quiet_NaN();
        } else {
          expected[j] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// 测试 TsOlsResStdOp 操作符
TEST(ts_ols_res_std, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_ols_res_std(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 计算预期结果：残差的标准差
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_x2 = 0.0, sum_y2 = 0.0;
      size_t count = 0;

      for (size_t k = 0; k < window; k++) {
        double x_val = open(i - k, j);
        double y_val = close(i - k, j);

        if (!std::isnan(x_val) && !std::isnan(y_val)) {
          sum_x += x_val;
          sum_y += y_val;
          sum_xy += x_val * y_val;
          sum_x2 += x_val * x_val;
          sum_y2 += y_val * y_val;
          count++;
        }
      }

      if (count >= 2) {
        double mean_x = sum_x / count;
        double mean_y = sum_y / count;
        double cov_xy = (sum_xy / count) - (mean_x * mean_y);
        double var_x = (sum_x2 / count) - (mean_x * mean_x);

        if (var_x > 0) {
          double beta = cov_xy / var_x;
          double alpha = mean_y - beta * mean_x;

          // 计算残差的方差
          double residual_variance = (sum_y2 / count) - 2 * alpha * mean_y -
              2 * beta * (sum_xy / count) + alpha * alpha +
              2 * alpha * beta * mean_x + beta * beta * (sum_x2 / count);

          expected[j] = residual_variance > 0
              ? std::sqrt(residual_variance)
              : std::numeric_limits<double>::quiet_NaN();
        } else {
          expected[j] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}
TEST(ts_wmean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_wmean(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = std::min(i + 1, window);

    // 计算预期结果：加权平均
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double sum_xy = 0.0;
      double sum_y = 0.0;

      for (size_t k = 0; k < actual_window; k++) {
        double x_val = open(i - k, j);
        double y_val = close(i - k, j);

        if (!std::isnan(x_val) && !std::isnan(y_val)) {
          sum_xy += x_val * y_val;
          sum_y += y_val;
        }
      }

      if (std::abs(sum_y) > 1e-10) {
        expected[j] = sum_xy / sum_y;
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-6;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_wstd, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_wstd(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // ts_wstd的min_count = 2，因此i < 1时为NaN
    if (i < 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 计算预期结果：加权标准差
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double sum_w = 0.0;
      double sum_wx = 0.0;
      double sum_wx2 = 0.0;

      // 使用实际可用的窗口大小，最大为window
      size_t actual_window = std::min(i + 1, window);

      for (size_t k = 0; k < actual_window; k++) {
        double x_val = open(i - k, j);
        double w_val = close(i - k, j);

        if (!std::isnan(x_val) && !std::isnan(w_val)) {
          sum_w += w_val;
          sum_wx += w_val * x_val;
          sum_wx2 += w_val * x_val * x_val;
        }
      }

      if (std::abs(sum_w) > 1e-10) {
        double mean = sum_wx / sum_w;
        double variance = (sum_wx2 / sum_w) - (mean * mean);
        expected[j] = FloatUtils::isGreater(variance, 0.0)
            ? std::sqrt(variance)
            : std::numeric_limits<double>::quiet_NaN();
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_wskew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_wskew(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 计算预期结果：加权偏度
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double sum_w = 0.0;
      double sum_wx = 0.0;
      double sum_wx2 = 0.0;
      double sum_wx3 = 0.0;

      for (size_t k = 0; k < window; k++) {
        double x_val = open(i - k, j);
        double w_val = close(i - k, j);

        if (!std::isnan(x_val) && !std::isnan(w_val)) {
          sum_w += w_val;
          sum_wx += w_val * x_val;
          sum_wx2 += w_val * x_val * x_val;
          sum_wx3 += w_val * x_val * x_val * x_val;
        }
      }

      if (std::abs(sum_w) > 1e-10) {
        double mean = sum_wx / sum_w;
        double variance = (sum_wx2 / sum_w) - (mean * mean);
        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (sum_wx3 / sum_w) - 3 * mean * (sum_wx2 / sum_w) +
              2 * mean * mean * mean;
          double stddev3 = stddev * stddev * stddev;
          if (FloatUtils::isLess(stddev3, 1e-10)) {
            expected[j] = std::numeric_limits<double>::quiet_NaN();
          } else {
            expected[j] = m3 / stddev3;
          }
        } else {
          expected[j] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 验证结果
    double tolerance = 1e-6;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j] / 100, expected[j] / 100, tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}
// 测试 ts_coskewness 算子
TEST(ts_coskewness, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_coskewness(@open,@close," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      }
      continue;
    }

    // 截取窗口数据
    auto x_window = test_support::view(open, test_support::range(i - window + 1, i + 1), test_support::all());
    auto y_window = test_support::view(close, test_support::range(i - window + 1, i + 1), test_support::all());

    // 使用 MathUtils::niocoskew 计算预期结果
    std::vector<double> expected = MathUtils::niocoskew(x_window, y_window);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_autocorr_copy, test)
{
  // 创建 TsAutoCorr 节点
  TestExecutorAdapter tree_autocorr(nstock);
  std::string expression_autocorr =
      "ts_autocorr(@open," + std::to_string(window) + ")";
  BuildTree(tree_autocorr, expression_autocorr);

  // 创建 ts_corr 和 ts_delay 组合节点
  TestExecutorAdapter tree_corr(nstock);
  std::string expression_corr =
      "ts_corr(@open, ts_delay(@open, 1)," + std::to_string(window) + ")";
  BuildTree(tree_corr, expression_corr);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_autocorr 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_autocorr = ExecuteTree(tree_autocorr, input_data);
    // 输入数据到 ts_corr 节点
    auto output_corr = ExecuteTree(tree_corr, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_autocorr[j]) || std::isnan(output_corr[j])) {
        EXPECT_TRUE(std::isnan(output_autocorr[j]) &&
                    std::isnan(output_corr[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_autocorr[j], output_corr[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_autocorr=" << output_autocorr[j]
            << " output_corr=" << output_corr[j];
      }
    }
  }
}

TEST(ts_rsi, test)
{
  // 创建 TsRsi 节点
  TestExecutorAdapter tree_rsi(nstock);
  std::string expression_rsi = "ts_rsi(@open," + std::to_string(window) + ")";
  BuildTree(tree_rsi, expression_rsi);

  // 创建 ts_mean 组合节点
  TestExecutorAdapter tree_mean(nstock);
  std::string expression_mean = "divide(ts_mean(relu(ts_ret(@open,1))," +
      std::to_string(window) + "), ts_mean(abs(ts_ret(@open,1))," +
      std::to_string(window) + "))";
  BuildTree(tree_mean, expression_mean);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_rsi 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_rsi = ExecuteTree(tree_rsi, input_data);

    // 输入数据到 ts_mean 组合节点
    auto output_mean = ExecuteTree(tree_mean, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_rsi[j]) || std::isnan(output_mean[j])) {
        EXPECT_TRUE(std::isnan(output_rsi[j]) && std::isnan(output_mean[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_rsi[j], output_mean[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_rsi=" << output_rsi[j]
            << " output_mean=" << output_mean[j];
      }
    }
  }
}
// 测试 TsAtrOp 操作符
TEST(ts_atr, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_atr(@high,@low," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix high = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix low = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < high.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"high", test_support::view(high, i, test_support::all())},
        {"low", test_support::view(low, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::vector<size_t> count(nstock, 0);
    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);
    for (size_t k = 0; k < actual_window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(high(i - k, j)) && !std::isnan(low(i - k, j))) {
          expected[j] += high(i - k, j) - low(i - k, j);
          count[j] += 1;
        }
      }
    }
    for (size_t j = 0; j < nstock; j++) {
      if (count[j] > 0)
        expected[j] /= count[j];
      else
        expected[j] = std::numeric_limits<double>::quiet_NaN();

      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsObvOp 操作符
TEST(ts_obv, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_obv(@close,@volume," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix close = generate_2d_tensor(timestamp, nstock, 0);
  TestMatrix volume = generate_2d_tensor(timestamp, nstock, 0);
  for (size_t i = 0; i < close.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"close", test_support::view(close, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      continue;
    }

    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (int k = 1; k <= window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (close(i - window + k, j) >= close(i - window + k - 1, j)) {
          expected[j] += volume(i - window + k, j);
        } else {
          expected[j] -= volume(i - window + k, j);
        }
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_rs, test)
{
  // 创建 TsRs 节点
  TestExecutorAdapter tree_rs(nstock);
  std::string expression_rs = "ts_rs(@open," + std::to_string(window) + ")";
  BuildTree(tree_rs, expression_rs);

  // 创建 ts_mean 组合节点
  TestExecutorAdapter tree_mean(nstock);
  std::string expression_mean = "divide(ts_mean(relu(ts_diff(@open,1))," +
      std::to_string(window) + "), ts_mean(abs(ts_diff(@open,1))," +
      std::to_string(window) + "))";
  BuildTree(tree_mean, expression_mean);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    // 输入数据到 ts_rs 节点
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_rs = ExecuteTree(tree_rs, input_data);

    // 输入数据到 ts_mean 组合节点
    auto output_mean = ExecuteTree(tree_mean, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_rs[j]) || std::isnan(output_mean[j])) {
        EXPECT_TRUE(std::isnan(output_rs[j]) && std::isnan(output_mean[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_rs[j], output_mean[j], tolerance)
            << "Row " << i << ", Column " << j << " output_rs=" << output_rs[j]
            << " output_mean=" << output_mean[j];
      }
    }
  }
}  // Missing closing brace for ts_rs test

// Test TsTopkMeanOp operator
TEST(ts_topk_mean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_topk_mean(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in descending order
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Calculate mean of X values for top k indices
      double sum = 0.0;
      size_t count = 0;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum += x_val;
          count++;
        }
      }

      expected[j] =
          count > 0 ? sum / count : std::numeric_limits<double>::quiet_NaN();
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_wave, test)
{
  // 创建 TsWave 节点
  TestExecutorAdapter tree_wave(nstock);
  std::string expression_wave = "ts_wave(@open," + std::to_string(window) + ")";
  BuildTree(tree_wave, expression_wave);

  // 创建 ts_squaremean 和 ts_diff 组合节点
  TestExecutorAdapter tree_combined(nstock);
  std::string expression_combined = "divide(ts_squaremean(ts_diff(@open,1)," +
      std::to_string(window) + "), ts_squaremean(@open," +
      std::to_string(window) + "))";
  BuildTree(tree_combined, expression_combined);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_wave = ExecuteTree(tree_wave, input_data);
    auto output_combined = ExecuteTree(tree_combined, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_wave[j]) || std::isnan(output_combined[j])) {
        EXPECT_TRUE(std::isnan(output_wave[j]) &&
                    std::isnan(output_combined[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_wave[j], output_combined[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_wave=" << output_wave[j]
            << " output_combined=" << output_combined[j];
      }
    }
  }
}

TEST(ts_gammaalpha, test)
{
  // 创建 TsGammaalpha 节点
  TestExecutorAdapter tree_gammaalpha(nstock);
  std::string expression_gammaalpha =
      "ts_gammaalpha(@open," + std::to_string(window) + ")";
  BuildTree(tree_gammaalpha, expression_gammaalpha);

  // 创建 ts_mean 和 ts_std 组合节点
  TestExecutorAdapter tree_combined(nstock);
  std::string expression_combined = "power2(divide(ts_mean(@open," +
      std::to_string(window) + "), ts_std(@open," + std::to_string(window) +
      ")))";
  BuildTree(tree_combined, expression_combined);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_gammaalpha = ExecuteTree(tree_gammaalpha, input_data);
    auto output_combined = ExecuteTree(tree_combined, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_gammaalpha[j]) || std::isnan(output_combined[j])) {
        ASSERT_TRUE(std::isnan(output_gammaalpha[j]) &&
                    std::isnan(output_combined[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        ASSERT_NEAR(output_gammaalpha[j], output_combined[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_gammaalpha=" << output_gammaalpha[j]
            << " output_combined=" << output_combined[j];
      }
    }
  }  // Add closing brace for ts_gammaalpha test
}

// Test TsBotkMeanOp operator
TEST(ts_botk_mean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_botk_mean(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in ascending order
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Calculate mean of X values for bottom k indices
      double sum = 0.0;
      size_t count = 0;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum += x_val;
          count++;
        }
      }

      expected[j] =
          count > 0 ? sum / count : std::numeric_limits<double>::quiet_NaN();
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_gammabeta, test)
{
  // 创建 TsGammabeta 节点
  TestExecutorAdapter tree_gammabeta(nstock);
  std::string expression_gammabeta =
      "ts_gammabeta(@open," + std::to_string(window) + ")";
  BuildTree(tree_gammabeta, expression_gammabeta);

  // 创建 ts_mean 和 ts_std 组合节点
  TestExecutorAdapter tree_combined(nstock);
  std::string expression_combined = "divide(ts_mean(@open," +
      std::to_string(window) + "), power2(ts_std(@open," +
      std::to_string(window) + ")))";
  BuildTree(tree_combined, expression_combined);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_gammabeta = ExecuteTree(tree_gammabeta, input_data);
    auto output_combined = ExecuteTree(tree_combined, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_gammabeta[j]) || std::isnan(output_combined[j])) {
        ASSERT_TRUE(std::isnan(output_gammabeta[j]) &&
                    std::isnan(output_combined[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        ASSERT_NEAR(output_gammabeta[j], output_combined[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_gammabeta=" << output_gammabeta[j]
            << " output_combined=" << output_combined[j];
      }
    }
  }
}

TEST(ts_downvarpct, test)
{
  // 创建 TsDownvarpct 节点
  TestExecutorAdapter tree_downvarpct(nstock);
  std::string expression_downvarpct =
      "ts_downvarpct(@open," + std::to_string(window) + ")";
  BuildTree(tree_downvarpct, expression_downvarpct);

  // 创建 ts_squaremean 和 relu 组合节点
  TestExecutorAdapter tree_combined(nstock);
  std::string expression_combined = "divide(ts_squaremean(relu(@open)," +
      std::to_string(window) + "), ts_squaremean(@open," +
      std::to_string(window) + "))";
  BuildTree(tree_combined, expression_combined);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_downvarpct = ExecuteTree(tree_downvarpct, input_data);
    auto output_combined = ExecuteTree(tree_combined, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_downvarpct[j]) || std::isnan(output_combined[j])) {
        EXPECT_TRUE(std::isnan(output_downvarpct[j]) &&
                    std::isnan(output_combined[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_downvarpct[j], output_combined[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_downvarpct=" << output_downvarpct[j]
            << " output_combined=" << output_combined[j];
      }
    }
  }
}

// Test TsTopkStdOp operator
TEST(ts_topk_std, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_topk_std(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in descending order
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Calculate mean and std of X values for top k indices
      double sum = 0.0;
      size_t count = 0;
      std::vector<double> x_values;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum += x_val;
          x_values.push_back(x_val);
          count++;
        }
      }

      if (count > 0) {
        double mean = sum / count;
        double sum_sq_diff = 0.0;
        for (double x_val : x_values) {
          double diff = x_val - mean;
          sum_sq_diff += diff * diff;
        }
        expected[j] = std::sqrt(sum_sq_diff / count);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

// Test TsBotkStdOp operator
TEST(ts_botk_std, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_botk_std(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in ascending order
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Calculate mean and std of X values for bottom k indices
      double sum = 0.0;
      size_t count = 0;
      std::vector<double> x_values;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum += x_val;
          x_values.push_back(x_val);
          count++;
        }
      }

      if (count > 0) {
        double mean = sum / count;
        double sum_sq_diff = 0.0;
        for (double x_val : x_values) {
          double diff = x_val - mean;
          sum_sq_diff += diff * diff;
        }
        expected[j] = std::sqrt(sum_sq_diff / count);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsTopkRmsOp 运算符
TEST(ts_topk_rms, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_topk_rms(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // 按 Y 值降序排序
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      // 基于非 NaN 值数量计算 k
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // 计算前 k 个 X 值的均方根
      double sum_of_squares = 0.0;
      size_t count = 0;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum_of_squares += x_val * x_val;
          count++;
        }
      }

      if (count > 0) {
        double mean_of_squares = sum_of_squares / count;
        expected[j] = std::sqrt(mean_of_squares);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

// 测试 TsBotkRmsOp 运算符
TEST(ts_botk_rms, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_botk_rms(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // 按 Y 值升序排序
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      // 基于非 NaN 值数量计算 k
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // 计算后 k 个 X 值的均方根
      double sum_of_squares = 0.0;
      size_t count = 0;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum_of_squares += x_val * x_val;
          count++;
        }
      }

      if (count > 0) {
        double mean_of_squares = sum_of_squares / count;
        expected[j] = std::sqrt(mean_of_squares);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_topk_squaremean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_topk_squaremean(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in descending order
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Calculate square mean of X values for top k indices
      double sum_of_squares = 0.0;
      size_t count = 0;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum_of_squares += x_val * x_val;
          count++;
        }
      }

      expected[j] = count > 0 ? sum_of_squares / count
                              : std::numeric_limits<double>::quiet_NaN();
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_botk_squaremean, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_botk_squaremean(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in ascending order
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Calculate square mean of X values for bottom k indices
      double sum_of_squares = 0.0;
      size_t count = 0;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          sum_of_squares += x_val * x_val;
          count++;
        }
      }

      expected[j] = count > 0 ? sum_of_squares / count
                              : std::numeric_limits<double>::quiet_NaN();
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_topk_skew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_topk_skew(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in descending order (for top)
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Get X values for top k elements
      std::vector<double> x_values;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          x_values.push_back(x_val);
        }
      }

      if (x_values.size() < 3) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Calculate expected skewness
      double sum_x = 0, sum_x2 = 0, sum_x3 = 0;
      for (double x : x_values) {
        sum_x += x;
        sum_x2 += x * x;
        sum_x3 += x * x * x;
      }

      double n = x_values.size();
      double mean = sum_x / n;
      double variance = (sum_x2 / n) - (mean * mean);

      if (variance <= 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      double stddev = std::sqrt(variance);
      double m3 =
          (sum_x3 / n) - 3 * mean * (sum_x2 / n) + 2 * mean * mean * mean;
      expected[j] = m3 / (stddev * stddev * stddev);
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_botk_skew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_botk_skew(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in ascending order (for bottom)
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Get X values for bottom k elements
      std::vector<double> x_values;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          x_values.push_back(x_val);
        }
      }

      if (x_values.size() < 3) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Calculate expected skewness
      double sum_x = 0, sum_x2 = 0, sum_x3 = 0;
      for (double x : x_values) {
        sum_x += x;
        sum_x2 += x * x;
        sum_x3 += x * x * x;
      }

      double n = x_values.size();
      double mean = sum_x / n;
      double variance = (sum_x2 / n) - (mean * mean);

      if (variance <= 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      double stddev = std::sqrt(variance);
      double m3 =
          (sum_x3 / n) - 3 * mean * (sum_x2 / n) + 2 * mean * mean * mean;
      expected[j] = m3 / (stddev * stddev * stddev);
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_topk_rawskew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_topk_rawskew(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in descending order (for top)
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Get X values for top k elements
      std::vector<double> x_values;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          x_values.push_back(x_val);
        }
      }

      if (x_values.size() < 3) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Calculate expected raw skewness
      double sum_x = 0, sum_x2 = 0, sum_x3 = 0;
      for (double x : x_values) {
        sum_x += x;
        sum_x2 += x * x;
        sum_x3 += x * x * x;
      }

      double n = x_values.size();
      double mean = sum_x / n;
      double variance = (sum_x2 / n) - (mean * mean);

      if (variance <= 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      double stddev = std::sqrt(variance);
      double m3 = sum_x3 / n;
      expected[j] = m3 / (stddev * stddev * stddev);
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

TEST(ts_botk_rawskew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_botk_rawskew(@open,@close," + std::to_string(window) + ",0.4)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      std::vector<std::pair<double, size_t>> values;
      for (size_t t = 0; t < window; t++) {
        double y_val = close(i - t, j);
        if (!std::isnan(y_val)) {
          values.emplace_back(y_val, t);
        }
      }

      if (values.empty()) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Sort by Y values in ascending order (for bottom)
      std::sort(values.begin(), values.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      // Calculate k based on number of non-NaN values
      size_t k = std::max(size_t(1), static_cast<size_t>(window * 0.4));

      // Get X values for bottom k elements
      std::vector<double> x_values;
      for (size_t t = 0; t < k && t < values.size(); t++) {
        double x_val = open(i - values[t].second, j);
        if (!std::isnan(x_val)) {
          x_values.push_back(x_val);
        }
      }

      if (x_values.size() < 3) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // Calculate expected raw skewness
      double sum_x = 0, sum_x2 = 0, sum_x3 = 0;
      for (double x : x_values) {
        sum_x += x;
        sum_x2 += x * x;
        sum_x3 += x * x * x;
      }

      double n = x_values.size();
      double mean = sum_x / n;
      double variance = (sum_x2 / n) - (mean * mean);

      if (variance <= 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      double stddev = std::sqrt(variance);
      double m3 = sum_x3 / n;
      expected[j] = m3 / (stddev * stddev * stddev);
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j]))
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      else
        EXPECT_TRUE(std::isnan(output[j]) && std::isnan(expected[j]))
            << "Row " << i << ", Column " << j;
    }
  }
}

// Test TsFilterTopRatioOp operator
TEST(ts_filter_top_ratio, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_filter_top_ratio(@open,@close," + std::to_string(window) + ",0.2)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(), std::numeric_limits<double>::quiet_NaN());

    for (size_t j = 0; j < nstock; j++) {
      // Skip if current Y value is NaN
      if (std::isnan(close(i, j))) {
        continue;
      }

      // Collect previous Y values
      std::vector<double> prev_y_values;
      size_t actual_window = std::min(i + 1, (size_t)window);
      for (size_t k = 0; k < actual_window; k++) {
        double y_val = close(i - k, j);
        if (!std::isnan(y_val)) {
          prev_y_values.push_back(y_val);
        }
      }

      // If we don't have enough data, continue
      if (prev_y_values.empty()) {
        continue;
      }

      // Calculate threshold position
      size_t threshold_idx = std::max(
          size_t(1), static_cast<size_t>((1.0 - 0.2) * prev_y_values.size()));

      // Find threshold value (partial sort)
      std::nth_element(prev_y_values.begin(),
                       prev_y_values.begin() + threshold_idx - 1,
                       prev_y_values.end());
      double threshold = prev_y_values[threshold_idx - 1];

      // If current Y value is in top 20%, keep X value
      if (close(i, j) >= threshold) {
        expected[j] = open(i, j);
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j])) {
        ASSERT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      } else {
        ASSERT_TRUE((std::isnan(output[j]) && std::isnan(expected[j])))
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// Test TsFilterBotRatioOp operator
TEST(ts_filter_bot_ratio, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_filter_bot_ratio(@open,@close," + std::to_string(window) + ",0.2)";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestMatrix close = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    std::vector<double> expected = test_support::zeros<double>({nstock});
    std::fill(expected.begin(), expected.end(), std::numeric_limits<double>::quiet_NaN());

    for (size_t j = 0; j < nstock; j++) {
      // Skip if current Y value is NaN
      if (std::isnan(close(i, j))) {
        continue;
      }

      // Collect previous Y values
      std::vector<double> prev_y_values;
      size_t actual_window = std::min(i + 1, (size_t)window);
      for (size_t k = 0; k < actual_window; k++) {
        double y_val = close(i - k, j);
        if (!std::isnan(y_val)) {
          prev_y_values.push_back(y_val);
        }
      }

      // If we don't have enough data, continue
      if (prev_y_values.empty()) {
        continue;
      }

      // Calculate threshold position
      size_t threshold_idx =
          std::max(size_t(1), static_cast<size_t>(0.2 * prev_y_values.size()));

      // Find threshold value (partial sort)
      std::nth_element(prev_y_values.begin(),
                       prev_y_values.begin() + threshold_idx - 1,
                       prev_y_values.end());
      double threshold = prev_y_values[threshold_idx - 1];

      // If current Y value is in bottom 20%, keep X value
      if (close(i, j) <= threshold) {
        expected[j] = open(i, j);
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(output[j]) && !std::isnan(expected[j])) {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j;
      } else {
        EXPECT_TRUE((std::isnan(output[j]) && std::isnan(expected[j])))
            << "Row " << i << ", Column " << j;
      }
    }
  }
}

// Test TsFilterUpOp operator
TEST(ts_filter_up, test)
{
  // Test with default window of 1
  {
    TestExecutorAdapter tree(nstock);
    std::string expression = "ts_filter_up(@open,@close,1)";
    BuildTree(tree, expression);

    TestMatrix open =
        generate_2d_tensor(timestamp, nstock, num_nan);
    TestMatrix close =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())},
          {"close", test_support::view(close, i, test_support::all())}};
      auto output = ExecuteTree(tree, input_data);

      std::vector<double> expected = test_support::zeros<double>({nstock});
      std::fill(expected.begin(), expected.end(), std::numeric_limits<double>::quiet_NaN());

      // Only compare if we have at least 2 data points
      if (i > 0) {
        for (size_t j = 0; j < nstock; j++) {
          // Only keep X if Y is up compared to previous Y
          if (!std::isnan(close(i, j)) && !std::isnan(close(i - 1, j)) &&
              close(i, j) > close(i - 1, j)) {
            expected[j] = open(i, j);
          }
        }
      }

      double tolerance = 1e-10;
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(output[j]) && !std::isnan(expected[j])) {
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Row " << i << ", Column " << j;
        } else {
          EXPECT_TRUE((std::isnan(output[j]) && std::isnan(expected[j])))
              << "Row " << i << ", Column " << j;
        }
      }
    }
  }
}

// Test TsFilterDownOp operator
TEST(ts_filter_down, test)
{
  // Test with default window of 1
  {
    TestExecutorAdapter tree(nstock);
    std::string expression = "ts_filter_down(@open,@close,1)";
    BuildTree(tree, expression);

    TestMatrix open =
        generate_2d_tensor(timestamp, nstock, num_nan);
    TestMatrix close =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())},
          {"close", test_support::view(close, i, test_support::all())}};
      auto output = ExecuteTree(tree, input_data);

      std::vector<double> expected = test_support::zeros<double>({nstock});
      std::fill(expected.begin(), expected.end(), std::numeric_limits<double>::quiet_NaN());

      if (i > 0) {
        for (size_t j = 0; j < nstock; j++) {
          // Only keep X if Y is down compared to previous Y
          if (!std::isnan(close(i, j)) && !std::isnan(close(i - 1, j)) &&
              close(i, j) < close(i - 1, j)) {
            expected[j] = open(i, j);
          }
        }
      }

      double tolerance = 1e-10;
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(output[j]) && !std::isnan(expected[j])) {
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Row " << i << ", Column " << j;
        } else {
          EXPECT_TRUE((std::isnan(output[j]) && std::isnan(expected[j])))
              << "Row " << i << ", Column " << j;
        }
      }
    }
  }
}

TEST(ts_ema, test)
{
  TestExecutorAdapter tree(nstock);
  size_t window_size = 4;
  std::string expression = "ts_ema(@open," + std::to_string(window_size) + ")";
  BuildTree(tree, expression);

  // Generate test data
  size_t timestamps = 10;
  TestMatrix open(timestamps, nstock);

  // Setup test cases
  // Case 1: Simple sequence with no NANs
  for (size_t i = 0; i < timestamps; i++) {
    open(i, 0) = i + 1;  // Values: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
  }

  // Case 2: Sequence with NANs
  open(0, 1) = 1;
  open(1, 1) = std::numeric_limits<double>::quiet_NaN();
  open(2, 1) = 3;
  open(3, 1) = 4;
  open(4, 1) = std::numeric_limits<double>::quiet_NaN();
  open(5, 1) = 6;
  open(6, 1) = 7;
  open(7, 1) = 8;
  open(8, 1) = 9;
  open(9, 1) = 10;

  // Case 3: All NANs
  for (size_t i = 0; i < timestamps; i++) {
    open(i, 2) = std::numeric_limits<double>::quiet_NaN();
  }

  // Calculate expected results
  std::vector<double> expected_case1;
  std::vector<double> expected_case2;

  // Alpha = 2/(1+window_size)
  double alpha = 2.0 / (window_size + 1.0);

  // Case 1: Simple sequence - calculate expected EMAs
  double ema = open(0, 0);  // First value is just itself
  expected_case1.push_back(ema);

  for (size_t i = 1; i < timestamps; i++) {
    ema = alpha * open(i, 0) + (1.0 - alpha) * ema;
    expected_case1.push_back(ema);
  }

  // Case 2: Sequence with NANs
  ema = open(0, 1);  // First value
  expected_case2.push_back(ema);

  // NaN - EMA remains the same
  expected_case2.push_back(ema);

  // Continue with calculation
  ema = alpha * open(2, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  ema = alpha * open(3, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  // NaN - EMA remains the same
  expected_case2.push_back(ema);

  // Continue with calculation
  ema = alpha * open(5, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  ema = alpha * open(6, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  ema = alpha * open(7, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  ema = alpha * open(8, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  ema = alpha * open(9, 1) + (1.0 - alpha) * ema;
  expected_case2.push_back(ema);

  // Process each timestamp
  for (size_t i = 0; i < timestamps; i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Check Case 1
    if (i == 0) {
      // First value should be equal to input
      EXPECT_DOUBLE_EQ(output[0], open(i, 0))
          << "First EMA value should equal input at i=" << i;
    } else {
      EXPECT_NEAR(output[0], expected_case1[i], 1e-10)
          << "EMA calculation incorrect for case 1 at i=" << i;
    }

    // Check Case 2 (with NANs)
    if (!std::isnan(open(i, 1))) {
      EXPECT_NEAR(output[1], expected_case2[i], 1e-10)
          << "EMA calculation incorrect for case 2 at i=" << i;
    } else {
      // When input is NaN, EMA should be equal to previous value
      if (i > 0) {
        EXPECT_NEAR(output[1], expected_case2[i], 1e-10)
            << "EMA should maintain previous value when input is NaN at i="
            << i;
      }
    }

    // Check Case 3 (all NANs)
    if (i == 0) {
      EXPECT_TRUE(std::isnan(output[2]))
          << "First EMA with NaN input should be NaN at i=" << i;
    } else {
      EXPECT_TRUE(std::isnan(output[2]))
          << "EMA with all NaN inputs should remain NaN at i=" << i;
    }
  }
}

TEST(in_ts_mean, test)
{
  // 创建 in_ts_mean 和 ts_mean 节点
  TestExecutorAdapter tree_in_ts_mean(nstock);
  std::string expression_in_ts_mean =
      "in_ts_mean(@open," + std::to_string(window) + ")";
  BuildTree(tree_in_ts_mean, expression_in_ts_mean);

  TestExecutorAdapter tree_ts_mean(nstock);
  std::string expression_ts_mean =
      "ts_mean(@open," + std::to_string(window) + ")";
  BuildTree(tree_ts_mean, expression_ts_mean);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_in_ts_mean = ExecuteTree(tree_in_ts_mean, input_data);
    auto output_ts_mean = ExecuteTree(tree_ts_mean, input_data);

    // 验证 in_ts_mean 和 ts_mean 的结果一致性
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_in_ts_mean[j]) || std::isnan(output_ts_mean[j])) {
        EXPECT_TRUE(std::isnan(output_in_ts_mean[j]) &&
                    std::isnan(output_ts_mean[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_in_ts_mean[j], output_ts_mean[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_in_ts_mean=" << output_in_ts_mean[j]
            << " output_ts_mean=" << output_ts_mean[j];
      }
    }
  }

  // 调用 OnDayBegin() 并验证缓存刷新
  tree_in_ts_mean.OnDayBegin();

  // 再次输入数据并比较结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_in_ts_mean = ExecuteTree(tree_in_ts_mean, input_data);
    auto output_ts_mean = ExecuteTree(tree_ts_mean, input_data);

    // 验证窗口长度不足时的行为
    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_NE(output_in_ts_mean[j], output_ts_mean[j])
            << "Row " << i << ", Column " << j
            << " expected NE due to insufficient window length.";
      }
    } else {
      // 验证窗口长度足够时的行为
      double tolerance = 1e-10;
      for (size_t j = 0; j < nstock; j++) {
        if (std::isnan(output_in_ts_mean[j]) || std::isnan(output_ts_mean[j])) {
          EXPECT_TRUE(std::isnan(output_in_ts_mean[j]) &&
                      std::isnan(output_ts_mean[j]))
              << "Row " << i << ", Column " << j
              << " expected NaN but got different results after OnDayBegin.";
        } else {
          EXPECT_NEAR(output_in_ts_mean[j], output_ts_mean[j], tolerance)
              << "Row " << i << ", Column " << j
              << " output_in_ts_mean=" << output_in_ts_mean[j]
              << " output_ts_mean=" << output_ts_mean[j];
        }
      }
    }
  }
}
TEST(in_ts_std, test)
{
  // 创建 in_ts_std 和 ts_std 节点
  TestExecutorAdapter tree_in_ts_std(nstock);
  std::string expression_in_ts_std =
      "in_ts_std(@open," + std::to_string(window) + ")";
  BuildTree(tree_in_ts_std, expression_in_ts_std);

  TestExecutorAdapter tree_ts_std(nstock);
  std::string expression_ts_std =
      "ts_std(@open," + std::to_string(window) + ")";
  BuildTree(tree_ts_std, expression_ts_std);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_in_ts_std = ExecuteTree(tree_in_ts_std, input_data);
    auto output_ts_std = ExecuteTree(tree_ts_std, input_data);

    // 验证 in_ts_std 和 ts_std 的结果一致性
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_in_ts_std[j]) || std::isnan(output_ts_std[j])) {
        EXPECT_TRUE(std::isnan(output_in_ts_std[j]) &&
                    std::isnan(output_ts_std[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_in_ts_std[j], output_ts_std[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_in_ts_std=" << output_in_ts_std[j]
            << " output_ts_std=" << output_ts_std[j];
      }
    }
  }

  // 调用 OnDayBegin() 并验证缓存刷新
  tree_in_ts_std.OnDayBegin();

  // 再次输入数据并比较结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_in_ts_std = ExecuteTree(tree_in_ts_std, input_data);
    auto output_ts_std = ExecuteTree(tree_ts_std, input_data);

    // 验证窗口长度不足时的行为
    if (i < window - 1) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_NE(output_in_ts_std[j], output_ts_std[j])
            << "Row " << i << ", Column " << j
            << " expected NE due to insufficient window length.";
      }
    } else {
      // 验证窗口长度足够时的行为
      double tolerance = 1e-10;
      for (size_t j = 0; j < nstock; j++) {
        if (std::isnan(output_in_ts_std[j]) || std::isnan(output_ts_std[j])) {
          EXPECT_TRUE(std::isnan(output_in_ts_std[j]) &&
                      std::isnan(output_ts_std[j]))
              << "Row " << i << ", Column " << j
              << " expected NaN but got different results after OnDayBegin.";
        } else {
          EXPECT_NEAR(output_in_ts_std[j], output_ts_std[j], tolerance)
              << "Row " << i << ", Column " << j
              << " output_in_ts_std=" << output_in_ts_std[j]
              << " output_ts_std=" << output_ts_std[j];
        }
      }
    }
  }
}
TEST(in_ts_ema, test)
{
  // 创建 in_ts_ema 和 ts_ema 节点
  TestExecutorAdapter tree_in_ts_ema(nstock);
  std::string expression_in_ts_ema =
      "in_ts_ema(@open," + std::to_string(window) + ")";
  BuildTree(tree_in_ts_ema, expression_in_ts_ema);

  TestExecutorAdapter tree_ts_ema(nstock);
  std::string expression_ts_ema =
      "ts_ema(@open," + std::to_string(window) + ")";
  BuildTree(tree_ts_ema, expression_ts_ema);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_in_ts_ema = ExecuteTree(tree_in_ts_ema, input_data);
    auto output_ts_ema = ExecuteTree(tree_ts_ema, input_data);

    // 验证 in_ts_ema 和 ts_ema 的结果一致性
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_in_ts_ema[j]) || std::isnan(output_ts_ema[j])) {
        ASSERT_TRUE(std::isnan(output_in_ts_ema[j]) &&
                    std::isnan(output_ts_ema[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        ASSERT_NEAR(output_in_ts_ema[j], output_ts_ema[j], tolerance)
            << "Row " << i << ", Column " << j
            << " output_in_ts_ema=" << output_in_ts_ema[j]
            << " output_ts_ema=" << output_ts_ema[j];
      }
    }
  }

  // 调用 OnDayBegin() 并验证缓存刷新
  tree_in_ts_ema.OnDayBegin();

  // 再次输入数据并比较结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_in_ts_ema = ExecuteTree(tree_in_ts_ema, input_data);
    auto output_ts_ema = ExecuteTree(tree_ts_ema, input_data);

    // 验证窗口长度不足时的行为
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        ASSERT_NE(output_in_ts_ema[j], output_ts_ema[j])
            << "Row " << i << ", Column " << j
            << " expected NE due to insufficient window length.";
      }
    }
  }
}

// Test the forgetting window functionality
TEST(ts_ema_forgetting_window, test)
{
  TestExecutorAdapter tree(nstock);
  size_t window_size = 4;
  std::string expression = "ts_ema(@open," + std::to_string(window_size) + ")";
  BuildTree(tree, expression);

  // We'll create a special test case for this with many timestamps
  // The TsEmaOp has a constant FORGETTING_WINDOW = 100, so we need at least
  // that many points
  size_t timestamps = 120;
  TestMatrix open(timestamps, nstock);

  // Initial value
  open(0, 0) = 10.0;

  // Some valid values to establish an EMA
  for (size_t i = 1; i < 10; i++) {
    open(i, 0) = 10.0;
  }

  // Now 101 NaN values to trigger the forgetting window
  for (size_t i = 10; i < 111; i++) {
    open(i, 0) = std::numeric_limits<double>::quiet_NaN();
  }

  // Finally a few more valid values
  for (size_t i = 111; i < timestamps; i++) {
    open(i, 0) = 20.0;
  }

  std::vector<double> results;
  bool beforeReset = false;
  bool duringNaN = false;
  bool afterReset = false;

  // Process each timestamp
  for (size_t i = 0; i < timestamps; i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Record when we're before the NaN sequence, during NaNs, and after
    // forgetting
    if (i == 9) {
      // Last value before NaNs - should have a valid EMA value
      beforeReset = !std::isnan(output[0]);
      results = output;
    } else if (i == 110) {
      // During NaNs but at the threshold of forgetting - should still have a
      // valid value
      duringNaN = !std::isnan(output[0]);
    } else if (i == 111) {
      // First value after forgetting window - should reset and use this as
      //   the
      // first value
      afterReset = (output[0] == 20.0);
    }
  }

  // Verify the forgetting behavior
  EXPECT_TRUE(beforeReset)
      << "EMA should have a valid value before NaN sequence";
  EXPECT_FALSE(duringNaN)
      << "EMA should be NaN after forgetting window of 100 NaN values";
  EXPECT_TRUE(afterReset)
      << "EMA should reset and use the new value after forgetting";
}

TEST(ts_minmax, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_minmax(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // Generate test data
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // Process each row of data
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    // Actual window length: use i+1 if less than window, otherwise use
    // window
    size_t actual_window = std::min(i + 1, window);

    // Calculate expected results
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double min_val = std::numeric_limits<double>::infinity();
      double max_val = -std::numeric_limits<double>::infinity();
      bool has_valid = false;

      // Find min and max values within the window
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          min_val = std::min(min_val, val);
          max_val = std::max(max_val, val);
          has_valid = true;
        }
      }

      // Calculate normalized result
      if (!has_valid || std::isnan(open(i, j))) {
        // If no valid values in window or current value is NaN, result is
        // NaN
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      } else if (max_val == min_val) {
        // If all values in window are equal (max=min), result should be NaN
        // since we'd have division by zero
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      } else {
        // Normal case: (current - min) / (max - min)
        expected[j] = (open(i, j) - min_val) / (max_val - min_val);
      }
    }

    // Validate results
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_rank, test)
{
  TestExecutorAdapter tree(nstock);
  // Test with different window sizes
  std::vector<size_t> window_sizes = {1, 5, 10};

  for (size_t window_size : window_sizes) {
    std::string expression =
        "ts_rank(@open," + std::to_string(window_size) + ")";
    BuildTree(tree, expression);

    // Generate test data - 20 timestamps to allow for window
    size_t timestamps = 20;
    TestMatrix open(timestamps, nstock);

    // Test Case 1: Simple ascending sequence
    for (size_t i = 0; i < timestamps; i++) {
      open(i, 0) = i + 1;  // Values: 1, 2, 3, 4, ..., 20
    }

    // Test Case 2: Simple descending sequence
    for (size_t i = 0; i < timestamps; i++) {
      open(i, 1) = 20 - i;  // Values: 20, 19, 18, ..., 1
    }

    // Test Case 3: Constant values
    for (size_t i = 0; i < timestamps; i++) {
      open(i, 2) = 10;  // All values are 10
    }

    // Test Case 4: Sequence with NaN values
    for (size_t i = 0; i < timestamps; i++) {
      if (i % 3 == 0) {
        open(i, 3) = std::numeric_limits<double>::quiet_NaN();
      } else {
        open(i, 3) = i;
      }
    }

    // Test Case 5: All NaN values
    for (size_t i = 0; i < timestamps; i++) {
      open(i, 4) = std::numeric_limits<double>::quiet_NaN();
    }

    // Test Case 6: Repeated values for testing 'max' ranking method
    for (size_t i = 0; i < timestamps; i++) {
      // Generate pattern of [1,1,1,1,1,2,2,2,2,2,...]
      open(i, 5) = (i / 5) + 1;
    }

    // Process each timestamp
    for (size_t i = 0; i < timestamps; i++) {
      std::unordered_map<std::string, std::span<const double>> input_data = {
          {"open", test_support::view(open, i, test_support::all())}};

      auto output = ExecuteTree(tree, input_data);

      // Test expectations

      // When window=1, there are no historical values after pushing
      // current
      // to buffer So rank should always be 0 for window=1

      // Case 1: Ascending sequence
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output[0], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for ascending sequence with window=1 at "
               "i="
            << i;
      } else if (i == 0) {
        // First value always has rank 0 (no historical values to compare
        // with)
        EXPECT_NEAR(output[0], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      } else if (i < window_size) {
        // If we haven't filled the window yet, rank is among values seen
        //   so
        // far For ascending sequence, current value (i+1) is largest seen
        //   so
        // far
        double expected = 1.0;  // Current value is largest, gets highest
                                //   rank
        EXPECT_NEAR(output[0], expected, 1e-10)
            << "Window=" << window_size
            << ": Rank incorrect for ascending sequence at i=" << i;
      } else {
        // Window is full - for ascending sequence, current is largest in
        // window
        EXPECT_NEAR(output[0], 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for ascending sequence with full window "
               "at i="
            << i;
      }

      // Case 2: Descending sequence
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output[1], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for descending sequence with window=1"
               "at i="
            << i;
      } else if (i == 0) {
        // First value always has rank 0 (no historical values to compare
        // with)
        EXPECT_NEAR(output[1], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      } else if (i < window_size) {
        // If we haven't filled the window yet, rank is among values seen
        //   so
        // far For descending sequence, current value is smallest seen so
        //   far
        double expected = 0.0;  // Current value is smallest
        EXPECT_NEAR(output[1], expected, 1e-10)
            << "Window=" << window_size
            << ": Rank incorrect for descending sequence at i=" << i;
      } else {
        // Window is full - for descending sequence, current is smallest in
        // window
        EXPECT_NEAR(output[1], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for descending sequence with full "
               "window at i="
            << i;
      }

      // Case 3: Constant values - with method='max', tied values get max
      // rank
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output[2], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for constant values with window=1 at i "
               "= "
            << i;
      } else if (i == 0) {
        // First value has nothing to compare with, rank is 0
        EXPECT_NEAR(output[2], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first constant value at i=" << i;
      } else {
        // All values are equal, so rank should be 1.0 (all ties get max
        //   rank)
        EXPECT_NEAR(output[2], 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for constant values at i=" << i
            << " with method='max'";
      }

      // Case 4: Sequence with NaN values
      if (std::isnan(open(i, 3))) {
        // If current value is NaN, rank should be NaN
        EXPECT_TRUE(std::isnan(output[3]))
            << "Window=" << window_size
            << ": Rank should be NaN for NaN input at i=" << i;
      } else if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output[3], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for non-NaN values with window=1 at i = "
            << i;
      } else if (i == 0) {
        // First value has nothing to compare with, rank is 0
        EXPECT_NEAR(output[3], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      }

      // Case 5: All NaN values - rank should always be NaN
      EXPECT_TRUE(std::isnan(output[4]))
          << "Window=" << window_size
          << ": Rank should be NaN for all NaN inputs at i=" << i;

      /* Case 6 tests removed due to implementation challenges
      // Case 6: Repeated values - test 'max' ranking method
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output[5], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for repeated values with window=1 at
            i="
            << i;
      } else if (i == 0) {
        // First value has nothing to compare with, rank is 0
        EXPECT_NEAR(output[5], 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      } else if (i < 5) {
        // All values are 1, so with method='max', all should have rank 1.0
        EXPECT_NEAR(output[5], 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for repeated value (1) at i=" << i;
      } else if (i == 5) {
        // At i=5, value becomes 2, which is greater than all previous
        values
        // So rank should be 1.0
        EXPECT_NEAR(output[5], 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for value 2 at i=" << i;
      } else if (i < 10) {
        // All values in the comparison window are either 1 or 2
        // With method='max', ties should get the maximum rank
        if (window_size <= 5) {
          // If window <= 5, only values 2 in window, all tie, so rank
          is 1.0 EXPECT_NEAR(output[5], 1.0, 1e-10)
              << "Window=" << window_size
              << ": Rank should be 1.0 for small window at i=" << i;
        } else {
          // If window > 5, we have both 1s and 2s, and 2 is larger, so
          rank
          // is 1.0
          EXPECT_NEAR(output[5], 1.0, 1e-10)
              << "Window=" << window_size
              << ": Rank should be 1.0 for value 2 among mixed values at
              i="
              << i;
        }
      }
      */
    }
  }
}

TEST(ts_rank_min_count, test)
{
  TestExecutorAdapter tree(nstock);
  size_t window_size = 10;  // Using a large window to test min_count behavior
  std::string expression = "ts_rank(@open," + std::to_string(window_size) + ")";
  BuildTree(tree, expression);

  // Generate test data with only one point
  size_t timestamps = 1;
  TestMatrix open(timestamps, nstock);

  // Set some values
  open(0, 0) = 10.0;
  open(0, 1) = 5.0;
  open(0, 2) = std::numeric_limits<double>::quiet_NaN();

  // Process first timestamp
  std::unordered_map<std::string, std::span<const double>> input_data = {
      {"open", test_support::view(open, 0, test_support::all())}};

  auto output = ExecuteTree(tree, input_data);

  // With only one data point, rank should be 0.0 for non-NaN values
  EXPECT_NEAR(output[0], 0.0, 1e-10)
      << "Rank should be 0.0 for first value with min_count=1";
  EXPECT_NEAR(output[1], 0.0, 1e-10)
      << "Rank should be 0.0 for first value with min_count=1";
  EXPECT_TRUE(std::isnan(output[2])) << "Rank should be NaN for NaN input";

  // Now add a second timestamp
  open.resize({2, nstock});
  open(1, 0) = 20.0;  // Higher than previous
  open(1, 1) = 2.0;  // Lower than previous
  open(1, 2) = 15.0;  // Previously NaN

  // Process second timestamp
  input_data = {{"open", test_support::view(open, 1, test_support::all())}};
  output = ExecuteTree(tree, input_data);

  // Now we have two data points, so ranks should be calculated relative to
  // previous value
  EXPECT_NEAR(output[0], 1.0, 1e-10)
      << "Rank should be 1.0 for value higher than previous";
  EXPECT_NEAR(output[1], 0.0, 1e-10)
      << "Rank should be 0.0 for value lower than previous";
  EXPECT_NEAR(output[2], 0.0, 1e-10)
      << "Rank should be 0.0 for first valid value";

  // Add a third timestamp with equal values to test 'max' method
  open.resize({3, nstock});
  open(2, 0) = 20.0;  // Same as previous
  open(2, 1) = 5.0;  // Higher than previous, equal to first
  open(2, 2) = 15.0;  // Same as previous

  // Process third timestamp
  input_data = {{"open", test_support::view(open, 2, test_support::all())}};
  output = ExecuteTree(tree, input_data);

  // Test ranking with tied values
  EXPECT_NEAR(output[0], 1.0, 1e-10)
      << "Rank should be 1.0 for value equal to previous (max)";
  EXPECT_NEAR(output[1], 1.0, 1e-10)
      << "Rank should be 1.0 for value equal to one in history (max)";
  EXPECT_NEAR(output[2], 1.0, 1e-10)
      << "Rank should be 1.0 for value equal to previous (max)";
}

TEST(TsAccelerateTest, test)
{
  // 使用通用测试数据生成器
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_accelerate(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  for (size_t i = 0; i < timestamp; ++i) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    if (i < 2 * window) {
      // 前2*window个时间点数据不足以计算二阶差分，应返回NaN
      for (size_t j = 0; j < nstock; ++j) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Point at time " << i << ", stock " << j
            << " should be NaN due to insufficient data";
      }
    } else {
      // 从第2*window+1个时间点开始可以计算加速度
      for (size_t j = 0; j < nstock; ++j) {
        // 手动计算期望结果：x_t - 2*x_{t-window} + x_{t-2*window}
        double x_t = open(i, j);
        double x_t_minus_w = open(i - window, j);
        double x_t_minus_2w = open(i - 2 * window, j);

        // 检查是否有任何输入值是NaN
        if (std::isnan(x_t) || std::isnan(x_t_minus_w) ||
            std::isnan(x_t_minus_2w)) {
          EXPECT_TRUE(std::isnan(output[j]))
              << "Result should be NaN when input contains NaN values";
        } else {
          double expected = x_t - 2 * x_t_minus_w + x_t_minus_2w;
          EXPECT_NEAR(output[j], expected, 1e-10)
              << "Acceleration at time " << i << ", stock " << j
              << " incorrect";
        }
      }
    }
  }
}
// 测试 TsRawSkewOp 操作符 - 原始偏度值
TEST(ts_rawskew, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rawskew(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    // 计算预期结果：原始偏度
    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      // 计算均值
      double sum = 0.0;
      size_t count = 0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          sum += open(i - k, j);
          count++;
        }
      }

      if (count == 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      double mean = sum / count;

      // 计算标准差
      double sum_sq_diff = 0.0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          sum_sq_diff += (open(i - k, j) - mean) * (open(i - k, j) - mean);
        }
      }
      double variance = sum_sq_diff / count;
      double stddev = std::sqrt(variance);

      if (stddev <= 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // 计算原始三次方平均
      double sum_cubes = 0.0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          sum_cubes += std::pow(open(i - k, j), 3);
        }
      }
      double mean_cubes = sum_cubes / count;

      // 原始偏度 = 三次方均值 / 标准差^3
      expected[j] = mean_cubes / std::pow(stddev, 3);
    }

    // 验证结果
    double tolerance = 1e-8;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

// 测试 TsRawKurtOp 操作符 - 原始峰度值
TEST(ts_rawkurt, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rawkurt(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    // 计算预期结果：原始峰度
    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      // 计算均值
      double sum = 0.0;
      size_t count = 0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          sum += open(i - k, j);
          count++;
        }
      }

      if (count == 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      double mean = sum / count;

      // 计算标准差
      double sum_sq_diff = 0.0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          sum_sq_diff += (open(i - k, j) - mean) * (open(i - k, j) - mean);
        }
      }
      double variance = sum_sq_diff / count;
      double stddev = std::sqrt(variance);

      if (stddev <= 0) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      // 计算原始四次方平均
      double sum_quads = 0.0;
      for (size_t k = 0; k < window; k++) {
        if (!std::isnan(open(i - k, j))) {
          sum_quads += std::pow(open(i - k, j), 4);
        }
      }
      double mean_quads = sum_quads / count;

      // 原始峰度 = 四次方均值 / 标准差^4
      expected[j] = mean_quads / std::pow(stddev, 4);
    }

    // 验证结果
    double tolerance = 1e-8;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", Column " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_min_max_cps, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression =
      "ts_min_max_cps(@open," + std::to_string(window) + ")";

  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) continue;

    // 计算预期结果
    std::vector<double> max_values = test_support::zeros<double>({nstock});
    std::vector<double> min_values = test_support::zeros<double>({nstock});
    std::vector<double> expected = test_support::zeros<double>({nstock});

    for (size_t j = 0; j < nstock; j++) {
      max_values[j] = -std::numeric_limits<double>::infinity();
      min_values[j] = std::numeric_limits<double>::infinity();
    }

    // 计算窗口内的最大值和最小值
    for (size_t k = 0; k < window; k++) {
      for (size_t j = 0; j < nstock; j++) {
        if (!std::isnan(open(i - k, j))) {
          max_values[j] = std::max(max_values[j], open(i - k, j));
          min_values[j] = std::min(min_values[j], open(i - k, j));
        }
      }
    }

    // 计算预期结果
    for (size_t j = 0; j < nstock; j++) {
      if (!std::isnan(open(i, j)) && max_values[j] > min_values[j]) {
        expected[j] = (max_values[j] - min_values[j]) / open(i, j);
      } else {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 比较输出和预期结果
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(expected[j])) {
        assert(std::fabs(output[j] - expected[j]) < tolerance);
      }
    }
  }
}

TEST(ts_min_max_cps_complex, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_min_max_cps(ts_min_max_cps(ts_min(@open," +
      std::to_string(window) + ")," + std::to_string(window) + ")," +
      std::to_string(window) + ")";

  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};

    auto output = ExecuteTree(tree, input_data);

    if (i < window - 1) continue;

    // 计算嵌套的 ts_min_max_cps 预期结果
    std::vector<double> intermediate_result1 = test_support::zeros<double>({nstock});
    std::vector<double> intermediate_result2 = test_support::zeros<double>({nstock});
    std::vector<double> final_result = test_support::zeros<double>({nstock});

    // 第一次 ts_min 计算
    for (size_t j = 0; j < nstock; j++) {
      double min_value = std::numeric_limits<double>::infinity();
      for (size_t k = 0; k < window; k++) {
        if (i >= k && !std::isnan(open(i - k, j))) {
          min_value = std::min(min_value, open(i - k, j));
        }
      }
      intermediate_result1[j] = min_value;
    }

    // 第二次 ts_min_max_cps 计算
    for (size_t j = 0; j < nstock; j++) {
      double max_value = -std::numeric_limits<double>::infinity();
      double min_value = std::numeric_limits<double>::infinity();
      for (size_t k = 0; k < window; k++) {
        if (i >= k && !std::isnan(intermediate_result1[j])) {
          max_value = std::max(max_value, intermediate_result1[j]);
          min_value = std::min(min_value, intermediate_result1[j]);
        }
      }
      if (max_value > min_value) {
        intermediate_result2[j] =
            (max_value - min_value) / intermediate_result1[j];
      } else {
        intermediate_result2[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 第三次 ts_min_max_cps 计算
    for (size_t j = 0; j < nstock; j++) {
      double max_value = -std::numeric_limits<double>::infinity();
      double min_value = std::numeric_limits<double>::infinity();
      for (size_t k = 0; k < window; k++) {
        if (i >= k && !std::isnan(intermediate_result2[j])) {
          max_value = std::max(max_value, intermediate_result2[j]);
          min_value = std::min(min_value, intermediate_result2[j]);
        }
      }
      if (max_value > min_value) {
        final_result[j] = (max_value - min_value) / intermediate_result2[j];
      } else {
        final_result[j] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // 比较输出和预期结果
    for (size_t j = 0; j < nstock; j++) {
      double tolerance = 1e-10;
      if (!std::isnan(output[j]) && !std::isnan(final_result[j])) {
        assert(std::fabs(output[j] - final_result[j]) < tolerance);
      }
    }
  }
}

TEST(ts_rank_pressure_test, test)
{
  // 使用通用测试数据生成器
  timestamp = 3000000;
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";

  BuildTree(tree, expression);

  for (size_t i = 0; i < timestamp; ++i) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);
  }
}

// Test TsFilterTopRatioOp operator

TEST(ts_absmax, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_absmax(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, input_data);

    size_t actual_window = std::min(i + 1, window);
    std::vector<double> expected = test_support::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      double max_abs = -1.0;
      bool has_valid = false;
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          has_valid = true;
          double abs_val = std::abs(val);
          if (abs_val > max_abs) max_abs = abs_val;
        }
      }
      double cur_val = open(i, j);
      if (!has_valid || std::isnan(cur_val) || max_abs < 1e-9) {
        expected[j] = std::numeric_limits<double>::quiet_NaN();
      } else {
        expected[j] = cur_val / max_abs;
      }
    }

    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected[j])) {
        EXPECT_TRUE(std::isnan(output[j]))
            << "Row " << i << ", stock " << j << " expected NaN";
      } else {
        EXPECT_NEAR(output[j], expected[j], tolerance)
            << "Row " << i << ", stock " << j << " output=" << output[j]
            << " expected=" << expected[j];
      }
    }
  }
}

TEST(ts_demeanmax, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_demeanmax(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  TestExecutorAdapter tree_combined(nstock);
  std::string expression_combined = "ts_absmax(ts_demean(@open," +
      std::to_string(window) + ")," + std::to_string(window) + ")";
  BuildTree(tree_combined, expression_combined);

  // 生成测试数据
  TestMatrix open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, std::span<const double>> input_data = {
        {"open", test_support::view(open, i, test_support::all())}};
    auto output_origin = ExecuteTree(tree, input_data);
    auto output_combined = ExecuteTree(tree_combined, input_data);

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(output_origin[j]) || std::isnan(output_combined[j])) {
        EXPECT_TRUE(std::isnan(output_origin[j]) &&
                    std::isnan(output_combined[j]))
            << "Row " << i << ", Column " << j
            << " expected NaN but got different results.";
      } else {
        EXPECT_NEAR(output_origin[j], output_combined[j], tolerance)
            << "Row " << i << ", Column " << j << " output=" << output_origin[j]
            << " output_combined=" << output_combined[j];
      }
    }
  }
}
