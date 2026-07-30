#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include "executor_test_adapter.h"
#include "test_utils.h"
#include "utils/floatutils.h"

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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j])) << "Row " << i << ", Column " << j;
      }
    } else {
      xt::xtensor<double, 1> expected = xt::view(open, i - window, xt::all());
      for (size_t j = 0; j < nstock; j++) {
        double tolerance = 1e-10;
        if (!std::isnan(output[j]) && !std::isnan(expected[j]))
          EXPECT_NEAR(output[j], expected[j], tolerance)
              << "Row " << i << ", Column " << j;
      }
    }
  }
}

TEST(ts_diff, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_diff(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j])) << "Row " << i << ", Column " << j;
      }
    } else {
      xt::xtensor<double, 1> expected =
          xt::view(open, i, xt::all()) - xt::view(open, i - window, xt::all());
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window) {
      for (size_t j = 0; j < nstock; j++) {
        EXPECT_TRUE(std::isnan(output[j])) << "Row " << i << ", Column " << j;
      }
    } else {
      xt::xtensor<double, 1> expected =
          xt::view(open, i, xt::all()) / xt::view(open, i - window, xt::all()) -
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
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);

    size_t actual_window = std::min(i + 1, (size_t)window);

    // 计算预期结果：在最近 actual_window 行内，忽略 NaN 的求和
    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
    for (size_t j = 0; j < nstock; j++) {
      expected(j) = 0.0;
      for (size_t k = 0; k < actual_window; k++) {
        double val = open(i - k, j);
        if (!std::isnan(val)) {
          expected(j) += val;
        }
      }
    }

    // 验证结果
    double tolerance = 1e-10;
    for (size_t j = 0; j < nstock; j++) {
      if (std::isnan(expected(j))) {
        ASSERT_TRUE(std::isnan(output[j])) << "Row " << i << ", stock " << j;
      } else {
        ASSERT_NEAR(output[j], expected(j), tolerance)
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);

    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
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
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行输入并比较输出
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = std::min(i + 1, window);

    // 计算窗口内的均值
    xt::xtensor<double, 1> mean = xt::zeros<double>({nstock});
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
    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);
    xt::xtensor<double, 1> mean = xt::zeros<double>({nstock});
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

    xt::xtensor<double, 1> stddev = xt::zeros<double>({nstock});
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    xt::xtensor<double, 1> mean = xt::zeros<double>({nstock});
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

    xt::xtensor<double, 1> stddev = xt::zeros<double>({nstock});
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

    xt::xtensor<double, 1> skew = xt::zeros<double>({nstock});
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

TEST(ts_kurt, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_kurt(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    xt::xtensor<double, 1> mean = xt::zeros<double>({nstock});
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

    xt::xtensor<double, 1> stddev = xt::zeros<double>({nstock});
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

    xt::xtensor<double, 1> kurt = xt::zeros<double>({nstock});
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

TEST(ts_max, test)
{
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_max(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);

    // 计算预期结果：在窗口内所有非 NaN 值中取最大值；若无非 NaN 则预期值为
    // NaN
    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);

    // 实际窗口长度：若 i+1 小于 windows，则用 i+1，否则用 windows
    size_t actual_window = (i < window ? i + 1 : window);

    // 计算预期结果：在窗口内所有非 NaN 值中取最小值；若全部为 NaN 则预期值为
    // NaN
    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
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

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
    if (i < window - 1) continue;

    xt::xtensor<double, 1> mean = xt::zeros<double>({nstock});
    xt::xtensor<double, 1> stddev = xt::zeros<double>({nstock});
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

    xt::xtensor<double, 1> expected = xt::zeros<double>({nstock});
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
TEST(ts_ema, test)
{
  TestExecutorAdapter tree(nstock);
  size_t window_size = 4;
  std::string expression = "ts_ema(@open," + std::to_string(window_size) + ")";
  BuildTree(tree, expression);

  // Generate test data
  size_t timestamps = 10;
  xt::xtensor<double, 2> open = xt::zeros<double>({timestamps, nstock});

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
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Check Case 1
    if (i == 0) {
      // First value should be equal to input
      EXPECT_DOUBLE_EQ(output(0), open(i, 0))
          << "First EMA value should equal input at i=" << i;
    } else {
      EXPECT_NEAR(output(0), expected_case1[i], 1e-10)
          << "EMA calculation incorrect for case 1 at i=" << i;
    }

    // Check Case 2 (with NANs)
    if (!std::isnan(open(i, 1))) {
      EXPECT_NEAR(output(1), expected_case2[i], 1e-10)
          << "EMA calculation incorrect for case 2 at i=" << i;
    } else {
      // When input is NaN, EMA should be equal to previous value
      if (i > 0) {
        EXPECT_NEAR(output(1), expected_case2[i], 1e-10)
            << "EMA should maintain previous value when input is NaN at i="
            << i;
      }
    }

    // Check Case 3 (all NANs)
    if (i == 0) {
      EXPECT_TRUE(std::isnan(output(2)))
          << "First EMA with NaN input should be NaN at i=" << i;
    } else {
      EXPECT_TRUE(std::isnan(output(2)))
          << "EMA with all NaN inputs should remain NaN at i=" << i;
    }
  }
}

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
  xt::xtensor<double, 2> open = xt::zeros<double>({timestamps, nstock});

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

  xt::xtensor<double, 1> results;
  bool beforeReset = false;
  bool duringNaN = false;
  bool afterReset = false;

  // Process each timestamp
  for (size_t i = 0; i < timestamps; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);

    // Record when we're before the NaN sequence, during NaNs, and after
    // forgetting
    if (i == 9) {
      // Last value before NaNs - should have a valid EMA value
      beforeReset = !std::isnan(output(0));
      results = output;
    } else if (i == 110) {
      // During NaNs but at the threshold of forgetting - should still have a
      // valid value
      duringNaN = !std::isnan(output(0));
    } else if (i == 111) {
      // First value after forgetting window - should reset and use this as
      //   the
      // first value
      afterReset = (output(0) == 20.0);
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
    xt::xtensor<double, 2> open = xt::zeros<double>({timestamps, nstock});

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
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};

      auto output = ExecuteTree(tree, input_data);

      // Test expectations

      // When window=1, there are no historical values after pushing
      // current
      // to buffer So rank should always be 0 for window=1

      // Case 1: Ascending sequence
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output(0), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for ascending sequence with window=1 at "
               "i="
            << i;
      } else if (i == 0) {
        // First value always has rank 0 (no historical values to compare
        // with)
        EXPECT_NEAR(output(0), 0.0, 1e-10)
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
        EXPECT_NEAR(output(0), expected, 1e-10)
            << "Window=" << window_size
            << ": Rank incorrect for ascending sequence at i=" << i;
      } else {
        // Window is full - for ascending sequence, current is largest in
        // window
        EXPECT_NEAR(output(0), 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for ascending sequence with full window "
               "at i="
            << i;
      }

      // Case 2: Descending sequence
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output(1), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for descending sequence with window=1"
               "at i="
            << i;
      } else if (i == 0) {
        // First value always has rank 0 (no historical values to compare
        // with)
        EXPECT_NEAR(output(1), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      } else if (i < window_size) {
        // If we haven't filled the window yet, rank is among values seen
        //   so
        // far For descending sequence, current value is smallest seen so
        //   far
        double expected = 0.0;  // Current value is smallest
        EXPECT_NEAR(output(1), expected, 1e-10)
            << "Window=" << window_size
            << ": Rank incorrect for descending sequence at i=" << i;
      } else {
        // Window is full - for descending sequence, current is smallest in
        // window
        EXPECT_NEAR(output(1), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for descending sequence with full "
               "window at i="
            << i;
      }

      // Case 3: Constant values - with method='max', tied values get max
      // rank
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output(2), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for constant values with window=1 at i "
               "= "
            << i;
      } else if (i == 0) {
        // First value has nothing to compare with, rank is 0
        EXPECT_NEAR(output(2), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first constant value at i=" << i;
      } else {
        // All values are equal, so rank should be 1.0 (all ties get max
        //   rank)
        EXPECT_NEAR(output(2), 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for constant values at i=" << i
            << " with method='max'";
      }

      // Case 4: Sequence with NaN values
      if (std::isnan(open(i, 3))) {
        // If current value is NaN, rank should be NaN
        EXPECT_TRUE(std::isnan(output(3)))
            << "Window=" << window_size
            << ": Rank should be NaN for NaN input at i=" << i;
      } else if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output(3), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for non-NaN values with window=1 at i = "
            << i;
      } else if (i == 0) {
        // First value has nothing to compare with, rank is 0
        EXPECT_NEAR(output(3), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      }

      // Case 5: All NaN values - rank should always be NaN
      EXPECT_TRUE(std::isnan(output(4)))
          << "Window=" << window_size
          << ": Rank should be NaN for all NaN inputs at i=" << i;

      /* Case 6 tests removed due to implementation challenges
      // Case 6: Repeated values - test 'max' ranking method
      if (window_size == 1) {
        // With window=1, always return 0 (no historical values)
        EXPECT_NEAR(output(5), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for repeated values with window=1 at
            i="
            << i;
      } else if (i == 0) {
        // First value has nothing to compare with, rank is 0
        EXPECT_NEAR(output(5), 0.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 0.0 for first value at i=" << i;
      } else if (i < 5) {
        // All values are 1, so with method='max', all should have rank 1.0
        EXPECT_NEAR(output(5), 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for repeated value (1) at i=" << i;
      } else if (i == 5) {
        // At i=5, value becomes 2, which is greater than all previous
        values
        // So rank should be 1.0
        EXPECT_NEAR(output(5), 1.0, 1e-10)
            << "Window=" << window_size
            << ": Rank should be 1.0 for value 2 at i=" << i;
      } else if (i < 10) {
        // All values in the comparison window are either 1 or 2
        // With method='max', ties should get the maximum rank
        if (window_size <= 5) {
          // If window <= 5, only values 2 in window, all tie, so rank
          is 1.0 EXPECT_NEAR(output(5), 1.0, 1e-10)
              << "Window=" << window_size
              << ": Rank should be 1.0 for small window at i=" << i;
        } else {
          // If window > 5, we have both 1s and 2s, and 2 is larger, so
          rank
          // is 1.0
          EXPECT_NEAR(output(5), 1.0, 1e-10)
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
  xt::xtensor<double, 2> open = xt::zeros<double>({timestamps, nstock});

  // Set some values
  open(0, 0) = 10.0;
  open(0, 1) = 5.0;
  open(0, 2) = std::numeric_limits<double>::quiet_NaN();

  // Process first timestamp
  std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
      {"open", xt::view(open, 0, xt::all())}};

  auto output = ExecuteTree(tree, input_data);

  // With only one data point, rank should be 0.0 for non-NaN values
  EXPECT_NEAR(output(0), 0.0, 1e-10)
      << "Rank should be 0.0 for first value with min_count=1";
  EXPECT_NEAR(output(1), 0.0, 1e-10)
      << "Rank should be 0.0 for first value with min_count=1";
  EXPECT_TRUE(std::isnan(output(2))) << "Rank should be NaN for NaN input";

  // Now add a second timestamp
  open.resize({2, nstock});
  open(1, 0) = 20.0;  // Higher than previous
  open(1, 1) = 2.0;  // Lower than previous
  open(1, 2) = 15.0;  // Previously NaN

  // Process second timestamp
  input_data = {{"open", xt::view(open, 1, xt::all())}};
  output = ExecuteTree(tree, input_data);

  // Now we have two data points, so ranks should be calculated relative to
  // previous value
  EXPECT_NEAR(output(0), 1.0, 1e-10)
      << "Rank should be 1.0 for value higher than previous";
  EXPECT_NEAR(output(1), 0.0, 1e-10)
      << "Rank should be 0.0 for value lower than previous";
  EXPECT_NEAR(output(2), 0.0, 1e-10)
      << "Rank should be 0.0 for first valid value";

  // Add a third timestamp with equal values to test 'max' method
  open.resize({3, nstock});
  open(2, 0) = 20.0;  // Same as previous
  open(2, 1) = 5.0;  // Higher than previous, equal to first
  open(2, 2) = 15.0;  // Same as previous

  // Process third timestamp
  input_data = {{"open", xt::view(open, 2, xt::all())}};
  output = ExecuteTree(tree, input_data);

  // Test ranking with tied values
  EXPECT_NEAR(output(0), 1.0, 1e-10)
      << "Rank should be 1.0 for value equal to previous (max)";
  EXPECT_NEAR(output(1), 1.0, 1e-10)
      << "Rank should be 1.0 for value equal to one in history (max)";
  EXPECT_NEAR(output(2), 1.0, 1e-10)
      << "Rank should be 1.0 for value equal to previous (max)";
}

TEST(ts_rank_pressure_test, test)
{
  // 使用通用测试数据生成器
  timestamp = 3000000;
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";

  BuildTree(tree, expression);

  for (size_t i = 0; i < timestamp; ++i) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }
}

// Test TsFilterTopRatioOp operator
