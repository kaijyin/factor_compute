#include "factor_tree.h"
#include "test_utils.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include <gtest/gtest.h>

using namespace factor_compute;

size_t nstock = 5;
size_t batch_per_day = 10;
size_t timestamp = 1000;
size_t window = 30;
size_t num_nan = 100;

// 测试 ad_mean 操作符
TEST(ad_mean, test) {
  InitArgs init_args;
  init_args.stock_num = nstock;
  init_args.batch_per_day = batch_per_day;
  FactorTree tree(init_args);
  std::string expression = "ad_mean(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < timestamp; i += batch_per_day) {
    for (size_t cur_batch = 0; cur_batch < batch_per_day; cur_batch++) {
      if (i + cur_batch >= timestamp) {
        break;
      }
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i + cur_batch, xt::all())}};
      auto output = ExecuteTree(tree, input_data);
      int day = i / batch_per_day;
      //   如果窗口不足,使用
      size_t actual_window = std::min(window, static_cast<size_t>(day + 1));
      // 计算预期结果
      for (size_t j = 0; j < nstock; j++) {
        double sum = 0.0;
        size_t count = 0;

        for (size_t k = 0; k < actual_window; k++) {
          if (!std::isnan(open(i + cur_batch - k * batch_per_day, j))) {
            sum += open(i + cur_batch - k * batch_per_day, j);
            count++;
          }
        }

        double expected = (count > 0)
                              ? sum / count
                              : std::numeric_limits<double>::quiet_NaN();

        // 验证输出结果
        double tolerance = 1e-10;
        if (!std::isnan(output[j]) && !std::isnan(expected)) {
          ASSERT_NEAR(output[j], expected, tolerance)
              << "Row " << i + cur_batch << ", Column " << j;
        } else {
          ASSERT_TRUE(std::isnan(output[j]) && std::isnan(expected))
              << "Row " << i + cur_batch << ", Column " << j << " " << output[j]
              << " " << expected;
        }
      }
    }
  }
}

TEST(ad_sum, test) {
  InitArgs init_args;
  init_args.stock_num = nstock;
  init_args.batch_per_day = batch_per_day;
  FactorTree tree(init_args);
  std::string expression = "ad_sum(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 生成随机数据并插入 NaN 值
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // 逐行更新并计算预期结果
  for (size_t i = 0; i < timestamp; i += batch_per_day) {
    for (size_t cur_batch = 0; cur_batch < batch_per_day; cur_batch++) {
      if (i + cur_batch >= timestamp) {
        break;
      }
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i + cur_batch, xt::all())}};
      auto output = ExecuteTree(tree, input_data);
      int day = i / batch_per_day;
      //   如果窗口不足,使用
      size_t actual_window = std::min(window, static_cast<size_t>(day + 1));
      // 计算预期结果
      for (size_t j = 0; j < nstock; j++) {
        double sum = 0.0;

        for (size_t k = 0; k < actual_window; k++) {
          if (!std::isnan(open(i + cur_batch - k * batch_per_day, j))) {
            sum += open(i + cur_batch - k * batch_per_day, j);
          }
        }

        double expected = sum;

        // 验证输出结果
        double tolerance = 1e-10;
        if (!std::isnan(output[j]) && !std::isnan(expected)) {
          ASSERT_NEAR(output[j], expected, tolerance)
              << "Row " << i + cur_batch << ", Column " << j;
        } else {
          ASSERT_TRUE(std::isnan(output[j]) && std::isnan(expected))
              << "Row " << i + cur_batch << ", Column " << j << " " << output[j]
              << " " << expected;
        }
      }
    }
  }
}
