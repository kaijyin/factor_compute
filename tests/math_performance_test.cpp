#include "factor_tree.h"
#include "test_utils.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include <gtest/gtest.h>

using namespace factor_compute;
size_t nstock = 3000;
size_t timestamp = 5000;
size_t num_nan = 10000;

// 测试基本数学操作符的性能
TEST(MathOps, PerformanceTest) {
  auto test_1D_expression = [](std::string expression) {
    // 记录开始时间
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree factor(nstock);
    BuildTree(factor, expression);

    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};
      auto output = ExecuteTree(factor, input_data);
    }
    // 记录结束时间
    auto end_time = std::chrono::high_resolution_clock::now();

    // 计算耗时
    std::chrono::duration<double> elapsed_time = end_time - start_time;
    std::cout << "Operator: " << std::left << std::setw(15) << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  // 测试所有数学操作符
  std::cout << "======= 基本数学操作符性能测试 =======" << std::endl;

  // 测试 null 操作符
  test_1D_expression("null(@open)");

  // 测试 abs 操作符
  test_1D_expression("abs(@open)");

  // 测试 sign 操作符
  test_1D_expression("sign(@open)");

  // 测试 log1p 操作符
  test_1D_expression("log1p(@open)");

  // 测试 symlog1p 操作符
  test_1D_expression("symlog1p(@open)");

  // 测试 relu 操作符
  test_1D_expression("relu(@open)");

  // 测试 minus 操作符
  test_1D_expression("minus(@open)");

  // 测试 inverse 操作符
  test_1D_expression("inverse(@open)");

  // 测试 sqrt 操作符
  test_1D_expression("sqrt(@open)");

  // 测试 power2 操作符
  test_1D_expression("power2(@open)");

  // 测试 power3 操作符
  test_1D_expression("power3(@open)");

  // 测试 power4 操作符
  test_1D_expression("power4(@open)");

  // 测试 positive 操作符
  test_1D_expression("positive(@open)");

  // 测试 negative 操作符
  test_1D_expression("negative(@open)");

  std::cout << "======= 测试完成 =======" << std::endl;
}

// 测试基本二元数学操作符的性能
TEST(MathBinaryOps, PerformanceTest) {
  auto test_2D_expression = [](std::string expression) {
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree tree(nstock);
    BuildTree(tree, expression);

    // A生成随机数据并插入 NaN 值
    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);
    xt::xtensor<double, 2> close =
        generate_2d_tensor(timestamp, nstock, num_nan);

    // 逐行更新并计算结果
    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())},
          {"close", xt::view(close, i, xt::all())}};
      auto output = ExecuteTree(tree, input_data);
    }

    // 记录结束时间
    auto end_time = std::chrono::high_resolution_clock::now();

    // 计算耗时
    std::chrono::duration<double> elapsed_time = end_time - start_time;
    std::cout << "Operator: " << std::left << std::setw(15) << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  // 测试常见的二元数学操作符
  std::cout << "======= 二元数学操作符性能测试 =======" << std::endl;

  // 测试 add 操作符
  test_2D_expression("add(@open,@close)");

  // 测试 subtract 操作符
  test_2D_expression("subtract(@open,@close)");

  // 测试 multiply 操作符
  test_2D_expression("multiply(@open,@close)");

  // 测试 divide 操作符
  test_2D_expression("divide(@open,@close)");

  // 测试 divide2 操作符
  test_2D_expression("divide2(@open,@close)");

  // 测试 imbalance 操作符
  test_2D_expression("imbalance(@open,@close)");

  // 测试 mask 操作符
  test_2D_expression("mask(@open,@close)");

  // 测试 cs_ols_res 操作符
  test_2D_expression("cs_ols_res(@open,@close)");

  std::cout << "======= 测试完成 =======" << std::endl;
}

// 测试组合数学表达式的性能
TEST(MathCombined, PerformanceTest) {
  auto test_1D_expression = [](std::string expression) {
    // 记录开始时间
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree factor(nstock);
    BuildTree(factor, expression);

    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};
      auto output = ExecuteTree(factor, input_data);
    }
    // 记录结束时间
    auto end_time = std::chrono::high_resolution_clock::now();

    // 计算耗时
    std::chrono::duration<double> elapsed_time = end_time - start_time;
    std::cout << "Combined Expression: " << std::left << std::setw(30)
              << expression << ", Time taken: " << elapsed_time.count()
              << " seconds" << std::endl;
  };

  // 测试复杂的组合表达式
  std::cout << "======= 组合数学表达式性能测试 =======" << std::endl;

  // 组合表达式1：log1p(abs(x))
  test_1D_expression("log1p(abs(@open))");

  // 组合表达式2：sqrt(power2(x))
  test_1D_expression("sqrt(power2(@open))");

  // 组合表达式3：abs(minus(x))
  test_1D_expression("abs(minus(@open))");

  // 组合表达式4：symlog1p(relu(x))
  test_1D_expression("symlog1p(relu(@open))");

  // 组合表达式5：power2(sign(x))
  test_1D_expression("power2(sign(@open))");

  // 组合表达式6：power3(abs(x))
  test_1D_expression("power3(abs(@open))");

  // 组合表达式7：power4(symlog1p(x))
  test_1D_expression("power4(symlog1p(@open))");

  std::cout << "======= 测试完成 =======" << std::endl;
}

// 测试横截面操作符的性能
TEST(CsOps, PerformanceTest) {
  auto test_1D_expression = [](std::string expression) {
    // 记录开始时间
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree factor(nstock);
    BuildTree(factor, expression);

    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())}};
      auto output = ExecuteTree(factor, input_data);
    }
    // 记录结束时间
    auto end_time = std::chrono::high_resolution_clock::now();

    // 计算耗时
    std::chrono::duration<double> elapsed_time = end_time - start_time;
    std::cout << "Operator: " << std::left << std::setw(20) << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  // 测试所有横截面操作符
  std::cout << "======= 横截面操作符性能测试 =======" << std::endl;

  // 测试 cs_rank 操作符
  test_1D_expression("cs_rank(@open)");

  // 测试 cs_zscore 操作符
  test_1D_expression("cs_zscore(@open)");

  // 测试 cs_demean 操作符
  test_1D_expression("cs_demean(@open)");

  // 测试 cs_mean 操作符
  test_1D_expression("cs_mean(@open)");

  // 测试 cs_std 操作符
  test_1D_expression("cs_std(@open)");

  // 测试 cs_sum 操作符
  test_1D_expression("cs_sum(@open)");

  // 测试 cs_minmax 操作符
  test_1D_expression("cs_minmax(@open)");

  // 测试 cs_winsorize 操作符（带参数）
  test_1D_expression("cs_winsorize(@open,3)");

  // 测试 cs_quantilize 操作符（带参数）
  test_1D_expression("cs_quantilize(@open,10)");

  std::cout << "======= 测试完成 =======" << std::endl;
}

// 测试横截面分组操作符的性能
TEST(CsGroupOps, PerformanceTest) {
  auto test_2D_expression = [](std::string expression) {
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree tree(nstock);
    BuildTree(tree, expression);

    // 生成随机数据和分组
    xt::xtensor<double, 2> data = generate_2d_tensor(timestamp, nstock, num_nan);
    
    // 生成分组数据（值在 -5 到 9 之间的整数，包含负值）
    xt::xtensor<double, 2> group = xt::random::randint<int>({timestamp, nstock}, -5, 10);
    group = group * 1.0; // 转换为 double
    
    // 随机将一部分值设为 NaN
    size_t nan_count = num_nan / 5; // 增加 NaN 数量以测试鲁棒性
    for (size_t i = 0; i < nan_count; i++) {
      size_t row = rand() % timestamp;
      size_t col = rand() % nstock;
      group(row, col) = std::numeric_limits<double>::quiet_NaN();
    }

    // 逐行更新并计算结果
    for (size_t i = 0; i < data.shape(0); i++) {
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"data", xt::view(data, i, xt::all())},
          {"group", xt::view(group, i, xt::all())}};
      auto output = ExecuteTree(tree, input_data);
    }

    // 记录结束时间
    auto end_time = std::chrono::high_resolution_clock::now();

    // 计算耗时
    std::chrono::duration<double> elapsed_time = end_time - start_time;
    std::cout << "Operator: " << std::left << std::setw(25) << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  // 测试横截面分组操作符
  std::cout << "======= 横截面分组操作符性能测试 =======" << std::endl;

  // 测试 cs_group_demean 操作符
  test_2D_expression("cs_group_demean(@data,@group)");

  // 测试 cs_group_rank 操作符
  test_2D_expression("cs_group_rank(@data,@group)");

  // 测试 cs_group_minmax 操作符
  test_2D_expression("cs_group_minmax(@data,@group)");

  // 测试 cs_group_zscore 操作符
  test_2D_expression("cs_group_zscore(@data,@group)");

  // 测试 cs_group_mean 操作符
  test_2D_expression("cs_group_mean(@data,@group)");

  // 测试 cs_group_sum 操作符
  test_2D_expression("cs_group_sum(@data,@group)");

  // 测试 cs_group_std 操作符
  test_2D_expression("cs_group_std(@data,@group)");

  std::cout << "======= 测试完成 =======" << std::endl;
}
