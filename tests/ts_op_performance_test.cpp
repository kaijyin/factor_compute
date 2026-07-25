#include "factor_tree.h"
#include "test_utils.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iomanip> // For std::setw
#include <unordered_map>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include <gtest/gtest.h>

using namespace factor_compute;

size_t nstock = 3000;
size_t timestamp = 3000;
size_t window = 100;
size_t num_nan = 10000;

TEST(Basic, PerformanceTest) {

  FactorTree factor_std(nstock);
  std::string expression_std = "ts_std(@open," + std::to_string(window) + ")";
  BuildTree(factor_std, expression_std);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    // auto output1 = ExecuteTree(factor_mean, input_data);
    auto output2 = ExecuteTree(factor_std, input_data);
  }
}

TEST(Union, PerformanceTest) {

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
    std::cout << "Operator: " << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  auto test_2D_expression = [](std::string expression) {
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree tree(nstock);
    BuildTree(tree, expression);
    // 生成随机数据并插入 NaN 值
    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);
    xt::xtensor<double, 2> close =
        generate_2d_tensor(timestamp, nstock, num_nan);

    // 逐行更新并计算预期结果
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
    std::cout << "Operator: " << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };
  std::string expression = "ts_mean(@open," + std::to_string(window) + ")";
  test_1D_expression(expression);
  std::string expression1 = "ts_std(@open," + std::to_string(window) + ")";
  test_1D_expression(expression1);
  std::string expression2 = "ts_skew(@open," + std::to_string(window) + ")";
  test_1D_expression(expression2);
  std::string expression3 = "ts_kurt(@open," + std::to_string(window) + ")";
  test_1D_expression(expression3);
  std::string expression4 = "ts_meanstd(@open," + std::to_string(window) + ")";
  test_1D_expression(expression4);
  std::string expression5 = "ts_mom(@open," + std::to_string(window) + ")";
  test_1D_expression(expression5);
  std::string expression6 = "ts_zscore(@open," + std::to_string(window) + ")";
  test_1D_expression(expression6);

  // 测试 ts_concent 操作符
  test_1D_expression("ts_concent(@open," + std::to_string(window) + ")");

  // 测试 ts_tcorr 操作符
  test_1D_expression("ts_tcorr(@open," + std::to_string(window) + ")");

  // 测试 ts_neoskew 操作符
  // test_1D_expression("ts_neoskew(@open," + std::to_string(window) + ")");

  // 测试 ts_rawskew 操作符
  test_1D_expression("ts_rawskew(@open," + std::to_string(window) + ")");

  // 测试 ts_rawkurt 操作符
  test_1D_expression("ts_rawkurt(@open," + std::to_string(window) + ")");

  // 测试 ts_min_max 操作符
  test_1D_expression("ts_minmax(@open," + std::to_string(window) + ")");

  std::string expression7 =
      "ts_ywap(@open,@close," + std::to_string(window) + ")";
  test_2D_expression(expression7);
  std::string expression8 =
      "ts_twapywap(@open,@close," + std::to_string(window) + ")";
  test_2D_expression(expression8);
  std::string expression9 =
      "ts_conv(@open,@close," + std::to_string(window) + ")";
  test_2D_expression(expression9);
  
  // 测试 ts_corr 操作符
  test_2D_expression("ts_corr(@open,@close," + std::to_string(window) + ")");
  
  // 测试 ts_coskewness 操作符
  test_2D_expression("ts_coskewness(@open,@close," + std::to_string(window) + ")");
  
  // 测试回归相关操作符
  test_2D_expression("ts_ols_alpha(@open,@close," + std::to_string(window) + ")");
  test_2D_expression("ts_ols_beta(@open,@close," + std::to_string(window) + ")");
  test_2D_expression("ts_ols_res_std(@open,@close," + std::to_string(window) + ")");
  test_2D_expression("ts_ols_yhat_std(@open,@close," + std::to_string(window) + ")");
}

TEST(MaxMin, PerformanceTest) {

  FactorTree factor(nstock);
  std::string expression = "ts_max(@open," + std::to_string(window) + ")";
  BuildTree(factor, expression);

  FactorTree factor2(nstock);
  std::string expression2 = "ts_min(@open," + std::to_string(window) + ")";
  BuildTree(factor2, expression2);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(factor, input_data);
    auto output2 = ExecuteTree(factor2, input_data);
  }
}

TEST(Filter, PerformanceTest) {
  auto test_filter_operator = [](std::string &expression) {
    auto start_time = std::chrono::high_resolution_clock::now();
    FactorTree tree(nstock);
    BuildTree(tree, expression);

    // Generate random data with NaN values
    xt::xtensor<double, 2> open =
        generate_2d_tensor(timestamp, nstock, num_nan);
    xt::xtensor<double, 2> close =
        generate_2d_tensor(timestamp, nstock, num_nan);

    // Update and calculate results
    for (size_t i = 0; i < open.shape(0); i++) {
      std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
          {"open", xt::view(open, i, xt::all())},
          {"close", xt::view(close, i, xt::all())}};
      auto output = ExecuteTree(tree, input_data);
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_time = end_time - start_time;
    std::cout << "Operator: " << expression
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  // Test original topk/botk operators
  std::string expression1 =
      "ts_topk_mean(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression1);

  std::string expression2 =
      "ts_botk_mean(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression2);

  std::string expression3 =
      "ts_topk_std(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression3);

  std::string expression4 =
      "ts_botk_std(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression4);

  // Test squaremean operators
  std::string expression5 =
      "ts_topk_squaremean(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression5);

  std::string expression6 =
      "ts_botk_squaremean(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression6);

  // Test skew operators
  std::string expression7 =
      "ts_topk_skew(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression7);

  std::string expression8 =
      "ts_botk_skew(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression8);

  // Test rawskew operators
  std::string expression9 =
      "ts_topk_rawskew(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression9);

  std::string expression10 =
      "ts_botk_rawskew(@open,@close," + std::to_string(window) + ",0.5)";
  test_filter_operator(expression10);

  // Test new filter operators
  std::string expression11 =
      "ts_filter_top_ratio(@open,@close," + std::to_string(window) + ",0.2)";
  test_filter_operator(expression11);

  std::string expression12 =
      "ts_filter_bot_ratio(@open,@close," + std::to_string(window) + ",0.2)";
  test_filter_operator(expression12);

  std::string expression13 =
      "ts_filter_up(@open,@close," + std::to_string(window) + ")";
  test_filter_operator(expression13);

  std::string expression14 =
      "ts_filter_down(@open,@close," + std::to_string(window) + ")";
  test_filter_operator(expression14);
}

TEST(CsGroupDemean, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_demean(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsGroupRank, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_rank(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsGroupMinmax, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_minmax(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsGroupZscore, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_zscore(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsGroupMean, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_mean(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsGroupSum, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_sum(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsGroupStd, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "cs_group_std(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsMask, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "mask(@open,@close)";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);
  xt::xtensor<double, 2> close = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())},
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: " << expression
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(Symlog1p, PerformanceTest) {
  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // Actual operator implementation test
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "symlog1p(@open)";
  BuildTree(tree, expression);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: symlog1p with actual operator"
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(Sign, PerformanceTest) {
  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // Actual operator implementation test
  auto start_time = std::chrono::high_resolution_clock::now();
  FactorTree tree(nstock);
  std::string expression = "sign(@open)";
  BuildTree(tree, expression);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: sign with actual operator"
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(CsQuantilize, PerformanceTest) {
  auto start = std::chrono::high_resolution_clock::now();

  FactorTree tree(nstock);
  std::string expression = "cs_quantilize(@open,10)";
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};

    auto output = ExecuteTree(tree, input_data);
  }

  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed = end - start;
  std::cout << "CsQuantilize took " << elapsed.count() << " seconds"
            << std::endl;
}

TEST(TsEma, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();

  FactorTree tree(nstock);
  std::string expression = "ts_ema(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: ts_ema with window=" << window
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

TEST(TsRank, PerformanceTest) {
  auto start_time = std::chrono::high_resolution_clock::now();

  FactorTree tree(nstock);
  std::string expression = "ts_rank(@open," + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // Generate random data with NaN values
  xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

  // Update and calculate results
  for (size_t i = 0; i < open.shape(0); i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, input_data);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> elapsed_time = end_time - start_time;
  std::cout << "Operator: ts_rank with window=" << window
            << ", Time taken: " << elapsed_time.count() << " seconds"
            << std::endl;
}

// 测试不同窗口大小对性能的影响
TEST(TsWindowSizes, PerformanceTest) {
  auto test_window_size = [](size_t window_size) {
    std::string expression =
        "ts_mean(@open," + std::to_string(window_size) + ")";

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

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_time = end_time - start_time;

    std::cout << "Window size: " << std::setw(4) << window_size
              << ", Time taken: " << elapsed_time.count() << " seconds"
              << std::endl;
  };

  std::cout << "\n======= 窗口大小性能测试 (ts_mean) =======\n" << std::endl;

  // 测试不同窗口大小
  test_window_size(5);
  test_window_size(10);
  test_window_size(20);
  test_window_size(30);
  test_window_size(60);
  test_window_size(120);
  test_window_size(250); // 约一年的交易日
}
