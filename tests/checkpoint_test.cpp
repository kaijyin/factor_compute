#include <cassert>
#include <cstdio>
#include <gtest/gtest.h>
#include <unordered_map>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include "executor_test_adapter.h"
#include "test_utils.h"

using namespace factor_compute;
int nstock = 50;
int timestamp = 10000;
int window = 30;

// Helper function to compare two values, considering NaN equality
bool AreEqual(double a, double b)
{
  return (std::isnan(a) && std::isnan(b)) || (a == b);
}

TEST(Checkpoint, TsMeanOp)
{
  std::string expression = "ts_mean(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsMeanOpComplex)
{
  std::string expression = "ts_mean(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (2 * timestamp / 3 > i && i > timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsStdOp)
{
  std::string expression = "ts_std(@close, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> close =
      xt::random::randn<double>({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsEmaOp)
{
  std::string expression = "ts_ema(@high, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> high =
      xt::random::randn<double>({timestamp, nstock}, 0, 3);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"high", xt::view(high, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsRankOp)
{
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsMaxOp)
{
  std::string expression = "ts_max(@high, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> high =
      xt::random::randn<double>({timestamp, nstock}, 0, 3);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"high", xt::view(high, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsMinOp)
{
  std::string expression = "ts_min(@low, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> low =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"low", xt::view(low, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsZscoreOp)
{
  std::string expression = "ts_zscore(@close, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> close =
      xt::random::randn<double>({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsRetOp)
{
  std::string expression = "ts_ret(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, ComplexOperatorTree)
{
  // Define a complex expression combining multiple operators
  std::string expression = "ts_mean(ts_ema(ts_std(@open, " +
      std::to_string(window) + "), " + std::to_string(window) + "), " +
      std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // Generate random input data
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    // Prepare input data for the current timestamp
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    // Save and load checkpoint at the middle of the data
    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    // Verify that the output matches after loading the checkpoint
    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsSkewOp)
{
  std::string expression = "ts_skew(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    // Save and load checkpoint at the middle of the data
    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsKurtOp)
{
  std::string expression = "ts_kurt(@close, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> close =
      xt::random::randn<double>({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    // Save and load checkpoint at the middle of the data
    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsRankSpecialCases)
{
  // 创建一个包含各种特殊情况的测试

  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成包含多种特殊模式的数据
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  // 对于前几个股票，创建特殊数据模式以测试红黑树的各种情况
  // 1. 恒定值序列
  for (int i = 0; i < timestamp; ++i) {
    open(i, 0) = 10.0;
  }

  // 2. 单调递增序列
  for (int i = 0; i < timestamp; ++i) {
    open(i, 1) = i;
  }

  // 3. 单调递减序列
  for (int i = 0; i < timestamp; ++i) {
    open(i, 2) = timestamp - i;
  }

  // 4. 包含重复值的序列
  for (int i = 0; i < timestamp; ++i) {
    open(i, 3) = i % 10;  // 创建重复值
  }

  // 5. 包含NaN的序列
  for (int i = 0; i < timestamp; ++i) {
    if (i % 5 == 0) {
      open(i, 4) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_rank_checkpoint";

  // 第一阶段：处理1/3的数据
  for (int i = 0; i < timestamp / 3; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);
  }

  // 在1/3处保存检查点
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 第二阶段：处理中间1/3的数据并验证输出
  for (int i = timestamp / 3; i < 2 * timestamp / 3; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    // 验证两个树的输出一致
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  // 在2/3处再次保存检查点
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 第三阶段：处理最后1/3的数据并验证输出
  for (int i = 2 * timestamp / 3; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    // 验证两个树的输出一致
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  // 清理临时文件
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsRankAfterFullWindow)
{
  // 这个测试确保窗口完全填满后序列化和恢复操作正确

  // 使用较小的窗口以确保能完全填满
  int small_window = 50;
  std::string expression =
      "ts_rank(@open, " + std::to_string(small_window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_rank_full_window";

  // 先处理足够多的数据以确保窗口填满
  for (int i = 0; i < small_window + 20; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
    ExecuteTree(tree, values);
  }

  // 保存并加载检查点
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理剩余数据并比较输出
  for (int i = small_window + 20; i < small_window + 100; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i % timestamp, xt::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    // 验证输出一致
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]));
    }
  }

  // 清理临时文件
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsRankWithNestedOperators)
{
  // 测试包含嵌套操作符的复杂表达式

  // 创建嵌套表达式，包含 ts_rank
  std::string expression = "ts_mean(ts_rank(@close, " +
      std::to_string(window / 2) + "), " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  xt::xtensor<double, 2> close =
      xt::random::randn<double>({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_rank_nested";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"close", xt::view(close, i, xt::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    }
  }

  // 清理临时文件
  remove(checkpoint_file_path.c_str());
}
