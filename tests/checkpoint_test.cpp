#include <cassert>
#include <cstdio>
#include <gtest/gtest.h>
#include <unordered_map>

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

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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

  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"close", test_support::view(close, i, test_support::all())}};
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

  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"high", test_support::view(high, i, test_support::all())}};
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

TEST(Checkpoint, TsFilterUpOp)
{
  std::string expression =
      "ts_filter_up(@low, @close, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix low =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"low", test_support::view(low, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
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

TEST(Checkpoint, TsFilterDownOp)
{
  std::string expression =
      "ts_filter_down(@high, @open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"high", test_support::view(high, i, test_support::all())},
        {"open", test_support::view(open, i, test_support::all())}};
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

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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

  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"high", test_support::view(high, i, test_support::all())}};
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

  TestMatrix low =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"low", test_support::view(low, i, test_support::all())}};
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

  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"close", test_support::view(close, i, test_support::all())}};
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

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    // Prepare input data for the current timestamp
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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

TEST(Checkpoint, MultiInputComplexTree)
{
  // Define a complex expression combining multiple inputs and operators
  std::string expression = "ts_mean(ts_filter_up(@high, ts_ema(@low, " +
      std::to_string(window) + "), " + std::to_string(window) + "), " +
      std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // Generate random input data
  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);
  TestMatrix low =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    // Prepare input data for the current timestamp
    std::unordered_map<std::string, std::span<const double>> values{
        {"high", test_support::view(high, i, test_support::all())},
        {"low", test_support::view(low, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    // Save and load checkpoint at the middle of the data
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

TEST(Checkpoint, NestedOperatorsWithMultipleInputs)
{
  // Define a deeply nested expression with multiple inputs
  std::string expression = "ts_zscore(ts_filter_down(@close, ts_rank(@open, " +
      std::to_string(window) + "), " + std::to_string(window) + "), " +
      std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // Generate random input data
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    // Prepare input data for the current timestamp
    std::unordered_map<std::string, std::span<const double>> values{
        {"close", test_support::view(close, i, test_support::all())},
        {"open", test_support::view(open, i, test_support::all())}};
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

TEST(Checkpoint, TsSkewOp)
{
  std::string expression = "ts_skew(@open, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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

  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"close", test_support::view(close, i, test_support::all())}};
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

TEST(Checkpoint, TsConcentOp)
{
  std::string expression = "ts_concent(@high, " + std::to_string(window) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"high", test_support::view(high, i, test_support::all())}};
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
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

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
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);
  }

  // 在1/3处保存检查点
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 第二阶段：处理中间1/3的数据并验证输出
  for (int i = timestamp / 3; i < 2 * timestamp / 3; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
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

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_rank_full_window";

  // 先处理足够多的数据以确保窗口填满
  for (int i = 0; i < small_window + 20; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 保存并加载检查点
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理剩余数据并比较输出
  for (int i = small_window + 20; i < small_window + 100; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i % timestamp, test_support::all())}};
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

  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_rank_nested";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"close", test_support::view(close, i, test_support::all())}};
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

TEST(Checkpoint, TsTopkMeanOp)
{
  // 创建TsTopkMeanOp表达式，使用open和close数据，以及窗口和比率参数
  std::string expression =
      "ts_topk_mean(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 添加一些NaN值以测试边缘情况
  for (int i = 0; i < timestamp; i += 7) {
    for (int j = 0; j < nstock; j += 5) {
      open(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  for (int i = 0; i < timestamp; i += 9) {
    for (int j = 0; j < nstock; j += 6) {
      close(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_topk_mean_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      // 在处理一半数据后保存检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      // 对比原始树和从检查点恢复的树的输出
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "在时间戳 " << i << "，股票 " << j << " 的输出不匹配";
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

// 增加多检查点测试，验证多次保存和加载检查点的情况
TEST(Checkpoint, TsTopkMeanOpMultiCheckpoint)
{
  std::string expression =
      "ts_topk_mean(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_topk_mean_multi_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      // 第一个检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      // 第二个检查点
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

// 测试特殊数据模式下的TsTopkMeanOp
TEST(Checkpoint, TsTopkMeanOpSpecialCases)
{
  std::string expression =
      "ts_topk_mean(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 特殊情况1: 恒定值
  for (int i = 0; i < timestamp; i++) {
    close(i, 0) = 10.0;
    open(i, 0) = 5.0;
  }

  // 特殊情况2: 单调递增
  for (int i = 0; i < timestamp; i++) {
    close(i, 1) = i;
  }

  // 特殊情况3: 交替NaN值
  for (int i = 0; i < timestamp; i++) {
    if (i % 2 == 0) {
      close(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
    if (i % 3 == 0) {
      open(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_topk_mean_special_cases";

  // 确保处理足够多数据以填满窗口
  for (int i = 0; i < window + 10; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 保存检查点并加载
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理并比较输出
  for (int i = window + 10; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, TsBotkMeanOp)
{
  // 创建TsBotkMeanOp表达式，使用open和close数据
  std::string expression =
      "ts_botk_mean(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 添加一些NaN值以测试边缘情况
  for (int i = 0; i < timestamp; i += 7) {
    for (int j = 0; j < nstock; j += 5) {
      open(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  for (int i = 0; i < timestamp; i += 9) {
    for (int j = 0; j < nstock; j += 6) {
      close(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_botk_mean_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      // 在处理一半数据后保存检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      // 对比原始树和从检查点恢复的树的输出
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "在时间戳 " << i << "，股票 " << j << " 的输出不匹配";
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

// 增加多检查点测试，验证多次保存和加载检查点的情况
TEST(Checkpoint, TsBotkMeanOpMultiCheckpoint)
{
  std::string expression =
      "ts_botk_mean(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_botk_mean_multi_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      // 第一个检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      // 第二个检查点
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

// 测试特殊数据模式下的TsBotkMeanOp
TEST(Checkpoint, TsBotkMeanOpSpecialCases)
{
  std::string expression =
      "ts_botk_mean(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 特殊情况1: 恒定值
  for (int i = 0; i < timestamp; i++) {
    close(i, 0) = 10.0;
    open(i, 0) = 5.0;
  }

  // 特殊情况2: 单调递减 (与topk相反，测试递减序列)
  for (int i = 0; i < timestamp; i++) {
    close(i, 1) = timestamp - i;
  }

  // 特殊情况3: 交替NaN值
  for (int i = 0; i < timestamp; i++) {
    if (i % 2 == 0) {
      close(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
    if (i % 3 == 0) {
      open(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_botk_mean_special_cases";

  // 确保处理足够多数据以填满窗口
  for (int i = 0; i < window + 10; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 保存检查点并加载
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理并比较输出
  for (int i = window + 10; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  remove(checkpoint_file_path.c_str());
}

// TsTopkStdOp的检查点测试
TEST(Checkpoint, TsTopkStdOp)
{
  // 创建TsTopkStdOp表达式
  std::string expression =
      "ts_topk_std(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 添加一些NaN值以测试边缘情况
  for (int i = 0; i < timestamp; i += 7) {
    for (int j = 0; j < nstock; j += 5) {
      open(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  for (int i = 0; i < timestamp; i += 9) {
    for (int j = 0; j < nstock; j += 6) {
      close(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_topk_std_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      // 在处理一半数据后保存检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      // 对比原始树和从检查点恢复的树的输出
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "在时间戳 " << i << "，股票 " << j << " 的输出不匹配";
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

// 多检查点测试，验证多次保存和加载检查点的情况
TEST(Checkpoint, TsTopkStdOpMultiCheckpoint)
{
  std::string expression =
      "ts_topk_std(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_topk_std_multi_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      // 第一个检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      // 第二个检查点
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

// TsBotkStdOp的检查点测试
TEST(Checkpoint, TsBotkStdOp)
{
  // 创建TsBotkStdOp表达式
  std::string expression =
      "ts_botk_std(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 添加一些NaN值以测试边缘情况
  for (int i = 0; i < timestamp; i += 7) {
    for (int j = 0; j < nstock; j += 5) {
      open(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  for (int i = 0; i < timestamp; i += 9) {
    for (int j = 0; j < nstock; j += 6) {
      close(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_botk_std_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      // 在处理一半数据后保存检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      // 对比原始树和从检查点恢复的树的输出
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "在时间戳 " << i << "，股票 " << j << " 的输出不匹配";
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

// 多检查点测试，验证多次保存和加载检查点的情况
TEST(Checkpoint, TsBotkStdOpMultiCheckpoint)
{
  std::string expression =
      "ts_botk_std(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_botk_std_multi_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      // 第一个检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      // 第二个检查点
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

// 测试特殊数据模式下的TsBotkStdOp
TEST(Checkpoint, TsBotkStdOpSpecialCases)
{
  std::string expression =
      "ts_botk_std(@open, @close, " + std::to_string(window) + ", 0.5)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 特殊情况1: 恒定值
  for (int i = 0; i < timestamp; i++) {
    close(i, 0) = 10.0;
    open(i, 0) = 5.0;
  }

  // 特殊情况2: 单调递减序列
  for (int i = 0; i < timestamp; i++) {
    close(i, 1) = timestamp - i;
  }

  // 特殊情况3: 交替NaN值
  for (int i = 0; i < timestamp; i++) {
    if (i % 2 == 0) {
      close(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
    if (i % 3 == 0) {
      open(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_botk_std_special_cases";

  // 确保处理足够多数据以填满窗口
  for (int i = 0; i < window + 10; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 保存检查点并加载
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理并比较输出
  for (int i = window + 10; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  remove(checkpoint_file_path.c_str());
}

// TsFilterTopRatioOp的检查点测试
TEST(Checkpoint, TsFilterTopRatioOp)
{
  // 创建TsFilterTopRatioOp表达式，使用open和close数据
  double ratio = 0.2;  // 过滤前20%的数据
  std::string expression = "ts_filter_top_ratio(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 添加一些NaN值以测试边缘情况
  for (int i = 0; i < timestamp; i += 7) {
    for (int j = 0; j < nstock; j += 5) {
      open(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  for (int i = 0; i < timestamp; i += 9) {
    for (int j = 0; j < nstock; j += 6) {
      close(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_filter_top_ratio_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      // 在处理一半数据后保存检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      // 对比原始树和从检查点恢复的树的输出
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "在时间戳 " << i << "，股票 " << j << " 的输出不匹配";
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

// 增加多检查点测试，验证多次保存和加载检查点的情况
TEST(Checkpoint, TsFilterTopRatioOpMultiCheckpoint)
{
  double ratio = 0.2;
  std::string expression = "ts_filter_top_ratio(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_filter_top_ratio_multi_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      // 第一个检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      // 第二个检查点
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

// 测试特殊数据模式下的TsFilterTopRatioOp
TEST(Checkpoint, TsFilterTopRatioOpSpecialCases)
{
  double ratio = 0.2;
  std::string expression = "ts_filter_top_ratio(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 特殊情况1: 恒定值
  for (int i = 0; i < timestamp; i++) {
    close(i, 0) = 10.0;
    open(i, 0) = 5.0;
  }

  // 特殊情况2: 单调递增
  for (int i = 0; i < timestamp; i++) {
    close(i, 1) = i;
  }

  // 特殊情况3: 交替NaN值
  for (int i = 0; i < timestamp; i++) {
    if (i % 2 == 0) {
      close(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
    if (i % 3 == 0) {
      open(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_filter_top_ratio_special_cases";

  // 确保处理足够多数据以填满窗口
  for (int i = 0; i < window + 10; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 保存检查点并加载
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理并比较输出
  for (int i = window + 10; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  remove(checkpoint_file_path.c_str());
}

// TsFilterBotRatioOp的检查点测试
TEST(Checkpoint, TsFilterBotRatioOp)
{
  // 创建TsFilterBotRatioOp表达式，使用open和close数据
  double ratio = 0.2;  // 过滤底部20%的数据
  std::string expression = "ts_filter_bot_ratio(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 添加一些NaN值以测试边缘情况
  for (int i = 0; i < timestamp; i += 7) {
    for (int j = 0; j < nstock; j += 5) {
      open(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  for (int i = 0; i < timestamp; i += 9) {
    for (int j = 0; j < nstock; j += 6) {
      close(i, j) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_filter_bot_ratio_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      // 在处理一半数据后保存检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      // 对比原始树和从检查点恢复的树的输出
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "在时间戳 " << i << "，股票 " << j << " 的输出不匹配";
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

// 增加多检查点测试，验证多次保存和加载检查点的情况
TEST(Checkpoint, TsFilterBotRatioOpMultiCheckpoint)
{
  double ratio = 0.2;
  std::string expression = "ts_filter_bot_ratio(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_filter_bot_ratio_multi_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      // 第一个检查点
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]));
      }
    } else if (i == 2 * timestamp / 3) {
      // 第二个检查点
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

// 测试特殊数据模式下的TsFilterBotRatioOp
TEST(Checkpoint, TsFilterBotRatioOpSpecialCases)
{
  double ratio = 0.2;
  std::string expression = "ts_filter_bot_ratio(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);

  // 特殊情况1: 恒定值
  for (int i = 0; i < timestamp; i++) {
    close(i, 0) = 10.0;
    open(i, 0) = 5.0;
  }

  // 特殊情况2: 单调递减 (与top相反，测试递减序列)
  for (int i = 0; i < timestamp; i++) {
    close(i, 1) = timestamp - i;
  }

  // 特殊情况3: 交替NaN值
  for (int i = 0; i < timestamp; i++) {
    if (i % 2 == 0) {
      close(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
    if (i % 3 == 0) {
      open(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./ts_filter_bot_ratio_special_cases";

  // 确保处理足够多数据以填满窗口
  for (int i = 0; i < window + 10; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 保存检查点并加载
  tree.SaveCheckpoint(checkpoint_file_path);
  new_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理并比较输出
  for (int i = window + 10; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};
    auto output = ExecuteTree(tree, values);
    auto new_output = ExecuteTree(new_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(output[j], new_output[j]))
          << "输出不匹配，时间戳=" << i << ", 股票=" << j;
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, ComplexNestedExpressionWithTopkBotk)
{
  // 创建一个包含嵌套 topk_mean 和 botk_mean 的复杂表达式
  std::string expression = "divide(subtract(ts_topk_mean(@open, @close, " +
      std::to_string(window) +
      ", 0.3), "
      "ts_botk_mean(@close, @high, " +
      std::to_string(window) +
      ", 0.3)), "
      "ts_std(ts_ema(@volume, " +
      std::to_string(window / 2) + "), " + std::to_string(window) + "))";

  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, nstock}, 0, 2);
  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);
  TestMatrix volume =
      test_support::random::randn({timestamp, nstock}, 5, 2);

  // 确保所有volume值都为正
  for (int i = 0; i < timestamp; i++) {
    for (int j = 0; j < nstock; j++) {
      volume(i, j) = std::abs(volume(i, j)) + 1.0;
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./complex_topk_botk_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())},
        {"high", test_support::view(high, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};

    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 3) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > timestamp / 3 && i < 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "输出不匹配，时间戳=" << i << ", 股票=" << j;
      }
    } else if (i == 2 * timestamp / 3) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    } else if (i > 2 * timestamp / 3) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "输出不匹配，时间戳=" << i << ", 股票=" << j;
      }
    }
  }

  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, MultiWindowSizesTopkBotkTest)
{
  // 测试多种窗口大小
  std::vector<int> test_windows = {5, 10, 30, 50, 100};

  for (int test_window : test_windows) {
    // 比例设置为0.5，表示取前/后一半的数据
    double ratio = 0.5;

    std::string expression = "ts_topk_mean(@open, @close, " +
        std::to_string(test_window) + ", " + std::to_string(ratio) + ")";
    TestExecutorAdapter tree(nstock);
    BuildTree(tree, expression);

    // 生成随机测试数据
    TestMatrix open =
        test_support::random::randn({timestamp, nstock}, 0, 1);
    TestMatrix close =
        test_support::random::randn({timestamp, nstock}, 0, 2);

    TestExecutorAdapter new_tree(nstock);
    BuildTree(new_tree, expression);
    std::string checkpoint_file_path =
        "./window_size_" + std::to_string(test_window) + "_checkpoint";

    // 确保数据点足够多
    int process_length = std::max(timestamp, test_window * 3);

    for (int i = 0; i < process_length; i++) {
      // 循环使用数据
      int data_idx = i % timestamp;

      std::unordered_map<std::string, std::span<const double>> values{
          {"open", test_support::view(open, data_idx, test_support::all())},
          {"close", test_support::view(close, data_idx, test_support::all())}};

      auto output = ExecuteTree(tree, values);

      if (i == test_window + 10) {  // 确保窗口已填满
        tree.SaveCheckpoint(checkpoint_file_path);
        new_tree.LoadCheckpoint(checkpoint_file_path);
      }

      if (i > test_window + 10) {
        auto new_output = ExecuteTree(new_tree, values);
        for (int j = 0; j < nstock; j++) {
          EXPECT_TRUE(AreEqual(output[j], new_output[j]))
              << "Window size " << test_window << " 输出不匹配，时间戳=" << i
              << ", 股票=" << j;
        }
      }
    }

    remove(checkpoint_file_path.c_str());

    // 对botk进行同样的测试
    TestExecutorAdapter botk_tree(nstock);
    BuildTree(botk_tree, expression);
    std::string botk_expression = "ts_botk_mean(@open, @close, " +
        std::to_string(test_window) + ", " + std::to_string(ratio) + ")";

    TestExecutorAdapter new_botk_tree(nstock);
    BuildTree(new_botk_tree, expression);
    std::string botk_checkpoint_file_path =
        "./window_size_botk_" + std::to_string(test_window) + "_checkpoint";

    for (int i = 0; i < process_length; i++) {
      int data_idx = i % timestamp;

      std::unordered_map<std::string, std::span<const double>> values{
          {"open", test_support::view(open, data_idx, test_support::all())},
          {"close", test_support::view(close, data_idx, test_support::all())}};

      auto output = ExecuteTree(botk_tree, values);

      if (i == test_window + 10) {
        botk_tree.SaveCheckpoint(botk_checkpoint_file_path);
        new_botk_tree.LoadCheckpoint(botk_checkpoint_file_path);
      }

      if (i > test_window + 10) {
        auto new_output = ExecuteTree(new_botk_tree, values);
        for (int j = 0; j < nstock; j++) {
          EXPECT_TRUE(AreEqual(output[j], new_output[j]))
              << "Window size " << test_window << " 输出不匹配，时间戳=" << i
              << ", 股票=" << j;
        }
      }
    }

    remove(botk_checkpoint_file_path.c_str());
  }
}

TEST(Checkpoint, DifferentDistributionsTopkBotkTest)
{
  // 使用标准窗口和比例
  std::string expression =
      "ts_topk_mean(@open, @close, " + std::to_string(window) + ", 0.3)";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成各种分布的测试数据
  TestMatrix open(timestamp, nstock);
  TestMatrix close(timestamp, nstock);

  // 分组：为不同股票设置不同数据分布
  // 组1: 正态分布
  for (int i = 0; i < timestamp; i++) {
    for (int j = 0; j < nstock / 4; j++) {
      open(i, j) = test_support::random::normal_scalar();
      close(i, j) = test_support::random::normal_scalar();
    }
  }

  // 组2: 均匀分布
  for (int i = 0; i < timestamp; i++) {
    for (int j = nstock / 4; j < nstock / 2; j++) {
      open(i, j) = test_support::random::uniform_scalar();
      close(i, j) = test_support::random::uniform_scalar();
    }
  }

  // 组3: 指数分布
  for (int i = 0; i < timestamp; i++) {
    for (int j = nstock / 2; j < 3 * nstock / 4; j++) {
      // 模拟指数分布 -log(1-U)，U为均匀分布
      double u1 = test_support::random::uniform_scalar();
      double u2 = test_support::random::uniform_scalar();
      if (u1 > 0.01) open(i, j) = -std::log(1 - u1);
      if (u2 > 0.01) close(i, j) = -std::log(1 - u2);
    }
  }

  // 组4: 混合分布与极值
  for (int i = 0; i < timestamp; i++) {
    for (int j = 3 * nstock / 4; j < nstock; j++) {
      // 混合各种分布和极端值
      if (i % 10 == 0) {
        open(i, j) = 100.0;  // 极大值
        close(i, j) = -100.0;  // 极小值
      } else if (i % 7 == 0) {
        open(i, j) = std::numeric_limits<double>::quiet_NaN();  // NaN
        close(i, j) = test_support::random::normal_scalar();
      } else {
        open(i, j) = test_support::random::normal_scalar() * 10;  // 放大的正态分布
        close(i, j) = test_support::random::uniform_scalar() * 5;  // 放大的均匀分布
      }
    }
  }

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./mixed_distributions_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, values);

    if (i == timestamp / 2) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "输出不匹配，时间戳=" << i << ", 股票=" << j;
      }
    }
  }

  remove(checkpoint_file_path.c_str());

  // 对botk进行同样的测试
  std::string botk_expression =
      "ts_botk_mean(@open, @close, " + std::to_string(window) + ", 0.3)";
  TestExecutorAdapter botk_tree(nstock);
  BuildTree(botk_tree, botk_expression);

  TestExecutorAdapter new_botk_tree(nstock);
  BuildTree(new_botk_tree, botk_expression);
  std::string botk_checkpoint_file_path =
      "./mixed_distributions_botk_checkpoint";

  for (int i = 0; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(botk_tree, values);

    if (i == timestamp / 2) {
      botk_tree.SaveCheckpoint(botk_checkpoint_file_path);
      new_botk_tree.LoadCheckpoint(botk_checkpoint_file_path);
    }

    if (i > timestamp / 2) {
      auto new_output = ExecuteTree(new_botk_tree, values);
      for (int j = 0; j < nstock; j++) {
        EXPECT_TRUE(AreEqual(output[j], new_output[j]))
            << "输出不匹配，时间戳=" << i << ", 股票=" << j;
      }
    }
  }

  remove(botk_checkpoint_file_path.c_str());
}
TEST(Checkpoint, StabilityStressTest)
{
  // 使用更大的时间窗口
  int stress_timestamp = 10000;
  int stress_window = 100;
  double ratio = 0.4;

  std::string expression = "ts_topk_mean(@open, @close, " +
      std::to_string(stress_window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  // 生成随机测试数据
  TestMatrix open =
      test_support::random::randn({stress_timestamp, nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({stress_timestamp, nstock}, 0, 2);

  TestExecutorAdapter new_tree(nstock);
  BuildTree(new_tree, expression);
  std::string checkpoint_file_path = "./stability_stress_test_checkpoint";

  // 每1000个时间点保存一次检查点
  int checkpoint_interval = 1000;

  for (int i = 0; i < stress_timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(tree, values);

    // 定期保存检查点并加载
    if (i > stress_window && i % checkpoint_interval == 0) {
      tree.SaveCheckpoint(checkpoint_file_path);
      new_tree.LoadCheckpoint(checkpoint_file_path);

      // 运行一段时间后比较输出
      for (int k = 1; k <= 100; k++) {
        if (i + k >= stress_timestamp) break;

        std::unordered_map<std::string, std::span<const double>> next_values{
            {"open", test_support::view(open, i + k, test_support::all())},
            {"close", test_support::view(close, i + k, test_support::all())}};

        auto original_output = ExecuteTree(tree, next_values);
        auto loaded_output = ExecuteTree(new_tree, next_values);

        for (int j = 0; j < nstock; j++) {
          EXPECT_TRUE(AreEqual(original_output[j], loaded_output[j]))
              << "压力测试输出不匹配，检查点后第" << k
              << "个时间点, 股票=" << j;
        }
      }

      // 跳过已经比较过的时间点
      i += 100;
    }
  }

  remove(checkpoint_file_path.c_str());

  // 对botk进行类似测试但使用不同的参数
  std::string botk_expression = "ts_botk_mean(@open, @close, " +
      std::to_string(stress_window) + ", " + std::to_string(ratio) + ")";
  TestExecutorAdapter botk_tree(nstock);
  BuildTree(botk_tree, botk_expression);
  TestExecutorAdapter new_botk_tree(nstock);
  BuildTree(new_botk_tree, botk_expression);
  std::string botk_checkpoint_file_path =
      "./stability_stress_test_botk_checkpoint";

  // 对botk每1500个时间点保存一次检查点，以便测试不同的保存频率
  int botk_checkpoint_interval = 1500;

  for (int i = 0; i < stress_timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    auto output = ExecuteTree(botk_tree, values);

    if (i > stress_window && i % botk_checkpoint_interval == 0) {
      botk_tree.SaveCheckpoint(botk_checkpoint_file_path);
      new_botk_tree.LoadCheckpoint(botk_checkpoint_file_path);

      for (int k = 1; k <= 100; k++) {
        if (i + k >= stress_timestamp) break;

        std::unordered_map<std::string, std::span<const double>> next_values{
            {"open", test_support::view(open, i + k, test_support::all())},
            {"close", test_support::view(close, i + k, test_support::all())}};

        auto original_output = ExecuteTree(botk_tree, next_values);
        auto loaded_output = ExecuteTree(new_botk_tree, next_values);

        for (int j = 0; j < nstock; j++) {
          EXPECT_TRUE(AreEqual(original_output[j], loaded_output[j]))
              << "Botk压力测试输出不匹配，检查点后第" << k
              << "个时间点, 股票=" << j;
        }
      }

      i += 100;
    }
  }

  remove(botk_checkpoint_file_path.c_str());
}
// ...existing code...

TEST(Checkpoint, FileStorageStockExpansionTest)
{
  // 测试通过文件存储方式进行股票扩充的检查点功能
  int initial_nstock = 30;
  int expanded_nstock = 60;

  // 创建足够大的测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, expanded_nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, expanded_nstock}, 0, 2);

  std::string expression = "ts_mean(@open, " + std::to_string(window) + ")";
  std::string checkpoint_file_path = "./stock_expansion_checkpoint.bin";

  // 第一阶段：使用初始股票数量
  TestExecutorAdapter initial_tree(initial_nstock);
  BuildTree(initial_tree, expression);

  int checkpoint_point = timestamp / 2;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(initial_tree, values);
  }

  // 保存检查点到文件
  initial_tree.SaveCheckpoint(checkpoint_file_path);

  // 第二阶段：创建扩展股票数量的新树并从文件加载检查点
  TestExecutorAdapter expanded_tree(expanded_nstock);
  BuildTree(expanded_tree, expression);
  expanded_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理数据并验证结果
  for (int i = checkpoint_point; i < timestamp; i++) {
    // 原始树使用初始股票数量
    std::unordered_map<std::string, std::span<const double>> initial_values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};

    // 扩展树使用完整股票数量
    std::unordered_map<std::string, std::span<const double>> expanded_values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto initial_output = ExecuteTree(initial_tree, initial_values);
    auto expanded_output = ExecuteTree(expanded_tree, expanded_values);

    // 验证重叠部分的输出一致
    ASSERT_EQ(initial_output.size(), initial_nstock);
    ASSERT_EQ(expanded_output.size(), expanded_nstock);

    for (int j = 0; j < initial_nstock; j++) {
      EXPECT_TRUE(AreEqual(initial_output[j], expanded_output[j]))
          << "股票扩充测试输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }

  // 清理临时文件
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, FileStorageMultipleStockExpansionTest)
{
  // 测试多次股票扩充的文件存储检查点功能
  int stage1_nstock = 20;
  int stage2_nstock = 50;
  int stage3_nstock = 100;

  // 创建足够大的测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, stage3_nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, stage3_nstock}, 0, 2);

  std::string expression = "ts_std(@close, " + std::to_string(window) + ")";
  std::string checkpoint1_path = "./multi_expansion_checkpoint1.bin";
  std::string checkpoint2_path = "./multi_expansion_checkpoint2.bin";

  // === 第一阶段：初始股票数量 ===
  TestExecutorAdapter stage1_tree(stage1_nstock);
  BuildTree(stage1_tree, expression);

  int stage1_end = timestamp / 3;
  for (int i = 0; i < stage1_end; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"close", test_support::view(close, i, test_support::range(0, stage1_nstock))}};
    ExecuteTree(stage1_tree, values);
  }

  // 保存第一阶段检查点
  stage1_tree.SaveCheckpoint(checkpoint1_path);

  // === 第二阶段：扩展到中等股票数量 ===
  TestExecutorAdapter stage2_tree(stage2_nstock);
  BuildTree(stage2_tree, expression);
  stage2_tree.LoadCheckpoint(checkpoint1_path);

  int stage2_end = timestamp * 2 / 3;
  for (int i = stage1_end; i < stage2_end; i++) {
    std::unordered_map<std::string, std::span<const double>> stage1_values{
        {"close", test_support::view(close, i, test_support::range(0, stage1_nstock))}};

    std::unordered_map<std::string, std::span<const double>> stage2_values{
        {"close", test_support::view(close, i, test_support::range(0, stage2_nstock))}};

    auto stage1_output = ExecuteTree(stage1_tree, stage1_values);
    auto stage2_output = ExecuteTree(stage2_tree, stage2_values);

    // 验证重叠部分一致
    for (int j = 0; j < stage1_nstock; j++) {
      EXPECT_TRUE(AreEqual(stage1_output[j], stage2_output[j]))
          << "第二阶段扩展失败，时间点 " << i << "，股票 " << j;
    }
  }

  // 保存第二阶段检查点
  stage2_tree.SaveCheckpoint(checkpoint2_path);

  // === 第三阶段：扩展到最大股票数量 ===
  TestExecutorAdapter stage3_tree(stage3_nstock);
  BuildTree(stage3_tree, expression);
  stage3_tree.LoadCheckpoint(checkpoint2_path);

  // 最终阶段测试
  for (int i = stage2_end; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> stage1_values{
        {"close", test_support::view(close, i, test_support::range(0, stage1_nstock))}};

    std::unordered_map<std::string, std::span<const double>> stage2_values{
        {"close", test_support::view(close, i, test_support::range(0, stage2_nstock))}};

    std::unordered_map<std::string, std::span<const double>> stage3_values{
        {"close", test_support::view(close, i, test_support::all())}};

    auto stage1_output = ExecuteTree(stage1_tree, stage1_values);
    auto stage2_output = ExecuteTree(stage2_tree, stage2_values);
    auto stage3_output = ExecuteTree(stage3_tree, stage3_values);

    // 验证所有重叠部分一致
    for (int j = 0; j < stage1_nstock; j++) {
      EXPECT_TRUE(AreEqual(stage1_output[j], stage2_output[j]))
          << "第三阶段测试失败(1vs2)，时间点 " << i << "，股票 " << j;
      EXPECT_TRUE(AreEqual(stage1_output[j], stage3_output[j]))
          << "第三阶段测试失败(1vs3)，时间点 " << i << "，股票 " << j;
    }

    for (int j = stage1_nstock; j < stage2_nstock; j++) {
      EXPECT_TRUE(AreEqual(stage2_output[j], stage3_output[j]))
          << "第三阶段测试失败(2vs3)，时间点 " << i << "，股票 " << j;
    }
  }

  // 清理临时文件
  remove(checkpoint1_path.c_str());
  remove(checkpoint2_path.c_str());
}

TEST(Checkpoint, FileStorageComplexExpressionStockExpansionTest)
{
  // 测试复杂表达式在股票扩充时的文件存储检查点功能
  int small_nstock = 25;
  int large_nstock = 75;

  // 创建多个输入数据
  TestMatrix open =
      test_support::random::randn({timestamp, large_nstock}, 0, 1);
  TestMatrix high =
      test_support::random::randn({timestamp, large_nstock}, 0, 3);
  TestMatrix low =
      test_support::random::randn({timestamp, large_nstock}, 0, 1);

  // 复杂嵌套表达式
  std::string expression = "ts_mean(ts_filter_up(@high, ts_ema(@low, " +
      std::to_string(window) + "), " + std::to_string(window) + "), " +
      std::to_string(window) + ")";

  std::string checkpoint_file_path = "./complex_expression_expansion.bin";

  // 创建小规模树并处理数据
  TestExecutorAdapter small_tree(small_nstock);
  BuildTree(small_tree, expression);

  int checkpoint_point = timestamp / 2;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::range(0, small_nstock))},
        {"high", test_support::view(high, i, test_support::range(0, small_nstock))},
        {"low", test_support::view(low, i, test_support::range(0, small_nstock))}};
    ExecuteTree(small_tree, values);
  }

  // 保存检查点
  small_tree.SaveCheckpoint(checkpoint_file_path);

  // 创建大规模树并加载检查点
  TestExecutorAdapter large_tree(large_nstock);
  BuildTree(large_tree, expression);
  large_tree.LoadCheckpoint(checkpoint_file_path);

  // 继续处理并验证
  for (int i = checkpoint_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> small_values{
        {"open", test_support::view(open, i, test_support::range(0, small_nstock))},
        {"high", test_support::view(high, i, test_support::range(0, small_nstock))},
        {"low", test_support::view(low, i, test_support::range(0, small_nstock))}};

    std::unordered_map<std::string, std::span<const double>> large_values{
        {"open", test_support::view(open, i, test_support::all())},
        {"high", test_support::view(high, i, test_support::all())},
        {"low", test_support::view(low, i, test_support::all())}};

    auto small_output = ExecuteTree(small_tree, small_values);
    auto large_output = ExecuteTree(large_tree, large_values);

    // 验证重叠部分一致
    for (int j = 0; j < small_nstock; j++) {
      EXPECT_TRUE(AreEqual(small_output[j], large_output[j]))
          << "复杂表达式扩展测试失败，时间点 " << i << "，股票 " << j;
    }
  }

  // 清理临时文件
  remove(checkpoint_file_path.c_str());
}

TEST(Checkpoint, FileStorageTopkBotkStockExpansionTest)
{
  // 测试topk/botk操作符在股票扩充时的文件存储检查点功能
  int initial_nstock = 40;
  int expanded_nstock = 80;

  TestMatrix open =
      test_support::random::randn({timestamp, expanded_nstock}, 0, 1);
  TestMatrix close =
      test_support::random::randn({timestamp, expanded_nstock}, 0, 2);

  double ratio = 0.3;
  std::string topk_expression = "ts_topk_mean(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  std::string botk_expression = "ts_botk_mean(@open, @close, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";

  std::string topk_checkpoint_path = "./topk_expansion_checkpoint.bin";
  std::string botk_checkpoint_path = "./botk_expansion_checkpoint.bin";

  // === 测试TsTopkMean ===
  TestExecutorAdapter topk_initial_tree(initial_nstock);
  BuildTree(topk_initial_tree, topk_expression);

  int checkpoint_point = timestamp / 2;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))},
        {"close", test_support::view(close, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(topk_initial_tree, values);
  }

  // 保存topk检查点
  topk_initial_tree.SaveCheckpoint(topk_checkpoint_path);

  // 创建扩展的topk树
  TestExecutorAdapter topk_expanded_tree(expanded_nstock);
  BuildTree(topk_expanded_tree, topk_expression);
  topk_expanded_tree.LoadCheckpoint(topk_checkpoint_path);

  // === 测试TsBotkMean ===
  TestExecutorAdapter botk_initial_tree(initial_nstock);
  BuildTree(botk_initial_tree, botk_expression);

  // 重新处理数据用于botk
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))},
        {"close", test_support::view(close, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(botk_initial_tree, values);
  }

  // 保存botk检查点
  botk_initial_tree.SaveCheckpoint(botk_checkpoint_path);

  // 创建扩展的botk树
  TestExecutorAdapter botk_expanded_tree(expanded_nstock);
  BuildTree(botk_expanded_tree, botk_expression);
  botk_expanded_tree.LoadCheckpoint(botk_checkpoint_path);

  // 继续处理并验证两种操作符
  for (int i = checkpoint_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> initial_values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))},
        {"close", test_support::view(close, i, test_support::range(0, initial_nstock))}};

    std::unordered_map<std::string, std::span<const double>> expanded_values{
        {"open", test_support::view(open, i, test_support::all())},
        {"close", test_support::view(close, i, test_support::all())}};

    // 测试topk
    auto topk_initial_output = ExecuteTree(topk_initial_tree, initial_values);
    auto topk_expanded_output =
        ExecuteTree(topk_expanded_tree, expanded_values);

    // 测试botk
    auto botk_initial_output = ExecuteTree(botk_initial_tree, initial_values);
    auto botk_expanded_output =
        ExecuteTree(botk_expanded_tree, expanded_values);

    // 验证topk重叠部分
    for (int j = 0; j < initial_nstock; j++) {
      EXPECT_TRUE(AreEqual(topk_initial_output[j], topk_expanded_output[j]))
          << "TopkMean扩展测试失败，时间点 " << i << "，股票 " << j;
    }

    // 验证botk重叠部分
    for (int j = 0; j < initial_nstock; j++) {
      EXPECT_TRUE(AreEqual(botk_initial_output[j], botk_expanded_output[j]))
          << "BotkMean扩展测试失败，时间点 " << i << "，股票 " << j;
    }
  }

  // 清理临时文件
  remove(topk_checkpoint_path.c_str());
  remove(botk_checkpoint_path.c_str());
}
