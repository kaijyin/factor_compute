#include <cassert>
#include <cstdio>
#include <gtest/gtest.h>
#include <unordered_map>

#include "Checkpoint.hpp"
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

TEST(Serialize, TsMeanOp)
{
  // 创建测试所需的数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_mean(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 使用Checkpoint序列化TestExecutorAdapter
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新的TestExecutorAdapter实例并反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);  // 需要先创建相同的树结构
  {
    ss->seekg(0);  // 重置流位置
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续为两个树提供相同的输入数据，并比较输出
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    // 验证两个树的输出一致
    ASSERT_EQ(original_output.size(), restored_output.size());
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, ExpandingNstockTest)
{
  // 定义初始股票数量和扩展后的股票数量
  int initial_nstock = 50;
  int expanded_nstock = 100;  // 扩大的股票数量

  // 创建测试所需的数据
  // 注意：数据维度应足够大以适应扩展后的股票数量
  TestMatrix open =
      test_support::random::randn({timestamp, expanded_nstock}, 0, 1);

  // 创建使用初始股票数量的 TestExecutorAdapter 实例
  TestExecutorAdapter tree(initial_nstock);
  std::string expression = "ts_mean(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一段时间来填充树的内部状态，但只使用初始股票数量的数据
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    // 提取初始股票数量的数据
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(tree, values);
  }

  // 保存最后一次更新的输出结果，用于后续比较
  std::unordered_map<std::string, std::span<const double>> last_values{
      {"open",
       test_support::view(open, halfway_point - 1, test_support::range(0, initial_nstock))}};
  auto last_output_original = ExecuteTree(tree, last_values);

  // 使用Checkpoint序列化TestExecutorAdapter
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建扩展股票数量的新TestExecutorAdapter实例并反序列化
  TestExecutorAdapter expanded_tree(expanded_nstock);
  BuildTree(expanded_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(expanded_tree);
  }

  // 继续为两个树提供相同的输入数据，但扩展树接收更多股票数据
  for (int i = halfway_point; i < timestamp; i++) {
    // 原始树仍使用初始股票数量
    std::unordered_map<std::string, std::span<const double>> values_original{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};

    // 扩展树使用全部扩展股票数量
    std::unordered_map<std::string, std::span<const double>> values_expanded{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values_original);
    auto expanded_output = ExecuteTree(expanded_tree, values_expanded);

    // 验证两个树在重叠股票部分的输出一致
    ASSERT_EQ(original_output.size(), initial_nstock);
    ASSERT_EQ(expanded_output.size(), expanded_nstock);

    for (int j = 0; j < initial_nstock; j++) {
      ASSERT_TRUE(AreEqual(original_output[j], expanded_output[j]))
          << "输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, MultipleExpansionTest)
{
  // 测试多次扩展股票数量的情况
  int initial_nstock = 30;
  int middle_nstock = 60;
  int final_nstock = 120;

  // 创建足够大的测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, final_nstock}, 0, 1);

  // 表达式使用多个操作符以测试复杂情况
  std::string expression = "ts_ema(ts_std(@open, " + std::to_string(window) +
      "), " + std::to_string(window) + ")";

  // 第一阶段：创建初始树并更新
  TestExecutorAdapter initial_tree(initial_nstock);
  BuildTree(initial_tree, expression);

  int first_point = timestamp / 4;
  for (int i = 0; i < first_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(initial_tree, values);
  }

  // 第一次序列化
  std::shared_ptr<std::stringstream> ss1 =
      std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss1);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(initial_tree);
  }

  // 第二阶段：创建中等大小的树并反序列化
  TestExecutorAdapter middle_tree(middle_nstock);
  BuildTree(middle_tree, expression);
  {
    ss1->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss1);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(middle_tree);
  }

  // 继续更新中等大小的树
  int second_point = timestamp / 2;
  for (int i = first_point; i < second_point; i++) {
    // 初始树继续接收原始数量的股票数据
    std::unordered_map<std::string, std::span<const double>> initial_values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(initial_tree, initial_values);

    // 中等树接收更大数量的股票数据
    std::unordered_map<std::string, std::span<const double>> middle_values{
        {"open", test_support::view(open, i, test_support::range(0, middle_nstock))}};
    ExecuteTree(middle_tree, middle_values);
  }

  // 第二次序列化
  std::shared_ptr<std::stringstream> ss2 =
      std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss2);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(middle_tree);
  }

  // 第三阶段：创建最终大小的树并反序列化
  TestExecutorAdapter final_tree(final_nstock);
  BuildTree(final_tree, expression);
  {
    ss2->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss2);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(final_tree);
  }

  // 继续处理并验证结果
  for (int i = second_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> initial_values{
        {"open", test_support::view(open, i, test_support::range(0, initial_nstock))}};
    auto initial_output = ExecuteTree(initial_tree, initial_values);

    std::unordered_map<std::string, std::span<const double>> middle_values{
        {"open", test_support::view(open, i, test_support::range(0, middle_nstock))}};
    auto middle_output = ExecuteTree(middle_tree, middle_values);

    std::unordered_map<std::string, std::span<const double>> final_values{
        {"open", test_support::view(open, i, test_support::range(0, final_nstock))}};
    auto final_output = ExecuteTree(final_tree, final_values);

    // 验证所有重叠部分的结果一致
    for (int j = 0; j < initial_nstock; j++) {
      ASSERT_TRUE(AreEqual(initial_output[j], middle_output[j]))
          << "初始与中等树输出不匹配，时间点 " << i << "，股票 " << j;
      ASSERT_TRUE(AreEqual(initial_output[j], final_output[j]))
          << "初始与最终树输出不匹配，时间点 " << i << "，股票 " << j;
    }

    // 验证中等与最终树的中间部分一致
    for (int j = initial_nstock; j < middle_nstock; j++) {
      ASSERT_TRUE(AreEqual(middle_output[j], final_output[j]))
          << "中等与最终树输出不匹配，时间点 " << i << "，股票 " << j
          << " middle:" << middle_output[j] << " final:" << final_output[j];
    }
  }
}

TEST(Serialize, ComplexOperatorTree)
{
  // 创建一个更复杂的表达式
  std::string expression = "ts_mean(ts_ema(ts_std(@open, " +
      std::to_string(window) + "), " + std::to_string(window) + "), " +
      std::to_string(window) + ")";

  // 生成测试数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  // 创建原始树并处理一部分数据
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 使用Checkpoint序列化
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新树并反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续处理剩余数据并验证结果
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "复杂树输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, MultiInputTree)
{
  // 测试多输入操作符
  std::string expression = "ts_filter_up(@low, ts_ema(@high, " +
      std::to_string(window) + "), " + std::to_string(window) + ")";

  // 生成测试数据
  TestMatrix low =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix high =
      test_support::random::randn({timestamp, nstock}, 0, 3);

  // 创建原始树并处理一部分数据
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  int checkpoint_point = timestamp / 3;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"low", test_support::view(low, i, test_support::all())},
        {"high", test_support::view(high, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 序列化状态
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新树并恢复状态
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续处理并比较结果
  for (int i = checkpoint_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"low", test_support::view(low, i, test_support::all())},
        {"high", test_support::view(high, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "多输入树输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

// 测试包含NaN值和特殊情况
TEST(Serialize, RobustnessTest)
{
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";

  // 生成包含一些特殊模式的数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  // 添加一些特殊数据模式
  for (int i = 0; i < timestamp; i++) {
    // 恒定值
    open(i, 0) = 10.0;

    // 单调递增序列
    open(i, 1) = i;

    // 包含NaN值的序列
    if (i % 5 == 0) {
      open(i, 2) = std::numeric_limits<double>::quiet_NaN();
    }
  }

  // 创建原始树并处理一部分数据
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  int checkpoint_point = timestamp / 2;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 序列化状态
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新树并恢复状态
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续处理并比较结果
  for (int i = checkpoint_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "特殊数据测试输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, TsMaxOp)
{
  // 创建测试所需的数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_max(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 使用Checkpoint序列化TestExecutorAdapter
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新的TestExecutorAdapter实例并反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);  // 需要先创建相同的树结构
  {
    ss->seekg(0);  // 重置流位置
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续为两个树提供相同的输入数据，并比较输出
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    // 验证两个树的输出一致
    ASSERT_EQ(original_output.size(), restored_output.size());
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "TsMax输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, TsTopkMeanOp)
{
  // 创建测试所需的数据
  TestMatrix price =
      test_support::random::randn({timestamp, nstock}, 0, 1);
  TestMatrix volume =
      test_support::random::randn({timestamp, nstock}, 1, 2);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  double ratio = 0.3;  // 选择top 30%
  std::string expression = "ts_topk_mean(@price, @volume, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"price", test_support::view(price, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 使用Checkpoint序列化TestExecutorAdapter
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新的TestExecutorAdapter实例并反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续为两个树提供相同的输入数据，并比较输出
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"price", test_support::view(price, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    // 验证两个树的输出一致
    ASSERT_EQ(original_output.size(), restored_output.size());
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "TsTopkMean输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, TsRankOp)
{
  // 创建测试所需的数据
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 使用Checkpoint序列化TestExecutorAdapter
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 创建新的TestExecutorAdapter实例并反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续为两个树提供相同的输入数据，并比较输出
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    // 验证两个树的输出一致
    ASSERT_EQ(original_output.size(), restored_output.size());
    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "TsRank输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, TsRankWithNaNValues)
{
  // 测试TsRank在包含NaN值情况下的序列化
  TestMatrix open =
      test_support::random::randn({timestamp, nstock}, 0, 1);

  // 人为添加一些NaN值
  for (int i = 0; i < timestamp; i++) {
    if (i % 7 == 0) {  // 每7个时间点设置一些NaN值
      for (int j = 0; j < nstock; j += 3) {
        open(i, j) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 序列化
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续测试
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"open", test_support::view(open, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "TsRank NaN测试输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, CombinedOperatorsTest)
{
  // 测试组合使用这些操作符的复杂表达式
  TestMatrix price =
      test_support::random::randn({timestamp, nstock}, 10, 5);
  TestMatrix volume =
      test_support::random::randn({timestamp, nstock}, 100, 50);

  TestExecutorAdapter tree(nstock);
  // 复杂表达式：结合rank、max和topk_mean
  std::string expression = "ts_rank(ts_max(@price, " + std::to_string(window) +
      "), " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  int checkpoint_point = timestamp / 3;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"price", test_support::view(price, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};
    ExecuteTree(tree, values);
  }

  // 序列化
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 反序列化
  TestExecutorAdapter restored_tree(nstock);
  BuildTree(restored_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(restored_tree);
  }

  // 继续测试
  for (int i = checkpoint_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"price", test_support::view(price, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "组合操作符测试输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, TsTopkMeanExpandStockTest)
{
  // 测试TsTopkMean在股票数量扩展时的序列化
  int initial_nstock = 40;
  int expanded_nstock = 80;

  TestMatrix price =
      test_support::random::randn({timestamp, expanded_nstock}, 0, 1);
  TestMatrix volume =
      test_support::random::randn({timestamp, expanded_nstock}, 1, 2);

  TestExecutorAdapter tree(initial_nstock);
  double ratio = 0.25;
  std::string expression = "ts_topk_mean(@price, @volume, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";
  BuildTree(tree, expression);

  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"price", test_support::view(price, i, test_support::range(0, initial_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, initial_nstock))}};
    ExecuteTree(tree, values);
  }

  // 序列化
  std::shared_ptr<std::stringstream> ss = std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(tree);
  }

  // 用扩展的股票数量反序列化
  TestExecutorAdapter expanded_tree(expanded_nstock);
  BuildTree(expanded_tree, expression);
  {
    ss->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(expanded_tree);
  }

  // 继续测试
  for (int i = halfway_point; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values_original{
        {"price", test_support::view(price, i, test_support::range(0, initial_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, initial_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values_expanded{
        {"price", test_support::view(price, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};

    auto original_output = ExecuteTree(tree, values_original);
    auto expanded_output = ExecuteTree(expanded_tree, values_expanded);

    // 验证重叠部分一致
    for (int j = 0; j < initial_nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], expanded_output[j]))
          << "TsTopkMean扩展测试输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, TsTopkMeanMultipleExpansionTest)
{
  // 测试TsTopkMean在连续多次扩展股票数量时的序列化和状态保持
  int stage1_nstock = 20;  // 第一阶段股票数
  int stage2_nstock = 50;  // 第二阶段股票数
  int stage3_nstock = 100;  // 第三阶段股票数
  int stage4_nstock = 150;  // 第四阶段股票数

  // 创建足够大的测试数据以支持所有阶段
  TestMatrix price =
      test_support::random::randn({timestamp, stage4_nstock}, 10, 5);
  TestMatrix volume =
      test_support::random::randn({timestamp, stage4_nstock}, 100, 50);

  double ratio = 0.3;  // 选择top 30%
  std::string expression = "ts_topk_mean(@price, @volume, " +
      std::to_string(window) + ", " + std::to_string(ratio) + ")";

  // === 第一阶段：创建初始树 ===
  TestExecutorAdapter stage1_tree(stage1_nstock);
  BuildTree(stage1_tree, expression);

  int stage1_end = timestamp / 5;
  for (int i = 0; i < stage1_end; i++) {
    std::unordered_map<std::string, std::span<const double>> values{
        {"price", test_support::view(price, i, test_support::range(0, stage1_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage1_nstock))}};
    ExecuteTree(stage1_tree, values);
  }

  // 序列化第一阶段状态
  std::shared_ptr<std::stringstream> ss1 =
      std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss1);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(stage1_tree);
  }

  // === 第二阶段：扩展到50只股票 ===
  TestExecutorAdapter stage2_tree(stage2_nstock);
  BuildTree(stage2_tree, expression);
  {
    ss1->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss1);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(stage2_tree);
  }

  int stage2_end = timestamp * 2 / 5;
  for (int i = stage1_end; i < stage2_end; i++) {
    std::unordered_map<std::string, std::span<const double>> values1{
        {"price", test_support::view(price, i, test_support::range(0, stage1_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage1_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values2{
        {"price", test_support::view(price, i, test_support::range(0, stage2_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage2_nstock))}};

    auto output1 = ExecuteTree(stage1_tree, values1);
    auto output2 = ExecuteTree(stage2_tree, values2);

    // 验证重叠部分一致
    for (int j = 0; j < stage1_nstock; j++) {
      EXPECT_TRUE(AreEqual(output1[j], output2[j]))
          << "第二阶段扩展测试失败，时间点 " << i << "，股票 " << j
          << " stage1:" << output1[j] << " stage2:" << output2[j];
    }
  }

  // 序列化第二阶段状态
  std::shared_ptr<std::stringstream> ss2 =
      std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss2);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(stage2_tree);
  }

  // === 第三阶段：扩展到100只股票 ===
  TestExecutorAdapter stage3_tree(stage3_nstock);
  BuildTree(stage3_tree, expression);
  {
    ss2->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss2);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(stage3_tree);
  }

  int stage3_end = timestamp * 3 / 5;
  for (int i = stage2_end; i < stage3_end; i++) {
    std::unordered_map<std::string, std::span<const double>> values1{
        {"price", test_support::view(price, i, test_support::range(0, stage1_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage1_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values2{
        {"price", test_support::view(price, i, test_support::range(0, stage2_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage2_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values3{
        {"price", test_support::view(price, i, test_support::range(0, stage3_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage3_nstock))}};

    auto output1 = ExecuteTree(stage1_tree, values1);
    auto output2 = ExecuteTree(stage2_tree, values2);
    auto output3 = ExecuteTree(stage3_tree, values3);

    // 验证所有重叠部分一致
    for (int j = 0; j < stage1_nstock; j++) {
      EXPECT_TRUE(AreEqual(output1[j], output2[j]))
          << "第三阶段扩展测试失败(1vs2)，时间点 " << i << "，股票 " << j;
      EXPECT_TRUE(AreEqual(output1[j], output3[j]))
          << "第三阶段扩展测试失败(1vs3)，时间点 " << i << "，股票 " << j;
    }

    for (int j = stage1_nstock; j < stage2_nstock; j++) {
      EXPECT_TRUE(AreEqual(output2[j], output3[j]))
          << "第三阶段扩展测试失败(2vs3)，时间点 " << i << "，股票 " << j;
    }
  }

  // 序列化第三阶段状态
  std::shared_ptr<std::stringstream> ss3 =
      std::make_shared<std::stringstream>();
  {
    auto archive = std::make_shared<cereal::BinaryOutputArchive>(*ss3);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(stage3_tree);
  }

  // === 第四阶段：最终扩展到150只股票 ===
  TestExecutorAdapter stage4_tree(stage4_nstock);
  BuildTree(stage4_tree, expression);
  {
    ss3->seekg(0);
    auto archive = std::make_shared<cereal::BinaryInputArchive>(*ss3);
    auto g_ckpt = std::make_shared<Checkpoint>();
    g_ckpt->set_archive(archive);
    g_ckpt->ar(stage4_tree);
  }

  // 最终阶段测试
  for (int i = stage3_end; i < timestamp; i++) {
    std::unordered_map<std::string, std::span<const double>> values1{
        {"price", test_support::view(price, i, test_support::range(0, stage1_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage1_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values2{
        {"price", test_support::view(price, i, test_support::range(0, stage2_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage2_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values3{
        {"price", test_support::view(price, i, test_support::range(0, stage3_nstock))},
        {"volume", test_support::view(volume, i, test_support::range(0, stage3_nstock))}};

    std::unordered_map<std::string, std::span<const double>> values4{
        {"price", test_support::view(price, i, test_support::all())},
        {"volume", test_support::view(volume, i, test_support::all())}};

    auto output1 = ExecuteTree(stage1_tree, values1);
    auto output2 = ExecuteTree(stage2_tree, values2);
    auto output3 = ExecuteTree(stage3_tree, values3);
    auto output4 = ExecuteTree(stage4_tree, values4);

    // 验证所有重叠部分的一致性
    for (int j = 0; j < stage1_nstock; j++) {
      EXPECT_TRUE(AreEqual(output1[j], output2[j]))
          << "最终阶段测试失败(1vs2)，时间点 " << i << "，股票 " << j;
      EXPECT_TRUE(AreEqual(output1[j], output3[j]))
          << "最终阶段测试失败(1vs3)，时间点 " << i << "，股票 " << j;
      EXPECT_TRUE(AreEqual(output1[j], output4[j]))
          << "最终阶段测试失败(1vs4)，时间点 " << i << "，股票 " << j;
    }

    for (int j = stage1_nstock; j < stage2_nstock; j++) {
      EXPECT_TRUE(AreEqual(output2[j], output3[j]))
          << "最终阶段测试失败(2vs3)，时间点 " << i << "，股票 " << j;
      EXPECT_TRUE(AreEqual(output2[j], output4[j]))
          << "最终阶段测试失败(2vs4)，时间点 " << i << "，股票 " << j;
    }

    for (int j = stage2_nstock; j < stage3_nstock; j++) {
      EXPECT_TRUE(AreEqual(output3[j], output4[j]))
          << "最终阶段测试失败(3vs4)，时间点 " << i << "，股票 " << j;
    }

    // 验证最终状态的数据结构完整性
    EXPECT_EQ(output1.size(), stage1_nstock);
    EXPECT_EQ(output2.size(), stage2_nstock);
    EXPECT_EQ(output3.size(), stage3_nstock);
    EXPECT_EQ(output4.size(), stage4_nstock);
  }
}
