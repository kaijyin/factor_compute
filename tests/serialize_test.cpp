#include <cassert>
#include <cstdio>
#include <gtest/gtest.h>
#include <unordered_map>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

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
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_mean(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};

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
TEST(Serialize, ComplexOperatorTree)
{
  // 创建一个更复杂的表达式
  std::string expression = "ts_mean(ts_ema(ts_std(@open, " +
      std::to_string(window) + "), " + std::to_string(window) + "), " +
      std::to_string(window) + ")";

  // 生成测试数据
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  // 创建原始树并处理一部分数据
  TestExecutorAdapter tree(nstock);
  BuildTree(tree, expression);

  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "复杂树输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}

TEST(Serialize, RobustnessTest)
{
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";

  // 生成包含一些特殊模式的数据
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};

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
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_max(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};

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

TEST(Serialize, TsRankOp)
{
  // 创建测试所需的数据
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

  // 创建第一个 TestExecutorAdapter 实例
  TestExecutorAdapter tree(nstock);
  std::string expression = "ts_rank(@open, " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  // 运行一半的时间点来填充树的内部状态
  int halfway_point = timestamp / 2;
  for (int i = 0; i < halfway_point; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};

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
  xt::xtensor<double, 2> open =
      xt::random::randn<double>({timestamp, nstock}, 0, 1);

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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"open", xt::view(open, i, xt::all())}};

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
  xt::xtensor<double, 2> price =
      xt::random::randn<double>({timestamp, nstock}, 10, 5);
  xt::xtensor<double, 2> volume =
      xt::random::randn<double>({timestamp, nstock}, 100, 50);

  TestExecutorAdapter tree(nstock);
  // 复杂表达式：结合rank、max和topk_mean
  std::string expression = "ts_rank(ts_max(@price, " + std::to_string(window) +
      "), " + std::to_string(window) + ")";
  BuildTree(tree, expression);

  int checkpoint_point = timestamp / 3;
  for (int i = 0; i < checkpoint_point; i++) {
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"price", xt::view(price, i, xt::all())},
        {"volume", xt::view(volume, i, xt::all())}};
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
    std::unordered_map<std::string, xt::xtensor<double, 1>> values{
        {"price", xt::view(price, i, xt::all())},
        {"volume", xt::view(volume, i, xt::all())}};

    auto original_output = ExecuteTree(tree, values);
    auto restored_output = ExecuteTree(restored_tree, values);

    for (int j = 0; j < nstock; j++) {
      EXPECT_TRUE(AreEqual(original_output[j], restored_output[j]))
          << "组合操作符测试输出不匹配，时间点 " << i << "，股票 " << j;
    }
  }
}
