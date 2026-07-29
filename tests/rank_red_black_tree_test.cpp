#include "utils/rank_red_black_tree.h"

#include <algorithm>
#include <cereal/archives/binary.hpp>
#include <cereal/types/tuple.hpp>
#include <cereal/types/utility.hpp>
#include <cereal/types/vector.hpp>
#include <fstream>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <sstream>
#include <vector>

#include "executor_test_adapter.h"
#include "operators/baseoperator.h"

using namespace factor_compute;
// 基本功能测试 - 空树
TEST(RankRedBlackTreeTest, EmptyTree)
{
  RankRedBlackTree tree;

  EXPECT_TRUE(tree.empty());
  EXPECT_EQ(tree.size(), 0);

  // 空树中获取排名
  auto [less_than, equal_to] = tree.get_rank(5.0);
  EXPECT_EQ(less_than, 0);
  EXPECT_EQ(equal_to, 0);

  // 移除不存在的值不应导致崩溃
  EXPECT_NO_THROW(tree.remove(10.0));
  EXPECT_TRUE(tree.empty());
}

// 基本插入功能测试
TEST(RankRedBlackTreeTest, BasicInsert)
{
  RankRedBlackTree tree;

  tree.insert(5.0);
  EXPECT_FALSE(tree.empty());
  EXPECT_EQ(tree.size(), 1);

  auto [less_than, equal_to] = tree.get_rank(5.0);
  EXPECT_EQ(less_than, 0);
  EXPECT_EQ(equal_to, 1);

  tree.insert(3.0);
  EXPECT_EQ(tree.size(), 2);

  auto [less_than2, equal_to2] = tree.get_rank(5.0);
  EXPECT_EQ(less_than2, 1);  // 3.0 小于 5.0
  EXPECT_EQ(equal_to2, 1);

  auto [less_than3, equal_to3] = tree.get_rank(3.0);
  EXPECT_EQ(less_than3, 0);
  EXPECT_EQ(equal_to3, 1);
}

// 测试插入重复值
TEST(RankRedBlackTreeTest, InsertDuplicates)
{
  RankRedBlackTree tree;

  tree.insert(5.0);
  tree.insert(5.0);
  tree.insert(5.0);

  EXPECT_EQ(tree.size(), 3);

  auto [less_than, equal_to] = tree.get_rank(5.0);
  EXPECT_EQ(less_than, 0);
  EXPECT_EQ(equal_to, 3);

  tree.insert(3.0);
  tree.insert(3.0);

  auto [less_than2, equal_to2] = tree.get_rank(5.0);
  EXPECT_EQ(less_than2, 2);  // 两个 3.0 小于 5.0
  EXPECT_EQ(equal_to2, 3);
}

// 测试删除功能
TEST(RankRedBlackTreeTest, BasicRemove)
{
  RankRedBlackTree tree;

  tree.insert(5.0);
  tree.insert(3.0);
  tree.insert(7.0);

  EXPECT_EQ(tree.size(), 3);

  tree.remove(3.0);
  EXPECT_EQ(tree.size(), 2);

  auto [less_than, equal_to] = tree.get_rank(3.0);
  EXPECT_EQ(less_than, 0);
  EXPECT_EQ(equal_to, 0);  // 3.0 已被删除

  auto [less_than2, equal_to2] = tree.get_rank(5.0);
  EXPECT_EQ(less_than2, 0);  // 没有值小于 5.0 了
  EXPECT_EQ(equal_to2, 1);
}

// 测试删除重复值
TEST(RankRedBlackTreeTest, RemoveDuplicates)
{
  RankRedBlackTree tree;

  tree.insert(5.0);
  tree.insert(5.0);
  tree.insert(5.0);

  EXPECT_EQ(tree.size(), 3);

  tree.remove(5.0);
  EXPECT_EQ(tree.size(), 2);

  auto [less_than, equal_to] = tree.get_rank(5.0);
  EXPECT_EQ(less_than, 0);
  EXPECT_EQ(equal_to, 2);  // 还剩两个 5.0

  tree.remove(5.0);
  tree.remove(5.0);

  EXPECT_EQ(tree.size(), 0);
  EXPECT_TRUE(tree.empty());
}

// 测试排名计算
TEST(RankRedBlackTreeTest, RankComputation)
{
  RankRedBlackTree tree;

  // 插入一系列有序值
  tree.insert(1.0);
  tree.insert(2.0);
  tree.insert(3.0);
  tree.insert(4.0);
  tree.insert(5.0);

  // 测试各种值的排名
  auto [less_than1, equal_to1] = tree.get_rank(0.0);
  EXPECT_EQ(less_than1, 0);
  EXPECT_EQ(equal_to1, 0);

  auto [less_than2, equal_to2] = tree.get_rank(1.0);
  EXPECT_EQ(less_than2, 0);
  EXPECT_EQ(equal_to2, 1);

  auto [less_than3, equal_to3] = tree.get_rank(3.0);
  EXPECT_EQ(less_than3, 2);  // 1.0 和 2.0 小于 3.0
  EXPECT_EQ(equal_to3, 1);

  auto [less_than4, equal_to4] = tree.get_rank(6.0);
  EXPECT_EQ(less_than4, 5);  // 所有 5 个值都小于 6.0
  EXPECT_EQ(equal_to4, 0);
}

// 测试树的再平衡 - 插入多个递增值
TEST(RankRedBlackTreeTest, InsertIncreasing)
{
  RankRedBlackTree tree;

  for (int i = 0; i < 100; ++i) {
    tree.insert(static_cast<double>(i));
  }

  EXPECT_EQ(tree.size(), 100);

  // 测试一些随机排名
  auto [less_than25, equal_to25] = tree.get_rank(25.0);
  EXPECT_EQ(less_than25, 25);
  EXPECT_EQ(equal_to25, 1);

  auto [less_than50, equal_to50] = tree.get_rank(50.0);
  EXPECT_EQ(less_than50, 50);
  EXPECT_EQ(equal_to50, 1);
}

// 测试树的再平衡 - 插入多个递减值
TEST(RankRedBlackTreeTest, InsertDecreasing)
{
  RankRedBlackTree tree;

  for (int i = 100; i > 0; --i) {
    tree.insert(static_cast<double>(i));
  }

  EXPECT_EQ(tree.size(), 100);

  // 测试一些随机排名
  auto [less_than25, equal_to25] = tree.get_rank(25.0);
  EXPECT_EQ(less_than25, 24);
  EXPECT_EQ(equal_to25, 1);

  auto [less_than75, equal_to75] = tree.get_rank(75.0);
  EXPECT_EQ(less_than75, 74);
  EXPECT_EQ(equal_to75, 1);
}

// 测试复杂操作序列
TEST(RankRedBlackTreeTest, ComplexOperationSequence)
{
  RankRedBlackTree tree;
  std::vector<double> values;

  // 插入一些随机值
  const unsigned int SEED = 42;  // 使用固定种子
  std::mt19937 gen(SEED);
  std::uniform_real_distribution<> dis(1.0, 100.0);

  for (int i = 0; i < 50; ++i) {
    double val = dis(gen);
    values.push_back(val);
    tree.insert(val);
  }

  // 排序以便验证排名
  std::sort(values.begin(), values.end());

  // 验证每个值的排名
  for (size_t i = 0; i < values.size(); ++i) {
    auto [less_than, equal_to] = tree.get_rank(values[i]);

    // 计算期望的小于当前值的元素数量
    size_t expected_less_than = 0;
    for (size_t j = 0; j < i; ++j) {
      if (values[j] < values[i] - 1e-10)  // 考虑浮点精度
        expected_less_than++;
    }

    // 计算期望的等于当前值的元素数量
    size_t expected_equal_to = 0;
    for (size_t j = 0; j < values.size(); ++j) {
      if (std::abs(values[j] - values[i]) < 1e-10) expected_equal_to++;
    }

    EXPECT_EQ(less_than, expected_less_than);
    EXPECT_EQ(equal_to, expected_equal_to);
  }

  for (size_t i = 0; i < values.size() / 2; ++i) {
    tree.remove(values[i]);
  }

  // 再次插入一些新值
  for (int i = 0; i < 20; ++i) {
    double val = dis(gen);
    tree.insert(val);
  }

  // 确保树的大小正确
  EXPECT_EQ(tree.size(), values.size() / 2 + 20);
}

// 测试清空功能
TEST(RankRedBlackTreeTest, ClearTree)
{
  RankRedBlackTree tree;

  for (int i = 0; i < 10; ++i) {
    tree.insert(static_cast<double>(i));
  }

  EXPECT_EQ(tree.size(), 10);

  tree.clear();

  EXPECT_TRUE(tree.empty());
  EXPECT_EQ(tree.size(), 0);

  // 清空后再次插入应该正常工作
  tree.insert(5.0);
  EXPECT_EQ(tree.size(), 1);
}

// 测试性能 - 大量数据
TEST(RankRedBlackTreeTest, LargeDataPerformance)
{
  RankRedBlackTree tree;
  std::multiset<double> control_set;  // 用标准库的multiset进行对比验证

  // 插入大量随机数据
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<> dis(1.0, 10000.0);

  const int N = 10000;
  std::vector<double> values;

  for (int i = 0; i < N; ++i) {
    double val = dis(gen);
    values.push_back(val);
    tree.insert(val);
    control_set.insert(val);
  }

  // 验证大小
  EXPECT_EQ(tree.size(), N);
  EXPECT_EQ(static_cast<int>(control_set.size()), N);

  //   随机抽查一些值的排名
  //   std::shuffle(values.begin(), values.end(), gen);
  for (int i = 0; i < 100; ++i) {
    double val = values[i];

    auto [less_than, equal_to] = tree.get_rank(val);

    // 使用标准库计算控制组的排名
    size_t control_less_than = 0;
    for (const auto &v : control_set) {
      if (v < val - 1e-10) control_less_than++;
    }

    size_t control_equal_to = 0;
    for (const auto &v : control_set) {
      if (std::abs(v - val) < 1e-10) control_equal_to++;
    }

    EXPECT_EQ(less_than, control_less_than);
    EXPECT_EQ(equal_to, control_equal_to);
  }

  // 删除一半的数据
  for (int i = 0; i < N / 2; ++i) {
    double val = values[i];
    tree.remove(val);

    // 在控制组中只删除一次该值
    auto it = control_set.find(val);
    if (it != control_set.end()) control_set.erase(it);
  }

  // 验证删除后的大小
  EXPECT_EQ(tree.size(), static_cast<size_t>(N - N / 2));
  EXPECT_EQ(control_set.size(), static_cast<size_t>(N - N / 2));
}

// 测试特殊情况 - 删除树的根节点
TEST(RankRedBlackTreeTest, RemoveRoot)
{
  RankRedBlackTree tree;

  tree.insert(50.0);
  tree.insert(25.0);
  tree.insert(75.0);

  // 根节点应该是 50
  auto [less_than50, equal_to50] = tree.get_rank(50.0);
  EXPECT_EQ(less_than50, 1);  // 25.0 小于 50.0
  EXPECT_EQ(equal_to50, 1);

  // 删除根节点
  tree.remove(50.0);

  // 验证树的结构是否正确
  EXPECT_EQ(tree.size(), 2);

  auto [less_than25, equal_to25] = tree.get_rank(25.0);
  EXPECT_EQ(less_than25, 0);
  EXPECT_EQ(equal_to25, 1);

  auto [less_than75, equal_to75] = tree.get_rank(75.0);
  EXPECT_EQ(less_than75, 1);  // 25.0 小于 75.0
  EXPECT_EQ(equal_to75, 1);
}

// 测试获取特定排名的值
TEST(RankRedBlackTreeTest, GetValueByRank)
{
  RankRedBlackTree tree;

  // 插入有序值
  for (int i = 1; i <= 10; ++i) {
    tree.insert(static_cast<double>(i));
  }

  // 测试获取各个排名的值
  EXPECT_DOUBLE_EQ(tree.get_value(1), 1.0);  // 排名1应该是值1.0
  EXPECT_DOUBLE_EQ(tree.get_value(5), 5.0);  // 排名5应该是值5.0
  EXPECT_DOUBLE_EQ(tree.get_value(10), 10.0);  // 排名10应该是值10.0

  // 测试排名超出范围
  EXPECT_TRUE(std::isnan(tree.get_value(11)));
  EXPECT_TRUE(std::isnan(tree.get_value(0)));

  // 插入重复值后测试
  tree.insert(5.0);
  tree.insert(5.0);

  // 现在树中有12个节点，其中3个是5.0
  EXPECT_DOUBLE_EQ(tree.get_value(5), 5.0);
  EXPECT_DOUBLE_EQ(tree.get_value(6), 5.0);  // 第6个也是5.0
  EXPECT_DOUBLE_EQ(tree.get_value(7), 5.0);  // 第7个也是5.0
  EXPECT_DOUBLE_EQ(tree.get_value(8), 6.0);  // 第8个是6.0
}

// 测试极值和边界情况
TEST(RankRedBlackTreeTest, ExtremeCases)
{
  RankRedBlackTree tree;

  // 测试插入非常大和非常小的数
  double min_val = -std::numeric_limits<double>::max();
  double max_val = std::numeric_limits<double>::max();

  tree.insert(min_val);
  tree.insert(max_val);

  auto [less_than_min, equal_to_min] = tree.get_rank(min_val);
  EXPECT_EQ(less_than_min, 0);
  EXPECT_EQ(equal_to_min, 1);

  auto [less_than_max, equal_to_max] = tree.get_rank(max_val);
  EXPECT_EQ(less_than_max, 1);  // min_val小于max_val
  EXPECT_EQ(equal_to_max, 1);

  // 测试NaN和Infinity
  double nan_val = std::numeric_limits<double>::quiet_NaN();
  double inf_val = std::numeric_limits<double>::infinity();

  // 注意：红黑树应该能够处理这些特殊值而不崩溃
  EXPECT_NO_THROW(tree.insert(inf_val));
  EXPECT_NO_THROW(tree.insert(-inf_val));

  // NaN比较是特殊的，可能需要单独处理
  EXPECT_NO_THROW(tree.insert(nan_val));
}
// 测试随机混合操作序列
TEST(RankRedBlackTreeTest, RandomOperationMix)
{
  RankRedBlackTree tree;
  std::multiset<double> control;  // 用于验证结果

  std::mt19937 gen(42);  // 使用固定种子以便结果可重现
  std::uniform_real_distribution<> val_dis(1.0, 1000.0);
  std::uniform_int_distribution<> op_dis(0, 2);  // 0=插入, 1=删除, 2=获取排名

  const int OPERATIONS = 5000;

  for (int i = 0; i < OPERATIONS; ++i) {
    int operation = op_dis(gen);

    switch (operation) {
      case 0: {  // 插入操作
        double val = val_dis(gen);
        tree.insert(val);
        control.insert(val);
        break;
      }
      case 1: {  // 删除操作
        if (!control.empty()) {
          // 随机选择一个已有的值删除
          std::uniform_int_distribution<> idx_dis(0, control.size() - 1);
          auto it = control.begin();
          std::advance(it, idx_dis(gen));
          double val = *it;

          tree.remove(val);
          control.erase(it);
        }
        break;
      }
      case 2: {  // 获取排名
        if (!control.empty()) {
          // 随机选择一个已有的值查询排名
          std::uniform_int_distribution<> idx_dis(0, control.size() - 1);
          auto it = control.begin();
          std::advance(it, idx_dis(gen));
          double val = *it;

          auto [less_than, equal_to] = tree.get_rank(val);

          // 计算控制组中的排名
          size_t expected_less = 0;
          size_t expected_equal = 0;
          for (const auto &v : control) {
            if (v < val - 1e-10)
              expected_less++;
            else if (std::abs(v - val) < 1e-10)
              expected_equal++;
          }

          EXPECT_EQ(less_than, expected_less);
          EXPECT_EQ(equal_to, expected_equal);
        }
        break;
      }
    }

    // 每500次操作验证树的大小
    if (i % 500 == 0) {
      EXPECT_EQ(tree.size(), control.size());
    }
  }

  // 最终验证树的大小
  EXPECT_EQ(tree.size(), control.size());
}

// 测试所有值都相同的极端情况
TEST(RankRedBlackTreeTest, AllSameValues)
{
  RankRedBlackTree tree;

  // 插入1000个相同的值
  const int COUNT = 1000;
  for (int i = 0; i < COUNT; ++i) {
    tree.insert(42.0);
  }

  EXPECT_EQ(tree.size(), COUNT);

  auto [less_than, equal_to] = tree.get_rank(42.0);
  EXPECT_EQ(less_than, 0);
  EXPECT_EQ(equal_to, COUNT);

  // 插入一个更小的值
  tree.insert(41.0);

  auto [less_than2, equal_to2] = tree.get_rank(42.0);
  EXPECT_EQ(less_than2, 1);  // 现在有一个值比42.0小
  EXPECT_EQ(equal_to2, COUNT);

  // 尝试删除一些值
  for (int i = 0; i < COUNT / 2; ++i) {
    tree.remove(42.0);
  }

  EXPECT_EQ(tree.size(), COUNT / 2 + 1);  // 删除一半的42.0，加上一个41.0

  auto [less_than3, equal_to3] = tree.get_rank(42.0);
  EXPECT_EQ(less_than3, 1);
  EXPECT_EQ(equal_to3, COUNT / 2);
}

// 测试复现67.664多次插入多次删除的错误
TEST(RankRedBlackTreeTest, ReproduceMultipleRemoveIssue)
{
  RankRedBlackTree tree;

  // 记录每次操作后树的状态，便于调试
  std::cout << "初始树大小: " << tree.size() << std::endl;

  // 第一次插入67.664
  tree.insert(67.664);
  std::cout << "插入67.664后，树大小: " << tree.size() << std::endl;
  auto [less1, equal1] = tree.get_rank(67.664);
  std::cout << "67.664的排名：小于数=" << less1 << ", 等于数=" << equal1
            << std::endl;

  // 第二次插入67.664
  tree.insert(67.664);
  std::cout << "再次插入67.664后，树大小: " << tree.size() << std::endl;
  auto [less2, equal2] = tree.get_rank(67.664);
  std::cout << "67.664的排名：小于数=" << less2 << ", 等于数=" << equal2
            << std::endl;

  // 第一次删除67.664
  auto [removed1, remaining1] = tree.remove(67.664);
  std::cout << "第一次删除67.664: 成功=" << (removed1 ? "true" : "false")
            << ", 剩余=" << remaining1 << std::endl;
  std::cout << "删除后树大小: " << tree.size() << std::endl;
  EXPECT_TRUE(removed1);
  EXPECT_EQ(remaining1, 1);  // 应该还剩1个

  // 第二次删除67.664
  auto [removed2, remaining2] = tree.remove(67.664);
  std::cout << "第二次删除67.664: 成功=" << (removed2 ? "true" : "false")
            << ", 剩余=" << remaining2 << std::endl;
  std::cout << "删除后树大小: " << tree.size() << std::endl;

  // 这里应该成功，但在生产环境中失败了
  EXPECT_TRUE(removed2);
  EXPECT_EQ(remaining2, 0);

  // 第三次删除67.664 - 此时已经没有67.664了，应该删除失败
  auto [removed3, remaining3] = tree.remove(67.664);
  std::cout << "第三次删除67.664: 成功=" << (removed3 ? "true" : "false")
            << ", 剩余=" << remaining3 << std::endl;
  EXPECT_FALSE(removed3);
  EXPECT_EQ(remaining3, 0);
}
// 测试完整复现错误序列
TEST(RankRedBlackTreeTest, ReproduceFullErrorSequence)
{
  RankRedBlackTree tree;

  // 按照日志中的顺序重现插入和删除操作
  std::vector<double> insertValues = {161.783, 59.881, 32.149, 67.664, 67.664,
                                      86.493,  39.589, 34.468, 47.761, 44.429,
                                      27.425,  46.917, 73.645, 52.623};

  std::vector<double> removeValues = {48.496,  59.692, 60.363, 25.967,  47.381,
                                      168.21,  80.384, 129.59, 171.351, 57.924,
                                      161.783, 59.881, 32.149, 67.664,  67.664};

  // 记录每一步操作
  for (size_t i = 0; i < removeValues.size(); i++) {
    // 先删除，模拟移除旧值
    auto [removed, remaining] = tree.remove(removeValues[i]);
    std::cout << "尝试删除 " << removeValues[i] << ": "
              << (removed ? "成功" : "失败") << std::endl;

    std::cout << "删除后树大小: " << tree.size() << std::endl;
    // 再插入，模拟添加新值
    if (i < insertValues.size()) {
      size_t dup = tree.insert(insertValues[i]);
      std::cout << "插入 " << insertValues[i] << ", 树大小: " << tree.size()
                << " (相同个数: " << dup << ")" << std::endl;
    }

    // 在问题出现的地方进行断言
    if (i == 13 || i == 14) {  // 这是删除两个67.664的位置
      std::cout << "检查树大小: " << tree.size() << std::endl;
      auto [less, equal] = tree.get_rank(67.664);
      std::cout << "67.664的排名：小于数=" << less << ", 等于数=" << equal
                << std::endl;

      if (i == 13) {
        // 第一次删除后应该还有一个67.664
        EXPECT_TRUE(equal == 1);
      } else {
        // 第二次删除后不应该有67.664
        EXPECT_TRUE(equal == 0);
      }
    }
  }
}

// 测试边缘情况：插入、删除相同值后再插入
TEST(RankRedBlackTreeTest, InsertRemoveInsertSameValue)
{
  RankRedBlackTree tree;

  // 第一步：插入两次相同的值
  tree.insert(67.664);
  tree.insert(67.664);
  EXPECT_EQ(tree.size(), 2);

  // 第二步：删除一次
  auto [removed1, remaining1] = tree.remove(67.664);
  EXPECT_TRUE(removed1);
  EXPECT_EQ(remaining1, 1);
  EXPECT_EQ(tree.size(), 1);

  // 第三步：再插入一次相同的值
  tree.insert(67.664);
  EXPECT_EQ(tree.size(), 2);

  auto [less, equal] = tree.get_rank(67.664);
  EXPECT_EQ(less, 0);
  EXPECT_EQ(equal, 2);

  // 第四步：再删除两次
  auto [removed2, remaining2] = tree.remove(67.664);
  EXPECT_TRUE(removed2);
  EXPECT_EQ(remaining2, 1);

  auto [removed3, remaining3] = tree.remove(67.664);
  EXPECT_TRUE(removed3);
  EXPECT_EQ(remaining3, 0);

  EXPECT_EQ(tree.size(), 0);
}
