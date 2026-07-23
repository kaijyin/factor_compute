#include "factor_graph.h"
#include "utils/factor_utils.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace factor_compute {
namespace {

class SchedulerTestOp final : public BaseOperator {
public:
  SchedulerTestOp(const InitArgsPtr &config, std::string name,
                  std::vector<OperatorPtr> children,
                  std::function<void()> execute)
      : BaseOperator(OpInitArgs{config}), name_(std::move(name)),
        children_(std::move(children)), execute_(std::move(execute)) {}

  void Execute() override { execute_(); }
  void GetChildren(std::vector<OperatorPtr> &children) const override {
    children.insert(children.end(), children_.begin(), children_.end());
  }
  std::string ToString() const override { return name_; }

private:
  std::string name_;
  std::vector<OperatorPtr> children_;
  std::function<void()> execute_;
};

TEST(FactorGraphTest, RunsReadyNodesConcurrentlyBeforeTheirDependent) {
  const auto config = std::make_shared<InitArgs>(1, 1, 2);
  std::atomic<int> running{0};
  std::atomic<int> max_running{0};
  std::atomic<int> completed_children{0};

  const auto run_child = [&]() {
    const int current = running.fetch_add(1, std::memory_order_relaxed) + 1;
    int previous = max_running.load(std::memory_order_relaxed);
    while (current > previous &&
           !max_running.compare_exchange_weak(previous, current)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    running.fetch_sub(1, std::memory_order_relaxed);
    completed_children.fetch_add(1, std::memory_order_release);
  };

  OperatorPtr left = std::make_shared<SchedulerTestOp>(
      config, "left", std::vector<OperatorPtr>{}, run_child);
  OperatorPtr right = std::make_shared<SchedulerTestOp>(
      config, "right", std::vector<OperatorPtr>{}, run_child);
  bool parent_saw_completed_children = false;
  OperatorPtr parent = std::make_shared<SchedulerTestOp>(
      config, "parent", std::vector<OperatorPtr>{left, right}, [&]() {
        parent_saw_completed_children =
            completed_children.load(std::memory_order_acquire) == 2;
      });

  ThreadPool thread_pool(2);
  FactorUtils::ExecuteNodes({left, right, parent}, thread_pool);

  EXPECT_GT(max_running.load(std::memory_order_relaxed), 1);
  EXPECT_TRUE(parent_saw_completed_children);
}

TEST(FactorGraphTest, ExecutesFactorsInInputOrderWithNickname) {
  FactorGraph graph(InitArgs(2, 2, 1));
  graph.Build({"amount", "volume"}, {"vwap", "vwap + 1"},
              {{"vwap", "amount / volume"}});

  std::vector<double> amount = {10.0, 40.0, 30.0, 80.0};
  std::vector<double> volume = {2.0, 4.0, 3.0, 8.0};
  std::vector<double> vwap_output(4, 0.0);
  std::vector<double> shifted_output(4, 0.0);

  graph.SetInput(FactorGraphInput(
      {std::span<const double>(amount), std::span<const double>(volume)}));
  graph.SetOutput(FactorGraphOutput(
      {std::span<double>(vwap_output), std::span<double>(shifted_output)}));

  for (const OperatorPtr &node : graph.GetExecutionNodes()) {
    if (node->ToString() == "divide(@amount,@volume)") {
      EXPECT_EQ(node->GetOpResultBuffer().data(), vwap_output.data());
    } else if (node->ToString() == "add(divide(@amount,@volume),1)") {
      EXPECT_EQ(node->GetOpResultBuffer().data(), shifted_output.data());
    }
  }
  graph.Execute();

  EXPECT_EQ(vwap_output, (std::vector<double>{5.0, 10.0, 10.0, 10.0}));
  EXPECT_EQ(shifted_output, (std::vector<double>{6.0, 11.0, 11.0, 11.0}));
  EXPECT_EQ(graph.GetExecutionNodes().size(), 3);
}

TEST(FactorGraphTest, RejectsDuplicateFactorExpressions) {
  FactorGraph graph(InitArgs(2, 2, 1));
  EXPECT_THROW(graph.Build({"open"}, {"open + 1", "add(open,1)"}),
               std::invalid_argument);
}

TEST(FactorGraphTest, ReusesStatefulNicknameAcrossFactors) {
  FactorGraph graph(InitArgs(1, 3, 1));
  graph.Build({"price"}, {"delta", "delta + 1"},
              {{"delta", "ts_diff(price,1)"}});

  std::vector<double> price = {1.0, 3.0, 8.0};
  std::vector<double> delta_output(3, 0.0);
  std::vector<double> shifted_output(3, 0.0);
  graph.SetInput(FactorGraphInput({std::span<const double>(price)}));
  graph.SetOutput(FactorGraphOutput(
      {std::span<double>(delta_output), std::span<double>(shifted_output)}));
  graph.Execute();

  EXPECT_TRUE(std::isnan(delta_output[0]));
  EXPECT_DOUBLE_EQ(delta_output[1], 2.0);
  EXPECT_DOUBLE_EQ(delta_output[2], 5.0);
  EXPECT_TRUE(std::isnan(shifted_output[0]));
  EXPECT_DOUBLE_EQ(shifted_output[1], 3.0);
  EXPECT_DOUBLE_EQ(shifted_output[2], 6.0);
  EXPECT_EQ(graph.GetExecutionNodes().size(), 3);
}

TEST(FactorGraphTest, SupportsNicknamesDependingOnNicknames) {
  FactorGraph graph(InitArgs(2));
  graph.Build({"amount", "volume"}, {"scaled"},
              {{"vwap", "amount / volume"}, {"scaled", "vwap * 2"}});

  std::vector<double> amount = {10.0, 40.0};
  std::vector<double> volume = {2.0, 4.0};
  std::vector<double> output(2, 0.0);
  graph.SetInput(FactorGraphInput(
      {std::span<const double>(amount), std::span<const double>(volume)}));
  graph.SetOutput(FactorGraphOutput({std::span<double>(output)}));
  graph.Execute();

  EXPECT_EQ(output, (std::vector<double>{10.0, 20.0}));
}

TEST(FactorGraphTest, RestoresSharedGraphCheckpoint) {
  const std::filesystem::path checkpoint =
      std::filesystem::temp_directory_path() /
      "factor_graph_checkpoint_test.bin";
  std::filesystem::remove(checkpoint);

  FactorGraph graph(InitArgs(1, 2, 1));
  graph.Build({"price"}, {"ts_mean(price,2)", "ts_mean(price,2) + 1"});
  std::vector<double> first_input = {1.0, 3.0};
  std::vector<double> first_mean_output(2, 0.0);
  std::vector<double> first_shifted_output(2, 0.0);
  graph.SetInput(FactorGraphInput({std::span<const double>(first_input)}));
  graph.SetOutput(FactorGraphOutput({std::span<double>(first_mean_output),
                                     std::span<double>(first_shifted_output)}));
  graph.Execute();
  graph.SaveCheckpoint(checkpoint.string());

  FactorGraph restored(InitArgs(1, 2, 1));
  restored.Build({"price"}, {"ts_mean(price,2)", "ts_mean(price,2) + 1"});
  restored.LoadCheckpoint(checkpoint.string());

  std::vector<double> second_input = {5.0, 7.0};
  std::vector<double> expected_mean(2, 0.0);
  std::vector<double> expected_shifted(2, 0.0);
  std::vector<double> actual_mean(2, 0.0);
  std::vector<double> actual_shifted(2, 0.0);
  graph.SetInput(FactorGraphInput({std::span<const double>(second_input)}));
  graph.SetOutput(FactorGraphOutput(
      {std::span<double>(expected_mean), std::span<double>(expected_shifted)}));
  graph.Execute();
  restored.SetInput(FactorGraphInput({std::span<const double>(second_input)}));
  restored.SetOutput(FactorGraphOutput(
      {std::span<double>(actual_mean), std::span<double>(actual_shifted)}));
  restored.Execute();

  EXPECT_EQ(actual_mean, expected_mean);
  EXPECT_EQ(actual_shifted, expected_shifted);
  std::filesystem::remove(checkpoint);
}

TEST(FactorGraphTest, RejectsInvalidBuildAndBufferSizes) {
  FactorGraph graph(InitArgs(2, 2, 1));
  EXPECT_THROW(graph.Build({"open"}, {"first"},
                           {{"first", "second"}, {"second", "first"}}),
               std::invalid_argument);
  EXPECT_THROW(graph.Build({"open", "open"}, {"open + 1"}),
               std::invalid_argument);
  EXPECT_THROW(graph.Build({"open"}, {}), std::invalid_argument);

  graph.Build({"open"}, {"open + 1", "open + 2"});
  std::vector<double> short_input(3, 0.0);
  EXPECT_THROW(
      graph.SetInput(FactorGraphInput({std::span<const double>(short_input)})),
      std::invalid_argument);

  std::vector<double> input(4, 0.0);
  std::vector<double> output(4, 0.0);
  std::vector<double> short_output(3, 0.0);
  graph.SetInput(FactorGraphInput({std::span<const double>(input)}));
  EXPECT_THROW(
      graph.SetOutput(FactorGraphOutput(
          {std::span<double>(output), std::span<double>(short_output)})),
      std::invalid_argument);
}

} // namespace
} // namespace factor_compute
