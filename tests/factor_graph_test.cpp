#include "factor_graph.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "executor.h"

namespace factor_compute {
namespace {

class FactorGraphInput {
public:
  explicit FactorGraphInput(InputColumns columns) : columns_(std::move(columns))
  {
  }
  const InputColumns &GetColumns() const { return columns_; }

private:
  InputColumns columns_;
};

class FactorGraphOutput {
public:
  explicit FactorGraphOutput(OutputColumns columns) :
      columns_(std::move(columns))
  {
  }
  const OutputColumns &GetColumns() const { return columns_; }

private:
  OutputColumns columns_;
};

class TestFactorGraph {
public:
  explicit TestFactorGraph(const InitArgs &init_args) :
      config_{.init_args = init_args}
  {
  }

  TestFactorGraph(const InitArgs &init_args,
                  SubgraphPartitionOptions partition_options) :
      config_{
          .init_args = init_args,
          .subgraph_partition_options = partition_options,
      }
  {
  }

  void Build(const std::vector<std::string> &fields,
             const std::vector<std::string> &factor_expressions,
             const std::map<std::string, std::string> &nicknames = {})
  {
    graph_ = BuildFactorGraph(fields, factor_expressions, nicknames);
    executor_ = CreateExecutor(graph_, config_);
  }

  void SetInput(FactorGraphInput input)
  {
    executor_->SetInput(input.GetColumns());
  }

  void SetOutput(FactorGraphOutput output)
  {
    executor_->SetOutput(output.GetColumns());
  }

  void Execute() { executor_->Execute(); }
  void SaveCheckpoint(const std::string &filepath)
  {
    executor_->SaveCheckpoint(filepath);
  }
  void LoadCheckpoint(const std::string &filepath)
  {
    executor_->LoadCheckpoint(filepath);
  }

private:
  ExecutorConfig config_;
  std::shared_ptr<const FactorGraph> graph_;
  std::unique_ptr<Executor> executor_;
};

TEST(FactorGraphTest, CreatesSingleFactorExecutors)
{
  const auto graph = BuildFactorGraph({"value"}, {"value + 1"});
  std::unique_ptr<Executor> live_executor =
      Executor::Create(graph, ExecutorConfig{.init_args = InitArgs(1)});
  std::unique_ptr<Executor> parallel_executor =
      CreateExecutor(graph, ExecutorConfig{.init_args = InitArgs(1, 4)});

  EXPECT_EQ(live_executor->GetFactorExpressions(),
            (std::vector<std::string>{"add(@value,1)"}));
  EXPECT_EQ(parallel_executor->GetFactorExpressions(),
            live_executor->GetFactorExpressions());
}

TEST(FactorGraphTest, CreatesMultiFactorExecutor)
{
  const auto graph = BuildFactorGraph({"value"}, {"value + 1", "value + 2"});
  std::unique_ptr<Executor> executor =
      CreateExecutor(graph, ExecutorConfig{.init_args = InitArgs(1, 2)});

  EXPECT_EQ(executor->GetFactorExpressions().size(), 2);
}

TEST(FactorGraphTest, ExecutesFactorsInInputOrderWithNickname)
{
  TestFactorGraph graph(InitArgs(2));
  graph.Build({"amount", "volume"}, {"vwap", "vwap + 1"},
              {{"vwap", "amount / volume"}});

  std::vector<double> amount = {10.0, 40.0};
  std::vector<double> volume = {2.0, 4.0};
  std::vector<double> vwap_output(2, 0.0);
  std::vector<double> shifted_output(2, 0.0);

  graph.SetInput(FactorGraphInput(
      {std::span<const double>(amount), std::span<const double>(volume)}));
  graph.SetOutput(FactorGraphOutput(
      {std::span<double>(vwap_output), std::span<double>(shifted_output)}));

  graph.Execute();

  EXPECT_EQ(vwap_output, (std::vector<double>{5.0, 10.0}));
  EXPECT_EQ(shifted_output, (std::vector<double>{6.0, 11.0}));
}

TEST(FactorGraphTest, RejectsDuplicateFactorExpressions)
{
  TestFactorGraph graph(InitArgs(2));
  EXPECT_THROW(graph.Build({"open"}, {"open + 1", "add(open,1)"}),
               std::invalid_argument);
}

TEST(FactorGraphTest, ReusesStatefulNicknameAcrossFactors)
{
  TestFactorGraph graph(InitArgs(1));
  graph.Build({"price"}, {"delta", "delta + 1"},
              {{"delta", "ts_diff(price,1)"}});

  std::vector<double> delta_output(1, 0.0);
  std::vector<double> shifted_output(1, 0.0);
  const std::vector<double> prices = {1.0, 3.0, 8.0};
  for (size_t execute = 0; execute < prices.size(); ++execute) {
    const std::array<double, 1> price = {prices[execute]};
    graph.SetInput(FactorGraphInput({std::span<const double>(price)}));
    graph.SetOutput(FactorGraphOutput(
        {std::span<double>(delta_output), std::span<double>(shifted_output)}));
    graph.Execute();
    if (execute == 0) {
      EXPECT_TRUE(std::isnan(delta_output[0]));
      EXPECT_TRUE(std::isnan(shifted_output[0]));
    } else {
      EXPECT_DOUBLE_EQ(delta_output[0], prices[execute] - prices[execute - 1]);
      EXPECT_DOUBLE_EQ(shifted_output[0], delta_output[0] + 1.0);
    }
  }
}

TEST(FactorGraphTest, SubgraphsPreserveFactorOrderAndStatefulResults)
{
  TestFactorGraph graph(InitArgs(1, 2));
  graph.Build({"price"},
              {"ts_mean(price,2)", "ts_mean(price,2) + 1",
               "ts_mean(price,2) + 2", "ts_mean(price,2) + 3"});

  const std::vector<double> prices = {1.0, 3.0, 8.0};
  std::vector<std::vector<double>> outputs(4, std::vector<double>(1, 0.0));
  for (size_t execute = 0; execute < prices.size(); ++execute) {
    const std::array<double, 1> price = {prices[execute]};
    graph.SetInput(FactorGraphInput({std::span<const double>(price)}));
    graph.SetOutput(FactorGraphOutput(
        {std::span<double>(outputs[0]), std::span<double>(outputs[1]),
         std::span<double>(outputs[2]), std::span<double>(outputs[3])}));
    graph.Execute();
    const double expected_mean = execute == 0
        ? prices[execute]
        : (prices[execute - 1] + prices[execute]) / 2.0;
    for (size_t factor = 0; factor < outputs.size(); ++factor) {
      EXPECT_DOUBLE_EQ(outputs[factor][0],
                       expected_mean + static_cast<double>(factor));
    }
  }
}

TEST(FactorGraphTest, SubgraphWorkersSupportRepeatedBuildAndExecute)
{
  TestFactorGraph graph(InitArgs(1, 2),
                        SubgraphPartitionOptions{
                            .partition_count = 2,
                            .solver_time_limit_seconds = 0.0,
                        });
  std::array<double, 1> input = {3.0};
  std::vector<std::vector<double>> outputs(4, std::vector<double>(1, 0.0));

  for (size_t build = 0; build < 2; ++build) {
    graph.Build({"value"},
                {"value + 1", "value + 2", "value + 3", "value + 4"});
    graph.SetInput(FactorGraphInput({std::span<const double>(input)}));
    graph.SetOutput(FactorGraphOutput(
        {std::span<double>(outputs[0]), std::span<double>(outputs[1]),
         std::span<double>(outputs[2]), std::span<double>(outputs[3])}));

    for (size_t execute = 0; execute < 100; ++execute) {
      graph.Execute();
    }
    for (size_t factor = 0; factor < outputs.size(); ++factor) {
      EXPECT_DOUBLE_EQ(outputs[factor][0],
                       input[0] + static_cast<double>(factor + 1));
    }
    input[0] += 1.0;
  }
}

TEST(FactorGraphTest, SupportsNicknamesDependingOnNicknames)
{
  TestFactorGraph graph(InitArgs(2));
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

TEST(FactorGraphTest, RestoresSharedGraphCheckpoint)
{
  const std::filesystem::path checkpoint =
      std::filesystem::temp_directory_path() /
      "factor_graph_checkpoint_test.bin";
  std::filesystem::remove(checkpoint);

  TestFactorGraph graph(InitArgs(1, 2));
  graph.Build({"price"}, {"ts_mean(price,2)", "ts_mean(price,2) + 1"});
  std::vector<double> first_mean_output(1, 0.0);
  std::vector<double> first_shifted_output(1, 0.0);
  for (const double value : {1.0, 3.0}) {
    const std::array<double, 1> first_input = {value};
    graph.SetInput(FactorGraphInput({std::span<const double>(first_input)}));
    graph.SetOutput(
        FactorGraphOutput({std::span<double>(first_mean_output),
                           std::span<double>(first_shifted_output)}));
    graph.Execute();
  }
  graph.SaveCheckpoint(checkpoint.string());

  TestFactorGraph restored(InitArgs(1, 2));
  restored.Build({"price"}, {"ts_mean(price,2)", "ts_mean(price,2) + 1"});
  restored.LoadCheckpoint(checkpoint.string());

  std::vector<double> second_input = {5.0};
  std::vector<double> expected_mean(1, 0.0);
  std::vector<double> expected_shifted(1, 0.0);
  std::vector<double> actual_mean(1, 0.0);
  std::vector<double> actual_shifted(1, 0.0);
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

TEST(FactorGraphTest, RejectsInvalidBuildAndBufferSizes)
{
  TestFactorGraph graph(InitArgs(2));
  EXPECT_THROW(graph.Build({"open"}, {"first"},
                           {{"first", "second"}, {"second", "first"}}),
               std::invalid_argument);
  EXPECT_THROW(graph.Build({"open", "open"}, {"open + 1"}),
               std::invalid_argument);
  EXPECT_THROW(graph.Build({"open"}, {}), std::invalid_argument);

  graph.Build({"open"}, {"open + 1", "open + 2"});
  std::vector<double> short_input(1, 0.0);
  EXPECT_THROW(
      graph.SetInput(FactorGraphInput({std::span<const double>(short_input)})),
      std::invalid_argument);

  std::vector<double> input(2, 0.0);
  std::vector<double> output(2, 0.0);
  std::vector<double> short_output(1, 0.0);
  graph.SetInput(FactorGraphInput({std::span<const double>(input)}));
  EXPECT_THROW(
      graph.SetOutput(FactorGraphOutput(
          {std::span<double>(output), std::span<double>(short_output)})),
      std::invalid_argument);
}

}  // namespace
}  // namespace factor_compute
