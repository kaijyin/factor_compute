#include <iostream>
#include <span>
#include <vector>

#include "factor_tree/executor.h"
#include "factor_tree/factor_graph.h"

int main()
{
  using factor_compute::ExecutorConfig;
  using factor_compute::InitArgs;

  constexpr size_t kStockCount = 5;
  auto graph = factor_compute::BuildFactorGraph({"open"}, {"ts_mean(open, 5)"});
  auto executor = factor_compute::CreateExecutor(
      std::move(graph), ExecutorConfig{.init_args = InitArgs(kStockCount, 1)});

  std::vector<double> open(kStockCount, 100.0);
  std::vector<double> output(kStockCount);
  executor->SetInput({std::span<const double>(open)});
  executor->SetOutput({std::span<double>(output)});
  executor->Execute();

  for (const double value : output) {
    std::cout << value << '\n';
  }
}
