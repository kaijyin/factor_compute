#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include "executor_test_adapter.h"

inline void BuildTree(factor_compute::TestExecutorAdapter &tree,
                      const std::string &expression)
{
  const factor_compute::TestParsedExpression parsed =
      factor_compute::TestExecutorAdapter::ParseExpression(expression);
  tree.Build(expression, parsed.fields);
}

template <typename InputMap>
xt::xtensor<double, 1> ExecuteTree(factor_compute::TestExecutorAdapter &tree,
                                   const InputMap &data)
{
  std::vector<std::span<const double>> columns;
  columns.reserve(tree.GetFields().size());
  for (const std::string &field : tree.GetFields()) {
    const auto it = data.find(field);
    if (it == data.end()) {
      throw std::invalid_argument("missing test input field: " + field);
    }
    columns.emplace_back(it->second.data(), it->second.size());
  }

  std::vector<double> output(tree.GetOutputSize());
  tree.SetInput(factor_compute::TestExecutorInput(std::move(columns)));
  tree.SetOutput(factor_compute::TestExecutorOutput(std::span<double>(output)));
  tree.Execute();

  xt::xtensor<double, 1> result =
      xt::xtensor<double, 1>::from_shape({output.size()});
  std::copy(output.begin(), output.end(), result.begin());
  return result;
}

inline xt::xtensor<double, 2> generate_2d_tensor(size_t nrow, size_t ncol,
                                                 size_t num_nan)
{
  xt::xtensor<double, 2> data = xt::random::randn<double>({nrow, ncol}, 0, 1);
  for (size_t i = 0; i < num_nan; ++i) {
    size_t row_idx = rand() % nrow;
    size_t col_idx = rand() % ncol;
    data(row_idx, col_idx) = std::numeric_limits<double>::quiet_NaN();
  }
  return data;
}
