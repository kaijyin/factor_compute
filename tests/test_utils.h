#include <cassert>
#include <cmath>
#include <cstdlib>
#include <xtensor/xrandom.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

inline xt::xtensor<double, 2> generate_2d_tensor(size_t nrow, size_t ncol,
                                                 size_t num_nan) {
  xt::xtensor<double, 2> data = xt::random::randn<double>({nrow, ncol}, 0, 1);
  for (size_t i = 0; i < num_nan; ++i) {
    size_t row_idx = rand() % nrow;
    size_t col_idx = rand() % ncol;
    data(row_idx, col_idx) = std::numeric_limits<double>::quiet_NaN();
  }
  return data;
}