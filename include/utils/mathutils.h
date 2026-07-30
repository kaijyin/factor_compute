#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>
#include <xtensor/xmath.hpp>
#include <xtensor/xsort.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include "floatutils.h"

namespace MathUtils {

template <typename E>
inline E &rank_in_place(E &alpha)
{
  using T = typename E::value_type;
  size_t n = alpha.shape()[0];

  // Create vector of pairs (value, index) for valid values
  std::vector<std::pair<T, size_t>> valid_pairs;
  valid_pairs.reserve(n);

  // Collect valid values and their indices
  for (size_t i = 0; i < n; i++) {
    if (std::isfinite(alpha[i])) {
      valid_pairs.push_back({alpha[i], i});
    }
  }

  // Sort by value
  std::sort(valid_pairs.begin(), valid_pairs.end());

  // Calculate denominator
  T denom = valid_pairs.size() - 1.0;

  // Assign ranks with handling of ties
  size_t i = 0;
  while (i < valid_pairs.size()) {
    // Find the end of the current group of ties
    size_t j = i + 1;
    while (j < valid_pairs.size() &&
           valid_pairs[j].first == valid_pairs[i].first) {
      j++;
    }

    // Calculate average rank for this group
    T avg_rank = (i + j - 1) / 2.0;  // Average of start and end positions
    T normalized_rank = avg_rank / denom;  // Normalize to [0,1]

    // Assign the same rank to all tied values
    for (size_t k = i; k < j; k++) {
      size_t orig_idx = valid_pairs[k].second;
      alpha[orig_idx] = normalized_rank;
    }

    i = j;  // Move to next group
  }

  return alpha;
}

template <typename E, typename T>
inline E &power_in_place(E &alpha, T exponent)
{
  // Get output
  rank_in_place(alpha);
  alpha -= 0.5;

  // Apply power transformation if exponent != 1
  if (!FloatUtils::isEqual<T>(exponent, 1.0)) {
    alpha = xt::sign(alpha) * xt::pow(xt::abs(alpha), exponent);
  }

  return alpha;
}

template <typename E>
inline E &normalize_in_place(E &alpha, bool use_std = true)
{
  using T = typename E::value_type;
  // Filter out NaN values for calculations
  auto valid_data = xt::filter(alpha, !xt::isnan(alpha));

  // Calculate the mean and standard deviation using only valid data
  T mean = valid_data.size() > 0 ? xt::mean(valid_data)() : T(0);
  T stddev = valid_data.size() > 1 ? xt::stddev(valid_data)() : T(0);

  // Normalize the input tensor
  alpha -= mean;
  if (use_std && FloatUtils::isNotEqual<T>(stddev, 0.0)) {
    alpha /= stddev;
  }
  return alpha;
}

template <typename E1, typename E2>
inline xt::xtensor<
    std::common_type_t<typename E1::value_type, typename E2::value_type>, 1>
safe_divide(
    const E1 &numerator, const E2 &denominator,
    std::common_type_t<typename E1::value_type, typename E2::value_type>
        fill_value = std::numeric_limits<std::common_type_t<
            typename E1::value_type, typename E2::value_type>>::quiet_NaN(),
    std::common_type_t<typename E1::value_type, typename E2::value_type>
        epsilon = 1e-9)
{
  // 创建分母接近零的掩码 (包括等于零和绝对值小于epsilon的情况)
  auto near_zero_denom = xt::abs(denominator) < epsilon;

  // 执行除法并立即具体化结果
  auto result = xt::eval(numerator / denominator);

  // 对无效结果应用填充值
  return xt::where(near_zero_denom, fill_value, result);
}

}  // namespace MathUtils
