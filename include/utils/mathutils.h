#pragma once

#include "floatutils.h"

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

namespace MathUtils {

template <typename E> inline E &rank_in_place(E &alpha) {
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
        while (j < valid_pairs.size() && valid_pairs[j].first == valid_pairs[i].first) {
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

template <typename T>
inline xt::xtensor<T, 1> rank(const xt::xtensor<T, 1> &alpha) {
  // Create a copy of the input
  xt::xtensor<T, 1> result = alpha;

  // Call rank_in_place on the copy
  rank_in_place(result);

  return result;
}

template <typename E, typename T>
inline E &power_in_place(E &alpha, T exponent) {
  // Get output
  rank_in_place(alpha);
  alpha -= 0.5;

  // Apply power transformation if exponent != 1
  if (!FloatUtils::isEqual<T>(exponent, 1.0)) {
    alpha = xt::sign(alpha) * xt::pow(xt::abs(alpha), exponent);
  }

  return alpha;
}

template <typename T>
inline xt::xtensor<T, 1> power(const xt::xtensor<T, 1> &alpha, T exponent) {
  // Create a copy of the input
  xt::xtensor<T, 1> result = alpha;

  // Call power_in_place on the copy
  power_in_place(result, exponent);

  return result;
}

template <typename T>
inline xt::xtensor<T, 1> &scaleToBook_in_place(xt::xtensor<T, 1> &arr, T book) {
  T cbook = xt::nansum(xt::abs(arr))();
  if (!FloatUtils::isEqual<T>(cbook, 0.0)) {
    arr *= (book / cbook);
  }
  return arr;
}

template <typename T>
inline xt::xtensor<T, 1> scaleToBook(const xt::xtensor<T, 1> &arr, T book) {
  // Create a copy of the input
  xt::xtensor<T, 1> result = arr;

  // Call scaleToBook_in_place on the copy
  scaleToBook_in_place(result, book);

  return result;
}

template <typename E>
inline E &normalize_in_place(E &alpha, bool use_std = true) {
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

template <typename T>
inline xt::xtensor<T, 1> normalize(const xt::xtensor<T, 1> &alpha,
                                   bool use_std = true) {
  // Create a copy of the input
  xt::xtensor<T, 1> result = alpha;

  // Call normalize_in_place on the copy
  normalize_in_place(result, use_std);

  return result;
}

template <typename T>
inline xt::xtensor<T, 1> &winsorize_in_place(xt::xtensor<T, 1> &alpha,
                                             T num_std) {
  // Create a mask for non-NaN values
  auto valid_mask = !xt::isnan(alpha);

  // Only winsorize valid values
  if (xt::any(valid_mask)) {
    // Filter out NaN values for calculations
    auto valid_data = xt::filter(alpha, valid_mask);

    // Calculate statistics only on valid data
    T mean = xt::mean(valid_data)();
    T stddev = xt::stddev(valid_data)();

    // Define the lower and upper bounds for Winsorization
    T lower_bound = mean - num_std * stddev;
    T upper_bound = mean + num_std * stddev;

    // Apply Winsorization only to non-NaN elements
    for (size_t i = 0; i < alpha.shape()[0]; ++i) {
      if (!std::isnan(alpha(i))) {
        if (FloatUtils::isLess<T>(alpha(i), lower_bound)) {
          alpha(i) = lower_bound;
        } else if (FloatUtils::isGreater<T>(alpha(i), upper_bound)) {
          alpha(i) = upper_bound;
        }
      }
    }
  }

  return alpha;
}

template <typename E, typename T>
inline xt::xtensor<typename E::value_type, 1> winsorize(const E &alpha,
                                                        T num_std) {
  // Create a copy of the input
  xt::xtensor<typename E::value_type, 1> result = alpha;

  // Call winsorize_in_place on the copy
  winsorize_in_place(result, num_std);

  return result;
}

template <typename E1, typename E2>
inline xt::xtensor<
    std::common_type_t<typename E1::value_type, typename E2::value_type>, 1>
safe_divide(
    const E1 &numerator, const E2 &denominator,
    std::common_type_t<typename E1::value_type, typename E2::value_type>
        fill_value = std::numeric_limits<std::common_type_t<
            typename E1::value_type,
            typename E2::value_type>>::quiet_NaN(),
    std::common_type_t<typename E1::value_type, typename E2::value_type>
        epsilon = 1e-9) {
  // 创建分母接近零的掩码 (包括等于零和绝对值小于epsilon的情况)
  auto near_zero_denom = xt::abs(denominator) < epsilon;

  // 执行除法并立即具体化结果
  auto result = xt::eval(numerator / denominator);

  // 对无效结果应用填充值
  return xt::where(near_zero_denom, fill_value, result);
}

template <typename T>
inline xt::xtensor<T, 1> niocorr(const xt::xtensor<T, 2> &X,
                                 const xt::xtensor<T, 2> &Y) {
  size_t numDays = X.shape()[0];
  size_t numInsts = X.shape()[1];

  // Initialize output correlation vector
  xt::xtensor<T, 1> cor = xt::xtensor<T, 1>::from_shape({numInsts});

  // For each instance (column)
  for (size_t iidx = 0; iidx < numInsts; iidx++) {
    // Initialize validity array for this column
    std::vector<bool> valid(numDays, false);
    int count = 0;
    T meanx = 0.0;
    T meany = 0.0;

    // First pass: compute means and count valid pairs
    for (size_t dd = 0; dd < numDays; dd++) {
      T a = X(dd, iidx);
      T b = Y(dd, iidx);

      if (!std::isnan(a) && !std::isnan(b)) {
        meanx += a;
        meany += b;
        count += 1;
        valid[dd] = true;
      }
    }

    // Check if we have enough valid points
    if (count < 2) {
      cor[iidx] = std::numeric_limits<T>::quiet_NaN();
      continue;
    }

    // Compute means
    meanx /= count;
    meany /= count;

    // Second pass: compute correlation
    T stdx = 0.0;
    T stdy = 0.0;
    T covar = 0.0;

    for (size_t dd = 0; dd < numDays; dd++) {
      if (valid[dd]) {
        T a = X(dd, iidx) - meanx;
        T b = Y(dd, iidx) - meany;
        stdx += a * a;
        stdy += b * b;
        covar += a * b;
      }
    }

    // Compute correlation coefficient
    cor[iidx] = covar / std::sqrt(stdx * stdy);
  }

  return cor;
}

template <typename T>
inline xt::xtensor<T, 1> niocov(const xt::xtensor<T, 2> &X,
                                const xt::xtensor<T, 2> &Y) {
  size_t numDays = X.shape()[0];
  size_t numInsts = X.shape()[1];

  // Initialize output covariance vector
  xt::xtensor<T, 1> cov = xt::xtensor<T, 1>::from_shape({numInsts});

  // For each instance (column)
  for (size_t iidx = 0; iidx < numInsts; iidx++) {
    // Initialize validity array for this column
    std::vector<bool> valid(numDays, false);
    int count = 0;
    T meanx = 0.0;
    T meany = 0.0;

    // First pass: compute means and count valid pairs
    for (size_t dd = 0; dd < numDays; dd++) {
      T a = X(dd, iidx);
      T b = Y(dd, iidx);

      if (!std::isnan(a) && !std::isnan(b)) {
        meanx += a;
        meany += b;
        count += 1;
        valid[dd] = true;
      }
    }

    // Check if we have enough valid points
    if (count < 2) {
      cov[iidx] = std::numeric_limits<T>::quiet_NaN();
      continue;
    }

    // Compute means
    meanx /= count;
    meany /= count;

    // Second pass: compute covariance
    T covar = 0.0;

    for (size_t dd = 0; dd < numDays; dd++) {
      if (valid[dd]) {
        T a = X(dd, iidx) - meanx;
        T b = Y(dd, iidx) - meany;
        covar += a * b;
      }
    }

    // Compute covariance value (normalize by count for an unbiased estimate)
    cov[iidx] = covar / count;
  }

  return cov;
}

template <typename T>
inline xt::xtensor<T, 1> niocoskew(const xt::xtensor<T, 2> &X,
                                   const xt::xtensor<T, 2> &Y) {
  size_t numDays = X.shape()[0];
  size_t numInsts = X.shape()[1];

  // Initialize output co-skewness vector
  xt::xtensor<T, 1> coskew = xt::xtensor<T, 1>::from_shape({numInsts});

  // For each instance (column)
  for (size_t iidx = 0; iidx < numInsts; iidx++) {
    // Initialize validity array for this column
    std::vector<bool> valid(numDays, false);
    int count = 0;
    T meanx = 0.0;
    T meany = 0.0;

    // First pass: compute means and count valid pairs
    for (size_t dd = 0; dd < numDays; dd++) {
      T a = X(dd, iidx);
      T b = Y(dd, iidx);

      if (!std::isnan(a) && !std::isnan(b)) {
        meanx += a;
        meany += b;
        count += 1;
        valid[dd] = true;
      }
    }

    // Check if we have enough valid points
    if (count < 3) {
      coskew[iidx] = std::numeric_limits<T>::quiet_NaN();
      continue;
    }

    // Compute means
    meanx /= count;
    meany /= count;

    // Second pass: compute co-skewness E[(X-μx)(Y-μy)²]/(σx*σy²)
    T sum_x_squared = 0.0;  // For σx
    T sum_y_squared = 0.0;  // For σy
    T sum_x_y_squared = 0.0;  // For E[(X-μx)(Y-μy)²]

    for (size_t dd = 0; dd < numDays; dd++) {
      if (valid[dd]) {
        T a = X(dd, iidx) - meanx;
        T b = Y(dd, iidx) - meany;
        sum_x_squared += a * a;
        sum_y_squared += b * b;
        sum_x_y_squared += a * b * b;
      }
    }

    // Compute co-skewness coefficient
    T sigma_x = std::sqrt(sum_x_squared / count);
    T sigma_y = std::sqrt(sum_y_squared / count);
    
    if (FloatUtils::isLess(sigma_x, 1e-9) || FloatUtils::isLess(sigma_y, 1e-9)) {
      coskew[iidx] = std::numeric_limits<T>::quiet_NaN();
    } else {
      // Normalized co-skewness: E[(X-μx)(Y-μy)²]/(σx*σy²)
      coskew[iidx] = (sum_x_y_squared / count) / (sigma_x * sigma_y * sigma_y);
    }
  }

  return coskew;
}

template <typename T>
inline xt::xtensor<T, 1> niobeta(const xt::xtensor<T, 2> &X,
                                 const xt::xtensor<T, 2> &Y) {
  size_t numDays = X.shape()[0];
  size_t numInsts = X.shape()[1];

  // Initialize output correlation vector
  xt::xtensor<T, 1> beta = xt::xtensor<T, 1>::from_shape({numInsts});

  // For each instance (column)
  for (size_t iidx = 0; iidx < numInsts; iidx++) {
    // Initialize validity array for this column
    std::vector<bool> valid(numDays, false);
    int count = 0;
    T meanx = 0.0;
    T meany = 0.0;

    // First pass: compute means and count valid pairs
    for (size_t dd = 0; dd < numDays; dd++) {
      T a = X(dd, iidx);
      T b = Y(dd, iidx);

      if (!std::isnan(a) && !std::isnan(b)) {
        meanx += a;
        meany += b;
        count += 1;
        valid[dd] = true;
      }
    }

    // Check if we have enough valid points
    if (count < 2) {
      beta[iidx] = std::numeric_limits<T>::quiet_NaN();
      continue;
    }

    // Compute means
    meanx /= count;
    meany /= count;

    // Second pass: compute correlation
    T stdx = 0.0;
    // T stdy = 0.0;
    T covar = 0.0;

    for (size_t dd = 0; dd < numDays; dd++) {
      if (valid[dd]) {
        T a = X(dd, iidx) - meanx;
        T b = Y(dd, iidx) - meany;
        stdx += a * a;
        covar += a * b;
      }
    }

    // Compute correlation coefficient
    beta[iidx] = covar / stdx;
  }

  return beta;
}

template <typename T>
inline xt::xtensor<T, 2> nioregress(const xt::xtensor<T, 2> &X,
                                    const xt::xtensor<T, 2> &Y) {
  // output first row is alpha, second row is beta; Y = a + bX + e
  size_t numDays = X.shape()[0];
  size_t numInsts = X.shape()[1];

  // Initialize output correlation vector
  xt::xtensor<T, 2> params = xt::xtensor<T, 2>::from_shape({2, numInsts});

  // For each instance (column)
  for (size_t iidx = 0; iidx < numInsts; iidx++) {
    // Initialize validity array for this column
    std::vector<bool> valid(numDays, false);
    int count = 0;
    T meanx = 0.0;
    T meany = 0.0;

    // First pass: compute means and count valid pairs
    for (size_t dd = 0; dd < numDays; dd++) {
      T a = X(dd, iidx);
      T b = Y(dd, iidx);

      if (!std::isnan(a) && !std::isnan(b)) {
        meanx += a;
        meany += b;
        count += 1;
        valid[dd] = true;
      }
    }

    // Check if we have enough valid points
    if (count < 2) {
      params(0, iidx) = std::numeric_limits<T>::quiet_NaN();
      params(1, iidx) = std::numeric_limits<T>::quiet_NaN();
      continue;
    }

    // Compute means
    meanx /= count;
    meany /= count;

    // Second pass: compute correlation
    T stdx = 0.0;
    // T stdy = 0.0;
    T covar = 0.0;

    for (size_t dd = 0; dd < numDays; dd++) {
      if (valid[dd]) {
        T a = X(dd, iidx) - meanx;
        T b = Y(dd, iidx) - meany;
        stdx += a * a;
        covar += a * b;
      }
    }

    // Compute correlation coefficient
    params(1, iidx) = covar / stdx;
    params(0, iidx) = meany - params(1, iidx) * meanx;
  }

  return params;
}

template <typename T>
inline xt::xtensor<T, 1> niotsrank(const xt::xtensor<T, 2> &data,
                                   const xt::xtensor<T, 1> &curr) {
  // Get dimensions
  std::size_t numDays = data.shape()[0];
  std::size_t numInsts = data.shape()[1];

  // Initialize output tensor with NaN
  xt::xtensor<T, 1> total = xt::empty<T>({numInsts});
  total.fill(std::numeric_limits<T>::quiet_NaN());

  // Process each instrument
  for (std::size_t iidx = 0; iidx < numInsts; ++iidx) {
    T a0 = curr(iidx);

    // Check if initial value is not NaN
    if (!std::isnan(a0)) {
      int total_count = 0;
      T larger = 0.0;
      T smaller = 0.0;

      // Process subsequent days
      for (std::size_t dd = 0; dd < numDays; ++dd) {
        T a = data(dd, iidx);

        if (!std::isnan(a)) {
          total_count += 1;

          // Compare with tolerance
          T tolerance = std::fabs(a + a0) * 1e-9;
          T diff = a - a0;

          if (diff > 0 && std::fabs(diff) > tolerance) {
            larger += 1.0;
          } else if (diff < 0 && std::fabs(diff) > tolerance) {
            smaller += 1.0;
          }
        }
      }

      // Calculate final value
      if (total_count >= 1) {
        T a0_final = (total_count - larger - smaller) / 2.0;
        total(iidx) = (smaller + a0_final) / total_count;
      }
    }
  }

  return total;
}

template <typename T>
inline T pearson_correlation(const xt::xtensor<T, 1> &alpha,
                             const xt::xtensor<T, 1> &rets) {

  // Create mask for valid (non-nan) pairs
  auto alpha_valid = !xt::isnan(alpha);
  auto rets_valid = !xt::isnan(rets);
  auto valid_mask = alpha_valid && rets_valid; // Element-wise AND operator

  // Filter out nan values
  auto valid_alpha = xt::filter(alpha, valid_mask);
  auto valid_rets = xt::filter(rets, valid_mask);

  // Check if we have enough valid data points
  if (valid_alpha.size() < 2) {
    return std::numeric_limits<T>::quiet_NaN();
  }

  // Calculate means
  T alpha_mean = xt::mean(valid_alpha)();
  T rets_mean = xt::mean(valid_rets)();

  // Calculate covariance and standard deviations
  auto alpha_diff = valid_alpha - alpha_mean;
  auto rets_diff = valid_rets - rets_mean;

  T covariance = xt::sum(alpha_diff * rets_diff)() / (valid_alpha.size() - 1);
  T alpha_std =
      std::sqrt(xt::sum(xt::pow(alpha_diff, 2))() / (valid_alpha.size() - 1));
  T rets_std =
      std::sqrt(xt::sum(xt::pow(rets_diff, 2))() / (valid_rets.size() - 1));

  // Check for zero standard deviation
  if (alpha_std == 0 || rets_std == 0) {
    return std::numeric_limits<T>::quiet_NaN();
  }

  // Calculate correlation
  return covariance / (alpha_std * rets_std);
}

} // namespace MathUtils
