#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "matrix_view.h"
#include "simd/kernel.h"

namespace MathUtils {

template <typename E> E &rank_in_place(E &values)
{
  using T = typename E::value_type;
  std::vector<std::pair<T, std::size_t>> valid;
  valid.reserve(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    if (std::isfinite(values[i])) valid.emplace_back(values[i], i);
  std::sort(valid.begin(), valid.end());
  const T denominator = static_cast<T>(valid.size()) - T{1};
  for (std::size_t first = 0; first < valid.size();) {
    std::size_t last = first + 1;
    while (last < valid.size() && valid[last].first == valid[first].first) ++last;
    const T rank = denominator == T{} ? T{} :
        static_cast<T>(first + last - 1) / T{2} / denominator;
    for (std::size_t i = first; i < last; ++i) values[valid[i].second] = rank;
    first = last;
  }
  return values;
}

template <typename E> auto rank(const E &values)
{
  using T = typename E::value_type;
  std::vector<T> result(values.begin(), values.end());
  return rank_in_place(result);
}

template <typename E, typename T> E &power_in_place(E &values, T exponent)
{
  rank_in_place(values);
  for (auto &value : values) {
    value -= T{0.5};
    if (std::abs(exponent - T{1}) >= std::numeric_limits<T>::epsilon())
      value = std::copysign(std::pow(std::abs(value), exponent), value);
  }
  return values;
}

template <typename E, typename T> auto power(const E &values, T exponent)
{
  std::vector<typename E::value_type> result(values.begin(), values.end());
  return power_in_place(result, exponent);
}

template <typename E, typename T> E &scaleToBook_in_place(E &values, T book)
{
  T current{};
  for (T value : values) if (!std::isnan(value)) current += std::abs(value);
  if (std::abs(current) >= std::numeric_limits<T>::epsilon())
    for (auto &value : values) value *= book / current;
  return values;
}

template <typename E, typename T> auto scaleToBook(const E &values, T book)
{
  std::vector<typename E::value_type> result(values.begin(), values.end());
  return scaleToBook_in_place(result, book);
}

template <typename E> E &normalize_in_place(E &values, bool use_std = true)
{
  using T = typename E::value_type;
  T sum{};
  std::size_t count = 0;
  for (T value : values) if (!std::isnan(value)) { sum += value; ++count; }
  const T mean = count ? sum / static_cast<T>(count) : T{};
  T variance{};
  for (T value : values) if (!std::isnan(value)) variance += (value - mean) * (value - mean);
  const T stddev = count ? std::sqrt(variance / static_cast<T>(count)) : T{};
  for (auto &value : values) {
    value -= mean;
    if (use_std &&
        std::abs(stddev) >= std::numeric_limits<T>::epsilon()) value /= stddev;
  }
  return values;
}

template <typename E> auto normalize(const E &values, bool use_std = true)
{
  std::vector<typename E::value_type> result(values.begin(), values.end());
  return normalize_in_place(result, use_std);
}

template <typename E, typename T> E &winsorize_in_place(E &values, T num_std)
{
  T sum{};
  std::size_t count = 0;
  for (T value : values) if (!std::isnan(value)) { sum += value; ++count; }
  if (!count) return values;
  const T mean = sum / static_cast<T>(count);
  T variance{};
  for (T value : values) if (!std::isnan(value)) variance += (value - mean) * (value - mean);
  const T stddev = std::sqrt(variance / static_cast<T>(count));
  const T lower = mean - num_std * stddev;
  const T upper = mean + num_std * stddev;
  for (auto &value : values) if (!std::isnan(value)) value = std::clamp(value, lower, upper);
  return values;
}

template <typename E, typename T> auto winsorize(const E &values, T num_std)
{
  std::vector<typename E::value_type> result(values.begin(), values.end());
  return winsorize_in_place(result, num_std);
}

template <typename E1, typename E2>
auto safe_divide(const E1 &numerator, const E2 &denominator,
                 std::common_type_t<typename E1::value_type,
                                    typename E2::value_type> fill_value =
                     std::numeric_limits<std::common_type_t<
                         typename E1::value_type,
                         typename E2::value_type>>::quiet_NaN(),
                 std::common_type_t<typename E1::value_type,
                                    typename E2::value_type> epsilon = 1e-9)
{
  using T = std::common_type_t<typename E1::value_type, typename E2::value_type>;
  if (numerator.size() != denominator.size())
    throw std::invalid_argument("safe_divide size mismatch");
  std::vector<T> result(numerator.size());
  if constexpr (std::same_as<T, double>) {
    factor_compute::simd::safe_divide(numerator.data(), denominator.data(),
                                      result.data(), result.size(), fill_value,
                                      epsilon);
  } else {
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = std::abs(denominator[i]) < epsilon ? fill_value :
                                                      numerator[i] / denominator[i];
  }
  return result;
}

template <typename T, typename Accumulator>
std::vector<T> paired_statistic(factor_compute::MatrixView<const T> x,
                                factor_compute::MatrixView<const T> y,
                                std::size_t minimum_count,
                                Accumulator accumulator)
{
  if (x.rows() != y.rows() || x.columns() != y.columns())
    throw std::invalid_argument("matrix size mismatch");
  std::vector<T> result(x.columns(), std::numeric_limits<T>::quiet_NaN());
  for (std::size_t column = 0; column < x.columns(); ++column) {
    T sum_x{}, sum_y{};
    std::size_t count = 0;
    for (std::size_t row = 0; row < x.rows(); ++row) {
      const T a = x(row, column), b = y(row, column);
      if (!std::isnan(a) && !std::isnan(b)) { sum_x += a; sum_y += b; ++count; }
    }
    if (count < minimum_count) continue;
    result[column] = accumulator(x, y, column, sum_x / count, sum_y / count, count);
  }
  return result;
}

template <typename T>
std::vector<T> niocorr(factor_compute::MatrixView<const T> x,
                       factor_compute::MatrixView<const T> y)
{
  return paired_statistic<T>(x, y, 2, [](auto a, auto b, std::size_t column,
                                         T mean_x, T mean_y, std::size_t) {
    T xx{}, yy{}, xy{};
    for (std::size_t row = 0; row < a.rows(); ++row) {
      if (std::isnan(a(row,column)) || std::isnan(b(row,column))) continue;
      const T dx=a(row,column)-mean_x, dy=b(row,column)-mean_y;
      xx+=dx*dx; yy+=dy*dy; xy+=dx*dy;
    }
    return xy/std::sqrt(xx*yy);
  });
}

template <typename T>
std::vector<T> niocov(factor_compute::MatrixView<const T> x,
                      factor_compute::MatrixView<const T> y)
{
  return paired_statistic<T>(x, y, 2, [](auto a, auto b, std::size_t column,
                                         T mean_x, T mean_y, std::size_t count) {
    T covariance{};
    for(std::size_t row=0;row<a.rows();++row)
      if(!std::isnan(a(row,column))&&!std::isnan(b(row,column)))
        covariance+=(a(row,column)-mean_x)*(b(row,column)-mean_y);
    return covariance/static_cast<T>(count);
  });
}

template <typename T>
std::vector<T> niobeta(factor_compute::MatrixView<const T> x,
                       factor_compute::MatrixView<const T> y)
{
  return paired_statistic<T>(x, y, 2, [](auto a, auto b, std::size_t column,
                                         T mean_x, T mean_y, std::size_t) {
    T variance{}, covariance{};
    for(std::size_t row=0;row<a.rows();++row)
      if(!std::isnan(a(row,column))&&!std::isnan(b(row,column))) {
        const T dx=a(row,column)-mean_x;
        variance+=dx*dx; covariance+=dx*(b(row,column)-mean_y);
      }
    return covariance/variance;
  });
}

template <typename T>
std::vector<T> niocoskew(factor_compute::MatrixView<const T> x,
                         factor_compute::MatrixView<const T> y)
{
  return paired_statistic<T>(x, y, 3, [](auto a, auto b, std::size_t column,
                                         T mean_x, T mean_y, std::size_t count) {
    T xx{}, yy{}, xyy{};
    for(std::size_t row=0;row<a.rows();++row)
      if(!std::isnan(a(row,column))&&!std::isnan(b(row,column))) {
        const T dx=a(row,column)-mean_x, dy=b(row,column)-mean_y;
        xx+=dx*dx; yy+=dy*dy; xyy+=dx*dy*dy;
      }
    const T sx=std::sqrt(xx/count), sy=std::sqrt(yy/count);
    return sx < 1e-9 || sy < 1e-9 ? std::numeric_limits<T>::quiet_NaN() :
                                    (xyy/count)/(sx*sy*sy);
  });
}

template <typename T>
std::vector<T> nioregress(factor_compute::MatrixView<const T> x,
                          factor_compute::MatrixView<const T> y)
{
  const auto beta = niobeta(x, y);
  std::vector<T> result(2 * x.columns(), std::numeric_limits<T>::quiet_NaN());
  for(std::size_t column=0;column<x.columns();++column) {
    T sx{}, sy{}; std::size_t count=0;
    for(std::size_t row=0;row<x.rows();++row)
      if(!std::isnan(x(row,column))&&!std::isnan(y(row,column))) {
        sx+=x(row,column); sy+=y(row,column); ++count;
      }
    if(count>=2) { result[x.columns()+column]=beta[column]; result[column]=sy/count-beta[column]*sx/count; }
  }
  return result;
}

template <typename T, typename E>
std::vector<T> niotsrank(factor_compute::MatrixView<const T> data,
                        const E &current)
{
  if (data.columns() != current.size())
    throw std::invalid_argument("matrix and current row size mismatch");
  std::vector<T> result(data.columns(), std::numeric_limits<T>::quiet_NaN());
  for (std::size_t column = 0; column < data.columns(); ++column) {
    const T value = current[column];
    if (std::isnan(value)) continue;
    std::size_t valid = 0;
    T larger{}, smaller{};
    for (std::size_t row = 0; row < data.rows(); ++row) {
      const T historical = data(row, column);
      if (std::isnan(historical)) continue;
      ++valid;
      const T difference = historical - value;
      const T tolerance = std::abs(historical + value) * T{1e-9};
      if (difference > 0 && std::abs(difference) > tolerance) ++larger;
      else if (difference < 0 && std::abs(difference) > tolerance) ++smaller;
    }
    if (valid) {
      const T tied = (static_cast<T>(valid) - larger - smaller) / T{2};
      result[column] = (smaller + tied) / static_cast<T>(valid);
    }
  }
  return result;
}

template <typename E1, typename E2> auto pearson_correlation(const E1 &a, const E2 &b)
{
  using T = std::common_type_t<typename E1::value_type, typename E2::value_type>;
  T sum_a{}, sum_b{}; std::size_t count=0;
  for(std::size_t i=0;i<a.size();++i) if(!std::isnan(a[i])&&!std::isnan(b[i])) {sum_a+=a[i];sum_b+=b[i];++count;}
  if(count<2) return std::numeric_limits<T>::quiet_NaN();
  const T mean_a=sum_a/count, mean_b=sum_b/count;
  T aa{},bb{},ab{};
  for(std::size_t i=0;i<a.size();++i) if(!std::isnan(a[i])&&!std::isnan(b[i])) {
    const T da=a[i]-mean_a, db=b[i]-mean_b; aa+=da*da;bb+=db*db;ab+=da*db;
  }
  return aa==0 || bb==0 ? std::numeric_limits<T>::quiet_NaN() : ab/std::sqrt(aa*bb);
}

}  // namespace MathUtils
