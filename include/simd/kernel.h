#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <type_traits>

namespace factor_compute::simd {

inline void copy(const double *src, double *dst, std::size_t size)
{
  if (src == dst || size == 0) return;
  if (dst > src && dst < src + size) {
    std::memmove(dst, src, size * sizeof(double));
    return;
  }
  std::size_t i = 0;
  for (; i + 4 <= size; i += 4)
    _mm256_storeu_pd(dst + i, _mm256_loadu_pd(src + i));
  for (; i < size; ++i) dst[i] = src[i];
}

inline void fill(double *dst, std::size_t size, double value)
{
  std::size_t i = 0;
  const __m256d v = _mm256_set1_pd(value);
  for (; i + 4 <= size; i += 4) _mm256_storeu_pd(dst + i, v);
  for (; i < size; ++i) dst[i] = value;
}

namespace detail {

inline __m256d non_nan_mask(__m256d value)
{
  return _mm256_cmp_pd(value, value, _CMP_ORD_Q);
}

inline __m256d mask_value(__m256d value, __m256d mask)
{
  return _mm256_and_pd(value, mask);
}

inline __m128i mask_count(__m256d mask)
{
  return _mm256_cvttpd_epi32(_mm256_and_pd(mask, _mm256_set1_pd(1.0)));
}

template <bool Add>
inline __m256d accumulate(__m256d total, __m256d value)
{
  if constexpr (Add) return _mm256_add_pd(total, value);
  return _mm256_sub_pd(total, value);
}

template <bool Add>
inline __m128i accumulate(__m128i total, __m128i value)
{
  if constexpr (Add) return _mm_add_epi32(total, value);
  return _mm_sub_epi32(total, value);
}

template <bool Add>
inline void nan_accumulate(const double *src, double *dst, std::size_t size)
{
  std::size_t i = 0;
  for (; i + 4 <= size; i += 4) {
    const __m256d value = _mm256_loadu_pd(src + i);
    const __m256d valid = non_nan_mask(value);
    const __m256d total = _mm256_loadu_pd(dst + i);
    _mm256_storeu_pd(dst + i, accumulate<Add>(total, mask_value(value, valid)));
  }
  for (; i < size; ++i) {
    if (!std::isnan(src[i])) {
      if constexpr (Add)
        dst[i] += src[i];
      else
        dst[i] -= src[i];
    }
  }
}

template <int MomentCount, bool Add>
inline void update_moments(const double *src, double *sum, double *square_sum,
                           double *cube_sum, double *fourth_sum, int *count,
                           std::size_t size)
{
  static_assert(MomentCount >= 1 && MomentCount <= 4);
  std::size_t i = 0;
  for (; i + 4 <= size; i += 4) {
    const __m256d value = _mm256_loadu_pd(src + i);
    const __m256d valid = non_nan_mask(value);
    const __m256d x = mask_value(value, valid);
    __m256d power = x;

    _mm256_storeu_pd(sum + i, accumulate<Add>(_mm256_loadu_pd(sum + i), power));
    if constexpr (MomentCount >= 2) {
      power = _mm256_mul_pd(power, x);
      _mm256_storeu_pd(square_sum + i,
                       accumulate<Add>(_mm256_loadu_pd(square_sum + i), power));
    }
    if constexpr (MomentCount >= 3) {
      power = _mm256_mul_pd(power, x);
      _mm256_storeu_pd(cube_sum + i,
                       accumulate<Add>(_mm256_loadu_pd(cube_sum + i), power));
    }
    if constexpr (MomentCount >= 4) {
      power = _mm256_mul_pd(power, x);
      _mm256_storeu_pd(fourth_sum + i,
                       accumulate<Add>(_mm256_loadu_pd(fourth_sum + i), power));
    }

    const __m128i old_count =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(count + i),
                     accumulate<Add>(old_count, mask_count(valid)));
  }

  for (; i < size; ++i) {
    const double value = src[i];
    if (std::isnan(value)) continue;
    const double direction = Add ? 1.0 : -1.0;
    sum[i] += direction * value;
    if constexpr (MomentCount >= 2) square_sum[i] += direction * value * value;
    if constexpr (MomentCount >= 3)
      cube_sum[i] += direction * value * value * value;
    if constexpr (MomentCount >= 4)
      fourth_sum[i] += direction * value * value * value * value;
    count[i] += Add ? 1 : -1;
  }
}

inline double horizontal_sum(__m256d value)
{
  const __m128d low = _mm256_castpd256_pd128(value);
  const __m128d high = _mm256_extractf128_pd(value, 1);
  const __m128d pair = _mm_add_pd(low, high);
  return _mm_cvtsd_f64(_mm_hadd_pd(pair, pair));
}

}  // namespace detail

inline void nan_add(const double *src, double *dst, std::size_t size)
{
  detail::nan_accumulate<true>(src, dst, size);
}

inline void nan_subtract(const double *src, double *dst, std::size_t size)
{
  detail::nan_accumulate<false>(src, dst, size);
}

inline void nan_add_sum_count(const double *src, double *sum, int *count,
                              std::size_t size)
{
  detail::update_moments<1, true>(src, sum, nullptr, nullptr, nullptr, count,
                                  size);
}

inline void nan_subtract_sum_count(const double *src, double *sum, int *count,
                                   std::size_t size)
{
  detail::update_moments<1, false>(src, sum, nullptr, nullptr, nullptr, count,
                                   size);
}

inline void nan_add_sum_square_count(const double *src, double *sum,
                                     double *square_sum, int *count,
                                     std::size_t size)
{
  detail::update_moments<2, true>(src, sum, square_sum, nullptr, nullptr, count,
                                  size);
}

inline void nan_subtract_sum_square_count(const double *src, double *sum,
                                          double *square_sum, int *count,
                                          std::size_t size)
{
  detail::update_moments<2, false>(src, sum, square_sum, nullptr, nullptr,
                                   count, size);
}

inline void nan_add_sum_cube_count(const double *src, double *sum,
                                   double *square_sum, double *cube_sum,
                                   int *count, std::size_t size)
{
  detail::update_moments<3, true>(src, sum, square_sum, cube_sum, nullptr,
                                  count, size);
}

inline void nan_subtract_sum_cube_count(const double *src, double *sum,
                                        double *square_sum, double *cube_sum,
                                        int *count, std::size_t size)
{
  detail::update_moments<3, false>(src, sum, square_sum, cube_sum, nullptr,
                                   count, size);
}

inline void nan_add_sum_fourth_count(const double *src, double *sum,
                                     double *square_sum, double *cube_sum,
                                     double *fourth_sum, int *count,
                                     std::size_t size)
{
  detail::update_moments<4, true>(src, sum, square_sum, cube_sum, fourth_sum,
                                  count, size);
}

inline void nan_subtract_sum_fourth_count(const double *src, double *sum,
                                          double *square_sum, double *cube_sum,
                                          double *fourth_sum, int *count,
                                          std::size_t size)
{
  detail::update_moments<4, false>(src, sum, square_sum, cube_sum, fourth_sum,
                                   count, size);
}

inline void mean_from_sum_count(const double *sum, const int *count,
                                double *dst, std::size_t size)
{
  std::size_t i = 0;
  const __m256d zero = _mm256_setzero_pd();
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d valid = _mm256_cmp_pd(count_value, zero, _CMP_GT_OQ);
    const __m256d mean = _mm256_div_pd(_mm256_loadu_pd(sum + i), count_value);
    _mm256_storeu_pd(dst + i, _mm256_blendv_pd(nan, mean, valid));
  }
  for (; i < size; ++i)
    dst[i] = count[i] > 0 ? sum[i] / count[i]
                          : std::numeric_limits<double>::quiet_NaN();
}

inline void std_from_sum_square_count(const double *sum,
                                      const double *square_sum,
                                      const int *count, double *dst,
                                      std::size_t size)
{
  std::size_t i = 0;
  const __m256d zero = _mm256_setzero_pd();
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d valid = _mm256_cmp_pd(count_value, zero, _CMP_GT_OQ);
    const __m256d sum_value = _mm256_loadu_pd(sum + i);
    const __m256d mean = _mm256_div_pd(sum_value, count_value);
    const __m256d variance =
        _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(square_sum + i),
                                    _mm256_mul_pd(sum_value, mean)),
                      count_value);
    const __m256d value = _mm256_sqrt_pd(variance);
    _mm256_storeu_pd(dst + i, _mm256_blendv_pd(nan, value, valid));
  }
  for (; i < size; ++i) {
    if (count[i] > 0) {
      const double mean = sum[i] / count[i];
      dst[i] = std::sqrt((square_sum[i] - sum[i] * mean) / count[i]);
    } else {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
    }
  }
}

inline void demean_from_sum_count(const double *src, const double *sum,
                                  const int *count, double *dst,
                                  std::size_t size)
{
  std::size_t i = 0;
  const __m256d zero = _mm256_setzero_pd();
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d valid = _mm256_cmp_pd(count_value, zero, _CMP_GT_OQ);
    const __m256d mean = _mm256_div_pd(_mm256_loadu_pd(sum + i), count_value);
    const __m256d value = _mm256_sub_pd(_mm256_loadu_pd(src + i), mean);
    _mm256_storeu_pd(dst + i, _mm256_blendv_pd(nan, value, valid));
  }
  for (; i < size; ++i)
    dst[i] = count[i] > 0 ? src[i] - sum[i] / count[i]
                          : std::numeric_limits<double>::quiet_NaN();
}

inline void mean_std_ratio_from_sum_square_count(const double *sum,
                                                 const double *square_sum,
                                                 const int *count, double *dst,
                                                 std::size_t size)
{
  std::size_t i = 0;
  const __m256d zero = _mm256_setzero_pd();
  const __m256d epsilon = _mm256_set1_pd(1e-9);
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d sum_value = _mm256_loadu_pd(sum + i);
    const __m256d mean = _mm256_div_pd(sum_value, count_value);
    const __m256d variance =
        _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(square_sum + i),
                                    _mm256_mul_pd(sum_value, mean)),
                      count_value);
    const __m256d stddev = _mm256_sqrt_pd(variance);
    const __m256d valid_count = _mm256_cmp_pd(count_value, zero, _CMP_GT_OQ);
    const __m256d valid_std = _mm256_cmp_pd(stddev, epsilon, _CMP_GE_OQ);
    const __m256d value = _mm256_div_pd(mean, stddev);
    _mm256_storeu_pd(
        dst + i,
        _mm256_blendv_pd(nan, value, _mm256_and_pd(valid_count, valid_std)));
  }
  for (; i < size; ++i) {
    if (count[i] <= 0) {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const double mean = sum[i] / count[i];
    const double stddev = std::sqrt((square_sum[i] - sum[i] * mean) / count[i]);
    dst[i] = std::abs(stddev) < 1e-9 ? std::numeric_limits<double>::quiet_NaN()
                                     : mean / stddev;
  }
}

inline void zscore_from_sum_square_count(const double *src, const double *sum,
                                         const double *square_sum,
                                         const int *count, double *dst,
                                         std::size_t size)
{
  std::size_t i = 0;
  const __m256d zero = _mm256_setzero_pd();
  const __m256d epsilon = _mm256_set1_pd(1e-9);
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d sum_value = _mm256_loadu_pd(sum + i);
    const __m256d mean = _mm256_div_pd(sum_value, count_value);
    const __m256d variance =
        _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(square_sum + i),
                                    _mm256_mul_pd(sum_value, mean)),
                      count_value);
    const __m256d stddev = _mm256_sqrt_pd(variance);
    const __m256d valid_count = _mm256_cmp_pd(count_value, zero, _CMP_GT_OQ);
    const __m256d valid_std = _mm256_cmp_pd(stddev, epsilon, _CMP_GE_OQ);
    const __m256d value =
        _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(src + i), mean), stddev);
    _mm256_storeu_pd(
        dst + i,
        _mm256_blendv_pd(nan, value, _mm256_and_pd(valid_count, valid_std)));
  }
  for (; i < size; ++i) {
    if (count[i] <= 0) {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const double mean = sum[i] / count[i];
    const double stddev = std::sqrt((square_sum[i] - sum[i] * mean) / count[i]);
    dst[i] = std::abs(stddev) < 1e-9 ? std::numeric_limits<double>::quiet_NaN()
                                     : (src[i] - mean) / stddev;
  }
}

inline void skew_from_moments(const double *sum, const double *square_sum,
                              const double *cube_sum, const int *count,
                              double *dst, std::size_t size)
{
  std::size_t i = 0;
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d three = _mm256_set1_pd(3.0);
  const __m256d two = _mm256_set1_pd(2.0);
  const __m256d variance_epsilon =
      _mm256_set1_pd(std::numeric_limits<double>::epsilon());
  const __m256d std_epsilon = _mm256_set1_pd(1e-9);
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d inverse_count = _mm256_div_pd(one, count_value);
    const __m256d mean = _mm256_mul_pd(_mm256_loadu_pd(sum + i), inverse_count);
    const __m256d second =
        _mm256_mul_pd(_mm256_loadu_pd(square_sum + i), inverse_count);
    const __m256d variance = _mm256_sub_pd(second, _mm256_mul_pd(mean, mean));
    const __m256d stddev = _mm256_sqrt_pd(variance);
    const __m256d mean_squared = _mm256_mul_pd(mean, mean);
    const __m256d third = _mm256_add_pd(
        _mm256_sub_pd(
            _mm256_mul_pd(_mm256_loadu_pd(cube_sum + i), inverse_count),
            _mm256_mul_pd(three, _mm256_mul_pd(mean, second))),
        _mm256_mul_pd(two, _mm256_mul_pd(mean_squared, mean)));
    const __m256d denominator =
        _mm256_mul_pd(stddev, _mm256_mul_pd(stddev, stddev));
    __m256d valid = _mm256_cmp_pd(count_value, one, _CMP_GT_OQ);
    valid = _mm256_and_pd(
        valid, _mm256_cmp_pd(variance, variance_epsilon, _CMP_GT_OQ));
    valid =
        _mm256_and_pd(valid, _mm256_cmp_pd(stddev, std_epsilon, _CMP_GE_OQ));
    _mm256_storeu_pd(
        dst + i,
        _mm256_blendv_pd(nan, _mm256_div_pd(third, denominator), valid));
  }
  for (; i < size; ++i) {
    if (count[i] < 2) {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const double inverse_count = 1.0 / count[i];
    const double mean = sum[i] * inverse_count;
    const double second = square_sum[i] * inverse_count;
    const double variance = second - mean * mean;
    const double stddev = std::sqrt(variance);
    if (!(variance > std::numeric_limits<double>::epsilon()) || stddev < 1e-9) {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const double third = cube_sum[i] * inverse_count - 3.0 * mean * second +
        2.0 * mean * mean * mean;
    dst[i] = third / (stddev * stddev * stddev);
  }
}

inline void kurt_from_moments(const double *sum, const double *square_sum,
                              const double *cube_sum, const double *fourth_sum,
                              const int *count, double *dst, std::size_t size)
{
  std::size_t i = 0;
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d three = _mm256_set1_pd(3.0);
  const __m256d four = _mm256_set1_pd(4.0);
  const __m256d six = _mm256_set1_pd(6.0);
  const __m256d variance_epsilon =
      _mm256_set1_pd(std::numeric_limits<double>::epsilon());
  const __m256d std_epsilon = _mm256_set1_pd(1e-9);
  const __m256d nan = _mm256_set1_pd(std::numeric_limits<double>::quiet_NaN());
  for (; i + 4 <= size; i += 4) {
    const __m256d count_value = _mm256_cvtepi32_pd(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(count + i)));
    const __m256d inverse_count = _mm256_div_pd(one, count_value);
    const __m256d mean = _mm256_mul_pd(_mm256_loadu_pd(sum + i), inverse_count);
    const __m256d second =
        _mm256_mul_pd(_mm256_loadu_pd(square_sum + i), inverse_count);
    const __m256d variance = _mm256_sub_pd(second, _mm256_mul_pd(mean, mean));
    const __m256d stddev = _mm256_sqrt_pd(variance);
    const __m256d mean_squared = _mm256_mul_pd(mean, mean);
    __m256d fourth =
        _mm256_mul_pd(_mm256_loadu_pd(fourth_sum + i), inverse_count);
    fourth = _mm256_sub_pd(
        fourth,
        _mm256_mul_pd(four,
                      _mm256_mul_pd(mean,
                                    _mm256_mul_pd(_mm256_loadu_pd(cube_sum + i),
                                                  inverse_count))));
    fourth = _mm256_add_pd(
        fourth, _mm256_mul_pd(six, _mm256_mul_pd(mean_squared, second)));
    fourth = _mm256_sub_pd(
        fourth,
        _mm256_mul_pd(three, _mm256_mul_pd(mean_squared, mean_squared)));
    __m256d valid = _mm256_cmp_pd(count_value, one, _CMP_GT_OQ);
    valid = _mm256_and_pd(
        valid, _mm256_cmp_pd(variance, variance_epsilon, _CMP_GT_OQ));
    valid =
        _mm256_and_pd(valid, _mm256_cmp_pd(stddev, std_epsilon, _CMP_GE_OQ));
    _mm256_storeu_pd(
        dst + i,
        _mm256_blendv_pd(
            nan, _mm256_div_pd(fourth, _mm256_mul_pd(variance, variance)),
            valid));
  }
  for (; i < size; ++i) {
    if (count[i] < 2) {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const double inverse_count = 1.0 / count[i];
    const double mean = sum[i] * inverse_count;
    const double second = square_sum[i] * inverse_count;
    const double variance = second - mean * mean;
    const double stddev = std::sqrt(variance);
    if (!(variance > std::numeric_limits<double>::epsilon()) || stddev < 1e-9) {
      dst[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const double fourth = fourth_sum[i] * inverse_count -
        4.0 * mean * cube_sum[i] * inverse_count + 6.0 * mean * mean * second -
        3.0 * mean * mean * mean * mean;
    const double variance_squared = variance * variance;
    dst[i] = fourth / variance_squared;
  }
}

struct SumCount {
  double sum;
  std::size_t count;
};

struct SumSquareCount {
  double sum;
  double square_sum;
  std::size_t count;
};

inline SumCount reduce_sum_count(const double *src, std::size_t size)
{
  __m256d sums[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(),
                     _mm256_setzero_pd(), _mm256_setzero_pd()};
  std::size_t count = 0;
  std::size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    for (std::size_t lane = 0; lane < 4; ++lane) {
      const __m256d value = _mm256_loadu_pd(src + i + lane * 4);
      const __m256d valid = detail::non_nan_mask(value);
      sums[lane] = _mm256_add_pd(sums[lane], detail::mask_value(value, valid));
      count += static_cast<std::size_t>(
          __builtin_popcount(static_cast<unsigned>(_mm256_movemask_pd(valid))));
    }
  }
  __m256d total = _mm256_add_pd(_mm256_add_pd(sums[0], sums[1]),
                                _mm256_add_pd(sums[2], sums[3]));
  for (; i + 4 <= size; i += 4) {
    const __m256d value = _mm256_loadu_pd(src + i);
    const __m256d valid = detail::non_nan_mask(value);
    total = _mm256_add_pd(total, detail::mask_value(value, valid));
    count += static_cast<std::size_t>(
        __builtin_popcount(static_cast<unsigned>(_mm256_movemask_pd(valid))));
  }
  double sum = detail::horizontal_sum(total);
  for (; i < size; ++i) {
    if (!std::isnan(src[i])) {
      sum += src[i];
      ++count;
    }
  }
  return {sum, count};
}

inline SumSquareCount reduce_sum_square_count(const double *src,
                                              std::size_t size)
{
  __m256d sums[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(),
                     _mm256_setzero_pd(), _mm256_setzero_pd()};
  __m256d squares[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(),
                        _mm256_setzero_pd(), _mm256_setzero_pd()};
  std::size_t count = 0;
  std::size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    for (std::size_t lane = 0; lane < 4; ++lane) {
      const __m256d value = _mm256_loadu_pd(src + i + lane * 4);
      const __m256d valid = detail::non_nan_mask(value);
      const __m256d x = detail::mask_value(value, valid);
      sums[lane] = _mm256_add_pd(sums[lane], x);
      squares[lane] = _mm256_add_pd(squares[lane], _mm256_mul_pd(x, x));
      count += static_cast<std::size_t>(
          __builtin_popcount(static_cast<unsigned>(_mm256_movemask_pd(valid))));
    }
  }
  __m256d sum = _mm256_add_pd(_mm256_add_pd(sums[0], sums[1]),
                              _mm256_add_pd(sums[2], sums[3]));
  __m256d square_sum = _mm256_add_pd(_mm256_add_pd(squares[0], squares[1]),
                                     _mm256_add_pd(squares[2], squares[3]));
  for (; i + 4 <= size; i += 4) {
    const __m256d value = _mm256_loadu_pd(src + i);
    const __m256d valid = detail::non_nan_mask(value);
    const __m256d x = detail::mask_value(value, valid);
    sum = _mm256_add_pd(sum, x);
    square_sum = _mm256_add_pd(square_sum, _mm256_mul_pd(x, x));
    count += static_cast<std::size_t>(
        __builtin_popcount(static_cast<unsigned>(_mm256_movemask_pd(valid))));
  }
  double scalar_sum = detail::horizontal_sum(sum);
  double scalar_square_sum = detail::horizontal_sum(square_sum);
  for (; i < size; ++i) {
    if (!std::isnan(src[i])) {
      scalar_sum += src[i];
      scalar_square_sum += src[i] * src[i];
      ++count;
    }
  }
  return {scalar_sum, scalar_square_sum, count};
}

inline double reduce_sum(const double *src, std::size_t size)
{
  return reduce_sum_count(src, size).sum;
}

inline double reduce_mean(const double *src, std::size_t size)
{
  const SumCount value = reduce_sum_count(src, size);
  return value.count > 0 ? value.sum / value.count : 0.0;
}

inline double reduce_std(const double *src, std::size_t size)
{
  const SumCount value = reduce_sum_count(src, size);
  if (value.count == 0) return 0.0;
  const __m256d mean = _mm256_set1_pd(value.sum / value.count);
  __m256d squares[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(),
                        _mm256_setzero_pd(), _mm256_setzero_pd()};
  std::size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    for (std::size_t lane = 0; lane < 4; ++lane) {
      const __m256d input = _mm256_loadu_pd(src + i + lane * 4);
      const __m256d valid = detail::non_nan_mask(input);
      const __m256d difference =
          detail::mask_value(_mm256_sub_pd(input, mean), valid);
      squares[lane] =
          _mm256_add_pd(squares[lane], _mm256_mul_pd(difference, difference));
    }
  }
  __m256d square_sum = _mm256_add_pd(_mm256_add_pd(squares[0], squares[1]),
                                     _mm256_add_pd(squares[2], squares[3]));
  for (; i + 4 <= size; i += 4) {
    const __m256d input = _mm256_loadu_pd(src + i);
    const __m256d valid = detail::non_nan_mask(input);
    const __m256d difference =
        detail::mask_value(_mm256_sub_pd(input, mean), valid);
    square_sum =
        _mm256_add_pd(square_sum, _mm256_mul_pd(difference, difference));
  }
  double scalar_square_sum = detail::horizontal_sum(square_sum);
  const double scalar_mean = value.sum / value.count;
  for (; i < size; ++i) {
    if (!std::isnan(src[i])) {
      const double difference = src[i] - scalar_mean;
      scalar_square_sum += difference * difference;
    }
  }
  return std::sqrt(scalar_square_sum / value.count);
}

inline void replace_non_nan(const double *src, double *dst, std::size_t size,
                            double value)
{
  std::size_t i = 0;
  const __m256d replacement = _mm256_set1_pd(value);
  for (; i + 4 <= size; i += 4) {
    const __m256d input = _mm256_loadu_pd(src + i);
    _mm256_storeu_pd(
        dst + i,
        _mm256_blendv_pd(input, replacement, detail::non_nan_mask(input)));
  }
  for (; i < size; ++i) dst[i] = std::isnan(src[i]) ? src[i] : value;
}

inline void demean_non_nan(const double *src, double *dst, std::size_t size,
                           double mean)
{
  std::size_t i = 0;
  const __m256d mean_value = _mm256_set1_pd(mean);
  for (; i + 4 <= size; i += 4) {
    const __m256d input = _mm256_loadu_pd(src + i);
    const __m256d value = _mm256_sub_pd(input, mean_value);
    _mm256_storeu_pd(
        dst + i, _mm256_blendv_pd(input, value, detail::non_nan_mask(input)));
  }
  for (; i < size; ++i) dst[i] = std::isnan(src[i]) ? src[i] : src[i] - mean;
}

enum class BinaryOp { add, subtract, multiply, divide };

template <BinaryOp Op>
inline void binary_block(const double *left, const double *right, double *dst,
                         std::size_t offset)
{
  const __m256d a = _mm256_loadu_pd(left + offset);
  const __m256d b = _mm256_loadu_pd(right + offset);
  __m256d out;
  if constexpr (Op == BinaryOp::add) out = _mm256_add_pd(a, b);
  if constexpr (Op == BinaryOp::subtract) out = _mm256_sub_pd(a, b);
  if constexpr (Op == BinaryOp::multiply) out = _mm256_mul_pd(a, b);
  if constexpr (Op == BinaryOp::divide) out = _mm256_div_pd(a, b);
  _mm256_storeu_pd(dst + offset, out);
}

template <BinaryOp Op>
inline void binary_tail(const double *left, const double *right, double *dst,
                        std::size_t begin, std::size_t size)
{
  std::size_t i = begin;
  for (; i + 4 <= size; i += 4) binary_block<Op>(left, right, dst, i);
  for (; i < size; ++i) {
    if constexpr (Op == BinaryOp::add) dst[i] = left[i] + right[i];
    if constexpr (Op == BinaryOp::subtract) dst[i] = left[i] - right[i];
    if constexpr (Op == BinaryOp::multiply) dst[i] = left[i] * right[i];
    if constexpr (Op == BinaryOp::divide) dst[i] = left[i] / right[i];
  }
}

template <BinaryOp Op>
inline void binary(const double *left, const double *right, double *dst,
                   std::size_t size)
{
  binary_tail<Op>(left, right, dst, 0, size);
}

template <BinaryOp Op>
inline void binary_unrolled4(const double *left, const double *right,
                             double *dst, std::size_t size)
{
  std::size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    binary_block<Op>(left, right, dst, i);
    binary_block<Op>(left, right, dst, i + 4);
    binary_block<Op>(left, right, dst, i + 8);
    binary_block<Op>(left, right, dst, i + 12);
  }
  binary_tail<Op>(left, right, dst, i, size);
}

inline void add(const double *a, const double *b, double *out, std::size_t n)
{
  binary<BinaryOp::add>(a, b, out, n);
}
inline void subtract(const double *a, const double *b, double *out,
                     std::size_t n)
{
  binary<BinaryOp::subtract>(a, b, out, n);
}
inline void multiply(const double *a, const double *b, double *out,
                     std::size_t n)
{
  binary<BinaryOp::multiply>(a, b, out, n);
}
inline void divide(const double *a, const double *b, double *out, std::size_t n)
{
  binary<BinaryOp::divide>(a, b, out, n);
}

inline void add_unrolled4(const double *a, const double *b, double *out,
                          std::size_t n)
{
  binary_unrolled4<BinaryOp::add>(a, b, out, n);
}
inline void subtract_unrolled4(const double *a, const double *b, double *out,
                               std::size_t n)
{
  binary_unrolled4<BinaryOp::subtract>(a, b, out, n);
}
inline void multiply_unrolled4(const double *a, const double *b, double *out,
                               std::size_t n)
{
  binary_unrolled4<BinaryOp::multiply>(a, b, out, n);
}
inline void divide_unrolled4(const double *a, const double *b, double *out,
                             std::size_t n)
{
  binary_unrolled4<BinaryOp::divide>(a, b, out, n);
}

inline void abs(const double *src, double *dst, std::size_t size)
{
  std::size_t i = 0;
  const __m256d mask =
      _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
  for (; i + 4 <= size; i += 4)
    _mm256_storeu_pd(dst + i, _mm256_and_pd(_mm256_loadu_pd(src + i), mask));
  for (; i < size; ++i) dst[i] = std::abs(src[i]);
}

inline void negate(const double *src, double *dst, std::size_t size)
{
  std::size_t i = 0;
  const __m256d sign = _mm256_set1_pd(-0.0);
  for (; i + 4 <= size; i += 4)
    _mm256_storeu_pd(dst + i, _mm256_xor_pd(_mm256_loadu_pd(src + i), sign));
  for (; i < size; ++i) dst[i] = -src[i];
}

inline void safe_divide(const double *numerator, const double *denominator,
                        double *dst, std::size_t size, double fill_value,
                        double epsilon = 1e-9)
{
  divide(numerator, denominator, dst, size);
  for (std::size_t i = 0; i < size; ++i)
    if (std::abs(denominator[i]) < epsilon) dst[i] = fill_value;
}

inline void safe_divide_unrolled4(const double *numerator,
                                  const double *denominator, double *dst,
                                  std::size_t size, double fill_value,
                                  double epsilon = 1e-9)
{
  divide_unrolled4(numerator, denominator, dst, size);
  for (std::size_t i = 0; i < size; ++i)
    if (std::abs(denominator[i]) < epsilon) dst[i] = fill_value;
}

}  // namespace factor_compute::simd
