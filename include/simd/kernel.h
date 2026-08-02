#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <immintrin.h>

namespace factor_compute::simd {

inline constexpr const char *backend_name() { return "avx2"; }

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

enum class BinaryOp { add, subtract, multiply, divide };

template <BinaryOp Op>
inline void binary(const double *left, const double *right, double *dst,
                   std::size_t size)
{
  std::size_t i = 0;
  for (; i + 4 <= size; i += 4) {
    const __m256d a = _mm256_loadu_pd(left + i);
    const __m256d b = _mm256_loadu_pd(right + i);
    __m256d out;
    if constexpr (Op == BinaryOp::add) out = _mm256_add_pd(a, b);
    if constexpr (Op == BinaryOp::subtract) out = _mm256_sub_pd(a, b);
    if constexpr (Op == BinaryOp::multiply) out = _mm256_mul_pd(a, b);
    if constexpr (Op == BinaryOp::divide) out = _mm256_div_pd(a, b);
    _mm256_storeu_pd(dst + i, out);
  }
  for (; i < size; ++i) {
    if constexpr (Op == BinaryOp::add) dst[i] = left[i] + right[i];
    if constexpr (Op == BinaryOp::subtract) dst[i] = left[i] - right[i];
    if constexpr (Op == BinaryOp::multiply) dst[i] = left[i] * right[i];
    if constexpr (Op == BinaryOp::divide) dst[i] = left[i] / right[i];
  }
}

inline void add(const double *a, const double *b, double *out, std::size_t n)
{ binary<BinaryOp::add>(a, b, out, n); }
inline void subtract(const double *a, const double *b, double *out, std::size_t n)
{ binary<BinaryOp::subtract>(a, b, out, n); }
inline void multiply(const double *a, const double *b, double *out, std::size_t n)
{ binary<BinaryOp::multiply>(a, b, out, n); }
inline void divide(const double *a, const double *b, double *out, std::size_t n)
{ binary<BinaryOp::divide>(a, b, out, n); }

inline void abs(const double *src, double *dst, std::size_t size)
{
  std::size_t i = 0;
  const __m256d mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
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

}  // namespace factor_compute::simd
