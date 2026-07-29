#pragma once

#include <cmath>
#include <limits>

namespace FloatUtils {

const float FLOAT_EPSILON = std::numeric_limits<float>::epsilon();
const double DOUBLE_EPSILON = std::numeric_limits<double>::epsilon();

template <typename T>
inline bool isEqual(T a, T b, T epsilon)
{
  return std::fabs(a - b) < epsilon;
}

template <typename T>
inline bool isEqual(T a, T b)
{
  return isEqual(a, b, std::numeric_limits<T>::epsilon());
}

template <typename T>
inline bool isNotEqual(T a, T b, T epsilon)
{
  return !isEqual(a, b, epsilon);
}

template <typename T>
inline bool isNotEqual(T a, T b)
{
  return isNotEqual(a, b, std::numeric_limits<T>::epsilon());
}

template <typename T>
inline bool isLess(T a, T b, T epsilon)
{
  return (b - a) > epsilon;
}

template <typename T>
inline bool isLess(T a, T b)
{
  return isLess(a, b, std::numeric_limits<T>::epsilon());
}

template <typename T>
inline bool isGreater(T a, T b, T epsilon)
{
  return (a - b) > epsilon;
}

template <typename T>
inline bool isGreater(T a, T b)
{
  return isGreater(a, b, std::numeric_limits<T>::epsilon());
}

template <typename T>
inline bool isLessOrEqual(T a, T b, T epsilon)
{
  return isLess(a, b, epsilon) || isEqual(a, b, epsilon);
}

template <typename T>
inline bool isLessOrEqual(T a, T b)
{
  return isLessOrEqual(a, b, std::numeric_limits<T>::epsilon());
}

template <typename T>
inline bool isGreaterOrEqual(T a, T b, T epsilon)
{
  return isGreater(a, b, epsilon) || isEqual(a, b, epsilon);
}

template <typename T>
inline bool isGreaterOrEqual(T a, T b)
{
  return isGreaterOrEqual(a, b, std::numeric_limits<T>::epsilon());
}

}  // namespace FloatUtils
