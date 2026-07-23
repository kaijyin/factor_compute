#pragma once

#include <sstream>
#include <string>
#include <type_traits>
namespace factor_compute {
namespace StringUtils {

template <typename T, typename = typename std::enable_if<
                          std::is_floating_point<T>::value>::type>
std::string ToString(T value) {
  std::ostringstream ss;
  ss << std::defaultfloat << value;
  return ss.str();
}

} // namespace StringUtils

} // namespace factor_compute