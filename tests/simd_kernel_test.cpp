#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>

#include "simd/kernel.h"

namespace factor_compute::simd {
namespace {

TEST(SimdKernelTest, HandlesVectorAndScalarTail)
{
  const std::array<double, 7> left{1, -2, 3, -4, 5, -6, 7};
  const std::array<double, 7> right{2, 3, 4, 5, 6, 7, 8};
  std::array<double, 7> out{};

  add(left.data(), right.data(), out.data(), out.size());
  EXPECT_EQ(out, (std::array<double, 7>{3, 1, 7, 1, 11, 1, 15}));

  abs(left.data(), out.data(), out.size());
  EXPECT_EQ(out, (std::array<double, 7>{1, 2, 3, 4, 5, 6, 7}));
}

TEST(SimdKernelTest, SafeDivideFillsNearZeroDenominators)
{
  const std::array<double, 5> numerator{1, 2, 3, 4, 5};
  const std::array<double, 5> denominator{1, 0, 1e-10, -2, 5};
  std::array<double, 5> out{};
  const double nan = std::numeric_limits<double>::quiet_NaN();

  safe_divide(numerator.data(), denominator.data(), out.data(), out.size(), nan);
  EXPECT_DOUBLE_EQ(out[0], 1.0);
  EXPECT_TRUE(std::isnan(out[1]));
  EXPECT_TRUE(std::isnan(out[2]));
  EXPECT_DOUBLE_EQ(out[3], -2.0);
  EXPECT_DOUBLE_EQ(out[4], 1.0);
}

}  // namespace
}  // namespace factor_compute::simd
