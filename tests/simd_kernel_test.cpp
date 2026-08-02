#include <array>
#include <cmath>
#include <gtest/gtest.h>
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

  safe_divide(numerator.data(), denominator.data(), out.data(), out.size(),
              nan);
  EXPECT_DOUBLE_EQ(out[0], 1.0);
  EXPECT_TRUE(std::isnan(out[1]));
  EXPECT_TRUE(std::isnan(out[2]));
  EXPECT_DOUBLE_EQ(out[3], -2.0);
  EXPECT_DOUBLE_EQ(out[4], 1.0);
}

TEST(SimdKernelTest, UnrolledBinaryOperationsHandleAllLoopSections)
{
  constexpr std::size_t size = 23;
  std::array<double, size> left{};
  std::array<double, size> right{};
  std::array<double, size> expected{};
  std::array<double, size> actual{};
  for (std::size_t i = 0; i < size; ++i) {
    left[i] = static_cast<double>(i) - 11.0;
    right[i] = static_cast<double>(i + 1);
  }

  add(left.data(), right.data(), expected.data(), size);
  add_unrolled4(left.data(), right.data(), actual.data(), size);
  EXPECT_EQ(actual, expected);

  subtract(left.data(), right.data(), expected.data(), size);
  subtract_unrolled4(left.data(), right.data(), actual.data(), size);
  EXPECT_EQ(actual, expected);

  multiply(left.data(), right.data(), expected.data(), size);
  multiply_unrolled4(left.data(), right.data(), actual.data(), size);
  EXPECT_EQ(actual, expected);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  right[3] = 0.0;
  right[17] = 1e-10;
  safe_divide(left.data(), right.data(), expected.data(), size, nan);
  safe_divide_unrolled4(left.data(), right.data(), actual.data(), size, nan);
  for (std::size_t i = 0; i < size; ++i) {
    if (std::isnan(expected[i]))
      EXPECT_TRUE(std::isnan(actual[i]));
    else
      EXPECT_DOUBLE_EQ(actual[i], expected[i]);
  }
}

TEST(SimdKernelTest, NanAwareFusedAccumulatorsHandleVectorTail)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::array<double, 7> values{1, nan, -2, 3, 4, nan, -1};
  std::array<double, 7> sum{};
  std::array<double, 7> square_sum{};
  std::array<double, 7> cube_sum{};
  std::array<double, 7> fourth_sum{};
  std::array<int, 7> count{};

  nan_add_sum_fourth_count(values.data(), sum.data(), square_sum.data(),
                           cube_sum.data(), fourth_sum.data(), count.data(),
                           values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (std::isnan(values[i])) {
      EXPECT_EQ(count[i], 0);
      EXPECT_DOUBLE_EQ(sum[i], 0.0);
      continue;
    }
    EXPECT_EQ(count[i], 1);
    EXPECT_DOUBLE_EQ(sum[i], values[i]);
    EXPECT_DOUBLE_EQ(square_sum[i], values[i] * values[i]);
    EXPECT_DOUBLE_EQ(cube_sum[i], values[i] * values[i] * values[i]);
    EXPECT_DOUBLE_EQ(fourth_sum[i],
                     values[i] * values[i] * values[i] * values[i]);
  }

  nan_subtract_sum_fourth_count(values.data(), sum.data(), square_sum.data(),
                                cube_sum.data(), fourth_sum.data(),
                                count.data(), values.size());
  EXPECT_EQ(count, (std::array<int, 7>{0, 0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(sum, (std::array<double, 7>{0, 0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(square_sum, (std::array<double, 7>{0, 0, 0, 0, 0, 0, 0}));
}

TEST(SimdKernelTest, NanAwareAddAndSubtractIgnoreNan)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::array<double, 7> values{1, nan, -2, 3, 4, nan, -1};
  std::array<double, 7> total{10, 10, 10, 10, 10, 10, 10};

  nan_add(values.data(), total.data(), total.size());
  EXPECT_EQ(total, (std::array<double, 7>{11, 10, 8, 13, 14, 10, 9}));
  nan_subtract(values.data(), total.data(), total.size());
  EXPECT_EQ(total, (std::array<double, 7>{10, 10, 10, 10, 10, 10, 10}));
}

TEST(SimdKernelTest, NanAwareReductionsComputeSumMeanAndStd)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::array<double, 19> values{1, nan, -2, 3, 4, nan, -1, 0, 0, 0,
                                      0, 0,   0,  0, 0, 0,   0,  0, 0};

  const SumCount sum_count = reduce_sum_count(values.data(), values.size());
  const SumSquareCount moments =
      reduce_sum_square_count(values.data(), values.size());
  EXPECT_DOUBLE_EQ(sum_count.sum, 5.0);
  EXPECT_EQ(sum_count.count, 17);
  EXPECT_DOUBLE_EQ(moments.sum, 5.0);
  EXPECT_DOUBLE_EQ(moments.square_sum, 31.0);
  EXPECT_EQ(moments.count, 17);
  EXPECT_DOUBLE_EQ(reduce_mean(values.data(), values.size()), 5.0 / 17.0);
  EXPECT_NEAR(reduce_std(values.data(), values.size()),
              std::sqrt(31.0 / 17.0 - 25.0 / (17.0 * 17.0)), 1e-15);
}

}  // namespace
}  // namespace factor_compute::simd
