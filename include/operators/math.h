#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <typeinfo>
#include <vector>

#include "baseoperator.h"
#include "utils/floatutils.h"
#include "utils/mathutils.h"
#include "simd/kernel.h"

namespace factor_compute {

template <typename RealOp>
class StatelessUnaryOp : public BaseOperator {
public:
  explicit StatelessUnaryOp(const OpInitArgs &init_args) :
      BaseOperator(init_args)
  {
  }
  // Static factory method that derived classes will inherit
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    if (args.size() != 1 || args[0].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    return OperatorPtr(new RealOp(init_args));
  }

  // Static method for argument types that derived classes will inherit
  static std::vector<ArgType> ArgTypes() { return {ArgType::Operator}; }
};

template <typename RealOp>
class StatelessBinaryOp : public BaseOperator {
public:
  explicit StatelessBinaryOp(const OpInitArgs &init_args) :
      BaseOperator(init_args)
  {
  }
  // Static factory method that derived classes will inherit
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    return OperatorPtr(new RealOp(init_args));
  }

  // Static method for argument types that derived classes will inherit
  static std::vector<ArgType> ArgTypes()
  {
    return {ArgType::Operator, ArgType::Operator};
  }
};

template <typename RealOp>
class StatelessTernaryOp : public BaseOperator {
public:
  explicit StatelessTernaryOp(const OpInitArgs &init_args) :
      BaseOperator(init_args)
  {
  }
  // Static factory method that derived classes will inherit
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    if (args.size() != 3 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    return OperatorPtr(new RealOp(init_args));
  }

  // Static method for argument types that derived classes will inherit
  static std::vector<ArgType> ArgTypes()
  {
    return {ArgType::Operator, ArgType::Operator, ArgType::Operator};
  }
};

// Stateless unary operator with one double parameter.
template <typename RealOp>
class StatelessUnaryDoubleParamOp : public BaseOperator {
public:
  StatelessUnaryDoubleParamOp(double param, const OpInitArgs &init_args) :
      BaseOperator(init_args), param_(param)
  {
  }
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Double) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    double param = args[1].GetDouble();
    return OperatorPtr(new RealOp(param, init_args));
  }

  static std::vector<ArgType> ArgTypes()
  {
    return {ArgType::Operator, ArgType::Double};
  }

  double GetParam() const { return param_; }

private:
  double param_;
};

class NullOp : public StatelessUnaryOp<NullOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    std::copy(child_output.begin(), child_output.end(), result.begin());
  }
  using StatelessUnaryOp::StatelessUnaryOp;
};

class InverseOp : public StatelessUnaryOp<InverseOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    std::vector<double> ones(child_output.size(), 1.0);
    simd::safe_divide(ones.data(), child_output.data(), result.data(),
                      result.size(), std::numeric_limits<double>::quiet_NaN());
  }
  using StatelessUnaryOp::StatelessUnaryOp;
};

class PositiveOp : public StatelessUnaryOp<PositiveOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();

    // Use standard C++ approach with FloatUtils
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output[i]) ||
          FloatUtils::isLess(child_output[i], 0.0)) {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      } else {
        result[i] = child_output[i];
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class NegativeOp : public StatelessUnaryOp<NegativeOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();

    // Use standard C++ approach with FloatUtils
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output[i]) ||
          FloatUtils::isGreater(child_output[i], 0.0)) {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      } else {
        result[i] = child_output[i];
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class ReluOp : public StatelessUnaryOp<ReluOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output[i])) {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      } else if (FloatUtils::isLess(child_output[i], 0.0)) {
        result[i] = 0.0;
      } else {
        result[i] = child_output[i];
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class IfOp : public StatelessTernaryOp<IfOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto first_output = input.GetColumnData(0);
    const auto second_output = input.GetColumnData(1);
    const auto third_output = input.GetColumnData(2);
    auto result = output.GetColumn();
    int nstock = Nstock();
    for (int i = 0; i < nstock; ++i) {
      if (std::isnan(first_output[i])) {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      } else if (FloatUtils::isLess(first_output[i], 0.0)) {
        result[i] = third_output[i];
      } else {
        result[i] = second_output[i];
      }
    }
  }

public:
  using StatelessTernaryOp::StatelessTernaryOp;
};

class AbsOp : public StatelessUnaryOp<AbsOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    simd::abs(child_output.data(), result.data(), result.size());
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class Log1pOp : public StatelessUnaryOp<Log1pOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = std::log1p(child_output[i]);
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class Power2Op : public StatelessUnaryOp<Power2Op> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    simd::multiply(child_output.data(), child_output.data(), result.data(),
                   result.size());
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class Power3Op : public StatelessUnaryOp<Power3Op> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = child_output[i] * child_output[i] * child_output[i];
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class Power4Op : public StatelessUnaryOp<Power4Op> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    for (std::size_t i = 0; i < result.size(); ++i) {
      const double square = child_output[i] * child_output[i];
      result[i] = square * square;
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class SqrtOp : public StatelessUnaryOp<SqrtOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = std::sqrt(child_output[i]);
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class Expm1Op : public StatelessUnaryOp<Expm1Op> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = std::expm1(child_output[i]);
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class MinusOp : public StatelessUnaryOp<MinusOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    simd::negate(child_output.data(), result.data(), result.size());
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsRankOp : public StatelessUnaryOp<CsRankOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    double exp = 1.0;
    simd::copy(child_output.data(), result.data(), result.size());
    MathUtils::power_in_place(result, exp);
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsZscoreOp : public StatelessUnaryOp<CsZscoreOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    simd::copy(child_output.data(), result.data(), result.size());
    MathUtils::normalize_in_place(result, true);
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsDemeanOp : public StatelessUnaryOp<CsDemeanOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();

    // Calculate the finite-value mean explicitly.
    double sum = 0.0;
    size_t count = 0;

    // Compute sum and count of non-NaN values
    for (auto val : child_output) {
      if (!std::isnan(val)) {
        sum += val;
        count++;
      }
    }

    // Calculate mean, default to 0 if no valid values
    double mean = (count > 0) ? sum / count : 0.0;

    simd::copy(child_output.data(), result.data(), result.size());
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] -= mean;
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsMeanOp : public StatelessUnaryOp<CsMeanOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    // Calculate the finite-value mean explicitly.
    double sum = 0.0;
    size_t count = 0;

    // Compute sum and count of non-NaN values
    for (auto val : child_output) {
      if (!std::isnan(val)) {
        sum += val;
        count++;
      }
    }

    // Calculate mean, default to 0 if no valid values
    double mean = (count > 0) ? sum / count : 0.0;

    // Create result tensor
    simd::copy(child_output.data(), result.data(), result.size());

    // Replace all non-NaN values with the mean
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] = mean;
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsStdOp : public StatelessUnaryOp<CsStdOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();

    // Calculate mean and standard deviation manually
    double sum = 0.0;
    size_t count = 0;

    // First pass: compute mean
    for (auto val : child_output) {
      if (!std::isnan(val)) {
        sum += val;
        count++;
      }
    }

    double mean = (count > 0) ? sum / count : 0.0;

    // Second pass: compute variance
    double sum_squared_diff = 0.0;
    for (auto val : child_output) {
      if (!std::isnan(val)) {
        double diff = val - mean;
        sum_squared_diff += diff * diff;
      }
    }

    // Calculate standard deviation
    double stddev = (count > 0) ? std::sqrt(sum_squared_diff / count) : 0.0;

    // Create result tensor
    simd::copy(child_output.data(), result.data(), result.size());

    // Replace all non-NaN values with the standard deviation
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] = stddev;
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsSumOp : public StatelessUnaryOp<CsSumOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();

    // Calculate sum of non-NaN values
    double sum = 0.0;

    // Compute sum of non-NaN values
    for (auto val : child_output) {
      if (!std::isnan(val)) {
        sum += val;
      }
    }

    // Create result tensor
    simd::copy(child_output.data(), result.data(), result.size());

    // Replace all non-NaN values with the sum
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] = sum;
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsMinMaxOp : public StatelessUnaryOp<CsMinMaxOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();

    // Initialize result with original values (will keep NaNs as NaNs)
    simd::copy(child_output.data(), result.data(), result.size());

    // Collect non-NaN values and their indices
    std::vector<std::pair<double, size_t>> values_with_indices;
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output[i])) {
        values_with_indices.emplace_back(child_output[i], i);
      }
    }

    // Only proceed if we have valid data
    if (!values_with_indices.empty()) {
      // Find min and max values
      double min_val = values_with_indices[0].first;
      double max_val = values_with_indices[0].first;

      for (const auto &[value, _] : values_with_indices) {
        min_val = std::min(min_val, value);
        max_val = std::max(max_val, value);
      }

      // Avoid division by zero
      if (FloatUtils::isGreater(max_val - min_val, 1e-9)) {
        // Apply min-max scaling to non-NaN values
        for (const auto &[value, index] : values_with_indices) {
          result[index] = (value - min_val) / (max_val - min_val);
        }
      } else {
        // If all values are the same, set all non-NaN values to 0.5
        for (const auto &[_, index] : values_with_indices) {
          result[index] = 0.5;
        }
      }
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsWinsorizeOp : public StatelessUnaryDoubleParamOp<CsWinsorizeOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    const auto child_output = input.GetColumnData();
    auto result = output.GetColumn();
    const auto winsorized = MathUtils::winsorize(child_output, GetParam());
    simd::copy(winsorized.data(), result.data(), result.size());
  }

public:
  using StatelessUnaryDoubleParamOp::StatelessUnaryDoubleParamOp;
};

class GreaterOp : public StatelessBinaryOp<GreaterOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = left_output[i] > right_output[i];
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class LessOp : public StatelessBinaryOp<LessOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = left_output[i] < right_output[i];
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class AddOp : public StatelessBinaryOp<AddOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    simd::add(left_output.data(), right_output.data(), result.data(), result.size());
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class SubtractOp : public StatelessBinaryOp<SubtractOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    simd::subtract(left_output.data(), right_output.data(), result.data(), result.size());
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class MultiplyOp : public StatelessBinaryOp<MultiplyOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    simd::multiply(left_output.data(), right_output.data(), result.data(), result.size());
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class DivideOp : public StatelessBinaryOp<DivideOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    simd::safe_divide(left_output.data(), right_output.data(), result.data(),
                      result.size(), std::numeric_limits<double>::quiet_NaN());
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class ImbalanceOp : public StatelessBinaryOp<ImbalanceOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    std::vector<double> diff(result.size());
    std::vector<double> left_abs(result.size()), right_abs(result.size());
    std::vector<double> sum(result.size());
    simd::subtract(left_output.data(), right_output.data(), diff.data(), result.size());
    simd::abs(left_output.data(), left_abs.data(), result.size());
    simd::abs(right_output.data(), right_abs.data(), result.size());
    simd::add(left_abs.data(), right_abs.data(), sum.data(), result.size());
    simd::safe_divide(diff.data(), sum.data(), result.data(), result.size(),
                      std::numeric_limits<double>::quiet_NaN());
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsOLSResOp : public StatelessBinaryOp<CsOLSResOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x = input.GetLeftColumnData();
    const auto y = input.GetRightColumnData();

    // Check dimensions early
    if (x.size() != y.size() || x.size() == 0) {
      std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
      return;
    }

    std::size_t valid_count = 0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!std::isnan(x[i]) && !std::isnan(y[i])) {
        ++valid_count;
        sum_x += x[i];
        sum_y += y[i];
      }
    }

    // Not enough data points for regression
    if (valid_count < 2) {
      std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate means of valid data
    const double mean_x = sum_x / valid_count;
    const double mean_y = sum_y / valid_count;

    // Calculate covariance and x variance
    double sum_xy = 0.0;
    double sum_xx = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!std::isnan(x[i]) && !std::isnan(y[i])) {
        const double x_centered = x[i] - mean_x;
        const double y_centered = y[i] - mean_y;
        sum_xy += x_centered * y_centered;
        sum_xx += x_centered * x_centered;
      }
    }

    // Protect against division by zero
    if (FloatUtils::isLess(sum_xx, 1e-9)) {
      std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate regression coefficients
    const double beta = sum_xy / sum_xx;
    const double alpha = mean_y - beta * mean_x;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t i = 0; i < x.size(); ++i) {
      result[i] = std::isnan(x[i]) || std::isnan(y[i])
          ? nan
          : y[i] - (alpha + beta * x[i]);
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupDemeanOp : public StatelessBinaryOp<CsGroupDemeanOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();

    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (!values.empty()) {
        // Calculate mean for current group
        double sum = 0.0;
        for (const auto &[value, _] : values) {
          sum += value;
        }
        double mean = sum / values.size();

        // Demean values in current group
        for (const auto &[_, index] : values) {
          result[index] = x_output[index] - mean;
        }
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupRankOp : public StatelessBinaryOp<CsGroupRankOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();

    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (!values.empty()) {
        // Sort values once per group
        std::sort(values.begin(), values.end());

        // Calculate ranks in a single pass
        size_t current_rank = 0;
        double prev_value = values[0].first;

        for (size_t i = 0; i < values.size(); ++i) {
          if (values[i].first != prev_value) {
            current_rank = i;
            prev_value = values[i].first;
          }

          // Calculate normalized rank [-0.5, 0.5]
          double normalized_rank =
              (static_cast<double>(current_rank) / (values.size() - 1)) - 0.5;
          result[values[i].second] = normalized_rank;
        }
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupMinMaxOp : public StatelessBinaryOp<CsGroupMinMaxOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();
    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.size() <= 1) {
        // Single value or empty group - position is 0
        for (const auto &[_, index] : values) {
          result[index] = 0.0;
        }
        continue;
      }

      // Find min and max values in current group
      double min_val = std::numeric_limits<double>::max();
      double max_val = std::numeric_limits<double>::lowest();

      for (const auto &[value, _] : values) {
        min_val = std::min(min_val, value);
        max_val = std::max(max_val, value);
      }

      // Min-max scaling to [0, 1]
      double range = max_val - min_val;
      if (FloatUtils::isGreater(range, 1e-9)) {
        for (const auto &[value, index] : values) {
          result[index] = (value - min_val) / range;
        }
      } else {
        // All values are the same
        double position = 0.5;  // Middle position when all values are equal
        for (const auto &[_, index] : values) {
          result[index] = position;
        }
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupZscoreOp : public StatelessBinaryOp<CsGroupZscoreOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();

    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.size() <= 1) {
        // Single value or empty group - zscore is 0
        for (const auto &[_, index] : values) {
          result[index] = 0.0;
        }
        continue;
      }

      // Calculate mean for the group
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }
      double mean = sum / values.size();

      // Calculate standard deviation
      double sum_sq_diff = 0.0;
      for (const auto &[value, _] : values) {
        double diff = value - mean;
        sum_sq_diff += diff * diff;
      }
      double stddev = std::sqrt(sum_sq_diff / values.size());

      // Apply zscore normalization
      if (FloatUtils::isGreater(stddev, 1e-9)) {
        for (const auto &[value, index] : values) {
          result[index] = (value - mean) / stddev;
        }
      } else {
        // All values are the same, stddev is 0
        for (const auto &[_, index] : values) {
          result[index] = 0.0;
        }
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupMeanOp : public StatelessBinaryOp<CsGroupMeanOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();

    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.empty()) {
        continue;
      }

      // Calculate mean for the group
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }
      double mean = sum / values.size();

      // Fill all elements in the group with the mean value
      for (const auto &[_, index] : values) {
        result[index] = mean;
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupSumOp : public StatelessBinaryOp<CsGroupSumOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();

    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.empty()) {
        continue;
      }

      // Calculate sum for the group
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }

      // Fill all elements in the group with the sum value
      for (const auto &[_, index] : values) {
        result[index] = sum;
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsGroupStdOp : public StatelessBinaryOp<CsGroupStdOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto group_output = input.GetRightColumnData();

    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Use map to organize values by group
    std::unordered_map<double, std::vector<std::pair<double, size_t>>>
        group_values;

    // Single pass to collect valid values and organize by group
    for (size_t i = 0; i < group_output.size(); ++i) {
      double group = group_output[i];
      if (!std::isnan(group) && FloatUtils::isGreaterOrEqual(group, 0.0)) {
        if (!std::isnan(x_output[i])) {
          group_values[group].emplace_back(x_output[i], i);
        } else {
          result[i] = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
    }

    // Process each group's values
    for (auto &[group, values] : group_values) {
      if (values.size() <= 1) {
        // Single value or empty group - std is 0
        for (const auto &[_, index] : values) {
          result[index] = 0.0;
        }
        continue;
      }

      // Calculate mean for the group first
      double sum = 0.0;
      for (const auto &[value, _] : values) {
        sum += value;
      }
      double mean = sum / values.size();

      // Calculate standard deviation
      double sum_sq_diff = 0.0;
      for (const auto &[value, _] : values) {
        double diff = value - mean;
        sum_sq_diff += diff * diff;
      }
      double stddev = std::sqrt(sum_sq_diff / values.size());

      // Fill all elements in the group with the stddev value
      for (const auto &[_, index] : values) {
        result[index] = stddev;
      }
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class CsMaskOp : public StatelessBinaryOp<CsMaskOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto x_output = input.GetLeftColumnData();
    const auto mask_output = input.GetRightColumnData();

    // Create output tensor
    simd::copy(x_output.data(), result.data(), result.size());

    // Apply mask: if mask_value <= 0 or is NaN, set result to NaN
    for (size_t i = 0; i < mask_output.size(); ++i) {
      double mask_value = mask_output[i];
      if (std::isnan(mask_value) ||
          FloatUtils::isLessOrEqual(mask_value, 0.0)) {
        result[i] = std::numeric_limits<double>::quiet_NaN();
      }
      // Otherwise, keep the original x_output value
    }
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};

class Symlog1pOp : public StatelessUnaryOp<Symlog1pOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();

    std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());

    // Calculate symlog1p: log1p(abs(x))*sign(x) using standard functions
    for (size_t i = 0; i < child_output.size(); ++i) {
      double x = child_output[i];
      if (!std::isnan(x)) {
        // Compute sign of the input
        double sign_x = (FloatUtils::isGreater(x, 0.0))
            ? 1.0
            : ((FloatUtils::isLess(x, 0.0)) ? -1.0 : 0.0);

        // Compute log1p(abs(x))*sign(x)
        result[i] = std::log1p(std::abs(x)) * sign_x;
      }
      // Otherwise keep as NaN
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class SignOp : public StatelessUnaryOp<SignOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();

    std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
    // Calculate sign(x): 1 if x > 0, -1 if x < 0, 0 if x == 0
    for (size_t i = 0; i < child_output.size(); ++i) {
      double x = child_output[i];
      if (!std::isnan(x)) {
        result[i] = (FloatUtils::isGreater(x, 0.0))
            ? 1.0
            : ((FloatUtils::isLess(x, 0.0)) ? -1.0 : 0.0);
      }
      // Otherwise keep as NaN
    }
  }

public:
  using StatelessUnaryOp::StatelessUnaryOp;
};

class CsQuantilizeOp : public StatelessUnaryDoubleParamOp<CsQuantilizeOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();

    // Convert the bins parameter to an integer
    int bins = static_cast<int>(GetParam());
    if (bins < 1) {
      bins = 1;  // Ensure at least 1 bin
    }

    std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());

    // Collect non-NaN values and their indices
    std::vector<std::pair<double, size_t>> values_with_indices;
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output[i])) {
        values_with_indices.emplace_back(child_output[i], i);
      }
    }

    // If no valid values, return all NaN
    if (values_with_indices.empty()) {
      return;
    }

    // Sort values for quantile calculation
    std::sort(values_with_indices.begin(), values_with_indices.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    // Calculate bin size
    size_t total_values = values_with_indices.size();
    double bin_size = static_cast<double>(total_values) / bins;

    // Assign quantile values (0 to bins-1)
    for (size_t i = 0; i < total_values; ++i) {
      int bin = static_cast<int>(i / bin_size);
      if (bin >= bins) bin = bins - 1;  // Ensure bin is within range
      result[values_with_indices[i].second] = static_cast<double>(bin);
    }
  }

public:
  using StatelessUnaryDoubleParamOp::StatelessUnaryDoubleParamOp;
};

}  // namespace factor_compute
