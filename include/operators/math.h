#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <typeinfo>
#include <vector>
#include <xtensor/xmath.hpp>
#include <xtensor/xnoalias.hpp>
#include <xtensor/xtensor.hpp>

#include "baseoperator.h"
#include "utils/floatutils.h"
#include "utils/mathutils.h"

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
    xt::xtensor<double, 1> ones = xt::ones_like(child_output);

    xt::noalias(result) = MathUtils::safe_divide(ones, child_output);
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
    xt::noalias(result) = xt::abs(child_output);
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
    xt::noalias(result) = xt::log1p(child_output);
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
    xt::noalias(result) = xt::pow<2>(child_output);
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
    xt::noalias(result) = xt::sqrt(child_output);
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
    xt::noalias(result) = child_output;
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
    xt::noalias(result) = child_output;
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

    // Calculate mean manually without using xt::nanmean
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

    xt::noalias(result) = child_output;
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
    // Calculate mean manually without using xt::nanmean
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
    xt::noalias(result) = child_output;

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
    xt::noalias(result) = child_output;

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
    xt::noalias(result) = child_output;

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



class GreaterOp : public StatelessBinaryOp<GreaterOp> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();
    xt::noalias(result) = xt::greater(left_output, right_output);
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
    xt::noalias(result) = xt::less(left_output, right_output);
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
    xt::noalias(result) = left_output + right_output;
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
    xt::noalias(result) = left_output - right_output;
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
    xt::noalias(result) = left_output * right_output;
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
    xt::noalias(result) = MathUtils::safe_divide(left_output, right_output);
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
    xt::xtensor<double, 1> diff = left_output - right_output;
    xt::xtensor<double, 1> sum = xt::abs(left_output) + xt::abs(right_output);
    xt::noalias(result) = MathUtils::safe_divide(diff, sum);
  }

public:
  using StatelessBinaryOp::StatelessBinaryOp;
};


}  // namespace factor_compute
