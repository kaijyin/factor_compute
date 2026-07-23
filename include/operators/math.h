#pragma once
#include "baseoperator.h"
#include "utils/floatutils.h"
#include "utils/mathutils.h"

#include <xtensor/xmath.hpp>
#include <xtensor/xnoalias.hpp>
#include <xtensor/xtensor.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace factor_compute {

template <typename RealOp> class MathUnaryOp : public UnaryOp<RealOp> {
public:
  MathUnaryOp(OperatorPtr child, const OpInitArgs &init_args)
      : UnaryOp<RealOp>(child, init_args) {}
  // Static factory method that derived classes will inherit
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    if (args.size() != 1 || args[0].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    OperatorPtr child = args[0].GetOperator();
    return OperatorPtr(new RealOp(child, init_args));
  }

  // Static method for argument types that derived classes will inherit
  static std::vector<ArgType> ArgTypes() { return {ArgType::Operator}; }
};

template <typename RealOp> class MathBinaryOp : public BinaryOp<RealOp> {
public:
  MathBinaryOp(OperatorPtr &left_child, OperatorPtr &right_child,
               const OpInitArgs &init_args)
      : BinaryOp<RealOp>(left_child, right_child, init_args) {}
  // Static factory method that derived classes will inherit
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    OperatorPtr left_child = args[0].GetOperator();
    OperatorPtr right_child = args[1].GetOperator();
    return OperatorPtr(new RealOp(left_child, right_child, init_args));
  }

  // Static method for argument types that derived classes will inherit
  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator};
  }
};

template <typename RealOp> class MathTernaryOp : public TernaryOp<RealOp> {
public:
  MathTernaryOp(OperatorPtr &first_child, OperatorPtr &second_child,
                OperatorPtr &third_child, const OpInitArgs &init_args)
      : TernaryOp<RealOp>(first_child, second_child, third_child, init_args) {}
  // Static factory method that derived classes will inherit
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    if (args.size() != 3 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    OperatorPtr first_child = args[0].GetOperator();
    OperatorPtr second_child = args[1].GetOperator();
    OperatorPtr third_child = args[2].GetOperator();
    return OperatorPtr(
        new RealOp(first_child, second_child, third_child, init_args));
  }

  // Static method for argument types that derived classes will inherit
  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator, ArgType::Operator};
  }
};

// MathUnaryOneParamOp: MathUnaryOp with one double parameter
template <typename RealOp> class MathUnaryOneParamOp : public UnaryOp<RealOp> {
public:
  MathUnaryOneParamOp(OperatorPtr &child, double param,
                      const OpInitArgs &init_args)
      : UnaryOp<RealOp>(child, init_args), param_(param) {}
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Double) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    OperatorPtr child = args[0].GetOperator();
    double param = args[1].GetDouble();
    return OperatorPtr(new RealOp(child, param, init_args));
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Double};
  }

  double GetParam() const { return param_; }

private:
  double param_;
};

class NullOp : public MathUnaryOp<NullOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto child_output = input.GetColumnData();
    auto &result = output.GetColumn();
    std::copy(child_output->begin(), child_output->end(), result.begin());
  }
  using MathUnaryOp::MathUnaryOp;

  std::string ToString() const override final {
    return "null(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::MathNull; }
};

class InverseOp : public MathUnaryOp<InverseOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    xt::xtensor<double, 1> ones = xt::ones_like(child_output);

    result = MathUtils::safe_divide(ones, child_output);
  }
  using MathUnaryOp::MathUnaryOp;

  std::string ToString() const override final {
    return "inverse(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathInverse;
  }
};

class PositiveOp : public MathUnaryOp<PositiveOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();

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
  using MathUnaryOp::MathUnaryOp;

  std::string ToString() const override final {
    return "positive(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathPositive;
  }
};

class NegativeOp : public MathUnaryOp<NegativeOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();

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
  std::string ToString() const override final {
    return "negative(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathNegative;
  }

  using MathUnaryOp::MathUnaryOp;
};

class ReluOp : public MathUnaryOp<ReluOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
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
  std::string ToString() const override final {
    return "relu(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::MathRelu; }

  using MathUnaryOp::MathUnaryOp;
};

class IfOp : public MathTernaryOp<IfOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &first_output = *input.GetColumnData(0);
    const auto &second_output = *input.GetColumnData(1);
    const auto &third_output = *input.GetColumnData(2);
    auto &result = output.GetColumn();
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
  std::string ToString() const override final {
    return "if(" + GetFirstChild()->ToString() + "," +
           GetSecondChild()->ToString() + "," + GetThirdChild()->ToString() +
           ")";
  }

  OperatorType GetType() const override final { return OperatorType::MathIf; }

  using MathTernaryOp::MathTernaryOp;
};

class AbsOp : public MathUnaryOp<AbsOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::abs(child_output);
  }

public:
  std::string ToString() const override final {
    return "abs(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::MathAbs; }

  using MathUnaryOp::MathUnaryOp;
};

class Log1pOp : public MathUnaryOp<Log1pOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::log1p(child_output);
  }

public:
  std::string ToString() const override final {
    return "log1p(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathLog1p;
  }

  using MathUnaryOp::MathUnaryOp;
};

class Power2Op : public MathUnaryOp<Power2Op> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::pow<2>(child_output);
  }

public:
  std::string ToString() const override final {
    return "power2(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathPower2;
  }

  using MathUnaryOp::MathUnaryOp;
};

class Power3Op : public MathUnaryOp<Power3Op> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::pow<3>(child_output);
  }

public:
  std::string ToString() const override final {
    return "power3(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathPower3;
  }

  using MathUnaryOp::MathUnaryOp;
};

class Power4Op : public MathUnaryOp<Power4Op> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::pow<4>(child_output);
  }

public:
  std::string ToString() const override final {
    return "power4(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathPower4;
  }

  using MathUnaryOp::MathUnaryOp;
};

class SqrtOp : public MathUnaryOp<SqrtOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::sqrt(child_output);
  }

public:
  std::string ToString() const override final {
    return "sqrt(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::MathSqrt; }

  using MathUnaryOp::MathUnaryOp;
};

class Expm1Op : public MathUnaryOp<Expm1Op> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = xt::expm1(child_output);
  }

public:
  std::string ToString() const override final {
    return "expm1(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathExpm1;
  }

  using MathUnaryOp::MathUnaryOp;
};

class MinusOp : public MathUnaryOp<MinusOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = -child_output;
  }

public:
  std::string ToString() const override final {
    return "minus(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final {
    return OperatorType::MathMinus;
  }

  using MathUnaryOp::MathUnaryOp;
};

class CsRankOp : public MathUnaryOp<CsRankOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    double exp = 1.0;
    result = child_output;
    MathUtils::power_in_place(result, exp);
  }

public:
  std::string ToString() const override final {
    return "cs_rank(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::CsRank; }

  using MathUnaryOp::MathUnaryOp;
};

class CsZscoreOp : public MathUnaryOp<CsZscoreOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = child_output;
    MathUtils::normalize_in_place(result, true);
  }

public:
  std::string ToString() const override final {
    return "cs_zscore(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::CsZscore; }

  using MathUnaryOp::MathUnaryOp;
};

class CsDemeanOp : public MathUnaryOp<CsDemeanOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();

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

    result = child_output;
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] -= mean;
      }
    }
  }

public:
  std::string ToString() const override final {
    return "cs_demean(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::CsDemean; }

  using MathUnaryOp::MathUnaryOp;
};

class CsMeanOp : public MathUnaryOp<CsMeanOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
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
    result = child_output;

    // Replace all non-NaN values with the mean
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] = mean;
      }
    }
  }

public:
  std::string ToString() const override final {
    return "cs_mean(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::CsMean; }

  using MathUnaryOp::MathUnaryOp;
};

class CsStdOp : public MathUnaryOp<CsStdOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();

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
    result = child_output;

    // Replace all non-NaN values with the standard deviation
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] = stddev;
      }
    }
  }

public:
  std::string ToString() const override final {
    return "cs_std(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::CsStd; }

  using MathUnaryOp::MathUnaryOp;
};

class CsSumOp : public MathUnaryOp<CsSumOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();

    // Calculate sum of non-NaN values
    double sum = 0.0;

    // Compute sum of non-NaN values
    for (auto val : child_output) {
      if (!std::isnan(val)) {
        sum += val;
      }
    }

    // Create result tensor
    result = child_output;

    // Replace all non-NaN values with the sum
    for (size_t i = 0; i < result.size(); ++i) {
      if (!std::isnan(result[i])) {
        result[i] = sum;
      }
    }
  }

public:
  std::string ToString() const override final {
    return "cs_sum(" + GetChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::CsSum; }

  using MathUnaryOp::MathUnaryOp;
};

class CsMinMaxOp : public MathUnaryOp<CsMinMaxOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();

    // Initialize result with original values (will keep NaNs as NaNs)
    result = child_output;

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
  std::string ToString() const override final {
    return "cs_minmax(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::CsMinMax; }

  using MathUnaryOp::MathUnaryOp;
};

class CsWinsorizeOp : public MathUnaryOneParamOp<CsWinsorizeOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    const auto &child_output = *input.GetColumnData();
    auto &result = output.GetColumn();
    result = MathUtils::winsorize(child_output, GetParam());
  }

public:
  std::string ToString() const override final {
    return "cs_winsorize(" + GetChild()->ToString() + "," +
           std::to_string(GetParam()) + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsWinsorize;
  }

  using MathUnaryOneParamOp::MathUnaryOneParamOp;
};

class GreaterOp : public MathBinaryOp<GreaterOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    result = xt::greater(left_output, right_output);
  }

public:
  std::string ToString() const override final {
    return "greater(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathGreater;
  }

  using MathBinaryOp::MathBinaryOp;
};

class LessOp : public MathBinaryOp<LessOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    result = xt::less(left_output, right_output);
  }

public:
  std::string ToString() const override final {
    return "less(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::MathLess; }

  using MathBinaryOp::MathBinaryOp;
};

class AddOp : public MathBinaryOp<AddOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    result = left_output + right_output;
  }

public:
  std::string ToString() const override final {
    return "add(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::MathAdd; }

  using MathBinaryOp::MathBinaryOp;
};

class SubtractOp : public MathBinaryOp<SubtractOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    result = left_output - right_output;
  }

public:
  std::string ToString() const override final {
    return "subtract(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathSubtract;
  }

  using MathBinaryOp::MathBinaryOp;
};

class MultiplyOp : public MathBinaryOp<MultiplyOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    result = left_output * right_output;
  }

public:
  std::string ToString() const override final {
    return "multiply(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathMultiply;
  }

  using MathBinaryOp::MathBinaryOp;
};

class DivideOp : public MathBinaryOp<DivideOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    result = MathUtils::safe_divide(left_output, right_output);
  }

public:
  std::string ToString() const override final {
    return "divide(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathDivide;
  }

  using MathBinaryOp::MathBinaryOp;
};

class ImbalanceOp : public MathBinaryOp<ImbalanceOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *input.GetLeftColumnData();
    const auto &right_output = *input.GetRightColumnData();
    xt::xtensor<double, 1> diff = left_output - right_output;
    xt::xtensor<double, 1> sum = xt::abs(left_output) + xt::abs(right_output);
    result = MathUtils::safe_divide(diff, sum);
  }

public:
  std::string ToString() const override final {
    return "imbalance(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathImbalance;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsOLSResOp : public MathBinaryOp<CsOLSResOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x = *input.GetLeftColumnData();
    const auto &y = *input.GetRightColumnData();

    // Check dimensions early
    if (x.size() != y.size() || x.size() == 0) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    std::size_t valid_count = 0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!std::isnan(x(i)) && !std::isnan(y(i))) {
        ++valid_count;
        sum_x += x(i);
        sum_y += y(i);
      }
    }

    // Not enough data points for regression
    if (valid_count < 2) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate means of valid data
    const double mean_x = sum_x / valid_count;
    const double mean_y = sum_y / valid_count;

    // Calculate covariance and x variance
    double sum_xy = 0.0;
    double sum_xx = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!std::isnan(x(i)) && !std::isnan(y(i))) {
        const double x_centered = x(i) - mean_x;
        const double y_centered = y(i) - mean_y;
        sum_xy += x_centered * y_centered;
        sum_xx += x_centered * x_centered;
      }
    }

    // Protect against division by zero
    if (FloatUtils::isLess(sum_xx, 1e-9)) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate regression coefficients
    const double beta = sum_xy / sum_xx;
    const double alpha = mean_y - beta * mean_x;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t i = 0; i < x.size(); ++i) {
      result(i) = std::isnan(x(i)) || std::isnan(y(i))
                      ? nan
                      : y(i) - (alpha + beta * x(i));
    }
  }

public:
  std::string ToString() const override final {
    return "cs_ols_res(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::CsOLSRes; }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupDemeanOp : public MathBinaryOp<CsGroupDemeanOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();

    // Create output tensor
    result = x_output;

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
  std::string ToString() const override final {
    return "cs_group_demean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupDemean;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupRankOp : public MathBinaryOp<CsGroupRankOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();

    // Create output tensor
    result = x_output;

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
  std::string ToString() const override final {
    return "cs_group_rank(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupRank;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupMinMaxOp : public MathBinaryOp<CsGroupMinMaxOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();
    // Create output tensor
    result = x_output;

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
        double position = 0.5; // Middle position when all values are equal
        for (const auto &[_, index] : values) {
          result[index] = position;
        }
      }
    }
  }

public:
  std::string ToString() const override final {
    return "cs_group_minmax(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupMinMax;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupZscoreOp : public MathBinaryOp<CsGroupZscoreOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();

    // Create output tensor
    result = x_output;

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
  std::string ToString() const override final {
    return "cs_group_zscore(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupZscore;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupMeanOp : public MathBinaryOp<CsGroupMeanOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();

    result = x_output;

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
  std::string ToString() const override final {
    return "cs_group_mean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupMean;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupSumOp : public MathBinaryOp<CsGroupSumOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();

    // Create output tensor
    result = x_output;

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
  std::string ToString() const override final {
    return "cs_group_sum(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupSum;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsGroupStdOp : public MathBinaryOp<CsGroupStdOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &group_output = *input.GetRightColumnData();

    // Create output tensor
    result = x_output;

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
  std::string ToString() const override final {
    return "cs_group_std(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsGroupStd;
  }

  using MathBinaryOp::MathBinaryOp;
};

class CsMaskOp : public MathBinaryOp<CsMaskOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x_output = *input.GetLeftColumnData();
    const auto &mask_output = *input.GetRightColumnData();

    // Create output tensor
    result = x_output;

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
  std::string ToString() const override final {
    return "mask(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + ")";
  }
  OperatorType GetType() const override final { return OperatorType::CsMask; }

  using MathBinaryOp::MathBinaryOp;
};

class Symlog1pOp : public MathUnaryOp<Symlog1pOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();

    result.fill(std::numeric_limits<double>::quiet_NaN());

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
  std::string ToString() const override final {
    return "symlog1p(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::MathSymlog1p;
  }

  using MathUnaryOp::MathUnaryOp;
};

class SignOp : public MathUnaryOp<SignOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();

    result.fill(std::numeric_limits<double>::quiet_NaN());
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
  std::string ToString() const override final {
    return "sign(" + GetChild()->ToString() + ")";
  }

  OperatorType GetType() const override final { return OperatorType::MathSign; }

  using MathUnaryOp::MathUnaryOp;
};

class CsQuantilizeOp : public MathUnaryOneParamOp<CsQuantilizeOp> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();

    // Convert the bins parameter to an integer
    int bins = static_cast<int>(GetParam());
    if (bins < 1) {
      bins = 1; // Ensure at least 1 bin
    }

    result.fill(std::numeric_limits<double>::quiet_NaN());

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
      if (bin >= bins)
        bin = bins - 1; // Ensure bin is within range
      result[values_with_indices[i].second] = static_cast<double>(bin);
    }
  }

public:
  std::string ToString() const override final {
    return "cs_quantilize(" + GetChild()->ToString() + "," +
           std::to_string(static_cast<int>(GetParam())) + ")";
  }

  OperatorType GetType() const override final {
    return OperatorType::CsQuantilize;
  }

  using MathUnaryOneParamOp::MathUnaryOneParamOp;
};

// combined operator
// 定义宏，用于生成 BinaryCombOp 类型的算子
#define ADD_BINARY_COMB_OP(OpName, OpType, Expression, UsageName)              \
  class OpName : public BinaryCombOp<OpName> {                                 \
  public:                                                                      \
    using BinaryCombOp::BinaryCombOp;                                          \
    std::string ToString() const override final {                              \
      return UsageName "(" + GetLeftChild()->ToString() + "," +                \
             GetRightChild()->ToString() + ")";                                \
    }                                                                          \
    OperatorType GetType() const override final {                              \
      return OperatorType::OpType;                                             \
    }                                                                          \
    std::string GetOpExpression() const override final { return Expression; }  \
  };

// 使用宏定义生成算子
ADD_BINARY_COMB_OP(Divide2Op, MathDivide2,
                   "subtract(symlog1p(@child_data1),symlog1p(@child_data2))",
                   "divide2")

} // namespace factor_compute
