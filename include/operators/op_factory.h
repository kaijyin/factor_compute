#pragma once

#include <cctype>

#include "baseoperator.h"
#include "data.h"
#include "math.h"
#include "ts_op.h"

namespace factor_compute {

namespace {
bool IsNumber(const std::string &str)
{
  if (str.empty()) return false;

  bool has_digit = false;
  bool has_decimal = false;

  for (size_t i = 0; i < str.length(); i++) {
    if (str[i] == '-') {
      // 负号只能出现在开头
      if (i != 0) return false;
    } else if (str[i] == '.') {
      // 小数点只能出现一次
      if (has_decimal) return false;
      has_decimal = true;
    } else if (std::isdigit(str[i])) {
      has_digit = true;
    } else {
      // 其他字符不允许
      return false;
    }
  }

  // 确保字符串包含至少一个数字（不仅仅是 "-" 或 "."）
  return has_digit;
}
}  // namespace

// (枚举类型，算子类，算子名称)
#define OPERATOR_REGISTRY(ENTRY)                                     \
  ENTRY(Constant, ConstantOp, "")                                    \
  ENTRY(Data, DataOp, "@")                                           \
  ENTRY(MathNull, NullOp, "null")                                    \
  ENTRY(MathInverse, InverseOp, "inverse")                           \
  ENTRY(MathPower2, Power2Op, "power2")                              \
  ENTRY(MathPositive, PositiveOp, "positive")                        \
  ENTRY(MathNegative, NegativeOp, "negative")                        \
  ENTRY(MathRelu, ReluOp, "relu")                                    \
  ENTRY(MathIf, IfOp, "if")                                          \
  ENTRY(MathLess, LessOp, "less")                                    \
  ENTRY(MathGreater, GreaterOp, "greater")                           \
  ENTRY(MathAbs, AbsOp, "abs")                                       \
  ENTRY(MathLog1p, Log1pOp, "log1p")                                 \
  ENTRY(MathSqrt, SqrtOp, "sqrt")                                    \
  ENTRY(CsRank, CsRankOp, "cs_rank")                                 \
  ENTRY(CsZscore, CsZscoreOp, "cs_zscore")                           \
  ENTRY(CsDemean, CsDemeanOp, "cs_demean")                           \
  ENTRY(CsMean, CsMeanOp, "cs_mean")                                 \
  ENTRY(CsStd, CsStdOp, "cs_std")                                    \
  ENTRY(CsSum, CsSumOp, "cs_sum")                                    \
  ENTRY(MathAdd, AddOp, "add")                                       \
  ENTRY(MathSubtract, SubtractOp, "subtract")                        \
  ENTRY(MathMultiply, MultiplyOp, "multiply")                        \
  ENTRY(MathDivide, DivideOp, "divide")                              \
  ENTRY(MathImbalance, ImbalanceOp, "imbalance")                     \
  ENTRY(TsDelay, TsDelayOp, "ts_delay")                              \
  ENTRY(TsDiff, TsDiffOp, "ts_diff")                                 \
  ENTRY(TsRet, TsRetOp, "ts_ret")                                    \
  ENTRY(TsMean, TsMeanOp, "ts_mean")                                 \
  ENTRY(TsDemean, TsDemeanOp, "ts_demean")                           \
  ENTRY(TsSum, TsSumOp, "ts_sum")                                    \
  ENTRY(TsStd, TsStdOp, "ts_std")                                    \
  ENTRY(TsSkew, TsSkewOp, "ts_skew")                                 \
  ENTRY(TsKurt, TsKurtOp, "ts_kurt")                                 \
  ENTRY(TsEma, TsEmaOp, "ts_ema")                                    \
  ENTRY(TsRank, TsRankOp, "ts_rank")                                 \
  ENTRY(TsMax, TsMaxOp, "ts_max")                                    \
  ENTRY(TsMin, TsMinOp, "ts_min")                                    \
  ENTRY(TsZscore, TsZscoreOp, "ts_zscore")                           \
  ENTRY(TsCorr, TsCorrOp, "ts_corr")

class OperatorFactory {
public:
  static std::string OpToStr(OperatorType type)
  {
    switch (type) {
#define OP_TOSTR_CASE(op_type, op_class, str_name) \
  case OperatorType::op_type:                      \
    return str_name;

      OPERATOR_REGISTRY(OP_TOSTR_CASE)
#undef OP_TOSTR_CASE
      default:
        throw std::runtime_error("Unknown operator type in OpToStr()");
    }
  }

  static std::vector<ArgType> GetArgTypes(OperatorType type)
  {
    switch (type) {
#define OP_GETARG_CASE(op_type, op_class, str_name) \
  case OperatorType::op_type:                       \
    return op_class::ArgTypes();

      OPERATOR_REGISTRY(OP_GETARG_CASE)
#undef OP_GETARG_CASE
      default:
        throw std::runtime_error("Unknown operator type in GetArgTypes()");
    }
  }

  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args,
                            OperatorType type)
  {
    switch (type) {
#define OP_CREATE_CASE(op_type, op_class, str_name) \
  case OperatorType::op_type:                       \
    return op_class::Create(args, init_args);

      OPERATOR_REGISTRY(OP_CREATE_CASE)
#undef OP_CREATE_CASE
      default:
        throw std::runtime_error("Unknown operator type in Create()");
    }
  }

  static OperatorType StrToOp(const std::string &name)
  {
    if (IsNumber(name)) {
      return OperatorType::Constant;
    }
    static const std::unordered_map<std::string, OperatorType> map_{
#define OP_STRMAP_ENTRY(op_type, op_class, str_name) \
  {str_name, OperatorType::op_type},
        OPERATOR_REGISTRY(OP_STRMAP_ENTRY)
#undef OP_STRMAP_ENTRY
    };

    auto it = map_.find(name);
    if (it == map_.end()) {
      throw std::runtime_error("Unknown operator name: " + name);
    }
    return it->second;
  }
};
}  // namespace factor_compute
