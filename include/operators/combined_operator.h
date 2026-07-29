#pragma once

#include <array>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "baseoperator.h"

namespace factor_compute {

enum class CombinedOperatorShape {
  Unary,
  UnaryInteger,
  Binary,
  BinaryInteger,
};

struct CombinedOperatorInfo {
  OperatorType type;
  std::string_view name;
  CombinedOperatorShape shape;
  std::string_view expression;
};

inline constexpr std::array kCombinedOperators = {
    CombinedOperatorInfo{
        OperatorType::MathDivide2,
        "divide2",
        CombinedOperatorShape::Binary,
        "subtract(symlog1p(@child_data1),symlog1p(@child_data2))",
    },
    CombinedOperatorInfo{
        OperatorType::TsMinMaxCps,
        "ts_min_max_cps",
        CombinedOperatorShape::UnaryInteger,
        "divide(subtract(ts_max(@child_data,{param}),"
        "ts_min(@child_data,{param})),@child_data)",
    },
    CombinedOperatorInfo{
        OperatorType::TsAbsMax,
        "ts_absmax",
        CombinedOperatorShape::UnaryInteger,
        "divide(@child_data,ts_max(abs(@child_data),{param}))",
    },
    CombinedOperatorInfo{
        OperatorType::TsDemeanMax,
        "ts_demeanmax",
        CombinedOperatorShape::UnaryInteger,
        "ts_absmax(ts_demean(@child_data,{param}),{param})",
    },
    CombinedOperatorInfo{
        OperatorType::TsSquareMean,
        "ts_squaremean",
        CombinedOperatorShape::UnaryInteger,
        "ts_mean(power2(@child_data),{param})",
    },
    CombinedOperatorInfo{
        OperatorType::TsRms,
        "ts_rms",
        CombinedOperatorShape::UnaryInteger,
        "sqrt(ts_squaremean(@child_data,{param}))",
    },
    CombinedOperatorInfo{
        OperatorType::TsAutoCorr,
        "ts_autocorr",
        CombinedOperatorShape::UnaryInteger,
        "ts_corr(@child_data,ts_delay(@child_data,1),{param})",
    },
    CombinedOperatorInfo{
        OperatorType::TsRs,
        "ts_rs",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_mean(relu(ts_diff(@child_data,1)),{param}),"
        "ts_mean(abs(ts_diff(@child_data,1)),{param}))",
    },
    CombinedOperatorInfo{
        OperatorType::TsRsi,
        "ts_rsi",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_mean(relu(ts_ret(@child_data,1)),{param}),"
        "ts_mean(abs(ts_ret(@child_data,1)),{param}))",
    },
    CombinedOperatorInfo{
        OperatorType::TsWave,
        "ts_wave",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_squaremean(ts_diff(@child_data,1),{param}),"
        "ts_squaremean(@child_data,{param}))",
    },
    CombinedOperatorInfo{
        OperatorType::TsGammaalpha,
        "ts_gammaalpha",
        CombinedOperatorShape::UnaryInteger,
        "power2(divide(ts_mean(@child_data,{param}),"
        "ts_std(@child_data,{param})))",
    },
    CombinedOperatorInfo{
        OperatorType::TsGammabeta,
        "ts_gammabeta",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_mean(@child_data,{param}),"
        "power2(ts_std(@child_data,{param})))",
    },
    CombinedOperatorInfo{
        OperatorType::TsDownvarpct,
        "ts_downvarpct",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_squaremean(relu(@child_data),{param}),"
        "ts_squaremean(@child_data,{param}))",
    },
    CombinedOperatorInfo{
        OperatorType::TsRawSkew,
        "ts_rawskew",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_mean(power3(@child_data),{param}),"
        "power3(ts_std(@child_data,{param})))",
    },
    CombinedOperatorInfo{
        OperatorType::TsRawKurt,
        "ts_rawkurt",
        CombinedOperatorShape::UnaryInteger,
        "divide(ts_mean(power4(@child_data),{param}),"
        "power4(ts_std(@child_data,{param})))",
    },
    CombinedOperatorInfo{
        OperatorType::TsMinMax,
        "ts_minmax",
        CombinedOperatorShape::UnaryInteger,
        "divide(subtract(@child_data,ts_min(@child_data,{param})),"
        "subtract(ts_max(@child_data,{param}),"
        "ts_min(@child_data,{param})))",
    },
    CombinedOperatorInfo{
        OperatorType::TsAtr,
        "ts_atr",
        CombinedOperatorShape::BinaryInteger,
        "ts_mean(subtract(@child_data1,@child_data2),{param})",
    },
    CombinedOperatorInfo{
        OperatorType::TsObv,
        "ts_obv",
        CombinedOperatorShape::BinaryInteger,
        "ts_sum(if(ts_diff(@child_data1,1),@child_data2,"
        "minus(@child_data2)),{param})",
    },
};

inline const CombinedOperatorInfo *FindCombinedOperator(OperatorType type)
{
  for (const CombinedOperatorInfo &info : kCombinedOperators) {
    if (info.type == type) {
      return &info;
    }
  }
  return nullptr;
}

inline const CombinedOperatorInfo *FindCombinedOperator(std::string_view name)
{
  for (const CombinedOperatorInfo &info : kCombinedOperators) {
    if (info.name == name) {
      return &info;
    }
  }
  return nullptr;
}

inline std::vector<ArgType> GetCombinedOperatorArgTypes(
    CombinedOperatorShape shape)
{
  switch (shape) {
    case CombinedOperatorShape::Unary:
      return {ArgType::Operator};
    case CombinedOperatorShape::UnaryInteger:
      return {ArgType::Operator, ArgType::Integer};
    case CombinedOperatorShape::Binary:
      return {ArgType::Operator, ArgType::Operator};
    case CombinedOperatorShape::BinaryInteger:
      return {ArgType::Operator, ArgType::Operator, ArgType::Integer};
  }
  throw std::logic_error("unknown combined operator shape");
}

}  // namespace factor_compute
