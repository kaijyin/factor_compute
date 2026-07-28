#pragma once

#include "ad_op.h"
#include "baseoperator.h"
#include "data.h"
#include "math.h"
#include "ts_op.h"
#include <cctype>

namespace factor_compute {

namespace {
bool IsNumber(const std::string &str) {
  if (str.empty())
    return false;

  bool has_digit = false;
  bool has_decimal = false;

  for (size_t i = 0; i < str.length(); i++) {
    if (str[i] == '-') {
      // 负号只能出现在开头
      if (i != 0)
        return false;
    } else if (str[i] == '.') {
      // 小数点只能出现一次
      if (has_decimal)
        return false;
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
} // namespace

// (枚举类型，算子类，算子名称)
#define OPERATOR_REGISTRY(ENTRY)                                               \
  ENTRY(Constant, ConstantOp, "")                                              \
  ENTRY(Data, DataOp, "@")                                                     \
  ENTRY(MathNull, NullOp, "null")                                              \
  ENTRY(MathInverse, InverseOp, "inverse")                                     \
  ENTRY(MathPower2, Power2Op, "power2")                                        \
  ENTRY(MathPower3, Power3Op, "power3")                                        \
  ENTRY(MathPower4, Power4Op, "power4")                                        \
  ENTRY(MathPositive, PositiveOp, "positive")                                  \
  ENTRY(MathNegative, NegativeOp, "negative")                                  \
  ENTRY(MathRelu, ReluOp, "relu")                                              \
  ENTRY(MathIf, IfOp, "if")                                                    \
  ENTRY(MathLess, LessOp, "less")                                              \
  ENTRY(MathGreater, GreaterOp, "greater")                                     \
  ENTRY(MathAbs, AbsOp, "abs")                                                 \
  ENTRY(MathLog1p, Log1pOp, "log1p")                                           \
  ENTRY(MathSqrt, SqrtOp, "sqrt")                                              \
  ENTRY(MathExpm1, Expm1Op, "expm1")                                           \
  ENTRY(MathMinus, MinusOp, "minus")                                           \
  ENTRY(CsRank, CsRankOp, "cs_rank")                                           \
  ENTRY(CsZscore, CsZscoreOp, "cs_zscore")                                     \
  ENTRY(CsDemean, CsDemeanOp, "cs_demean")                                     \
  ENTRY(CsMean, CsMeanOp, "cs_mean")                                           \
  ENTRY(CsStd, CsStdOp, "cs_std")                                              \
  ENTRY(CsSum, CsSumOp, "cs_sum")                                              \
  ENTRY(CsMinMax, CsMinMaxOp, "cs_minmax")                                     \
  ENTRY(CsWinsorize, CsWinsorizeOp, "cs_winsorize")                            \
  ENTRY(MathAdd, AddOp, "add")                                                 \
  ENTRY(MathSubtract, SubtractOp, "subtract")                                  \
  ENTRY(MathMultiply, MultiplyOp, "multiply")                                  \
  ENTRY(MathDivide, DivideOp, "divide")                                        \
  ENTRY(MathDivide2, Divide2Op, "divide2")                                     \
  ENTRY(MathImbalance, ImbalanceOp, "imbalance")                               \
  ENTRY(CsOLSRes, CsOLSResOp, "cs_ols_res")                                    \
  ENTRY(TsDelay, TsDelayOp, "ts_delay")                                        \
  ENTRY(TsDiff, TsDiffOp, "ts_diff")                                           \
  ENTRY(TsRet, TsRetOp, "ts_ret")                                              \
  ENTRY(TsMean, TsMeanOp, "ts_mean")                                           \
  ENTRY(TsDemean, TsDemeanOp, "ts_demean")                                     \
  ENTRY(TsSum, TsSumOp, "ts_sum")                                              \
  ENTRY(TsStd, TsStdOp, "ts_std")                                              \
  ENTRY(TsSkew, TsSkewOp, "ts_skew")                                           \
  ENTRY(TsKurt, TsKurtOp, "ts_kurt")                                           \
  ENTRY(TsRawSkew, TsRawSkewOp, "ts_rawskew")                                  \
  ENTRY(TsRawKurt, TsRawKurtOp, "ts_rawkurt")                                  \
  ENTRY(TsNeoSkew, TsNeoSkewOp, "ts_neoskew")                                  \
  ENTRY(TsMeanstd, TsMeanstdOp, "ts_meanstd")                                  \
  ENTRY(TsMom, TsMomOp, "ts_mom")                                              \
  ENTRY(TsConcent, TsConcentOp, "ts_concent")                                  \
  ENTRY(TsEma, TsEmaOp, "ts_ema")                                              \
  ENTRY(TsRank, TsRankOp, "ts_rank")                                           \
  ENTRY(TsMinMax, TsMinMaxOp, "ts_minmax")                                     \
  ENTRY(TsDemeanMax, TsDemeanMaxOp, "ts_demeanmax")                            \
  ENTRY(TsAbsMax, TsAbsMaxOp, "ts_absmax")                                     \
  ENTRY(TsAccelerate, TsAccelerateOp, "ts_accelerate")                         \
  ENTRY(TsMax, TsMaxOp, "ts_max")                                              \
  ENTRY(TsMin, TsMinOp, "ts_min")                                              \
  ENTRY(TsZscore, TsZscoreOp, "ts_zscore")                                     \
  ENTRY(TsTcorr, TsTcorrOp, "ts_tcorr")                                        \
  ENTRY(TsCorr, TsCorrOp, "ts_corr")                                           \
  ENTRY(TsRankCorr, TsRankCorrOp, "ts_rankcorr")                               \
  ENTRY(TsAutoCorr, TsAutoCorrOp, "ts_autocorr")                               \
  ENTRY(TsCov, TsCovOp, "ts_cov")                                              \
  ENTRY(TsOLSBeta, TsOLSBetaOp, "ts_ols_beta")                                 \
  ENTRY(TsOLSAlpha, TsOLSAlphaOp, "ts_ols_alpha")                              \
  ENTRY(TsConv, TsConvOp, "ts_conv")                                           \
  ENTRY(TsYwap, TsYwapOp, "ts_ywap")                                           \
  ENTRY(TsTwapywap, TsTwapywapOp, "ts_twapywap")                               \
  ENTRY(TsMinMaxCps, TsMinMaxCpsOp, "ts_min_max_cps")                          \
  ENTRY(TsSquareMean, TsSquareMeanOp, "ts_squaremean")                         \
  ENTRY(TsRms, TsRmsOp, "ts_rms")                                              \
  ENTRY(TsRs, TsRsOp, "ts_rs")                                                 \
  ENTRY(TsRsi, TsRsiOp, "ts_rsi")                                              \
  ENTRY(TsAtr, TsAtrOp, "ts_atr")                                              \
  ENTRY(TsObv, TsObvOp, "ts_obv")                                              \
  ENTRY(TsWave, TsWaveOp, "ts_wave")                                           \
  ENTRY(TsGammaalpha, TsGammaalphaOp, "ts_gammaalpha")                         \
  ENTRY(TsGammabeta, TsGammabetaOp, "ts_gammabeta")                            \
  ENTRY(TsDownvarpct, TsDownvarpctOp, "ts_downvarpct")                         \
  ENTRY(TsTopkMean, TsTopkMeanOp, "ts_topk_mean")                              \
  ENTRY(TsBotkMean, TsBotkMeanOp, "ts_botk_mean")                              \
  ENTRY(TsTopkStd, TsTopkStdOp, "ts_topk_std")                                 \
  ENTRY(TsBotkStd, TsBotkStdOp, "ts_botk_std")                                 \
  ENTRY(TsTopkRms, TsTopkRmsOp, "ts_topk_rms")                                 \
  ENTRY(TsBotkRms, TsBotkRmsOp, "ts_botk_rms")                                 \
  ENTRY(TsFilterTopRatio, TsFilterTopRatioOp, "ts_filter_top_ratio")           \
  ENTRY(TsFilterBotRatio, TsFilterBotRatioOp, "ts_filter_bot_ratio")           \
  ENTRY(TsFilterUp, TsFilterUpOp, "ts_filter_up")                              \
  ENTRY(TsFilterDown, TsFilterDownOp, "ts_filter_down")                        \
  ENTRY(CsGroupDemean, CsGroupDemeanOp, "cs_group_demean")                     \
  ENTRY(CsGroupRank, CsGroupRankOp, "cs_group_rank")                           \
  ENTRY(CsGroupMinMax, CsGroupMinMaxOp, "cs_group_minmax")                     \
  ENTRY(CsGroupZscore, CsGroupZscoreOp, "cs_group_zscore")                     \
  ENTRY(CsGroupMean, CsGroupMeanOp, "cs_group_mean")                           \
  ENTRY(CsGroupSum, CsGroupSumOp, "cs_group_sum")                              \
  ENTRY(CsGroupStd, CsGroupStdOp, "cs_group_std")                              \
  ENTRY(CsMask, CsMaskOp, "mask")                                              \
  ENTRY(MathSymlog1p, Symlog1pOp, "symlog1p")                                  \
  ENTRY(MathSign, SignOp, "sign")                                              \
  ENTRY(CsQuantilize, CsQuantilizeOp, "cs_quantilize")                         \
  ENTRY(InTsMean, InTsMeanOp, "in_ts_mean")                                    \
  ENTRY(InTsStd, InTsStdOp, "in_ts_std")                                       \
  ENTRY(InTsEma, InTsEmaOp, "in_ts_ema")                                       \
  ENTRY(TsWmean, TsWmeanOp, "ts_wmean")                                        \
  ENTRY(TsWstd, TsWstdOp, "ts_wstd")                                           \
  ENTRY(TsWskew, TsWskewOp, "ts_wskew")                                        \
  ENTRY(TsOlsResStd, TsOlsResStdOp, "ts_ols_res_std")                          \
  ENTRY(TsOlsYhatStd, TsOlsYhatStdOp, "ts_ols_yhat_std")                       \
  ENTRY(TsCoskewness, TsCoskewnessOp, "ts_coskewness")                         \
  ENTRY(AdSum, AdSumOp, "ad_sum")                                              \
  ENTRY(AdMean, AdMeanOp, "ad_mean")                                           \
  ENTRY(TsTopkSquareMean, TsTopkSquareMeanOp, "ts_topk_squaremean")            \
  ENTRY(TsBotkSquareMean, TsBotkSquareMeanOp, "ts_botk_squaremean")            \
  ENTRY(TsTopkSkew, TsTopkSkewOp, "ts_topk_skew")                              \
  ENTRY(TsBotkSkew, TsBotkSkewOp, "ts_botk_skew")                              \
  ENTRY(TsTopkRawSkew, TsTopkRawSkewOp, "ts_topk_rawskew")                     \
  ENTRY(TsBotkRawSkew, TsBotkRawSkewOp, "ts_botk_rawskew")

class OperatorFactor {
public:
  static std::string OpToStr(OperatorType type) {
    switch (type) {
#define OP_TOSTR_CASE(op_type, op_class, str_name)                             \
  case OperatorType::op_type:                                                  \
    return str_name;

      OPERATOR_REGISTRY(OP_TOSTR_CASE)
#undef OP_TOSTR_CASE
    default:
      throw std::runtime_error("Unknown operator type in OpToStr()");
    }
  }

  static std::vector<ArgType> GetArgTypes(OperatorType type) {
    switch (type) {
#define OP_GETARG_CASE(op_type, op_class, str_name)                            \
  case OperatorType::op_type:                                                  \
    return op_class::ArgTypes();

      OPERATOR_REGISTRY(OP_GETARG_CASE)
#undef OP_GETARG_CASE
    default:
      throw std::runtime_error("Unknown operator type in GetArgTypes()");
    }
  }

  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args,
                            OperatorType type) {
    switch (type) {
#define OP_CREATE_CASE(op_type, op_class, str_name)                            \
  case OperatorType::op_type:                                                  \
    return op_class::Create(args, init_args);

      OPERATOR_REGISTRY(OP_CREATE_CASE)
#undef OP_CREATE_CASE
    default:
      throw std::runtime_error("Unknown operator type in Create()");
    }
  }

  static OperatorType StrToOp(const std::string &name) {
    if (IsNumber(name)) {
      return OperatorType::Constant;
    }
    static const std::unordered_map<std::string, OperatorType> map_{
#define OP_STRMAP_ENTRY(op_type, op_class, str_name)                           \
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
} // namespace factor_compute
