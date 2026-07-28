#pragma once

#include <cereal/archives/binary.hpp>
#include <xtensor/xadapt.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xtensor_forward.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#ifndef FACTOR_OPERATOR_ALWAYS_INLINE
#define FACTOR_OPERATOR_ALWAYS_INLINE 0
#endif

#if FACTOR_OPERATOR_ALWAYS_INLINE && (defined(__GNUC__) || defined(__clang__))
#define FACTOR_INLINE inline __attribute__((always_inline))
#else
#define FACTOR_INLINE inline
#endif

namespace factor_compute {

// 支持算子类型
enum class OperatorType : int {
  Data = 0,
  Constant,
  MathNull,
  MathRelu,
  MathIf,
  MathAbs,
  MathLog1p,
  MathSqrt,
  MathInverse,
  MathPositive,
  MathNegative,
  MathPower2,
  MathPower3,
  MathPower4,
  MathExpm1,
  MathMinus,
  CsRank,
  CsZscore,
  CsDemean,
  CsMean,
  CsStd,
  CsSum,
  CsMinMax,
  CsWinsorize,
  MathLess,
  MathGreater,
  MathAdd,
  MathSubtract,
  MathMultiply,
  MathDivide,
  MathDivide2,
  MathImbalance,
  CsOLSRes,
  TsDiff,
  TsRet,
  TsDelay,
  TsSum,
  TsMean,
  TsDemean,
  TsConcent,
  TsStd,
  TsSkew,
  TsKurt,
  TsRawSkew,
  TsRawKurt,
  TsNeoSkew,
  TsMeanstd,
  TsMom,
  TsSlope,
  TsEma,
  TsRank,
  TsMinMax,
  TsAccelerate,
  TsMax,
  TsMin,
  TsAbsMax,
  TsDemeanMax,
  TsZscore,
  TsTcorr,
  TsCorr,
  TsRankCorr,
  TsAutoCorr,
  TsCov,
  TsOLSBeta,
  TsOLSAlpha,
  TsConv,
  TsYwap,
  TsTwapywap,
  TsMinMaxCps,
  TsRsi,
  TsSquareMean,
  TsRms,
  TsRs,
  TsWave,
  TsGammaalpha,
  TsGammabeta,
  TsDownvarpct,
  TsTopkMean,
  TsBotkMean,
  TsTopkStd,
  TsBotkStd,
  TsTopkRms,
  TsBotkRms,
  TsFilterTopRatio,
  TsFilterBotRatio,
  TsFilterUp,
  TsFilterDown,
  //   tech
  TsAtr,
  TsObv,

  CsGroupDemean,
  CsGroupRank,
  CsGroupMinMax,
  CsGroupZscore,
  CsGroupMean,
  CsGroupSum,
  CsGroupStd,
  CsMask,
  MathSymlog1p,
  MathSign,
  CsQuantilize,
  InTsMean,
  InTsStd,
  InTsEma,
  TsWmean,
  TsWstd,
  TsWskew,
  TsOlsResStd,
  TsOlsYhatStd,
  TsCoskewness,
  AdMean,
  AdSum,
  TsTopkSquareMean,
  TsBotkSquareMean,
  TsTopkSkew,
  TsBotkSkew,
  TsTopkRawSkew,
  TsBotkRawSkew,
};

enum class ArgType : int {
  // 目前支持四种类型的参数
  Operator = 0,
  Integer,
  Double,
  String,
};

class BaseOperator;

using Column = std::span<double>;
using ConstColumn = std::span<const double>;

using MutableColumnView =
    decltype(xt::adapt(std::declval<double *>(), std::array<size_t, 1>{}));
using ConstColumnView = decltype(xt::adapt(std::declval<const double *>(),
                                           std::array<size_t, 1>{}));

using OperatorPtr = std::shared_ptr<BaseOperator>;

struct OperatorInput {};

class OpOutput {
public:
  void Set(Column data) { data_ = data; }

  MutableColumnView GetColumn() {
    return xt::adapt(data_.data(), std::array<size_t, 1>{data_.size()});
  }

private:
  Column data_;
};

class OpInput {
public:
  void Set(const std::vector<ConstColumn> &inputs) {
    if (inputs.size() > input_columns_.size()) {
      throw std::invalid_argument("operator supports at most three inputs");
    }
    input_columns_.fill({});
    std::copy(inputs.begin(), inputs.end(), input_columns_.begin());
  }

  inline ConstColumnView GetColumnData() const {
    return MakeView(input_columns_[0]);
  }

  inline ConstColumnView GetColumnData(int col_idx) const {
    return MakeView(input_columns_[col_idx]);
  }

  inline ConstColumnView GetLeftColumnData() const {
    return MakeView(input_columns_[0]);
  }

  inline ConstColumnView GetRightColumnData() const {
    return MakeView(input_columns_[1]);
  }

private:
  static ConstColumnView MakeView(ConstColumn input) {
    return xt::adapt(input.data(), std::array<size_t, 1>{input.size()});
  }

  std::array<ConstColumn, 3> input_columns_;
};

class Arg {
public:
  Arg(OperatorInput input) : data_(input) {}
  Arg(int integer) : data_(integer) {}
  Arg(std::string str) : data_(std::move(str)) {}
  Arg(double arg) : data_(arg) {}

  int GetInteger() const { return std::get<int>(data_); }

  double GetDouble() const { return std::get<double>(data_); }

  std::string GetString() const { return std::get<std::string>(data_); }

  ArgType GetType() const {
    static constexpr std::array<ArgType, 4> kArgTypes = {
        ArgType::Operator, ArgType::Integer, ArgType::Double, ArgType::String};
    return kArgTypes[data_.index()];
  }

private:
  std::variant<OperatorInput, int, double, std::string> data_;
};

// 初始化参数。
// 通过结构体封装,以后新加参数就不需要改原有Operator接口

struct InitArgs {
  size_t stock_num;

  // Maximum number of operators executed concurrently.
  size_t thread_num;

  // Used by ad_* operators to identify the same intraday slot across days.
  size_t batch_per_day;

  InitArgs() : stock_num(0), thread_num(1), batch_per_day(49) {}
  InitArgs(const InitArgs &init_args)
      : stock_num(init_args.stock_num), thread_num(init_args.thread_num),
        batch_per_day(init_args.batch_per_day) {}
  explicit InitArgs(size_t stock_num)
      : stock_num(stock_num), thread_num(1), batch_per_day(49) {}
  InitArgs(size_t stock_num, size_t thread_num)
      : stock_num(stock_num), thread_num(thread_num), batch_per_day(49) {}

  template <class Archive> void serialize(Archive &ar) {
    ar(stock_num, thread_num, batch_per_day);
  }
};

using InitArgsPtr = std::shared_ptr<InitArgs>;

struct OpInitArgs {
  InitArgsPtr config;
};

class BaseOperator {
public:
  BaseOperator() = delete;
  BaseOperator(const BaseOperator &) = delete;
  virtual ~BaseOperator() = default;

  explicit BaseOperator(const OpInitArgs &init_args) : op_config_(init_args) {}

  void BindInput(const std::vector<ConstColumn> &inputs) { input.Set(inputs); }
  void BindOutput(Column result) { output.Set(result); }
  virtual void Update() = 0;

  inline size_t Nstock() const { return op_config_.config->stock_num; }
  inline size_t BatchPerDay() const { return op_config_.config->batch_per_day; }

  // 如果算子不实现这些接口，则默认不做缓存
  inline virtual void LoadCheckpoint(cereal::BinaryInputArchive &ar) {};
  inline virtual void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const {};

  // 如果算子不实现这些接口，则默认不做日终处理
  inline virtual void OnDayBegin() {};
  inline virtual void OnDayEnd() {};

  //   股票池数量变化时，扩展缓存空间
  inline virtual void ExpandStockNumber(size_t nstock) {}

protected:
  OpInput input;
  OpOutput output;

private:
  OpInitArgs op_config_;
};

struct BaseState {
  virtual void OnDayBegin() {};
  virtual void OnDayEnd() {};
  virtual void ExpandStockNumber(size_t nstock) = 0;
};

template <typename State> class StatefulOperator : public BaseOperator {
public:
  StatefulOperator(State &&state, const OpInitArgs &init_args)
      : BaseOperator(init_args), state_(std::move(state)) {}

  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override final {
    ar(state_);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override final {
    ar(state_);
  }

  void OnDayBegin() override final { state_.OnDayBegin(); }

  void OnDayEnd() override final { state_.OnDayEnd(); }

  void ExpandStockNumber(size_t nstock) override final {
    state_.ExpandStockNumber(nstock);
  }

protected:
  State &GetState() { return state_; }

private:
  State state_;
};

// Combined operators are expression descriptors. BuildDagGraph lowers them
// before runtime operators are materialized.
class GeneralCombOp {
public:
  explicit GeneralCombOp(const OpInitArgs &) {}
};

template <typename T> class UnaryCombOp : public GeneralCombOp {
public:
  explicit UnaryCombOp(const OpInitArgs &init_args)
      : GeneralCombOp(init_args) {}

  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 1 || args[0].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 1 arguments");
    }
    throw std::logic_error(
        "combined operators must be lowered into the logical DAG");
  }

  static std::vector<ArgType> ArgTypes() { return {ArgType::Operator}; }
};

template <typename T> class UnaryCombOp2 : public GeneralCombOp {
public:
  UnaryCombOp2(int param, const OpInitArgs &init_args)
      : GeneralCombOp(init_args), param_(param) {}

  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 2 arguments");
    }
    int param = args[1].GetInteger();
    throw std::logic_error(
        "combined operators must be lowered into the logical DAG");
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Integer};
  }

  int GetParam() const { return param_; }

private:
  int param_;
};

template <typename T> class BinaryCombOp : public GeneralCombOp {
public:
  explicit BinaryCombOp(const OpInitArgs &init_args)
      : GeneralCombOp(init_args) {}

  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 2 arguments");
    }
    throw std::logic_error(
        "combined operators must be lowered into the logical DAG");
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator};
  }
};

template <typename T> class BinaryCombOp2 : public GeneralCombOp {
public:
  BinaryCombOp2(int param, const OpInitArgs &init_args)
      : GeneralCombOp(init_args), param_(param) {}

  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 3 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 3 arguments");
    }
    int param = args[2].GetInteger();
    throw std::logic_error(
        "combined operators must be lowered into the logical DAG");
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator, ArgType::Integer};
  }

  int GetParam() const { return param_; }

private:
  int param_;
};

} // namespace factor_compute
