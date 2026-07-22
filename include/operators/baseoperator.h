#pragma once

#include "utils/buffer.h"

#include <cereal/archives/binary.hpp>
#include <xtensor/xadapt.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xtensor_forward.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <regex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace factor_tree {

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
using OperatorId = size_t;

using Column = std::span<double>;
using ConstColumn = std::span<const double>;

using MutableColumnView =
    decltype(xt::adapt(std::declval<double *>(), size_t{}, xt::no_ownership()));
using ConstColumnView = decltype(xt::adapt(std::declval<const double *>(),
                                           size_t{}, xt::no_ownership()));

using OperatorPtr = std::shared_ptr<BaseOperator>;

using OpExprMap = std::unordered_map<std::string, OperatorPtr>;
using OpIdMap = std::unordered_map<OperatorId, OperatorPtr>;

class OpResult {
public:
  explicit OpResult(ConstColumn data) : data_(data) {}

  ConstColumn GetColumn() const { return data_; }

private:
  ConstColumn data_;
};

class OpOutput {
public:
  explicit OpOutput(Column data)
      : data_(xt::adapt(data.data(), data.size(), xt::no_ownership())) {}

  MutableColumnView &GetColumn() { return data_; }

private:
  MutableColumnView data_;
};

using RequestIdx = size_t;
class OpInput {
public:
  OpInput() = default;
  explicit OpInput(ConstColumn input) {
    input_columns_[0].emplace(
        xt::adapt(input.data(), input.size(), xt::no_ownership()));
  }
  OpInput(ConstColumn first, ConstColumn second) {
    input_columns_[0].emplace(
        xt::adapt(first.data(), first.size(), xt::no_ownership()));
    input_columns_[1].emplace(
        xt::adapt(second.data(), second.size(), xt::no_ownership()));
  }
  OpInput(ConstColumn first, ConstColumn second, ConstColumn third) {
    input_columns_[0].emplace(
        xt::adapt(first.data(), first.size(), xt::no_ownership()));
    input_columns_[1].emplace(
        xt::adapt(second.data(), second.size(), xt::no_ownership()));
    input_columns_[2].emplace(
        xt::adapt(third.data(), third.size(), xt::no_ownership()));
  }

  inline const ConstColumnView *GetColumnData() {
    return &input_columns_[0].value();
  }

  inline const ConstColumnView *GetColumnData(int col_idx) {
    return &input_columns_[col_idx].value();
  }

  inline const ConstColumnView *GetLeftColumnData() {
    return &input_columns_[0].value();
  }
  inline const ConstColumnView *GetRightColumnData() {
    return &input_columns_[1].value();
  }

private:
  std::array<std::optional<ConstColumnView>, 3> input_columns_;
};

class Arg {
public:
  Arg(OperatorPtr op) : ptr_data_(op), type_(ArgType::Operator) {}
  Arg(int integer) : int_data_(integer), type_(ArgType::Integer) {}
  Arg(std::string str) : str_data_(str), type_(ArgType::String) {}
  Arg(double arg) : double_data_(arg), type_(ArgType::Double) {}

  OperatorPtr GetOperator() const { return ptr_data_; }

  int GetInteger() const { return int_data_; }

  double GetDouble() const { return double_data_; }

  std::string GetString() const { return str_data_; }

  ArgType GetType() const { return type_; }

private:
  OperatorPtr ptr_data_;
  int int_data_;
  double double_data_;
  std::string str_data_;
  ArgType type_;
};

// 初始化参数。
// 通过结构体封装,以后新加参数就不需要改原有Operator接口

struct InitArgs {
  // `nstock` is kept as a source-compatible alias for existing callers.
  union {
    size_t stock_num;
    size_t nstock;
  };

  // Number of consecutive cross-sections processed by one Execute() call.
  size_t batch_size;

  // Reserved for the graph executor. FactorTree currently executes serially.
  size_t thread_num;

  // Used by ad_* operators to identify the same intraday slot across days.
  size_t batch_per_day;

  InitArgs() : stock_num(0), batch_size(1), thread_num(1), batch_per_day(49) {}
  InitArgs(const InitArgs &init_args)
      : stock_num(init_args.stock_num), batch_size(init_args.batch_size),
        thread_num(init_args.thread_num),
        batch_per_day(init_args.batch_per_day) {}
  explicit InitArgs(size_t stock_num)
      : stock_num(stock_num), batch_size(1), thread_num(1), batch_per_day(49) {}
  InitArgs(size_t stock_num, size_t batch_size, size_t thread_num)
      : stock_num(stock_num), batch_size(batch_size), thread_num(thread_num),
        batch_per_day(49) {}

  template <class Archive> void serialize(Archive &ar) {
    ar(stock_num, batch_size, thread_num, batch_per_day);
  }
};

using InitArgsPtr = std::shared_ptr<InitArgs>;

struct OpInitArgs {
  OperatorId op_id;
  InitArgsPtr config;
};

class BaseOperator {
public:
  BaseOperator() = delete;
  BaseOperator(const BaseOperator &) = delete;
  virtual ~BaseOperator() = default;

  explicit BaseOperator(const OpInitArgs &init_args)
      : op_config_(init_args), current_idx_(0), buffer_(Nstock()),
        output_(buffer_.Get()), result_(output_) {}

  inline virtual OpResult GetResult(RequestIdx input) = 0;

  inline Column GetOpResultBuffer() { return output_; }
  inline ConstColumn GetOpResult() const { return result_; }

  inline size_t GetOpCacheIdx() const { return current_idx_; }

  inline void UpdateRequestIdx(RequestIdx idx) {
    current_idx_ = idx;
    result_ = output_;
  }

  // Binds a non-owning input column. Used by DataOp.
  inline void SetOpCache(size_t idx, ConstColumn data) {
    current_idx_ = idx;
    result_ = data;
  }

  virtual void BindOutput(Column output) {
    if (output.size() != Nstock()) {
      throw std::invalid_argument("operator output size mismatch");
    }
    output_ = output;
    result_ = output_;
  }

  void ResizeOutputBuffer(size_t stock_num) {
    buffer_.Resize(stock_num);
    output_ = buffer_.Get();
    result_ = output_;
  }

  inline size_t Nstock() const { return op_config_.config->nstock; }
  inline size_t BatchPerDay() const { return op_config_.config->batch_per_day; }

  inline const OpInitArgs &GetOpInitArgs() const { return op_config_; }

  inline const InitArgsPtr &GetInitArgs() const { return op_config_.config; }

  inline const OperatorId &GetOperatorId() const { return op_config_.op_id; }

  //   change op_id, for combined op
  inline void SetOperatorId(OperatorId op_id) { op_config_.op_id = op_id; }

  inline virtual OperatorType GetType() const = 0;

  // Appends the operators this node depends on. The default is a leaf node.
  virtual void GetChildren(std::vector<OperatorPtr> &children) const {}

  //   是否是传输原始输入字段数据的算子,@开头
  inline bool IsInputDataOp() const { return GetType() == OperatorType::Data; }

  inline virtual bool IsCombinedOp() const { return false; }

  //   ExpOp需要实现这个接口
  inline virtual void BuildFromExpression(
      const std::function<std::pair<OperatorPtr, OpExprMap>(
          const std::string &, InitArgsPtr, OperatorId &, const OpExprMap &)>
          &build,
      OperatorId &next_op_id) {}

  inline virtual std::string ToString() const = 0;

  // 如果算子不实现这些接口，则默认不做缓存
  inline virtual void LoadCheckpoint(cereal::BinaryInputArchive &ar) {};
  inline virtual void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const {};

  // 如果算子不实现这些接口，则默认不做日终处理
  inline virtual void OnDayBegin() {};
  inline virtual void OnDayEnd() {};

  //   股票池数量变化时，扩展缓存空间
  inline virtual void ExpandStockNumber(size_t nstock) {
    ResizeOutputBuffer(nstock);
  };

private:
  OpInitArgs op_config_;
  RequestIdx current_idx_;
  Buffer buffer_;
  Column output_;
  ConstColumn result_;
};

struct BaseState {
  virtual void OnDayBegin() {};
  virtual void OnDayEnd() {};
  virtual void ExpandStockNumber(size_t nstock) = 0;
};

template <typename RealOp> class UnaryOp : public BaseOperator {
public:
  UnaryOp(std::shared_ptr<BaseOperator> &child, const OpInitArgs &init_args)
      : BaseOperator(init_args), child_(child) {}
  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override {
    UnaryChildLoadCheckpoint(ar);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override {
    UnaryChildSaveCheckpoint(ar);
  }

  void OnDayBegin() override { UnaryChildOnDayBegin(); }

  void OnDayEnd() override { UnaryChildOnDayEnd(); }

  void ExpandStockNumber(size_t nstock) override {
    ResizeOutputBuffer(nstock);
    UnaryChildExpandStockNumber(nstock);
  }

  void UnaryChildLoadCheckpoint(cereal::BinaryInputArchive &ar) {
    child_->LoadCheckpoint(ar);
  }
  void UnaryChildSaveCheckpoint(cereal::BinaryOutputArchive &ar) const {
    child_->SaveCheckpoint(ar);
  }

  void UnaryChildOnDayBegin() { child_->OnDayBegin(); }
  void UnaryChildOnDayEnd() { child_->OnDayEnd(); }
  void UnaryChildExpandStockNumber(size_t nstock) {
    child_->ExpandStockNumber(nstock);
  }

  std::shared_ptr<BaseOperator> GetChild() const { return child_; }

  void GetChildren(std::vector<OperatorPtr> &children) const override {
    children.push_back(child_);
  }

  //  计算函数，直接返回结果
  OpResult GetResult(RequestIdx idx) override final {
    if (GetOpCacheIdx() == idx) {
      return OpResult(GetOpResult());
    }
    auto child_output = child_->GetResult(idx);
    OpInput input(child_output.GetColumn());
    OpOutput output(GetOpResultBuffer());

    static_cast<RealOp *>(this)->Update(input, output);

    UpdateRequestIdx(idx);
    return OpResult(GetOpResult());
  };

private:
  std::shared_ptr<BaseOperator> child_;
};

template <typename RealOp> class BinaryOp : public BaseOperator {
public:
  BinaryOp(OperatorPtr &left_child, OperatorPtr &right_child,
           const OpInitArgs &init_args)
      : BaseOperator(init_args), left_child_(left_child),
        right_child_(right_child) {}
  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override {
    BinaryChildLoadCheckpoint(ar);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override {
    BinaryChildSaveCheckpoint(ar);
  }

  void OnDayBegin() override { BinaryChildOnDayBegin(); }

  void OnDayEnd() override { BinaryChildOnDayEnd(); }

  void ExpandStockNumber(size_t nstock) override {
    ResizeOutputBuffer(nstock);
    BinaryChildExpandStockNumber(nstock);
  }

  void BinaryChildLoadCheckpoint(cereal::BinaryInputArchive &ar) {
    left_child_->LoadCheckpoint(ar);
    right_child_->LoadCheckpoint(ar);
  }

  void BinaryChildSaveCheckpoint(cereal::BinaryOutputArchive &ar) const {
    left_child_->SaveCheckpoint(ar);
    right_child_->SaveCheckpoint(ar);
  }

  void BinaryChildOnDayBegin() {
    left_child_->OnDayBegin();
    right_child_->OnDayBegin();
  }
  void BinaryChildOnDayEnd() {
    left_child_->OnDayEnd();
    right_child_->OnDayEnd();
  }
  void BinaryChildExpandStockNumber(size_t nstock) {
    left_child_->ExpandStockNumber(nstock);
    right_child_->ExpandStockNumber(nstock);
  }

  // Getters for child operators
  OperatorPtr GetLeftChild() const { return left_child_; }

  OperatorPtr GetRightChild() const { return right_child_; }

  void GetChildren(std::vector<OperatorPtr> &children) const override {
    children.push_back(left_child_);
    children.push_back(right_child_);
  }

  OpResult GetResult(RequestIdx idx) override final {
    if (GetOpCacheIdx() == idx) {
      return OpResult(GetOpResult());
    }
    auto left_output = left_child_->GetResult(idx);
    auto right_output = right_child_->GetResult(idx);
    OpInput input(left_output.GetColumn(), right_output.GetColumn());
    OpOutput output(GetOpResultBuffer());
    //   有输入的Op需要实现这个接口
    //   即除data,constant,combined op外的所有算子都需要实现这个接口

    static_cast<RealOp *>(this)->Update(input, output);

    // 更新缓存标记为最新的idx
    UpdateRequestIdx(idx);
    return OpResult(GetOpResult());
  };

private:
  OperatorPtr left_child_;
  OperatorPtr right_child_;
};

template <typename RealOp> class TernaryOp : public BaseOperator {
public:
  TernaryOp(OperatorPtr &first_child, OperatorPtr &second_child,
            OperatorPtr &third_child, const OpInitArgs &init_args)
      : BaseOperator(init_args), first_child_(first_child),
        second_child_(second_child), third_child_(third_child) {}
  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override {
    BinaryChildLoadCheckpoint(ar);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override {
    BinaryChildSaveCheckpoint(ar);
  }

  void OnDayBegin() override { BinaryChildOnDayBegin(); }

  void OnDayEnd() override { BinaryChildOnDayEnd(); }

  void ExpandStockNumber(size_t nstock) override {
    ResizeOutputBuffer(nstock);
    BinaryChildExpandStockNumber(nstock);
  }

  void BinaryChildLoadCheckpoint(cereal::BinaryInputArchive &ar) {
    first_child_->LoadCheckpoint(ar);
    second_child_->LoadCheckpoint(ar);
    third_child_->LoadCheckpoint(ar);
  }

  void BinaryChildSaveCheckpoint(cereal::BinaryOutputArchive &ar) const {
    first_child_->SaveCheckpoint(ar);
    second_child_->SaveCheckpoint(ar);
    third_child_->SaveCheckpoint(ar);
  }

  void BinaryChildOnDayBegin() {
    first_child_->OnDayBegin();
    second_child_->OnDayBegin();
    third_child_->OnDayBegin();
  }
  void BinaryChildOnDayEnd() {
    first_child_->OnDayEnd();
    second_child_->OnDayEnd();
    third_child_->OnDayEnd();
  }
  void BinaryChildExpandStockNumber(size_t nstock) {
    first_child_->ExpandStockNumber(nstock);
    second_child_->ExpandStockNumber(nstock);
    third_child_->ExpandStockNumber(nstock);
  }

  // Getters for child operators
  OperatorPtr GetFirstChild() const { return first_child_; }

  OperatorPtr GetSecondChild() const { return second_child_; }

  OperatorPtr GetThirdChild() const { return third_child_; }

  void GetChildren(std::vector<OperatorPtr> &children) const override {
    children.push_back(first_child_);
    children.push_back(second_child_);
    children.push_back(third_child_);
  }

  OpResult GetResult(RequestIdx idx) override final {
    if (GetOpCacheIdx() == idx) {
      return OpResult(GetOpResult());
    }
    auto first_output = first_child_->GetResult(idx);
    auto second_output = second_child_->GetResult(idx);
    auto third_output = third_child_->GetResult(idx);
    OpInput input(first_output.GetColumn(), second_output.GetColumn(),
                  third_output.GetColumn());
    OpOutput output(GetOpResultBuffer());
    //   有输入的Op需要实现这个接口
    //   即除data,constant,combined op外的所有算子都需要实现这个接口

    static_cast<RealOp *>(this)->Update(input, output);

    // 更新缓存标记为最新的idx
    UpdateRequestIdx(idx);
    return OpResult(GetOpResult());
  };

private:
  OperatorPtr first_child_;
  OperatorPtr second_child_;
  OperatorPtr third_child_;
};

template <typename State> class StateClass {
public:
  StateClass(State &&state) : state_(std::move(state)) {}
  void StateLoadCheckpoint(cereal::BinaryInputArchive &ar) { ar(state_); }
  void StateSaveCheckpoint(cereal::BinaryOutputArchive &ar) const {
    ar(state_);
  }
  void StateOnDayBegin() { state_.OnDayBegin(); }
  void StateOnDayEnd() { state_.OnDayEnd(); }
  void StateExpandStockNumber(size_t nstock) {
    state_.ExpandStockNumber(nstock);
  }

  State &GetState() { return state_; }

private:
  State state_;
};

template <typename RealOp, typename State>
class StatefulUnaryOp : public UnaryOp<RealOp>, public StateClass<State> {
public:
  StatefulUnaryOp(OperatorPtr &child, State &&state,
                  const OpInitArgs &init_args)
      : UnaryOp<RealOp>(child, init_args), StateClass<State>(std::move(state)) {
  }
  // Common checkpoint handling for all stateful unary operators
  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override final {
    this->UnaryChildLoadCheckpoint(ar);
    this->StateLoadCheckpoint(ar);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override final {
    this->UnaryChildSaveCheckpoint(ar);
    this->StateSaveCheckpoint(ar);
  }

  void OnDayBegin() override final {
    this->StateOnDayBegin();
    this->UnaryChildOnDayBegin();
  }

  void OnDayEnd() override final {
    this->StateOnDayEnd();
    this->UnaryChildOnDayEnd();
  }

  void ExpandStockNumber(size_t nstock) override final {
    this->ResizeOutputBuffer(nstock);
    this->StateExpandStockNumber(nstock);
    this->UnaryChildExpandStockNumber(nstock);
  }
};

template <typename RealOp, typename State>
class StatefulBinaryOp : public BinaryOp<RealOp>, public StateClass<State> {
public:
  StatefulBinaryOp(OperatorPtr &left_child, OperatorPtr &right_child,
                   State &&state, const OpInitArgs &init_args)
      : BinaryOp<RealOp>(left_child, right_child, init_args),
        StateClass<State>(std::move(state)) {}
  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override final {
    this->BinaryChildLoadCheckpoint(ar);
    this->StateLoadCheckpoint(ar);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override final {
    this->BinaryChildSaveCheckpoint(ar);
    this->StateSaveCheckpoint(ar);
  }

  void OnDayBegin() override final {
    this->StateOnDayBegin();
    this->BinaryChildOnDayBegin();
  }

  void OnDayEnd() override final {
    this->StateOnDayEnd();
    this->BinaryChildOnDayEnd();
  }

  void ExpandStockNumber(size_t nstock) override final {
    this->ResizeOutputBuffer(nstock);
    this->StateExpandStockNumber(nstock);
    this->BinaryChildExpandStockNumber(nstock);
  }
};

class GeneralCombOp : public BaseOperator {
public:
  GeneralCombOp(const OpInitArgs &init_args) : BaseOperator(init_args) {}
  void LoadCheckpoint(cereal::BinaryInputArchive &ar) override {
    for (auto &child : child_) {
      child.second->LoadCheckpoint(ar);
    }
    real_operator_->LoadCheckpoint(ar);
  }

  void SaveCheckpoint(cereal::BinaryOutputArchive &ar) const override {
    for (auto &child : child_) {
      child.second->SaveCheckpoint(ar);
    }
    real_operator_->SaveCheckpoint(ar);
  }

  void OnDayBegin() override {
    for (auto &child : child_) {
      child.second->OnDayBegin();
    }
    real_operator_->OnDayBegin();
  }

  void OnDayEnd() override {
    for (auto &child : child_) {
      child.second->OnDayEnd();
    }
    real_operator_->OnDayEnd();
  }

  void ExpandStockNumber(size_t nstock) override {
    for (auto &child : child_) {
      child.second->ExpandStockNumber(nstock);
    }
    real_operator_->ExpandStockNumber(nstock);
  }

  void BindOutput(Column output) override {
    real_operator_->BindOutput(output);
  }

  void GetChildren(std::vector<OperatorPtr> &children) const override {
    if (real_operator_) {
      children.push_back(real_operator_);
    }
  }

  OperatorPtr GetChild(const std::string &&child_name) const {
    auto it = child_.find(child_name);
    if (it == child_.end()) {
      throw std::invalid_argument("child_name not found");
    }
    return it->second;
  }

  void SetExpression(const std::string &expression) {
    expression_ = expression;
  };

  void SetChild(const std::string &child_name, OperatorPtr &child) {
    child_[child_name] = child;
  }

  virtual std::string GetOpExpression() const = 0;

  virtual void CombOpInit() = 0;

  bool IsCombinedOp() const override final { return true; }

  virtual void BuildFromExpression(
      const std::function<std::pair<OperatorPtr, OpExprMap>(
          const std::string &, InitArgsPtr, OperatorId &, const OpExprMap &)>
          &build,
      OperatorId &next_op_id) override final {
    CombOpInit();
    auto [root, expr_map] =
        build(expression_, GetInitArgs(), next_op_id, child_);
    real_operator_ = root;
  }

  OpResult GetResult(RequestIdx input) override final {
    return real_operator_->GetResult(input);
  }

private:
  // Op表达式
  std::string expression_;
  // Op计算子节点, {<"child_data1", child1>, <"child_data2", child2>}
  OpExprMap child_;
  // Op实际计算节点
  OperatorPtr real_operator_;
};

template <typename T> class UnaryCombOp : public GeneralCombOp {
public:
  UnaryCombOp(OperatorPtr &child, const OpInitArgs &init_args)
      : GeneralCombOp(init_args) {
    // 把表达式里的 @child_data 添加到基类的 child_ map 中
    SetChild("@child_data", child);
  }

  static OperatorPtr Create(const std::vector<Arg> &args,
                            const InitArgs &init_args) {
    if (args.size() != 1 || args[0].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 1 arguments");
    }
    auto child = args[0].GetOperator();
    return OperatorPtr(new T(child, init_args));
  }

  void CombOpInit() override final {
    std::string expression = GetOpExpression();
    SetExpression(expression);
  }

  OperatorPtr GetChildOp() const { return GetChild("@child_data"); }

  static std::vector<ArgType> ArgTypes() { return {ArgType::Operator}; }
};

template <typename T> class UnaryCombOp2 : public GeneralCombOp {
public:
  UnaryCombOp2(OperatorPtr &child, int param, const OpInitArgs &init_args)
      : GeneralCombOp(init_args), param_(param) {
    SetChild("@child_data", child);
  }
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 2 arguments");
    }
    auto child = args[0].GetOperator();
    int param = args[1].GetInteger();
    return OperatorPtr(new T(child, param, init_args));
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Integer};
  }

  OperatorPtr GetChildOp() const { return GetChild("@child_data"); }

  void CombOpInit() override final {
    std::string expression = std::regex_replace(
        GetOpExpression(), std::regex("\\{param\\}"), std::to_string(param_));
    SetExpression(expression);
  }

  int GetParam() const { return param_; }

private:
  int param_;
};

template <typename T> class BinaryCombOp : public GeneralCombOp {
public:
  BinaryCombOp(OperatorPtr &left_child, OperatorPtr &right_child,
               const OpInitArgs &init_args)
      : GeneralCombOp(init_args) {
    // 把表达式里的 @child_data 添加到基类的 child_ map 中
    SetChild("@child_data1", left_child);
    SetChild("@child_data2", right_child);
  }
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 2 arguments");
    }
    auto left_child = args[0].GetOperator();
    auto right_child = args[1].GetOperator();
    return OperatorPtr(new T(left_child, right_child, init_args));
  }

  OperatorPtr GetLeftChild() const { return GetChild("@child_data1"); }
  OperatorPtr GetRightChild() const { return GetChild("@child_data2"); }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator};
  }

  void CombOpInit() override final {
    std::string expression = GetOpExpression();
    SetExpression(expression);
  }
};

template <typename T> class BinaryCombOp2 : public GeneralCombOp {
public:
  BinaryCombOp2(OperatorPtr &left_child, OperatorPtr &right_child, int param,
                const OpInitArgs &init_args)
      : GeneralCombOp(init_args), param_(param) {
    // 把表达式里的 @child_data 添加到基类的 child_ map 中
    SetChild("@child_data1", left_child);
    SetChild("@child_data2", right_child);
  }
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 3 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(T).name()) +
                                  " operator should have 3 arguments");
    }
    auto left_child = args[0].GetOperator();
    auto right_child = args[1].GetOperator();
    int param = args[2].GetInteger();
    return OperatorPtr(new T(left_child, right_child, param, init_args));
  }

  OperatorPtr GetLeftChild() const { return GetChild("@child_data1"); }
  OperatorPtr GetRightChild() const { return GetChild("@child_data2"); }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator, ArgType::Integer};
  }

  void CombOpInit() override final {
    std::string expression = std::regex_replace(
        GetOpExpression(), std::regex("\\{param\\}"), std::to_string(param_));
    SetExpression(expression);
  }

  int GetParam() const { return param_; }

private:
  int param_;
};

} // namespace factor_tree
