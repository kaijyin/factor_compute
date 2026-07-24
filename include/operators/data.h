#pragma once
#include "baseoperator.h"

#include "utils/stringutils.h"

#include <cereal/archives/binary.hpp>
#include <cereal/types/string.hpp>
#include <xtensor/xbuilder.hpp>
#include <xtensor/xtensor.hpp>

#include <string>

namespace factor_compute {
class DataOp : public BaseOperator {
private:
  void Execute() override final {}

public:
  void SetInput(ConstColumn input) { BindResult(input); }

  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    std::string data_id = args[0].GetString();
    return OperatorPtr(new DataOp(data_id, init_args));
  }
  static std::vector<ArgType> ArgTypes() { return {ArgType::String}; }

  std::string ToString() const override final { return "@" + data_name_; }

  bool IsInputDataOp() const override final { return true; }

  //   Data不需要缓存，数据只有data_id,是创建时传入的，不需要保存
  //   也不需要做日终处理

private:
  DataOp(const std::string &data_id, const OpInitArgs &init_args)
      : BaseOperator(init_args), data_name_(data_id) {};

private:
  std::string data_name_;
};

class ConstantOp : public BaseOperator {
private:
  void Execute() override final {}

  void BindOutput(Column output) override {
    BaseOperator::BindOutput(output);
    FillOutput();
  }

  void ExpandStockNumber(size_t stock_num) override {
    ResizeOutputBuffer(stock_num);
    FillOutput();
  }

  void FillOutput() {
    OpOutput output;
    output.Set(GetOpResultBuffer());
    output.GetColumn().fill(constant_value_);
  }

public:
  bool IsConstantOp() const override final { return true; }

  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    double constant_value = args[0].GetDouble();
    return OperatorPtr(new ConstantOp(constant_value, init_args));
  }

  static std::vector<ArgType> ArgTypes() { return {ArgType::Double}; }

  std::string ToString() const override final {
    return StringUtils::ToString(constant_value_);
  }

  //   Data不需要缓存，数据只有data_id,是创建时传入的，不需要保存
  //   也不需要做日终处理

private:
  ConstantOp(double constant_value, const OpInitArgs &init_args)
      : BaseOperator(init_args), constant_value_(constant_value) {
    FillOutput();
  };

private:
  double constant_value_;
};
} // namespace factor_compute
