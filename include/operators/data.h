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
  void Update(const OpInput &input, OpOutput &output) override final {}

public:
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    if (args.size() != 1 || args[0].GetType() != ArgType::String) {
      throw std::invalid_argument("DataOp::Create: invalid args");
    }
    return OperatorPtr(new DataOp(init_args));
  }
  static std::vector<ArgType> ArgTypes() { return {ArgType::String}; }

  //   Data不需要缓存，数据只有data_id,是创建时传入的，不需要保存
  //   也不需要做日终处理

private:
  explicit DataOp(const OpInitArgs &init_args) : BaseOperator(init_args) {}
};

class ConstantOp : public BaseOperator {
private:
  void Update(const OpInput &input, OpOutput &output) override final { output.GetColumn().fill(constant_value_); }

public:
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    double constant_value = args[0].GetDouble();
    return OperatorPtr(new ConstantOp(constant_value, init_args));
  }

  static std::vector<ArgType> ArgTypes() { return {ArgType::Double}; }

  //   Data不需要缓存，数据只有data_id,是创建时传入的，不需要保存
  //   也不需要做日终处理

private:
  ConstantOp(double constant_value, const OpInitArgs &init_args)
      : BaseOperator(init_args), constant_value_(constant_value) {}

private:
  double constant_value_;
};
} // namespace factor_compute
