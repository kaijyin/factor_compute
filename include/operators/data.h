#pragma once
#include "baseoperator.h"

#include "utils/stringutils.h"

#include <cereal/archives/binary.hpp>
#include <cereal/types/string.hpp>
#include <xtensor/xbuilder.hpp>
#include <xtensor/xtensor.hpp>

#include <string>

namespace factor_tree {
class DataOp : public BaseOperator {
private:
  OpResult GetResult(RequestIdx input) override final {
    return OpResult(GetOpResult());
  }

public:
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    std::string data_id = args[0].GetString();
    return OperatorPtr(new DataOp(data_id, init_args));
  }
  static std::vector<ArgType> ArgTypes() { return {ArgType::String}; }

  std::string ToString() const override final { return "@" + data_name_; }

  OperatorType GetType() const override final { return OperatorType::Data; }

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
  OpResult GetResult(RequestIdx input) override final {
    if (GetOpCacheIdx() == input) {
      return OpResult(GetOpResult());
    }
    OpOutput output(GetOpResultBuffer());
    output.GetColumn().fill(constant_value_);
    UpdateRequestIdx(input);
    return OpResult(GetOpResult());
  };

public:
  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    double constant_value = args[0].GetDouble();
    return OperatorPtr(new ConstantOp(constant_value, init_args));
  }

  static std::vector<ArgType> ArgTypes() { return {ArgType::Double}; }

  std::string ToString() const override final {
    return StringUtils::ToString(constant_value_);
  }

  OperatorType GetType() const override final { return OperatorType::Constant; }

  //   Data不需要缓存，数据只有data_id,是创建时传入的，不需要保存
  //   也不需要做日终处理

private:
  ConstantOp(double constant_value, const OpInitArgs &init_args)
      : BaseOperator(init_args), constant_value_(constant_value) {
    OpOutput output(GetOpResultBuffer());
    output.GetColumn().fill(constant_value_);
  };

private:
  double constant_value_;
};
} // namespace factor_tree
