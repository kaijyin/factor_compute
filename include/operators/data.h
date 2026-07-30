#pragma once
#include <cereal/archives/binary.hpp>
#include <cereal/types/string.hpp>
#include <string>
#include <xtensor/xbuilder.hpp>
#include <xtensor/xtensor.hpp>

#include "baseoperator.h"
#include "utils/stringutils.h"

namespace factor_compute {
class DataOp : public BaseOperator {
private:
  void Update(const OpInput &input, OpOutput &output) override final {}

public:
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    if (args.size() != 1 || args[0].GetType() != ArgType::String) {
      throw std::invalid_argument("DataOp::Create: invalid args");
    }
    return OperatorPtr(new DataOp(init_args));
  }
  static std::vector<ArgType> ArgTypes() { return {ArgType::String}; }


private:
  explicit DataOp(const OpInitArgs &init_args) : BaseOperator(init_args) {}
};

class ConstantOp : public BaseOperator {
private:
  void Update(const OpInput &input, OpOutput &output) override final
  {
    output.GetColumn().fill(constant_value_);
  }

public:
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    double constant_value = args[0].GetDouble();
    return OperatorPtr(new ConstantOp(constant_value, init_args));
  }

  static std::vector<ArgType> ArgTypes() { return {ArgType::Double}; }

private:
  ConstantOp(double constant_value, const OpInitArgs &init_args) :
      BaseOperator(init_args), constant_value_(constant_value)
  {
  }

private:
  double constant_value_;
};
}  // namespace factor_compute
