#pragma once
#include "baseoperator.h"
#include "utils/ringbuffer.h"

#include <xtensor/xmath.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xtensor_forward.hpp>
#include <xtensor/xview.hpp>

#include <stdexcept>
#include <string>
#include <vector>

namespace factor_compute {

struct AdOpState : public BaseState {
  RingBuffer buffer;
  //   buffer的形状:<窗口*批次,股票数>
  AdOpState(size_t window, const InitArgs &init_args)
      : buffer(window * init_args.batch_per_day, init_args.nstock) {}
  template <class Archive> void serialize(Archive &ar) { ar(buffer); }

  void ExpandStockNumber(size_t nstock) override {
    buffer.expand_stock_number(nstock);
  }
};

template <typename RealOp, typename State>
class AdUnaryOp : public StatefulUnaryOp<RealOp, State> {
public:
  AdUnaryOp(OperatorPtr &child, State &&state, int window,
            const OpInitArgs &init_args)
      : StatefulUnaryOp<RealOp, State>(child, std::move(state), init_args),
        window_(window) {}

  static OperatorPtr Create(std::vector<Arg> args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    }
    OperatorPtr child = args[0].GetOperator();
    int window = args[1].GetInteger();
    return OperatorPtr(
        new RealOp(child, State(window, *init_args.config), window, init_args));
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Integer};
  }

  int GetWindow() const { return window_; }

private:
  int window_;
};

struct AdMeanOpState : public AdOpState {

  //   sum维度:<批次,股票数>
  xt::xtensor<double, 2> sum;
  xt::xtensor<double, 2> count;
  AdMeanOpState(size_t window, const InitArgs &init_args)
      : AdOpState(window, init_args),
        sum(xt::zeros<double>({init_args.batch_per_day, init_args.nstock})),
        count(xt::zeros<double>({init_args.batch_per_day, init_args.nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    AdOpState::serialize(ar);
    ar(sum, count);
  }
  void ExpandStockNumber(size_t nstock) override {
    AdOpState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0.0);
  }
};

class AdMeanOp : public AdUnaryOp<AdMeanOp, AdMeanOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
    auto &buffer = GetState().buffer;

    size_t nstock = Nstock();
    int batch_per_day = BatchPerDay();
    int current_batch = buffer.next_index() % batch_per_day;

    auto batch_sum = xt::view(GetState().sum, current_batch, xt::all());
    auto batch_count = xt::view(GetState().count, current_batch, xt::all());

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.next_index());
      for (size_t i = 0; i < nstock; ++i) {
        if (!std::isnan(replace(i))) {
          batch_sum(i) -= replace(i);
          batch_count(i) -= 1;
        }
      }
    }
    buffer.push(child_output);
    for (size_t i = 0; i < nstock; ++i) {
      if (!std::isnan(child_output(i))) {
        batch_sum(i) += child_output(i);
        batch_count(i) += 1;
      }
    }
    for (size_t i = 0; i < nstock; ++i) {
      if (batch_count(i) > 0) {
        result(i) = batch_sum(i) / batch_count(i);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using AdUnaryOp::AdUnaryOp;

  std::string ToString() const override final {
    return "ad_mean(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }
  OperatorType GetType() const override final { return OperatorType::AdMean; }
};

struct AdSumOpState : public AdOpState {

  xt::xtensor<double, 2> sum;

  AdSumOpState(size_t window, const InitArgs &init_args)
      : AdOpState(window, init_args),
        sum(xt::zeros<double>({init_args.batch_per_day, init_args.nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    AdOpState::serialize(ar);
    ar(sum);
  }
  void ExpandStockNumber(size_t nstock) override {
    AdOpState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
  };
};

class AdSumOp : public AdUnaryOp<AdSumOp, AdSumOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
    auto &buffer = GetState().buffer;

    size_t nstock = Nstock();
    int batch_per_day = BatchPerDay();
    int current_batch = buffer.next_index() % batch_per_day;

    auto batch_sum = xt::view(GetState().sum, current_batch, xt::all());

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.next_index());
      for (size_t i = 0; i < nstock; ++i) {
        if (!std::isnan(replace(i))) {
          batch_sum(i) -= replace(i);
        }
      }
    }
    buffer.push(child_output);
    for (size_t i = 0; i < nstock; ++i) {
      if (!std::isnan(child_output(i))) {
        batch_sum(i) += child_output(i);
      }
    }
    result = batch_sum;
  }

public:
  using AdUnaryOp::AdUnaryOp;

  std::string ToString() const override final {
    return "ad_sum(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }
  OperatorType GetType() const override final { return OperatorType::AdSum; }
};

} // namespace factor_compute