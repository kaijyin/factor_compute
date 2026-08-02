#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#include "baseoperator.h"
#include "simd/kernel.h"
#include "utils/ringbuffer.h"

namespace factor_compute {

inline void ExpandFlatRows(std::vector<double> &values, std::size_t rows,
                           std::size_t old_columns, std::size_t new_columns)
{
  if (new_columns <= old_columns) return;
  std::vector<double> expanded(rows * new_columns, 0.0);
  for (std::size_t row = 0; row < rows; ++row)
    std::copy_n(values.data() + row * old_columns, old_columns,
                expanded.data() + row * new_columns);
  values = std::move(expanded);
}

struct AdOpState : public BaseState {
  RingBuffer buffer;
  AdOpState(std::size_t window, const InitArgs &args) :
      buffer(window * args.batch_per_day, args.stock_num) {}
  template <class Archive> void serialize(Archive &archive) { archive(buffer); }
  void ExpandStockNumber(std::size_t nstock) override
  { buffer.expand_stock_number(nstock); }
};

template <typename RealOp, typename State>
class AdUnaryOp : public StatefulOperator<State> {
public:
  AdUnaryOp(State &&state, int window, const OpInitArgs &args) :
      StatefulOperator<State>(std::move(state), args), window_(window) {}
  static OperatorPtr Create(std::vector<Arg> args, const OpInitArgs &init_args)
  {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Integer)
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  "::Create: invalid args");
    const int window = args[1].GetInteger();
    return OperatorPtr(new RealOp(State(window, *init_args.config), window,
                                  init_args));
  }
  static std::vector<ArgType> ArgTypes()
  { return {ArgType::Operator, ArgType::Integer}; }
  int GetWindow() const { return window_; }
private:
  int window_;
};

struct AdMeanOpState : public AdOpState {
  std::vector<double> sum;
  std::vector<double> count;
  std::size_t columns;
  AdMeanOpState(std::size_t window, const InitArgs &args) :
      AdOpState(window, args), sum(args.batch_per_day * args.stock_num, 0.0),
      count(args.batch_per_day * args.stock_num, 0.0), columns(args.stock_num) {}
  template <class Archive> void serialize(Archive &archive)
  { AdOpState::serialize(archive); archive(sum, count, columns); }
  void ExpandStockNumber(std::size_t nstock) override
  {
    AdOpState::ExpandStockNumber(nstock);
    const std::size_t rows = sum.size() / columns;
    ExpandFlatRows(sum, rows, columns, nstock);
    ExpandFlatRows(count, rows, columns, nstock);
    columns = std::max(columns, nstock);
  }
};

class AdMeanOp : public AdUnaryOp<AdMeanOp, AdMeanOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto values = input.GetColumnData();
    auto &state = GetState();
    const std::size_t nstock = Nstock();
    const std::size_t batch = state.buffer.next_index() % BatchPerDay();
    auto sum = std::span<double>(state.sum).subspan(batch * state.columns, nstock);
    auto count = std::span<double>(state.count).subspan(batch * state.columns, nstock);
    if (state.buffer.is_full()) {
      const auto replaced = state.buffer.data(state.buffer.next_index());
      for (std::size_t i = 0; i < nstock; ++i) if (!std::isnan(replaced[i])) {
        sum[i] -= replaced[i]; count[i] -= 1.0;
      }
    }
    state.buffer.push(values);
    for (std::size_t i = 0; i < nstock; ++i) if (!std::isnan(values[i])) {
      sum[i] += values[i]; count[i] += 1.0;
    }
    for (std::size_t i = 0; i < nstock; ++i)
      result[i] = count[i] > 0 ? sum[i] / count[i] :
                                std::numeric_limits<double>::quiet_NaN();
  }
  using AdUnaryOp::AdUnaryOp;
};

struct AdSumOpState : public AdOpState {
  std::vector<double> sum;
  std::size_t columns;
  AdSumOpState(std::size_t window, const InitArgs &args) :
      AdOpState(window, args), sum(args.batch_per_day * args.stock_num, 0.0),
      columns(args.stock_num) {}
  template <class Archive> void serialize(Archive &archive)
  { AdOpState::serialize(archive); archive(sum, columns); }
  void ExpandStockNumber(std::size_t nstock) override
  {
    AdOpState::ExpandStockNumber(nstock);
    const std::size_t rows = sum.size() / columns;
    ExpandFlatRows(sum, rows, columns, nstock);
    columns = std::max(columns, nstock);
  }
};

class AdSumOp : public AdUnaryOp<AdSumOp, AdSumOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto values = input.GetColumnData();
    auto &state = GetState();
    const std::size_t nstock = Nstock();
    const std::size_t batch = state.buffer.next_index() % BatchPerDay();
    auto sum = std::span<double>(state.sum).subspan(batch * state.columns, nstock);
    if (state.buffer.is_full()) {
      const auto replaced = state.buffer.data(state.buffer.next_index());
      for (std::size_t i = 0; i < nstock; ++i)
        if (!std::isnan(replaced[i])) sum[i] -= replaced[i];
    }
    state.buffer.push(values);
    for (std::size_t i = 0; i < nstock; ++i)
      if (!std::isnan(values[i])) sum[i] += values[i];
    simd::copy(sum.data(), result.data(), nstock);
  }
  using AdUnaryOp::AdUnaryOp;
};

}  // namespace factor_compute
