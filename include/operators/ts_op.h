#pragma once
#include <cereal/archives/binary.hpp>
#include <cereal/types/deque.hpp>
#include <cereal/types/map.hpp>
#include <cereal/types/unordered_set.hpp>
#include <cereal/types/vector.hpp>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <typeinfo>
#include <unordered_set>
#include <vector>
#include <xtensor/xbuilder.hpp>
#include <xtensor/xmath.hpp>
#include <xtensor/xnoalias.hpp>
#include <xtensor/xpad.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xtensor_forward.hpp>
#include <xtensor/xview.hpp>

#include "baseoperator.h"
#include "utils/floatutils.h"
#include "utils/mathutils.h"
#include "utils/rank_red_black_tree.h"
#include "utils/ringbuffer.h"
#include "utils/stringutils.h"

namespace factor_compute {
struct TsUnaryState : public BaseState {
  RingBuffer buffer;
  TsUnaryState(int window, size_t nstock) : buffer(window, nstock) {}

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(buffer);
  }

  void ExpandStockNumber(size_t nstock) override
  {
    buffer.expand_stock_number(nstock);
  }
};

template <typename RealOp, typename State>
class TsUnaryOp : public StatefulOperator<State> {
public:
  TsUnaryOp(State &&state, size_t window, const OpInitArgs &init_args) :
      StatefulOperator<State>(std::move(state), init_args), window_(window)
  {
  }

  // Static factory method that derived classes will inherit
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args)
  {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  " operator should have 2 arguments");
    }
    int window = args[1].GetInteger();
    return OperatorPtr(new RealOp(State(window, init_args.config->stock_num),
                                  window, init_args));
  }

  static std::vector<ArgType> ArgTypes()
  {
    return {ArgType::Operator, ArgType::Integer};
  }

  size_t GetWindow() const { return window_; }

private:
  size_t window_;
};

struct TsBinaryState : public BaseState {
  RingBuffer left_buffer;
  RingBuffer right_buffer;
  TsBinaryState(int window, size_t nstock) :
      left_buffer(window, nstock), right_buffer(window, nstock)
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(left_buffer, right_buffer);
  }

  void ExpandStockNumber(size_t nstock) override
  {
    left_buffer.expand_stock_number(nstock);
    right_buffer.expand_stock_number(nstock);
  }
};

template <typename RealOp, typename State>
class TsBinaryOp : public StatefulOperator<State> {
public:
  TsBinaryOp(State &&state, size_t window, const OpInitArgs &init_args) :
      StatefulOperator<State>(std::move(state), init_args), window_(window)
  {
  }

  // Static factory method that derived classes will inherit
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args)
  {
    if (args.size() != 3 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  " operator should have 3 arguments");
    }
    int window = args[2].GetInteger();
    return OperatorPtr(new RealOp(State(window, init_args.config->stock_num),
                                  window, init_args));
  }

  static std::vector<ArgType> ArgTypes()
  {
    return {ArgType::Operator, ArgType::Operator, ArgType::Integer};
  }

  size_t GetWindow() const { return window_; }

private:
  size_t window_;
};

struct TsDelayOpState : public TsUnaryState {
  TsDelayOpState(int window, size_t nstock) : TsUnaryState(window, nstock) {}
};

class TsDelayOp : public TsUnaryOp<TsDelayOp, TsDelayOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
    } else {
      auto first_index = buffer.first_index();
      xt::noalias(result) = buffer.data(first_index);
    }
    buffer.push(child_output);
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsDiffOpState : public TsUnaryState {
  TsDiffOpState(int window, size_t nstock) : TsUnaryState(window, nstock) {}
};

class TsDiffOp : public TsUnaryOp<TsDiffOp, TsDiffOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
    } else {
      auto first_index = buffer.first_index();
      xt::noalias(result) = child_output - buffer.data(first_index);
    }
    buffer.push(child_output);
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsRetOpState : public TsUnaryState {
  TsRetOpState(int window, size_t nstock) : TsUnaryState(window, nstock) {}
};

class TsRetOp : public TsUnaryOp<TsRetOp, TsRetOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
    } else {
      auto first_index = buffer.first_index();
      xt::xtensor<double, 1> first_value = buffer.data(first_index);
      xt::noalias(result) =
          MathUtils::safe_divide(child_output, first_value) - 1.0;
    }
    buffer.push(child_output);
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsSumOpState : public TsUnaryState {
  TsSumOpState(int window, size_t nstock) :
      TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock}))
  {
  }
  xt::xtensor<double, 1> sum;
  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
  }
};

class TsSumOp : public TsUnaryOp<TsSumOp, TsSumOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &sum = GetState().sum;
    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < replace.size(); ++i) {
        if (!std::isnan(replace(i))) {
          sum(i) -= replace(i);
        }
      }
    }
    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum(i) += child_output(i);
      }
    }

    for (size_t i = 0; i < sum.size(); ++i) {
      result(i) = sum(i);
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsMeanState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<int, 1> count;

  TsMeanState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
      count(xt::zeros<int>({nstock}))
  {
  }
  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum, count);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};
class TsMeanOp : public TsUnaryOp<TsMeanOp, TsMeanState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;
    auto &sum = GetState().sum;
    auto &count = GetState().count;

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < replace.size(); ++i) {
        if (!std::isnan(replace(i))) {
          sum(i) -= replace(i);
          count(i) -= 1;
        }
      }
    }
    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum(i) += child_output(i);
        count(i) += 1;
      }
    }
    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) > 0) {
        result(i) = sum(i) / count(i);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsDemeanOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<int, 1> count;

  TsDemeanOpState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
      count(xt::zeros<int>({nstock}))
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum, count);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsDemeanOp : public TsUnaryOp<TsDemeanOp, TsDemeanOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &sum = GetState().sum;
    auto &count = GetState().count;

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < replace.size(); ++i) {
        if (!std::isnan(replace(i))) {
          sum(i) -= replace(i);
          count(i) -= 1;
        }
      }
    }

    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum(i) += child_output(i);
        count(i) += 1;
      }
    }

    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) > 0) {
        result(i) = child_output(i) - (sum(i) / count(i));
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsStdOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  TsStdOpState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
      sum_of_squares(xt::zeros<double>({nstock})),
      count(xt::zeros<int>({nstock}))
  {
  }
  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsStdOp : public TsUnaryOp<TsStdOp, TsStdOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;
    auto &sum = GetState().sum;
    auto &sum_of_squares = GetState().sum_of_squares;
    auto &count = GetState().count;

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < replace.size(); ++i) {
        if (!std::isnan(replace(i))) {
          sum(i) -= replace(i);
          sum_of_squares(i) -= replace(i) * replace(i);
          count(i) -= 1;
        }
      }
    }

    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum(i) += child_output(i);
        sum_of_squares(i) += child_output(i) * child_output(i);
        count(i) += 1;
      }
    }

    if (buffer.size() < 2) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) > 0) {
        double mean = sum(i) / count(i);
        double variance = (sum_of_squares(i) - sum(i) * mean) / count(i);
        result(i) = std::sqrt(variance);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsSkewOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_x2;  // Sum of X^2
  xt::xtensor<double, 1> sum_x3;  // Sum of X^3
  xt::xtensor<int, 1> count;  // Count of valid elements

  TsSkewOpState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
      sum_x2(xt::zeros<double>({nstock})), sum_x3(xt::zeros<double>({nstock})),
      count(xt::zeros<int>({nstock}))
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum_x, sum_x2, sum_x3, count);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(sum_x3, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsSkewOp : public TsUnaryOp<TsSkewOp, TsSkewOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto input_data = input.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &state = GetState();
    auto &sum_x = state.sum_x;
    auto &sum_x2 = state.sum_x2;
    auto &sum_x3 = state.sum_x3;
    auto &count = state.count;

    // Remove old values if the buffer is full
    if (buffer.is_full()) {
      auto old_value = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < old_value.size(); ++i) {
        if (!std::isnan(old_value(i))) {
          sum_x(i) -= old_value(i);
          sum_x2(i) -= old_value(i) * old_value(i);
          sum_x3(i) -= old_value(i) * old_value(i) * old_value(i);
          count(i) -= 1;
        }
      }
    }

    // Add new values
    buffer.push(input_data);
    for (size_t i = 0; i < input_data.size(); ++i) {
      if (!std::isnan(input_data(i))) {
        sum_x(i) += input_data(i);
        sum_x2(i) += input_data(i) * input_data(i);
        sum_x3(i) += input_data(i) * input_data(i) * input_data(i);
        count(i) += 1;
      }
    }

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    for (size_t i = 0; i < sum_x.size(); ++i) {
      if (count(i) >= 2) {
        double mean = sum_x(i) / count(i);
        double variance = (sum_x2(i) / count(i)) - (mean * mean);
        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (sum_x3(i) / count(i)) -
              3 * mean * (sum_x2(i) / count(i)) + 2 * mean * mean * mean;
          if (FloatUtils::isLess(stddev, 1e-9)) {
            result(i) = std::numeric_limits<double>::quiet_NaN();
          } else {
            result(i) = m3 / (stddev * stddev * stddev);
          }
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
};


struct TsKurtOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_x2;  // Sum of X^2
  xt::xtensor<double, 1> sum_x3;  // Sum of X^3
  xt::xtensor<double, 1> sum_x4;  // Sum of X^4
  xt::xtensor<int, 1> count;  // Count of valid elements

  TsKurtOpState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
      sum_x2(xt::zeros<double>({nstock})), sum_x3(xt::zeros<double>({nstock})),
      sum_x4(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock}))
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum_x, sum_x2, sum_x3, sum_x4, count);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(sum_x3, nstock, 0.0);
    expand_tensor(sum_x4, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsKurtOp : public TsUnaryOp<TsKurtOp, TsKurtOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &state = GetState();
    auto &sum_x = state.sum_x;
    auto &sum_x2 = state.sum_x2;
    auto &sum_x3 = state.sum_x3;
    auto &sum_x4 = state.sum_x4;
    auto &count = state.count;

    // Remove old values if the buffer is full
    if (buffer.is_full()) {
      auto old_value = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < old_value.size(); ++i) {
        if (!std::isnan(old_value(i))) {
          sum_x(i) -= old_value(i);
          sum_x2(i) -= old_value(i) * old_value(i);
          sum_x3(i) -= old_value(i) * old_value(i) * old_value(i);
          sum_x4(i) -=
              old_value(i) * old_value(i) * old_value(i) * old_value(i);
          count(i) -= 1;
        }
      }
    }

    // Add new values
    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum_x(i) += child_output(i);
        sum_x2(i) += child_output(i) * child_output(i);
        sum_x3(i) += child_output(i) * child_output(i) * child_output(i);
        sum_x4(i) += child_output(i) * child_output(i) * child_output(i) *
            child_output(i);
        count(i) += 1;
      }
    }

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate kurtosis
    for (size_t i = 0; i < sum_x.size(); ++i) {
      if (count(i) >= 2) {
        double mean = sum_x(i) / count(i);
        double variance = (sum_x2(i) / count(i)) - (mean * mean);
        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m4 = (sum_x4(i) / count(i)) -
              4 * mean * (sum_x3(i) / count(i)) +
              6 * mean * mean * (sum_x2(i) / count(i)) -
              3 * mean * mean * mean * mean;
          if (FloatUtils::isLess(stddev, 1e-9)) {
            result(i) = std::numeric_limits<double>::quiet_NaN();
          } else {
            result(i) = m4 / (stddev * stddev * stddev * stddev);
          }
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
};




struct TsEmaOpState : public BaseState {
  xt::xtensor<double, 1> current_ema;
  std::vector<bool> has_value;
  std::vector<size_t> nan_counts;

  TsEmaOpState(size_t window, size_t nstock) :
      current_ema(xt::zeros<double>({nstock})),
      has_value(std::vector<bool>(nstock, false)),
      nan_counts(std::vector<size_t>(nstock, 0))
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(current_ema, has_value, nan_counts);
  }
  void ExpandStockNumber(size_t nstock) override final
  {
    expand_tensor(current_ema, nstock, 0.0);
    has_value.resize(nstock, false);
    nan_counts.resize(nstock, 0);
  }
};

class TsEmaOp : public TsUnaryOp<TsEmaOp, TsEmaOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();

    auto &nan_counts = GetState().nan_counts;
    auto &has_value = GetState().has_value;
    auto &current_ema = GetState().current_ema;

    // Alpha (smoothing factor) = 2/(1+window)
    double alpha = 2.0 / (GetWindow() + 1.0);

    // Update EMA for each stock
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output(i))) {
        // If current input is NaN
        nan_counts[i]++;  // Increment NaN counter

        // Check if we've exceeded the forgetting window
        if (nan_counts[i] >= FORGETTING_WINDOW) {
          // Reset state if we've seen too many consecutive NaNs
          has_value[i] = false;
          result(i) = std::numeric_limits<double>::quiet_NaN();
        } else if (has_value[i]) {
          // If we still have a valid history, keep previous value
          result(i) = current_ema[i];
        } else {
          // No valid history
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        // Current input is not NaN, reset NaN counter
        nan_counts[i] = 0;

        if (!has_value[i]) {
          // First valid observation, EMA starts with this value
          current_ema[i] = child_output(i);
          has_value[i] = true;
          result(i) = child_output(i);
        } else {
          // Apply EMA formula: new_ema = alpha * current_value + (1 - alpha)
          // * previous_ema
          current_ema[i] =
              alpha * child_output(i) + (1.0 - alpha) * current_ema[i];
          result(i) = current_ema[i];
        }
      }
    }
  }

public:
  using TsUnaryOp::TsUnaryOp;
  // Forgetting window length - if we see this many consecutive NaNs, forget
  // previous values
  static constexpr size_t FORGETTING_WINDOW = 100;
};

struct TsRankOpState : public TsUnaryState {
  std::vector<RankRedBlackTree> rank_trees;

  TsRankOpState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), rank_trees(nstock)
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    if (typename Archive::is_loading()) {
      size_t nstock = rank_trees.size();
      size_t size = buffer.size();
      size_t first_idx = buffer.first_index();
      for (size_t i = 0; i < nstock; ++i) {
        rank_trees[i].clear();
        for (size_t j = 0; j < size; ++j) {
          double value = buffer.data((first_idx + j) % size)(i);
          if (!std::isnan(value)) {
            rank_trees[i].insert(value);
          }
        }
      }
    }
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    if (nstock > rank_trees.size()) {
      rank_trees.resize(nstock);
    }
  }
};

class TsRankOp : public TsUnaryOp<TsRankOp, TsRankOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;
    auto &rank_trees = GetState().rank_trees;

    result.fill(std::numeric_limits<double>::quiet_NaN());

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < child_output.size(); ++i) {
        double oldest_value = replace(i);
        if (!std::isnan(oldest_value)) {
          auto [removed, last] = rank_trees[i].remove(oldest_value);
          if (!removed) {
            throw std::runtime_error(
                "Failed to remove value:" + std::to_string(oldest_value) +
                " from rank tree");
          }
        }
      }
    }

    buffer.push(child_output);

    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output(i))) {
        continue;
      }

      double current_value = child_output(i);
      rank_trees[i].insert(current_value);
      auto [less_than_count, equal_count] =
          rank_trees[i].get_rank(current_value);
      size_t total_nodes = rank_trees[i].size();

      if (total_nodes > 1) {
        if (less_than_count + equal_count == total_nodes) {
          result(i) = 1.0;
        } else {
          result(i) = static_cast<double>(less_than_count) / total_nodes;
        }
      } else {
        result(i) = 0.0;
      }
    }
  }

  using TsUnaryOp::TsUnaryOp;
};

struct TsMaxOpState : public BaseState {
  std::vector<std::deque<std::pair<double, size_t>>> deques;
  size_t current_index;

  TsMaxOpState(size_t window, size_t nstock) : deques(nstock), current_index(0)
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(deques, current_index);  // 序列化基类的成员变量
  }
  void ExpandStockNumber(size_t nstock) override final
  {
    if (nstock > deques.size()) {
      deques.resize(nstock);
    }
  }
};

class TsMaxOp : public TsUnaryOp<TsMaxOp, TsMaxOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();

    auto &deques = GetState().deques;
    auto &current_index = GetState().current_index;

    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        while (!deques[i].empty() &&
               deques[i].back().first <= child_output(i)) {
          deques[i].pop_back();
        }
        deques[i].emplace_back(child_output(i), current_index);
      }

      while (!deques[i].empty() &&
             deques[i].front().second + GetWindow() <= current_index) {
        deques[i].pop_front();
      }

      if (!deques[i].empty()) {
        result(i) = deques[i].front().first;
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }

    ++current_index;
  }

public:
  using TsUnaryOp::TsUnaryOp;
};
struct TsMinOpState : public BaseState {
  std::vector<std::deque<std::pair<double, size_t>>> deques;
  size_t current_index;

  TsMinOpState(size_t window, size_t nstock) : deques(nstock), current_index(0)
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(deques, current_index);  // 序列化基类的成员变量
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    if (nstock > deques.size()) {
      deques.resize(nstock);
    }
  }
};
class TsMinOp : public TsUnaryOp<TsMinOp, TsMinOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();

    auto &deques = GetState().deques;
    auto &current_index = GetState().current_index;

    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        while (!deques[i].empty() &&
               deques[i].back().first >= child_output(i)) {
          deques[i].pop_back();
        }
        deques[i].emplace_back(child_output(i), current_index);
      }

      while (!deques[i].empty() &&
             deques[i].front().second + GetWindow() <= current_index) {
        deques[i].pop_front();
      }

      if (!deques[i].empty()) {
        result(i) = deques[i].front().first;
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }

    ++current_index;
  }

public:
  using TsUnaryOp::TsUnaryOp;
};
struct TsZscoreOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  TsZscoreOpState(size_t window, size_t nstock) :
      TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
      sum_of_squares(xt::zeros<double>({nstock})),
      count(xt::zeros<int>({nstock}))
  {
  }
  template <class Archive>
  void serialize(Archive &ar)
  {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count);
  }
  void ExpandStockNumber(size_t nstock) override final
  {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};
class TsZscoreOp : public TsUnaryOp<TsZscoreOp, TsZscoreOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto child_output = input.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &sum = GetState().sum;
    auto &sum_of_squares = GetState().sum_of_squares;
    auto &count = GetState().count;

    if (buffer.is_full()) {
      auto replace = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < replace.size(); ++i) {
        if (!std::isnan(replace(i))) {
          sum(i) -= replace(i);
          sum_of_squares(i) -= replace(i) * replace(i);
          count(i) -= 1;
        }
      }
    }

    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum(i) += child_output(i);
        sum_of_squares(i) += child_output(i) * child_output(i);
        count(i) += 1;
      }
    }

    xt::xtensor<double, 1> mean = xt::zeros<double>({count.size()});
    xt::xtensor<double, 1> stddev = xt::zeros<double>({count.size()});
    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) > 0) {
        mean(i) = sum(i) / count(i);
        double variance = (sum_of_squares(i) - sum(i) * mean(i)) / count(i);
        stddev(i) = std::sqrt(variance);
      } else {
        mean(i) = std::numeric_limits<double>::quiet_NaN();
        stddev(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }

    xt::xtensor<double, 1> diff = child_output - mean;
    xt::noalias(result) = MathUtils::safe_divide(diff, stddev);
  }

public:
  using TsUnaryOp::TsUnaryOp;
};

struct TsCorrOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of left inputs
  xt::xtensor<double, 1> sum_y;  // Sum of right inputs
  xt::xtensor<double, 1> sum_xy;  // Sum of products
  xt::xtensor<double, 1> sum_x2;  // Sum of squares of left inputs
  xt::xtensor<double, 1> sum_y2;  // Sum of squares of right inputs
  xt::xtensor<int, 1> count;  // Count of valid pairs

  TsCorrOpState(size_t window, size_t nstock) :
      TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
      sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
      sum_x2(xt::zeros<double>({nstock})), sum_y2(xt::zeros<double>({nstock})),
      count(xt::zeros<int>({nstock}))
  {
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, sum_x2, sum_y2, count);
  }

  void ExpandStockNumber(size_t nstock) override final
  {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(sum_y2, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsCorrOp : public TsBinaryOp<TsCorrOp, TsCorrOpState> {
public:
  FACTOR_INLINE void Update(const OpInput &input, OpOutput &output) override
  {
    auto result = output.GetColumn();
    const auto left_output = input.GetLeftColumnData();
    const auto right_output = input.GetRightColumnData();

    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &sum_x = GetState().sum_x;
    auto &sum_y = GetState().sum_y;
    auto &sum_xy = GetState().sum_xy;
    auto &sum_x2 = GetState().sum_x2;
    auto &sum_y2 = GetState().sum_y2;
    auto &count = GetState().count;

    // Remove old values if the buffer is full
    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto left_old = left_buffer.data(left_buffer.oldest_index());
      auto right_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < left_old.size(); ++i) {
        if (!std::isnan(left_old(i)) && !std::isnan(right_old(i))) {
          sum_x(i) -= left_old(i);
          sum_y(i) -= right_old(i);
          sum_xy(i) -= left_old(i) * right_old(i);
          sum_x2(i) -= left_old(i) * left_old(i);
          sum_y2(i) -= right_old(i) * right_old(i);
          count(i) -= 1;
        }
      }
    }

    // Add new values
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i)) && !std::isnan(right_output(i))) {
        sum_x(i) += left_output(i);
        sum_y(i) += right_output(i);
        sum_xy(i) += left_output(i) * right_output(i);
        sum_x2(i) += left_output(i) * left_output(i);
        sum_y2(i) += right_output(i) * right_output(i);
        count(i) += 1;
      }
    }

    if (!left_buffer.is_full()) {  // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate correlation coefficient

    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) >= 2) {
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);
        double var_x = sum_x2(i) / count(i) - mean_x * mean_x;
        double var_y = sum_y2(i) / count(i) - mean_y * mean_y;
        double cov_xy = sum_xy(i) / count(i) - mean_x * mean_y;

        // Prevent division by zero and handle numerical errors
        double stddev_x = std::sqrt(var_x);
        double stddev_y = std::sqrt(var_y);
        if (FloatUtils::isGreater(stddev_x, 1e-9) &&
            FloatUtils::isGreater(stddev_y, 1e-9)) {
          result(i) = cov_xy / (stddev_x * stddev_y);
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  using TsBinaryOp::TsBinaryOp;
};

}  // namespace factor_compute
