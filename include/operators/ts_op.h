#pragma once
#include "baseoperator.h"
#include "utils/floatutils.h"
#include "utils/mathutils.h"
#include "utils/rank_red_black_tree.h"
#include "utils/ringbuffer.h"
#include "utils/stringutils.h"

#include <cereal/archives/binary.hpp>
#include <cereal/types/deque.hpp>
#include <cereal/types/map.hpp>
#include <cereal/types/unordered_set.hpp>
#include <cereal/types/vector.hpp>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <xtensor/xbuilder.hpp>
#include <xtensor/xmath.hpp>
#include <xtensor/xpad.hpp>
#include <xtensor/xtensor.hpp>
#include <xtensor/xtensor_forward.hpp>
#include <xtensor/xview.hpp>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace factor_compute {
struct TsUnaryState : public BaseState {
  RingBuffer buffer;
  TsUnaryState(int window, size_t nstock) : buffer(window, nstock) {}

  template <class Archive> void serialize(Archive &ar) { ar(buffer); }

  void ExpandStockNumber(size_t nstock) override {
    buffer.expand_stock_number(nstock);
  }
};

template <typename RealOp, typename State>
class TsUnaryOp : public StatefulUnaryOp<RealOp, State> {
public:
  TsUnaryOp(OperatorPtr child, State &&state, size_t window,
            const OpInitArgs &init_args)
      : StatefulUnaryOp<RealOp, State>(child, std::move(state), init_args),
        window_(window) {}

  // Static factory method that derived classes will inherit
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 2 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  " operator should have 2 arguments");
    }
    auto child = args[0].GetOperator();
    int window = args[1].GetInteger();
    return OperatorPtr(new RealOp(
        child, State(window, init_args.config->nstock), window, init_args));
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Integer};
  }

  size_t GetWindow() const { return window_; }

private:
  size_t window_;
};

struct TsBinaryState : public BaseState {
  RingBuffer left_buffer;
  RingBuffer right_buffer;
  TsBinaryState(int window, size_t nstock)
      : left_buffer(window, nstock), right_buffer(window, nstock) {}

  template <class Archive> void serialize(Archive &ar) {
    ar(left_buffer, right_buffer);
  }

  void ExpandStockNumber(size_t nstock) override {
    left_buffer.expand_stock_number(nstock);
    right_buffer.expand_stock_number(nstock);
  }
};

template <typename RealOp, typename State>
class TsBinaryOp : public StatefulBinaryOp<RealOp, State> {
public:
  TsBinaryOp(OperatorPtr &left_child, OperatorPtr &right_child, State &&state,
             size_t window, const OpInitArgs &init_args)
      : StatefulBinaryOp<RealOp, State>(left_child, right_child,
                                        std::move(state), init_args),
        window_(window) {}

  // Static factory method that derived classes will inherit
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 3 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Integer) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  " operator should have 3 arguments");
    }
    auto left_child = args[0].GetOperator();
    auto right_child = args[1].GetOperator();
    int window = args[2].GetInteger();
    return OperatorPtr(new RealOp(left_child, right_child,
                                  State(window, init_args.config->nstock),
                                  window, init_args));
  }

  static std::vector<ArgType> ArgTypes() {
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
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
    auto &buffer = GetState().buffer;

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
    } else {
      auto first_index = buffer.first_index();
      result = buffer.data(first_index);
    }
    buffer.push(child_output);
  }

public:
  std::string ToString() const override final {
    return "ts_delay(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }
  OperatorType GetType() const override { return OperatorType::TsDelay; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsDiffOpState : public TsUnaryState {
  TsDiffOpState(int window, size_t nstock) : TsUnaryState(window, nstock) {}
};

class TsDiffOp : public TsUnaryOp<TsDiffOp, TsDiffOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
    auto &buffer = GetState().buffer;

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
    } else {
      auto first_index = buffer.first_index();
      result = child_output - buffer.data(first_index);
    }
    buffer.push(child_output);
  }

public:
  std::string ToString() const override final {
    return "ts_diff(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsDiff; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsRetOpState : public TsUnaryState {
  TsRetOpState(int window, size_t nstock) : TsUnaryState(window, nstock) {}
};

class TsRetOp : public TsUnaryOp<TsRetOp, TsRetOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
    auto &buffer = GetState().buffer;

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
    } else {
      auto first_index = buffer.first_index();
      xt::xtensor<double, 1> first_value = buffer.data(first_index);
      result = MathUtils::safe_divide(child_output, first_value) - 1.0;
    }
    buffer.push(child_output);
  }

public:
  std::string ToString() const override final {
    return "ts_ret(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsRet; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsSumOpState : public TsUnaryState {
  TsSumOpState(int window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})) {}
  xt::xtensor<double, 1> sum;
  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
  }
};

class TsSumOp : public TsUnaryOp<TsSumOp, TsSumOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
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
  std::string ToString() const override final {
    return "ts_sum(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsSum; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsMeanState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<int, 1> count;

  TsMeanState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};
class TsMeanOp : public TsUnaryOp<TsMeanOp, TsMeanState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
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
  std::string ToString() const override final {
    return "ts_mean(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsMean; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsDemeanOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<int, 1> count;

  TsDemeanOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsDemeanOp : public TsUnaryOp<TsDemeanOp, TsDemeanOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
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
  std::string ToString() const override final {
    return "ts_demean(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsDemean; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsStdOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  TsStdOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        sum_of_squares(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsStdOp : public TsUnaryOp<TsStdOp, TsStdOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *input.GetColumnData();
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
  std::string ToString() const override final {
    return "ts_std(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsStd; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsSkewOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_x2; // Sum of X^2
  xt::xtensor<double, 1> sum_x3; // Sum of X^3
  xt::xtensor<int, 1> count;     // Count of valid elements

  TsSkewOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})),
        sum_x3(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum_x, sum_x2, sum_x3, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(sum_x3, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsSkewOp : public TsUnaryOp<TsSkewOp, TsSkewOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &input_data = *input.GetColumnData();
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
                      3 * mean * (sum_x2(i) / count(i)) +
                      2 * mean * mean * mean;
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
  std::string ToString() const override final {
    return "ts_skew(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsSkew; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsNeoSkewOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  TsNeoSkewOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        sum_of_squares(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsNeoSkewOp : public TsUnaryOp<TsNeoSkewOp, TsNeoSkewOpState> {
public:
  inline void Update(OpInput &input, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &input_data = *input.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &state = GetState();
    auto &sum = state.sum;
    auto &sum_of_squares = state.sum_of_squares;
    auto &count = state.count;

    int n_stocks = Nstock();
    // Remove old values if the buffer is full
    if (buffer.is_full()) {
      auto old_value = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < n_stocks; ++i) {
        if (!std::isnan(old_value(i))) {
          sum(i) -= old_value(i);
          sum_of_squares(i) -= old_value(i) * old_value(i);
          count(i) -= 1;
        }
      }
    }

    // Add new values
    buffer.push(input_data);
    for (size_t i = 0; i < n_stocks; ++i) {
      if (!std::isnan(input_data(i))) {
        sum(i) += input_data(i);
        sum_of_squares(i) += input_data(i) * input_data(i);
        count(i) += 1;
      }
    }

    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    for (size_t i = 0; i < n_stocks; ++i) {
      if (count(i) >= 2) {
        double mean = sum(i) / count(i);
        double variance = (sum_of_squares(i) / count(i)) - (mean * mean);
        double stddev = std::sqrt(variance);
        if (FloatUtils::isLess(stddev, 1e-9)) {
          result(i) = std::numeric_limits<double>::quiet_NaN();
          continue;
        }
        int window = GetWindow();
        std::vector<double> normalized_values;
        for (int j = 0; j < window; j++) {
          double value = buffer.at(j, i);
          double normalized_value = (value - mean) / stddev; // 归一化
          if (!std::isnan(normalized_value)) {
            normalized_values.push_back(normalized_value);
          }
        }
        if (normalized_values.size() == 0) {
          result(i) = std::numeric_limits<double>::quiet_NaN();
          continue;
        }
        // 对归一化值进行排序
        std::sort(normalized_values.begin(), normalized_values.end(),
                  [](double a, double b) { return std::abs(a) < std::abs(b); });
        double sum_of_cumulative_sum = normalized_values[0];
        for (size_t j = 1; j < normalized_values.size(); ++j) {
          normalized_values[j] += normalized_values[j - 1];
          sum_of_cumulative_sum += normalized_values[j];
        }
        double mean_of_cumulative_sum =
            sum_of_cumulative_sum / normalized_values.size();
        result(i) = mean_of_cumulative_sum * 100;
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_neoskew(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsNeoSkew; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsKurtOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_x2; // Sum of X^2
  xt::xtensor<double, 1> sum_x3; // Sum of X^3
  xt::xtensor<double, 1> sum_x4; // Sum of X^4
  xt::xtensor<int, 1> count;     // Count of valid elements

  TsKurtOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})),
        sum_x3(xt::zeros<double>({nstock})),
        sum_x4(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum_x, sum_x2, sum_x3, sum_x4, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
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
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &input = *inputs.GetColumnData();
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
    buffer.push(input);
    for (size_t i = 0; i < input.size(); ++i) {
      if (!std::isnan(input(i))) {
        sum_x(i) += input(i);
        sum_x2(i) += input(i) * input(i);
        sum_x3(i) += input(i) * input(i) * input(i);
        sum_x4(i) += input(i) * input(i) * input(i) * input(i);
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
  std::string ToString() const override final {
    return "ts_kurt(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsKurt; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsConcentOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum_abs;  // 仅存储每只股票绝对值总和
  xt::xtensor<int, 1> valid_count; // 有效值计数

  TsConcentOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum_abs(xt::zeros<double>({nstock})),
        valid_count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum_abs, valid_count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_abs, nstock, 0.0);
    expand_tensor(valid_count, nstock, 0);
  }
};

class TsConcentOp : public TsUnaryOp<TsConcentOp, TsConcentOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
    auto &buffer = GetState().buffer;

    auto &sum_abs = GetState().sum_abs;
    auto &valid_count = GetState().valid_count;

    // 如果窗口已满，移除最旧的值对sum_abs的贡献
    if (buffer.is_full()) {
      auto old_value = buffer.data(buffer.oldest_index());
      for (size_t i = 0; i < child_output.size(); ++i) {
        if (!std::isnan(old_value(i))) {
          sum_abs(i) -= std::abs(old_value(i));
          valid_count(i) -= 1;
        }
      }
    }

    // 添加新值到buffer和sum_abs
    buffer.push(child_output);
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (!std::isnan(child_output(i))) {
        sum_abs(i) += std::abs(child_output(i));
        valid_count(i) += 1;
      }
    }

    // 计算集中度

    for (size_t i = 0; i < child_output.size(); ++i) {
      // 如果没有有效值或sum_abs接近0，返回NaN或0
      if (valid_count(i) == 0) {
        result(i) = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      if (FloatUtils::isLess(sum_abs(i), 1e-9)) {
        result(i) = 0.0;
        continue;
      }

      // 计算集中度指标
      double sum_squares = 0.0;
      size_t first_idx = buffer.first_index();
      size_t size = buffer.size();

      // 从buffer读取值计算归一化平方和
      for (size_t j = 0; j < size; ++j) {
        double val = buffer.at((first_idx + j) % size, i);
        if (!std::isnan(val)) {
          double normalized = std::abs(val) / sum_abs(i);
          sum_squares += normalized * normalized;
        }
      }

      result(i) = sum_squares;
    }
  }

public:
  std::string ToString() const override final {
    return "ts_concent(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsConcent; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsMeanstdOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  TsMeanstdOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        sum_of_squares(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsMeanstdOp : public TsUnaryOp<TsMeanstdOp, TsMeanstdOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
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

    xt::xtensor<double, 1> mean_value = xt::zeros<double>({count.size()});
    xt::xtensor<double, 1> std_value = xt::zeros<double>({count.size()});
    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) > 0) {
        mean_value(i) = sum(i) / count(i);
        double variance =
            (sum_of_squares(i) - sum(i) * sum(i) / count(i)) / count(i);
        std_value(i) = std::sqrt(variance);
      } else {
        mean_value(i) = std::numeric_limits<double>::quiet_NaN();
        std_value(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }

    result = MathUtils::safe_divide(mean_value, std_value);
  }

public:
  std::string ToString() const override final {
    return "ts_meanstd(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsMeanstd; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsMomOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<int, 1> count;

  TsMomOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsMomOp : public TsUnaryOp<TsMomOp, TsMomOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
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

    xt::xtensor<double, 1> mean_value = xt::zeros<double>({count.size()});
    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) > 0) {
        mean_value(i) = sum(i) / count(i);
      } else {
        mean_value(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
    result = MathUtils::safe_divide(child_output, mean_value);
  }

public:
  std::string ToString() const override final {
    return "ts_mom(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsMom; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsEmaOpState : public BaseState {
  xt::xtensor<double, 1> current_ema;
  std::vector<bool> has_value;
  std::vector<size_t> nan_counts;

  TsEmaOpState(size_t window, size_t nstock)
      : current_ema(xt::zeros<double>({nstock})),
        has_value(std::vector<bool>(nstock, false)),
        nan_counts(std::vector<size_t>(nstock, 0)) {}

  template <class Archive> void serialize(Archive &ar) {
    ar(current_ema, has_value, nan_counts);
  }
  void ExpandStockNumber(size_t nstock) override final {
    expand_tensor(current_ema, nstock, 0.0);
    has_value.resize(nstock, false);
    nan_counts.resize(nstock, 0);
  }
};

class TsEmaOp : public TsUnaryOp<TsEmaOp, TsEmaOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();

    auto &nan_counts = GetState().nan_counts;
    auto &has_value = GetState().has_value;
    auto &current_ema = GetState().current_ema;

    // Alpha (smoothing factor) = 2/(1+window)
    double alpha = 2.0 / (GetWindow() + 1.0);

    // Update EMA for each stock
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output(i))) {
        // If current input is NaN
        nan_counts[i]++; // Increment NaN counter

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
  std::string ToString() const override final {
    return "ts_ema(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsEma; }

  using TsUnaryOp::TsUnaryOp;
  // Forgetting window length - if we see this many consecutive NaNs, forget
  // previous values
  static constexpr size_t FORGETTING_WINDOW = 100;
};

struct TsRankOpState : public TsUnaryState {
  std::vector<RankRedBlackTree> rank_trees; // 每只股票一棵红黑树

  TsRankOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), rank_trees(nstock) {}

  template <class Archive> void serialize(Archive &ar) {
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
  };

  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    if (nstock > rank_trees.size()) {
      rank_trees.resize(nstock);
    }
  }
};

class TsRankOp : public TsUnaryOp<TsRankOp, TsRankOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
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

    // Push the new data to buffer
    buffer.push(child_output);

    // Process each stock
    for (size_t i = 0; i < child_output.size(); ++i) {
      // Skip if current value is NaN
      if (std::isnan(child_output(i))) {
        continue;
      }

      // 获取当前值
      double current_value = child_output(i);
      rank_trees[i].insert(current_value);
      // 插入当前值到红黑树并获取排名
      auto [less_than_count, equal_count] =
          rank_trees[i].get_rank(current_value);

      // 计算红黑树中的总节点数
      size_t total_nodes = rank_trees[i].size();

      if (total_nodes > 1) {
        // 检查当前值是否是最大值
        if (less_than_count + equal_count == total_nodes) {
          result(i) = 1.0; // 最高排名
        } else {
          // 归一化到[0,1]范围
          result(i) = static_cast<double>(less_than_count) / total_nodes;
        }
      } else {
        // 只有当前值，返回0
        result(i) = 0.0;
      }
    }
  }

  std::string ToString() const override final {
    return "ts_rank(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsRank; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsAccelerateOpState : public TsUnaryState {
  TsAccelerateOpState(size_t window, size_t nstock)
      : TsUnaryState(window * 2 + 1, nstock) {}
};
class TsAccelerateOp : public TsUnaryOp<TsAccelerateOp, TsAccelerateOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
    auto &buffer = GetState().buffer;

    // 初始化结果向量，用NaN填充
    result.fill(std::numeric_limits<double>::quiet_NaN());

    // 将新数据添加到缓冲区
    buffer.push(child_output);

    // 加速度计算需要至少2*window+1个数据点
    if (buffer.size() <= 2 * GetWindow()) {
      return; // 不够数据，返回全NaN
    }

    size_t window = GetWindow();

    // 获取当前值 x_t 的索引 (最后添加的数据)
    size_t current_idx = buffer.last_index();

    // 计算t-window时刻的物理索引
    size_t prev_idx =
        (current_idx + buffer.capacity() - window) % buffer.capacity();

    // 计算t-2*window时刻的物理索引
    size_t prev_prev_idx =
        (current_idx + buffer.capacity() - 2 * window) % buffer.capacity();

    // 获取对应数据
    const auto &current_data = buffer.data(current_idx);
    const auto &prev_data = buffer.data(prev_idx);
    const auto &prev_prev_data = buffer.data(prev_prev_idx);

    // 计算加速度：x_t - 2*x_{t-window} + x_{t-2*window}
    for (size_t i = 0; i < result.size(); ++i) {
      // 检查是否有NaN值
      if (std::isnan(current_data(i)) || std::isnan(prev_data(i)) ||
          std::isnan(prev_prev_data(i))) {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      } else {
        // 二阶差分计算
        result(i) = current_data(i) - 2.0 * prev_data(i) + prev_prev_data(i);
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_accelerate(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsAccelerate; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsMaxOpState : public BaseState {
  std::vector<std::deque<std::pair<double, size_t>>> deques;
  size_t current_index;

  TsMaxOpState(size_t window, size_t nstock)
      : deques(nstock), current_index(0) {}

  template <class Archive> void serialize(Archive &ar) {
    ar(deques, current_index); // 序列化基类的成员变量
  }
  void ExpandStockNumber(size_t nstock) override final {
    if (nstock > deques.size()) {
      deques.resize(nstock);
    }
  }
};

class TsMaxOp : public TsUnaryOp<TsMaxOp, TsMaxOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();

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
  std::string ToString() const override final {
    return "ts_max(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsMax; }

  using TsUnaryOp::TsUnaryOp;
};
struct TsMinOpState : public BaseState {
  std::vector<std::deque<std::pair<double, size_t>>> deques;
  size_t current_index;

  TsMinOpState(size_t window, size_t nstock)
      : deques(nstock), current_index(0) {}

  template <class Archive> void serialize(Archive &ar) {
    ar(deques, current_index); // 序列化基类的成员变量
  }

  void ExpandStockNumber(size_t nstock) override final {
    if (nstock > deques.size()) {
      deques.resize(nstock);
    }
  }
};
class TsMinOp : public TsUnaryOp<TsMinOp, TsMinOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();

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
  std::string ToString() const override final {
    return "ts_min(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsMin; }

  using TsUnaryOp::TsUnaryOp;
};
struct TsZscoreOpState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  TsZscoreOpState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        sum_of_squares(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};
class TsZscoreOp : public TsUnaryOp<TsZscoreOp, TsZscoreOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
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
    result = MathUtils::safe_divide(diff, stddev);
  }

public:
  std::string ToString() const override final {
    return "ts_zscore(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsZscore; }

  using TsUnaryOp::TsUnaryOp;
};
struct TsTcorrOpState : public TsUnaryState {
  TsTcorrOpState(size_t window, size_t nstock) : TsUnaryState(window, nstock) {}
};

class TsTcorrOp : public TsUnaryOp<TsTcorrOp, TsTcorrOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
    auto &buffer = GetState().buffer;

    // Add new values to buffer
    buffer.push(child_output);
    size_t window = GetWindow();
    size_t nstock = child_output.shape(0);

    // Only compute correlation when buffer is full
    if (!buffer.is_full()) {
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // For each stock, calculate correlation with range(window)
    for (size_t i = 0; i < nstock; ++i) {
      // Collect data pairs for correlation calculation
      std::vector<double> x_values;
      std::vector<double> y_values; // Range values (0, 1, 2, ..., window-1)

      // Start from the oldest value in the buffer
      size_t first_idx = buffer.first_index();
      for (size_t j = 0; j < window; ++j) {
        // Calculate circular buffer index
        size_t buf_idx = (first_idx + j) % window;
        double x_val = buffer.at(buf_idx, i);

        if (!std::isnan(x_val)) {
          x_values.push_back(x_val);
          y_values.push_back(
              static_cast<double>(j)); // Position in window (0 to window-1)
        }
      }

      // Need at least 2 points to calculate a meaningful correlation
      if (x_values.size() >= 2) {
        // Calculate means
        double sum_x = 0.0, sum_y = 0.0;
        for (size_t j = 0; j < x_values.size(); ++j) {
          sum_x += x_values[j];
          sum_y += y_values[j];
        }
        double mean_x = sum_x / x_values.size();
        double mean_y = sum_y / y_values.size();

        // Calculate variances and covariance
        double var_x = 0.0, var_y = 0.0, covar = 0.0;
        for (size_t j = 0; j < x_values.size(); ++j) {
          double dx = x_values[j] - mean_x;
          double dy = y_values[j] - mean_y;
          var_x += dx * dx;
          var_y += dy * dy;
          covar += dx * dy;
        }

        // Normalize by count
        var_x /= x_values.size();
        var_y /= y_values.size();
        covar /= x_values.size();

        // Calculate correlation coefficient
        double stddev_x = std::sqrt(var_x);
        double stddev_y = std::sqrt(var_y);
        if (FloatUtils::isGreater(stddev_x, 1e-9) &&
            FloatUtils::isGreater(stddev_y, 1e-9)) {
          result(i) = covar / (stddev_x * stddev_y);
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_tcorr(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTcorr; }

  using TsUnaryOp::TsUnaryOp;
};

struct TsCorrOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of left inputs
  xt::xtensor<double, 1> sum_y;  // Sum of right inputs
  xt::xtensor<double, 1> sum_xy; // Sum of products
  xt::xtensor<double, 1> sum_x2; // Sum of squares of left inputs
  xt::xtensor<double, 1> sum_y2; // Sum of squares of right inputs
  xt::xtensor<int, 1> count;     // Count of valid pairs

  TsCorrOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})),
        sum_y2(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, sum_x2, sum_y2, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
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
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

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

    if (!left_buffer.is_full()) { // min_count = window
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
  std::string ToString() const override final {
    return "ts_corr(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsCorr; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsRankCorrOpState : public TsBinaryState {
  xt::xtensor<int, 1> count; // Count of valid pairs

  TsRankCorrOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(count, nstock, 0);
  }
};

class TsRankCorrOp : public TsBinaryOp<TsRankCorrOp, TsRankCorrOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &count = GetState().count;

    // Update buffers
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    // 更新计数
    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i)) && !std::isnan(right_output(i))) {
        if (!left_buffer.is_full()) {
          count(i)++;
        }
      }
    }

    // Remove old values from count if buffer is full
    if (left_buffer.is_full()) {
      auto left_old = left_buffer.data(left_buffer.oldest_index());
      auto right_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < left_old.size(); ++i) {
        if (!std::isnan(left_old(i)) && !std::isnan(right_old(i))) {
          // 注意：因为是环形缓冲区，在is_full时已经覆盖了最旧的值
          // 所以count保持不变
        }
      }
    }

    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate rank correlation for each stock
    for (size_t i = 0; i < result.size(); ++i) {
      // 收集当前股票的有效数据对
      std::vector<std::pair<double, double>> data_pairs;
      size_t window = GetWindow();
      size_t first_idx = left_buffer.first_index();

      for (size_t j = 0; j < window; ++j) {
        size_t buf_idx = (first_idx + j) % window;
        double x_val = left_buffer.at(buf_idx, i);
        double y_val = right_buffer.at(buf_idx, i);

        if (!std::isnan(x_val) && !std::isnan(y_val)) {
          data_pairs.emplace_back(x_val, y_val);
        }
      }

      // 需要至少2个点才能计算相关系数
      if (data_pairs.size() < 2) {
        result(i) = std::numeric_limits<double>::quiet_NaN();
        continue;
      }

      size_t n = data_pairs.size();

      // 创建索引数组用于排序
      std::vector<size_t> x_indices(n), y_indices(n);
      std::iota(x_indices.begin(), x_indices.end(), 0);
      std::iota(y_indices.begin(), y_indices.end(), 0);

      // 对X值排序获得等级
      std::sort(x_indices.begin(), x_indices.end(),
                [&data_pairs](size_t a, size_t b) {
                  return data_pairs[a].first < data_pairs[b].first;
                });

      // 对Y值排序获得等级
      std::sort(y_indices.begin(), y_indices.end(),
                [&data_pairs](size_t a, size_t b) {
                  return data_pairs[a].second < data_pairs[b].second;
                });

      // 计算等级
      std::vector<double> x_ranks(n), y_ranks(n);

      // 处理X的等级（包括平均等级处理）
      for (size_t j = 0; j < n;) {
        size_t start = j;
        double value = data_pairs[x_indices[j]].first;

        // 找到相同值的范围
        while (j < n &&
               FloatUtils::isEqual(data_pairs[x_indices[j]].first, value)) {
          j++;
        }

        // 分配平均等级
        double avg_rank = (start + j - 1) * 0.5 + 1; // 等级从1开始
        for (size_t k = start; k < j; k++) {
          x_ranks[x_indices[k]] = avg_rank;
        }
      }

      // 处理Y的等级（包括平均等级处理）
      for (size_t j = 0; j < n;) {
        size_t start = j;
        double value = data_pairs[y_indices[j]].second;

        // 找到相同值的范围
        while (j < n &&
               FloatUtils::isEqual(data_pairs[y_indices[j]].second, value)) {
          j++;
        }

        // 分配平均等级
        double avg_rank = (start + j - 1) * 0.5 + 1; // 等级从1开始
        for (size_t k = start; k < j; k++) {
          y_ranks[y_indices[k]] = avg_rank;
        }
      }

      // 计算等级的Pearson相关系数
      double sum_x = 0.0, sum_y = 0.0;
      for (size_t j = 0; j < n; ++j) {
        sum_x += x_ranks[j];
        sum_y += y_ranks[j];
      }
      double mean_x = sum_x / n;
      double mean_y = sum_y / n;

      double sum_xy = 0.0, sum_x2 = 0.0, sum_y2 = 0.0;
      for (size_t j = 0; j < n; ++j) {
        double dx = x_ranks[j] - mean_x;
        double dy = y_ranks[j] - mean_y;
        sum_xy += dx * dy;
        sum_x2 += dx * dx;
        sum_y2 += dy * dy;
      }

      double stddev_x = std::sqrt(sum_x2);
      double stddev_y = std::sqrt(sum_y2);

      if (FloatUtils::isGreater(stddev_x, 1e-9) &&
          FloatUtils::isGreater(stddev_y, 1e-9)) {
        result(i) = sum_xy / (stddev_x * stddev_y);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_rankcorr(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsRankCorr; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsCovOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of left inputs
  xt::xtensor<double, 1> sum_y;  // Sum of right inputs
  xt::xtensor<double, 1> sum_xy; // Sum of products
  xt::xtensor<int, 1> count;     // Count of valid pairs

  TsCovOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
        count(xt::zeros<double>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsCovOp : public TsBinaryOp<TsCovOp, TsCovOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();
    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &sum_x = GetState().sum_x;
    auto &sum_y = GetState().sum_y;
    auto &sum_xy = GetState().sum_xy;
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
        count(i) += 1;
      }
    }

    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }
    // Calculate correlation coefficient

    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) >= 2) {
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);
        double cov_xy = sum_xy(i) / count(i) - mean_x * mean_y;
        result(i) = cov_xy;
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_cov(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsCov; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsOLSBetaOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_y;  // Sum of Y
  xt::xtensor<double, 1> sum_xy; // Sum of X * Y
  xt::xtensor<double, 1> sum_x2; // Sum of X^2
  xt::xtensor<int, 1> count;     // Count of valid pairs

  TsOLSBetaOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, sum_x2, count);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsOLSBetaOp : public TsBinaryOp<TsOLSBetaOp, TsOLSBetaOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;

    // Buffers for maintaining sums
    auto &sum_x = state.sum_x;   // Sum of X
    auto &sum_y = state.sum_y;   // Sum of Y
    auto &sum_xy = state.sum_xy; // Sum of X * Y
    auto &sum_x2 = state.sum_x2; // Sum of X^2
    auto &count = state.count;   // Count of valid pairs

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
        count(i) += 1;
      }
    }

    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) >= 2) {
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);
        double cov_xy = sum_xy(i) / count(i) - mean_x * mean_y;
        double var_x = sum_x2(i) / count(i) - mean_x * mean_x;

        // Prevent division by zero
        if (FloatUtils::isGreater(var_x, 1e-9)) {
          result(i) = cov_xy / var_x;
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_ols_beta(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsOLSBeta; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsOLSAlphaOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_y;  // Sum of Y
  xt::xtensor<double, 1> sum_xy; // Sum of X * Y
  xt::xtensor<double, 1> sum_x2; // Sum of X^2
  xt::xtensor<int, 1> count;     // Count of valid pairs

  TsOLSAlphaOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, sum_x2, count);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsOLSAlphaOp : public TsBinaryOp<TsOLSAlphaOp, TsOLSAlphaOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;

    // Buffers for maintaining sums
    auto &sum_x = state.sum_x;   // Sum of X
    auto &sum_y = state.sum_y;   // Sum of Y
    auto &sum_xy = state.sum_xy; // Sum of X * Y
    auto &sum_x2 = state.sum_x2; // Sum of X^2
    auto &count = state.count;   // Count of valid pairs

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
        count(i) += 1;
      }
    }

    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }
    // Calculate alpha values
    for (size_t i = 0; i < count.size(); ++i) {
      if (count(i) >= 2) {
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);
        double cov_xy = sum_xy(i) / count(i) - mean_x * mean_y;
        double var_x = sum_x2(i) / count(i) - mean_x * mean_x;

        // Prevent division by zero
        if (FloatUtils::isGreater(var_x, 1e-9)) {
          double beta = cov_xy / var_x;
          result(i) = mean_y - beta * mean_x;
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_ols_alpha(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsOLSAlpha; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsOlsResStdOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_y;  // Sum of Y
  xt::xtensor<double, 1> sum_xy; // Sum of X * Y
  xt::xtensor<double, 1> sum_x2; // Sum of X^2
  xt::xtensor<double, 1> sum_y2; // Sum of Y^2
  xt::xtensor<int, 1> count;     // Count of valid elements

  TsOlsResStdOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})),
        sum_y2(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, sum_x2, sum_y2, count);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(sum_y2, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsOlsResStdOp : public TsBinaryOp<TsOlsResStdOp, TsOlsResStdOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &sum_x = state.sum_x;
    auto &sum_y = state.sum_y;
    auto &sum_xy = state.sum_xy;
    auto &sum_x2 = state.sum_x2;
    auto &sum_y2 = state.sum_y2;
    auto &count = state.count;

    // Remove old values if the buffer is full
    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto x_old = left_buffer.data(left_buffer.oldest_index());
      auto y_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < x_old.size(); ++i) {
        if (!std::isnan(x_old(i)) && !std::isnan(y_old(i))) {
          sum_x(i) -= x_old(i);
          sum_y(i) -= y_old(i);
          sum_xy(i) -= x_old(i) * y_old(i);
          sum_x2(i) -= x_old(i) * x_old(i);
          sum_y2(i) -= y_old(i) * y_old(i);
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
    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }
    // Calculate standard deviation of residuals
    for (size_t i = 0; i < sum_x.size(); ++i) {
      if (count(i) >= 2) {
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);
        double cov_xy = (sum_xy(i) / count(i)) - (mean_x * mean_y);
        double var_x = (sum_x2(i) / count(i)) - (mean_x * mean_x);

        if (FloatUtils::isGreater(var_x, 1e-9)) {
          double beta = cov_xy / var_x;
          double alpha = mean_y - beta * mean_x;

          // Calculate residuals and their variance
          double residual_variance =
              (sum_y2(i) / count(i)) - 2 * alpha * mean_y -
              2 * beta * (sum_xy(i) / count(i)) + alpha * alpha +
              2 * alpha * beta * mean_x + beta * beta * (sum_x2(i) / count(i));

          result(i) = FloatUtils::isGreater(residual_variance, 0.0)
                          ? std::sqrt(residual_variance)
                          : std::numeric_limits<double>::quiet_NaN();
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_ols_res_std(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsOlsResStd; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsOlsYhatStdOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;  // Sum of X
  xt::xtensor<double, 1> sum_y;  // Sum of Y
  xt::xtensor<double, 1> sum_xy; // Sum of X * Y
  xt::xtensor<double, 1> sum_x2; // Sum of X^2
  xt::xtensor<int, 1> count;     // Count of valid elements

  TsOlsYhatStdOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_xy(xt::zeros<double>({nstock})),
        sum_x2(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_xy, sum_x2, count);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsOlsYhatStdOp : public TsBinaryOp<TsOlsYhatStdOp, TsOlsYhatStdOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &sum_x = state.sum_x;
    auto &sum_y = state.sum_y;
    auto &sum_xy = state.sum_xy;
    auto &sum_x2 = state.sum_x2;
    auto &count = state.count;

    // Remove old values if the buffer is full
    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto x_old = left_buffer.data(left_buffer.oldest_index());
      auto y_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < x_old.size(); ++i) {
        if (!std::isnan(x_old(i)) && !std::isnan(y_old(i))) {
          sum_x(i) -= x_old(i);
          sum_y(i) -= y_old(i);
          sum_xy(i) -= x_old(i) * y_old(i);
          sum_x2(i) -= x_old(i) * x_old(i);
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
        count(i) += 1;
      }
    }
    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    for (size_t i = 0; i < sum_x.size(); ++i) {
      if (count(i) >= 2) {
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);
        double cov_xy = (sum_xy(i) / count(i)) - (mean_x * mean_y);
        double var_x = (sum_x2(i) / count(i)) - (mean_x * mean_x);

        if (FloatUtils::isGreater(var_x, 1e-9)) {
          double beta = cov_xy / var_x;
          double alpha = mean_y - beta * mean_x;

          // Calculate y_hat variance
          double y_hat_variance = (alpha * alpha) + 2 * alpha * beta * mean_x +
                                  beta * beta * (sum_x2(i) / count(i));

          result(i) = FloatUtils::isGreater(y_hat_variance, 0.0)
                          ? std::sqrt(y_hat_variance)
                          : std::numeric_limits<double>::quiet_NaN();
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_ols_yhat_std(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsOlsYhatStd; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsWmeanOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_y;
  xt::xtensor<double, 1> sum_xy;

  TsWmeanOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_y(xt::zeros<double>({nstock})),
        sum_xy(xt::zeros<double>({nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_y, sum_xy);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
  }
};

class TsWmeanOp : public TsBinaryOp<TsWmeanOp, TsWmeanOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();
    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &sum_y = GetState().sum_y;
    auto &sum_xy = GetState().sum_xy;

    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto replace_x = left_buffer.data(left_buffer.oldest_index());
      auto replace_y = right_buffer.data(right_buffer.oldest_index());
      for (size_t i = 0; i < Nstock(); ++i) {
        if (!std::isnan(replace_x(i)) && !std::isnan(replace_y(i))) {
          sum_y(i) -= replace_y(i);
          sum_xy(i) -= replace_y(i) * replace_x(i);
        }
      }
    }
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < Nstock(); ++i) {
      if (!std::isnan(left_output(i)) && !std::isnan(right_output(i))) {
        sum_y(i) += right_output(i);
        sum_xy(i) += right_output(i) * left_output(i);
      }
    }

    for (size_t i = 0; i < Nstock(); ++i) {
      if (FloatUtils::isGreater(std::abs(sum_y(i)), 1e-9)) {
        result(i) = sum_xy(i) / sum_y(i);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_wmean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsWmean; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsWstdOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_w;   // Sum of weights
  xt::xtensor<double, 1> sum_wx;  // Weighted sum of X
  xt::xtensor<double, 1> sum_wx2; // Weighted sum of X^2

  TsWstdOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_w(xt::zeros<double>({nstock})),
        sum_wx(xt::zeros<double>({nstock})),
        sum_wx2(xt::zeros<double>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_w, sum_wx, sum_wx2);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_w, nstock, 0.0);
    expand_tensor(sum_wx, nstock, 0.0);
    expand_tensor(sum_wx2, nstock, 0.0);
  }
};

class TsWstdOp : public TsBinaryOp<TsWstdOp, TsWstdOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &sum_w = state.sum_w;
    auto &sum_wx = state.sum_wx;
    auto &sum_wx2 = state.sum_wx2;

    // Remove old values if the buffer is full
    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto x_old = left_buffer.data(left_buffer.oldest_index());
      auto w_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < x_old.size(); ++i) {
        if (!std::isnan(x_old(i)) && !std::isnan(w_old(i))) {
          sum_w(i) -= w_old(i);
          sum_wx(i) -= w_old(i) * x_old(i);
          sum_wx2(i) -= w_old(i) * x_old(i) * x_old(i);
        }
      }
    }

    // Add new values
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i)) && !std::isnan(right_output(i))) {
        sum_w(i) += right_output(i);
        sum_wx(i) += right_output(i) * left_output(i);
        sum_wx2(i) += right_output(i) * left_output(i) * left_output(i);
      }
    }

    if (left_buffer.size() < 2) { // min_count = 2
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate weighted standard deviation
    for (size_t i = 0; i < sum_w.size(); ++i) {
      if (FloatUtils::isGreater(std::abs(sum_w(i)), 1e-9)) {
        double mean = sum_wx(i) / sum_w(i);
        double variance = (sum_wx2(i) / sum_w(i)) - (mean * mean);
        result(i) = FloatUtils::isGreater(variance, 0.0)
                        ? std::sqrt(variance)
                        : std::numeric_limits<double>::quiet_NaN();
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_wstd(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsWstd; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsWskewOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_w;   // Sum of weights
  xt::xtensor<double, 1> sum_wx;  // Weighted sum of X
  xt::xtensor<double, 1> sum_wx2; // Weighted sum of X^2
  xt::xtensor<double, 1> sum_wx3; // Weighted sum of X^3

  TsWskewOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_w(xt::zeros<double>({nstock})),
        sum_wx(xt::zeros<double>({nstock})),
        sum_wx2(xt::zeros<double>({nstock})),
        sum_wx3(xt::zeros<double>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_w, sum_wx, sum_wx2, sum_wx3);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_w, nstock, 0.0);
    expand_tensor(sum_wx, nstock, 0.0);
    expand_tensor(sum_wx2, nstock, 0.0);
    expand_tensor(sum_wx3, nstock, 0.0);
  }
};

class TsWskewOp : public TsBinaryOp<TsWskewOp, TsWskewOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &sum_w = state.sum_w;
    auto &sum_wx = state.sum_wx;
    auto &sum_wx2 = state.sum_wx2;
    auto &sum_wx3 = state.sum_wx3;

    // Remove old values if the buffer is full
    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto x_old = left_buffer.data(left_buffer.oldest_index());
      auto w_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < x_old.size(); ++i) {
        if (!std::isnan(x_old(i)) && !std::isnan(w_old(i))) {
          sum_w(i) -= w_old(i);
          sum_wx(i) -= w_old(i) * x_old(i);
          sum_wx2(i) -= w_old(i) * x_old(i) * x_old(i);
          sum_wx3(i) -= w_old(i) * x_old(i) * x_old(i) * x_old(i);
        }
      }
    }

    // Add new values
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i)) && !std::isnan(right_output(i))) {
        sum_w(i) += right_output(i);
        sum_wx(i) += right_output(i) * left_output(i);
        sum_wx2(i) += right_output(i) * left_output(i) * left_output(i);
        sum_wx3(i) +=
            right_output(i) * left_output(i) * left_output(i) * left_output(i);
      }
    }

    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate weighted skewness
    for (size_t i = 0; i < sum_w.size(); ++i) {
      if (FloatUtils::isGreater(std::abs(sum_w(i)), 1e-9)) {
        double mean = sum_wx(i) / sum_w(i);
        double variance = (sum_wx2(i) / sum_w(i)) - (mean * mean);
        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (sum_wx3(i) / sum_w(i)) -
                      3 * mean * (sum_wx2(i) / sum_w(i)) +
                      2 * mean * mean * mean;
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
  std::string ToString() const override final {
    return "ts_wskew(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsWskew; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsCoskewnessOpState : public TsBinaryState {
  xt::xtensor<double, 1> sum_x;   // Sum of X
  xt::xtensor<double, 1> sum_y;   // Sum of Y
  xt::xtensor<double, 1> sum_x2;  // Sum of X^2
  xt::xtensor<double, 1> sum_y2;  // Sum of Y^2
  xt::xtensor<double, 1> sum_xy;  // Sum of X * Y
  xt::xtensor<double, 1> sum_xy2; // Sum of X * Y^2
  xt::xtensor<int, 1> count;      // Count of valid elements

  TsCoskewnessOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), sum_x(xt::zeros<double>({nstock})),
        sum_y(xt::zeros<double>({nstock})), sum_x2(xt::zeros<double>({nstock})),
        sum_y2(xt::zeros<double>({nstock})),
        sum_xy(xt::zeros<double>({nstock})),
        sum_xy2(xt::zeros<double>({nstock})), count(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(sum_x, sum_y, sum_x2, sum_y2, sum_xy, sum_xy2, count);
  }
  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(sum_x, nstock, 0.0);
    expand_tensor(sum_y, nstock, 0.0);
    expand_tensor(sum_x2, nstock, 0.0);
    expand_tensor(sum_y2, nstock, 0.0);
    expand_tensor(sum_xy, nstock, 0.0);
    expand_tensor(sum_xy2, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class TsCoskewnessOp : public TsBinaryOp<TsCoskewnessOp, TsCoskewnessOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &x = *inputs.GetLeftColumnData();
    const auto &y = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &sum_x = state.sum_x;
    auto &sum_y = state.sum_y;
    auto &sum_x2 = state.sum_x2;
    auto &sum_y2 = state.sum_y2;
    auto &sum_xy = state.sum_xy;
    auto &sum_xy2 = state.sum_xy2;
    auto &count = state.count;

    // Remove old values if the buffer is full
    if (left_buffer.is_full() && right_buffer.is_full()) {
      auto x_old = left_buffer.data(left_buffer.oldest_index());
      auto y_old = right_buffer.data(right_buffer.oldest_index());

      for (size_t i = 0; i < x_old.size(); ++i) {
        if (!std::isnan(x_old(i)) && !std::isnan(y_old(i))) {
          sum_x(i) -= x_old(i);
          sum_y(i) -= y_old(i);
          sum_x2(i) -= x_old(i) * x_old(i);
          sum_y2(i) -= y_old(i) * y_old(i);
          sum_xy(i) -= x_old(i) * y_old(i);
          sum_xy2(i) -= x_old(i) * y_old(i) * y_old(i);
          count(i) -= 1;
        }
      }
    }

    // Add new values
    left_buffer.push(x);
    right_buffer.push(y);

    for (size_t i = 0; i < x.size(); ++i) {
      if (!std::isnan(x(i)) && !std::isnan(y(i))) {
        sum_x(i) += x(i);
        sum_y(i) += y(i);
        sum_x2(i) += x(i) * x(i);
        sum_y2(i) += y(i) * y(i);
        sum_xy(i) += x(i) * y(i);
        sum_xy2(i) += x(i) * y(i) * y(i);
        count(i) += 1;
      }
    }

    // Check if we have enough data points
    if (!left_buffer.is_full()) { // min_count = window
      result.fill(std::numeric_limits<double>::quiet_NaN());
      return;
    }

    // Calculate coskewness
    for (size_t i = 0; i < sum_x.size(); ++i) {
      if (count(i) >= 3) { // Need at least 3 points for meaningful skewness
        // Calculate means
        double mean_x = sum_x(i) / count(i);
        double mean_y = sum_y(i) / count(i);

        // Calculate variances
        double var_x = (sum_x2(i) / count(i)) - (mean_x * mean_x);
        double var_y = (sum_y2(i) / count(i)) - (mean_y * mean_y);

        // Calculate expected values
        double E_xy2 = sum_xy2(i) / count(i); // E[XY²]
        double E_xy = sum_xy(i) / count(i);   // E[XY]

        // Compute the third moment - final simplified formula
        double third_moment = E_xy2 - 2 * mean_y * E_xy +
                              mean_x * mean_y * mean_y - mean_x * var_y;

        double sigma_x = std::sqrt(var_x);
        double sigma_y = std::sqrt(var_y);
        if (FloatUtils::isGreater(sigma_x, 1e-9) &&
            FloatUtils::isGreater(sigma_y, 1e-9)) {
          // Normalized co-skewness: E[(X-μx)(Y-μy)²]/(σx·σy²)
          result(i) = third_moment / (sigma_x * var_y);
        } else {
          result(i) = std::numeric_limits<double>::quiet_NaN();
        }
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_coskewness(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsCoskewness; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsConvOpState : public TsBinaryState {
  xt::xtensor<double, 1> weighted_sum;
  xt::xtensor<int, 1> num;
  TsConvOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock),
        weighted_sum(xt::zeros<double>({nstock})),
        num(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(weighted_sum, num);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(weighted_sum, nstock, 0.0);
    expand_tensor(num, nstock, 0);
  }
};

class TsConvOp : public TsBinaryOp<TsConvOp, TsConvOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &weighted_sum = GetState().weighted_sum;
    auto &num = GetState().num;
    if (left_buffer.is_full()) {
      auto left_replace = left_buffer.data(left_buffer.oldest_index());
      auto right_replace = right_buffer.data(right_buffer.oldest_index());
      for (size_t i = 0; i < left_replace.size(); ++i) {
        if (!std::isnan(left_replace(i)) && !std::isnan(right_replace(i))) {
          weighted_sum(i) -= left_replace(i) * right_replace(i);
          num(i) -= 1;
        }
      }
    }

    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i)) && !std::isnan(right_output(i))) {
        weighted_sum(i) += left_output(i) * right_output(i);
        num(i) += 1;
      }
    }

    for (size_t i = 0; i < num.size(); ++i) {
      if (num(i) > 0) {
        result(i) = weighted_sum(i) / num(i);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_conv(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsConv; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsYwapOpState : public TsBinaryState {
  xt::xtensor<double, 1> left_sum;
  xt::xtensor<double, 1> right_sum;
  xt::xtensor<double, 1> weighted_sum;
  xt::xtensor<int, 1> left_num;
  xt::xtensor<int, 1> right_num;

  TsYwapOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), left_sum(xt::zeros<double>({nstock})),
        right_sum(xt::zeros<double>({nstock})),
        weighted_sum(xt::zeros<double>({nstock})),
        left_num(xt::zeros<int>({nstock})),
        right_num(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(left_sum, right_sum, weighted_sum, left_num,
       right_num); // 序列化基类的成员变量
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(left_sum, nstock, 0.0);
    expand_tensor(right_sum, nstock, 0.0);
    expand_tensor(weighted_sum, nstock, 0.0);
    expand_tensor(left_num, nstock, 0);
    expand_tensor(right_num, nstock, 0);
  }
};
class TsYwapOp : public TsBinaryOp<TsYwapOp, TsYwapOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &left_sum = state.left_sum;
    auto &right_sum = state.right_sum;
    auto &weighted_sum = state.weighted_sum;
    auto &left_num = state.left_num;
    auto &right_num = state.right_num;

    if (left_buffer.is_full()) {
      auto left_replace = left_buffer.data(left_buffer.oldest_index());
      auto right_replace = right_buffer.data(right_buffer.oldest_index());
      for (size_t i = 0; i < left_replace.size(); ++i) {
        if (!std::isnan(left_replace(i))) {
          left_sum(i) -= left_replace(i);
          left_num(i) -= 1;
        }
        if (!std::isnan(right_replace(i))) {
          right_sum(i) -= right_replace(i);
          if (!std::isnan(left_replace(i))) {
            weighted_sum(i) -= left_replace(i) * right_replace(i);
          }
          right_num(i) -= 1;
        }
      }
    }

    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i))) {
        left_sum(i) += left_output(i);
        left_num(i) += 1;
      }
      if (!std::isnan(right_output(i))) {
        right_sum(i) += right_output(i);
        if (!std::isnan(left_output(i))) {
          weighted_sum(i) += left_output(i) * right_output(i);
        }
        right_num(i) += 1;
      }
    }

    for (size_t i = 0; i < right_num.size(); ++i) {
      if (FloatUtils::isGreater(std::abs(right_sum(i)), 1e-9)) {
        result(i) = weighted_sum(i) / right_sum(i);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override final {
    return "ts_ywap(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsYwap; }

  using TsBinaryOp::TsBinaryOp;
};

struct TsTwapywapOpState : public TsBinaryState {
  xt::xtensor<double, 1> left_sum;
  xt::xtensor<double, 1> right_sum;
  xt::xtensor<double, 1> weighted_sum;
  xt::xtensor<int, 1> left_num;
  xt::xtensor<int, 1> right_num;

  TsTwapywapOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock), left_sum(xt::zeros<double>({nstock})),
        right_sum(xt::zeros<double>({nstock})),
        weighted_sum(xt::zeros<double>({nstock})),
        left_num(xt::zeros<int>({nstock})),
        right_num(xt::zeros<int>({nstock})) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(left_sum, right_sum, weighted_sum, left_num, right_num);
  }

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    expand_tensor(left_sum, nstock, 0.0);
    expand_tensor(right_sum, nstock, 0.0);
    expand_tensor(weighted_sum, nstock, 0.0);
    expand_tensor(left_num, nstock, 0);
    expand_tensor(right_num, nstock, 0);
  }
};

class TsTwapywapOp : public TsBinaryOp<TsTwapywapOp, TsTwapywapOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;
    auto &left_sum = state.left_sum;
    auto &right_sum = state.right_sum;
    auto &weighted_sum = state.weighted_sum;
    auto &left_num = state.left_num;
    auto &right_num = state.right_num;

    if (left_buffer.is_full()) {
      auto left_replace = left_buffer.data(left_buffer.oldest_index());
      auto right_replace = right_buffer.data(right_buffer.oldest_index());
      for (size_t i = 0; i < left_replace.size(); ++i) {
        if (!std::isnan(left_replace(i))) {
          left_sum(i) -= left_replace(i);
          left_num(i) -= 1;
        }
        if (!std::isnan(right_replace(i))) {
          right_sum(i) -= right_replace(i);
          if (!std::isnan(left_replace(i))) {
            weighted_sum(i) -= left_replace(i) * right_replace(i);
          }
          right_num(i) -= 1;
        }
      }
    }

    left_buffer.push(left_output);
    right_buffer.push(right_output);

    for (size_t i = 0; i < left_output.size(); ++i) {
      if (!std::isnan(left_output(i))) {
        left_sum(i) += left_output(i);
        left_num(i) += 1;
      }
      if (!std::isnan(right_output(i))) {
        right_sum(i) += right_output(i);
        if (!std::isnan(left_output(i))) {
          weighted_sum(i) += left_output(i) * right_output(i);
        }
        right_num(i) += 1;
      }
    }

    xt::xtensor<double, 1> twap = xt::empty<double>({left_num.size()});
    xt::xtensor<double, 1> ywap = xt::empty<double>({right_num.size()});
    for (size_t i = 0; i < left_num.size(); ++i) {
      if (left_num(i) > 0) {
        twap(i) = left_sum(i) / left_num(i);
      } else {
        twap(i) = std::numeric_limits<double>::quiet_NaN();
      }
      if (FloatUtils::isGreater(std::abs(right_sum(i)), 1e-9)) {
        ywap(i) = weighted_sum(i) / right_sum(i);
      } else {
        ywap(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }

    result = MathUtils::safe_divide(twap, ywap);
  }

public:
  std::string ToString() const override final {
    return "ts_twapywap(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTwapywap; }

  using TsBinaryOp::TsBinaryOp;
};

struct InTsEmaOpState : public BaseState {
  xt::xtensor<double, 1> current_ema;
  std::vector<bool> has_value;
  std::vector<size_t> nan_counts;

  InTsEmaOpState(size_t window, size_t nstock)
      : current_ema(xt::zeros<double>({nstock})),
        has_value(std::vector<bool>(nstock, false)),
        nan_counts(std::vector<size_t>(nstock, 0)) {}

  void OnDayBegin() override final {
    current_ema = xt::zeros<double>({current_ema.size()});
    std::fill(has_value.begin(), has_value.end(), false);
    std::fill(nan_counts.begin(), nan_counts.end(), 0);
  }

  template <class Archive> void serialize(Archive &ar) {
    ar(current_ema, has_value, nan_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    expand_tensor(current_ema, nstock, 0.0);
    if (has_value.size() < nstock) {
      // resize会填充新增的部分为设置的默认值
      has_value.resize(nstock, false);
      nan_counts.resize(nstock, 0);
    }
  }
};

class InTsEmaOp : public TsUnaryOp<InTsEmaOp, InTsEmaOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();

    auto &nan_counts = GetState().nan_counts;
    auto &has_value = GetState().has_value;
    auto &current_ema = GetState().current_ema;

    // Alpha (smoothing factor) = 2/(1+window)
    double alpha = 2.0 / (GetWindow() + 1.0);

    // Update EMA for each stock
    for (size_t i = 0; i < child_output.size(); ++i) {
      if (std::isnan(child_output(i))) {
        // If current input is NaN
        nan_counts[i]++; // Increment NaN counter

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
  std::string ToString() const override final {
    return "in_ts_ema(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::InTsEma; }

  using TsUnaryOp::TsUnaryOp;
  // Forgetting window length - if we see this many consecutive NaNs, forget
  // previous values
  static constexpr size_t FORGETTING_WINDOW = 100;
};

struct InTsMeanState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<int, 1> count;

  void OnDayBegin() override final {
    int nstock = sum.size();
    buffer.reset();
    sum = xt::zeros<double>({nstock});
    count = xt::zeros<double>({nstock});
  }

  InTsMeanState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, count);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class InTsMeanOp : public TsUnaryOp<InTsMeanOp, InTsMeanState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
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
  std::string ToString() const override final {
    return "in_ts_mean(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::InTsMean; }

  using TsUnaryOp::TsUnaryOp;
};

struct InTsStdState : public TsUnaryState {
  xt::xtensor<double, 1> sum;
  xt::xtensor<double, 1> sum_of_squares;
  xt::xtensor<int, 1> count;

  void OnDayBegin() override {
    buffer.reset();
    sum = xt::zeros<double>({sum.size()});
    sum_of_squares = xt::zeros<double>({sum_of_squares.size()});
    count = xt::zeros<int>({count.size()});
  }

  InTsStdState(size_t window, size_t nstock)
      : TsUnaryState(window, nstock), sum(xt::zeros<double>({nstock})),
        sum_of_squares(xt::zeros<double>({nstock})),
        count(xt::zeros<int>({nstock})) {}
  template <class Archive> void serialize(Archive &ar) {
    TsUnaryState::serialize(ar);
    ar(sum, sum_of_squares, count); // 序列化基类的成员变量
  }

  void ExpandStockNumber(size_t nstock) override {
    TsUnaryState::ExpandStockNumber(nstock);
    expand_tensor(sum, nstock, 0.0);
    expand_tensor(sum_of_squares, nstock, 0.0);
    expand_tensor(count, nstock, 0);
  }
};

class InTsStdOp : public TsUnaryOp<InTsStdOp, InTsStdState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &child_output = *inputs.GetColumnData();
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
      }
    }
  }

public:
  std::string ToString() const override final {
    return "in_ts_std(" + GetChild()->ToString() + "," +
           std::to_string(GetWindow()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::InTsStd; }

  using TsUnaryOp::TsUnaryOp;
};

template <typename RealOp, typename State>
class TsBinaryTwoParamOp : public StatefulBinaryOp<RealOp, State> {
public:
  TsBinaryTwoParamOp(OperatorPtr &left_child, OperatorPtr &right_child,
                     State &&state, size_t window, double ratio,
                     const OpInitArgs &init_args)
      : StatefulBinaryOp<RealOp, State>(left_child, right_child,
                                        std::move(state), init_args),
        window_(window), ratio_(ratio) {}

  // Static factory method that derived classes will inherit
  static OperatorPtr Create(const std::vector<Arg> &args,
                            const OpInitArgs &init_args) {
    if (args.size() != 4 || args[0].GetType() != ArgType::Operator ||
        args[1].GetType() != ArgType::Operator ||
        args[2].GetType() != ArgType::Integer ||
        args[3].GetType() != ArgType::Double) {
      throw std::invalid_argument(std::string(typeid(RealOp).name()) +
                                  " operator should have 4 arguments");
    }
    auto left_child = args[0].GetOperator();
    auto right_child = args[1].GetOperator();
    int window = args[2].GetInteger();
    double ratio = args[3].GetDouble();
    return OperatorPtr(new RealOp(
        left_child, right_child, State(window, ratio, init_args.config->nstock),
        window, ratio, init_args));
  }

  static std::vector<ArgType> ArgTypes() {
    return {ArgType::Operator, ArgType::Operator, ArgType::Integer,
            ArgType::Double};
  }

  // Getters
  size_t GetWindow() const { return window_; }
  double GetRatio() const { return ratio_; }

private:
  size_t window_;
  double ratio_;
};

struct TsTopkState : public TsBinaryState {
public:
  double ratio;
  //   窗口内所有有效的y以及其对应的下标
  std::vector<std::map<double, std::unordered_set<int>, std::less<double>>>
      value_map;
  std::vector<int> valid_y_count;
  //   first:指向排名第k的元素,如果树元素个数<=k,则设置为begin()
  //   second:当前迭代器(包含)右侧的元素个数,用于判断是否需要移动
  std::vector<std::pair<
      std::map<double, std::unordered_set<int>, std::less<double>>::iterator,
      int>>
      topk_positions;

  TsTopkState(size_t window, double ratio, size_t nstock)
      : TsBinaryState(window, nstock), ratio(ratio), value_map(nstock),
        valid_y_count(nstock, 0), topk_positions(nstock) {
    for (size_t i = 0; i < nstock; ++i) {
      topk_positions[i] = {value_map[i].end(), 0};
    }
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBinaryState::ExpandStockNumber(nstock);
    if (value_map.size() < nstock) {
      value_map.resize(nstock);
      valid_y_count.resize(nstock, 0);
      size_t prev_size = topk_positions.size();
      topk_positions.resize(nstock);
      for (size_t i = prev_size; i < nstock; ++i) {
        topk_positions[i] = {value_map[i].end(), 0};
      }
    }
  }

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(ratio);
    ar(value_map, valid_y_count);
    if (typename Archive::is_loading()) {
      int window = left_buffer.capacity();
      int k = std::max(1, static_cast<int>(window * ratio));
      // 设置positions
      int nstock = value_map.size();
      for (int i = 0; i < nstock; ++i) {
        if (valid_y_count[i] == 0) {
          topk_positions[i].first = value_map[i].end();
          topk_positions[i].second = 0;
        } else if (valid_y_count[i] <= k) {
          topk_positions[i].first = value_map[i].begin();
          topk_positions[i].second = valid_y_count[i];
        } else {
          int left_num = 0;
          auto previous_it = value_map[i].end();
          for (auto it = value_map[i].begin(); it != value_map[i].end(); ++it) {
            if (valid_y_count[i] - left_num < k) {
              topk_positions[i].first = previous_it;
              topk_positions[i].second =
                  valid_y_count[i] - left_num + previous_it->second.size();
              break;
            }
            left_num += it->second.size();
            previous_it = it;
          }
        }
      }
    }
  };
};

// template <typename RealOp, typename State>
// class TsBinaryTwoParamOp : public StatefulBinaryOp<RealOp, State> {};
template <typename RealOp, typename State>
class TsTopkOp : public TsBinaryTwoParamOp<RealOp, State> {
public:
  TsTopkOp(OperatorPtr &left_child, OperatorPtr &right_child, State &&state,
           size_t window, double ratio, const OpInitArgs &init_args)
      : TsBinaryTwoParamOp<RealOp, State>(left_child, right_child,
                                          std::move(state), window, ratio,
                                          init_args) {}

  inline void Update(OpInput &inputs, OpOutput &output) {
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();
    auto &left_buffer = this->GetState().left_buffer;
    auto &right_buffer = this->GetState().right_buffer;
    auto &value_map = this->GetState().value_map;
    auto &valid_y_count = this->GetState().valid_y_count;
    auto &topk_positions = this->GetState().topk_positions;
    // 计算k值
    int k = std::max(1, static_cast<int>(this->GetWindow() * this->GetRatio()));
    // 如果buffer已满，移除最旧的元素
    if (left_buffer.is_full()) {

      size_t x_idx = left_buffer.oldest_index();
      size_t y_idx = right_buffer.oldest_index();
      auto old_left = left_buffer.data(x_idx);
      auto old_right = right_buffer.data(y_idx);

      // 对每只股票处理其最旧的数据
      for (size_t i = 0; i < this->Nstock(); ++i) {
        if (!std::isnan(old_right(i))) {
          // 检查是否需要更新topk
          auto it = value_map[i].find(old_right(i));
          if (it != value_map[i].end()) {

            it->second.erase(y_idx);

            valid_y_count[i]--;
            auto &topk_it = topk_positions[i].first;
            auto &right_num = topk_positions[i].second;

            // 删除元素是否在topk内
            bool is_in_topk = (it->first >= topk_it->first);

            if (is_in_topk) {
              right_num--;
              if (!std::isnan(old_left(i))) {
                static_cast<RealOp *>(this)->PopState(old_left(i), i);
              }
            }

            if (it->second.empty()) {
              // 如果当前topk迭代器指向要删除的元素
              if (it == topk_it) {
                // 先移动到下一个元素
                topk_it = std::next(it);
              }
              // 移除元素
              value_map[i].erase(it);
            }
            // 如果当前迭代器不是begin(),且右侧的元素不够了
            // 需要把topk迭代器向左移动
            if (valid_y_count[i] > 0 && topk_it != value_map[i].begin() &&
                right_num < k) {
              topk_it = std::prev(topk_it);
              right_num += topk_it->second.size();
              auto &idx_set = topk_it->second;
              for (int idx : idx_set) {
                double x_val = left_buffer.at(idx, i);
                if (!std::isnan(x_val)) {
                  static_cast<RealOp *>(this)->PushState(x_val, i);
                }
              }
            }
          }
        }
      }
    }

    // 添加新元素到缓冲区
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    // 处理新添加的数据
    for (size_t i = 0; i < this->Nstock(); ++i) {
      if (!std::isnan(right_output(i))) {
        int cur_idx = left_buffer.last_index();
        // 更新value_map,如果键存在,返回原本的it,inserted=false.
        auto [it, inserted] = value_map[i].insert({right_output(i), {}});
        it->second.insert(cur_idx);
        valid_y_count[i]++;

        auto &topk_it = topk_positions[i].first;
        auto &right_num = topk_positions[i].second;

        // 1.先调整iterator
        if (valid_y_count[i] <= k) {
          // 如果有效元素个数不足k,设置topk迭代器为begin()
          topk_it = value_map[i].begin();
          right_num = valid_y_count[i];
        } else {
          // 插入元素比当前topk要大,向右移动迭代器
          bool is_in_topk = it->first >= topk_it->first;
          if (is_in_topk) {
            right_num++;
          }
          if (right_num - static_cast<int>(topk_it->second.size()) >= k) {
            // 如果右侧元素超过k,向右移动迭代器
            // 1.减去当前迭代器指向元素的sum和count
            auto &idx_set = topk_it->second;
            for (int idx : idx_set) {
              double x_val = left_buffer.at(idx, i);
              if (!std::isnan(x_val)) {
                static_cast<RealOp *>(this)->PopState(x_val, i);
              }
            }
            // 2.右移
            right_num -= topk_it->second.size();
            topk_it = std::next(topk_it);
          }
        }
        // 2.维护topk(y)的x的sum和count
        bool is_in_topk = it->first >= topk_it->first;
        // 添加新X值到topk_sums
        if (is_in_topk && !std::isnan(left_output(i))) {
          static_cast<RealOp *>(this)->PushState(left_output(i), i);
        }
      }
    }
    static_cast<RealOp *>(this)->CalculateResult(output);
  }
};

struct TsBotkState : public TsBinaryState {
public:
  double ratio;
  //   窗口内所有有效的y以及其对应的下标,降序排列
  std::vector<std::map<double, std::unordered_set<int>, std::greater<double>>>
      value_map;
  std::vector<int> valid_y_count;
  std::vector<std::pair<
      std::map<double, std::unordered_set<int>, std::greater<double>>::iterator,
      int>>
      botk_positions;

  TsBotkState(size_t window, double ratio, size_t nstock)
      : TsBinaryState(window, nstock), ratio(ratio), value_map(nstock),
        valid_y_count(nstock, 0), botk_positions(nstock) {
    for (size_t i = 0; i < nstock; ++i) {
      botk_positions[i] = {value_map[i].end(), 0};
    }
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBinaryState::ExpandStockNumber(nstock);
    if (value_map.size() < nstock) {
      value_map.resize(nstock);
      valid_y_count.resize(nstock, 0);
      size_t prev_size = botk_positions.size();
      botk_positions.resize(nstock);
      for (size_t i = prev_size; i < nstock; ++i) {
        botk_positions[i] = {value_map[i].end(), 0};
      }
    }
  }

  template <class Archive> void serialize(Archive &ar) {
    TsBinaryState::serialize(ar);
    ar(ratio);
    ar(value_map, valid_y_count);
    if (typename Archive::is_loading()) {
      int window = left_buffer.capacity();
      int k = std::max(1, static_cast<int>(window * ratio));
      // 设置positions
      int nstock = value_map.size();
      for (int i = 0; i < nstock; ++i) {
        if (valid_y_count[i] == 0) {
          botk_positions[i].first = value_map[i].end();
          botk_positions[i].second = 0;
        } else if (valid_y_count[i] <= k) {
          botk_positions[i].first = value_map[i].begin();
          botk_positions[i].second = valid_y_count[i];
        } else {
          int left_num = 0;
          auto previous_it = value_map[i].end();
          for (auto it = value_map[i].begin(); it != value_map[i].end(); ++it) {
            if (valid_y_count[i] - left_num < k) {
              botk_positions[i].first = previous_it;
              botk_positions[i].second =
                  valid_y_count[i] - left_num + previous_it->second.size();
              break;
            }
            left_num += it->second.size();
            previous_it = it;
          }
        }
      }
    }
  };
};

template <typename RealOp, typename State>
class TsBotkOp : public TsBinaryTwoParamOp<RealOp, State> {
public:
  TsBotkOp(OperatorPtr &left_child, OperatorPtr &right_child, State &&state,
           size_t window, double ratio, const OpInitArgs &init_args)
      : TsBinaryTwoParamOp<RealOp, State>(left_child, right_child,
                                          std::move(state), window, ratio,
                                          init_args) {}

  inline void Update(OpInput &inputs, OpOutput &output) {
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();
    auto &left_buffer = this->GetState().left_buffer;
    auto &right_buffer = this->GetState().right_buffer;
    auto &value_map = this->GetState().value_map;
    auto &valid_y_count = this->GetState().valid_y_count;
    auto &botk_positions = this->GetState().botk_positions;
    // 计算k值
    int k = std::max(1, static_cast<int>(this->GetWindow() * this->GetRatio()));
    // 如果buffer已满，移除最旧的元素
    if (left_buffer.is_full()) {

      size_t x_idx = left_buffer.oldest_index();
      size_t y_idx = right_buffer.oldest_index();
      auto old_left = left_buffer.data(x_idx);
      auto old_right = right_buffer.data(y_idx);

      // 对每只股票处理其最旧的数据
      for (size_t i = 0; i < this->Nstock(); ++i) {
        if (!std::isnan(old_right(i))) {
          // 检查是否需要更新topk
          auto it = value_map[i].find(old_right(i));
          if (it != value_map[i].end()) {

            it->second.erase(y_idx);

            valid_y_count[i]--;
            auto &botk_it = botk_positions[i].first;
            auto &right_num = botk_positions[i].second;

            bool is_in_botk = (it->first <= botk_it->first);

            if (is_in_botk) {
              right_num--;
              if (!std::isnan(old_left(i))) {
                static_cast<RealOp *>(this)->PopState(old_left(i), i);
              }
            }

            if (it->second.empty()) {
              // 如果当前topk迭代器指向要删除的元素
              if (it == botk_it) {
                // 先移动到下一个元素
                botk_it = std::next(it);
              }
              // 移除元素
              value_map[i].erase(it);
            }
            // 如果当前迭代器不是begin(),且右侧的元素不够了
            // 需要把迭代器向左移动
            if (valid_y_count[i] > 0 && botk_it != value_map[i].begin() &&
                right_num < k) {
              botk_it = std::prev(botk_it);
              right_num += botk_it->second.size();
              auto &idx_set = botk_it->second;
              for (int idx : idx_set) {
                double x_val = left_buffer.at(idx, i);
                if (!std::isnan(x_val)) {
                  static_cast<RealOp *>(this)->PushState(x_val, i);
                }
              }
            }
          }
        }
      }
    }

    // 添加新元素到缓冲区
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    // 处理新添加的数据
    for (size_t i = 0; i < this->Nstock(); ++i) {
      if (!std::isnan(right_output(i))) {
        int cur_idx = left_buffer.last_index();
        // 更新value_map,如果键存在,返回原本的it,inserted=false.
        auto [it, inserted] = value_map[i].insert({right_output(i), {}});
        it->second.insert(cur_idx);
        valid_y_count[i]++;

        auto &botk_it = botk_positions[i].first;
        auto &right_num = botk_positions[i].second;

        // 1.先调整iterator
        if (valid_y_count[i] <= k) {
          // 如果有效元素个数不足k,设置迭代器为begin()
          botk_it = value_map[i].begin();
          right_num = valid_y_count[i];
        } else {
          // 插入元素比当前botk要小
          bool is_in_botk = it->first <= botk_it->first;
          if (is_in_botk) {
            right_num++;
          }
          if (right_num - static_cast<int>(botk_it->second.size()) >= k) {
            // 如果右侧元素超过k,向右移动迭代器
            // 1.减去当前迭代器指向元素的sum和count
            auto &idx_set = botk_it->second;
            for (int idx : idx_set) {
              double x_val = left_buffer.at(idx, i);
              if (!std::isnan(x_val)) {
                static_cast<RealOp *>(this)->PopState(x_val, i);
              }
            }
            // 2.右移
            right_num -= botk_it->second.size();
            botk_it = std::next(botk_it);
          }
        }
        bool is_in_botk = it->first <= botk_it->first;
        if (is_in_botk && !std::isnan(left_output(i))) {
          static_cast<RealOp *>(this)->PushState(left_output(i), i);
        }
      }
    }

    static_cast<RealOp *>(this)->CalculateResult(output);
  }
};

struct TsTopkMeanOpState : public TsTopkState {
public:
  //   求mean维护的内容
  std::vector<double> topk_sums;
  std::vector<int> topk_counts;

  TsTopkMeanOpState(size_t window, double ratio, size_t nstock)
      : TsTopkState(window, ratio, nstock), topk_sums(nstock, 0),
        topk_counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsTopkState::serialize(ar);
    ar(topk_sums, topk_counts);
  };

  void ExpandStockNumber(size_t nstock) override {
    TsTopkState::ExpandStockNumber(nstock);
    if (topk_sums.size() < nstock) {
      topk_sums.resize(nstock, 0);
      topk_counts.resize(nstock, 0);
    }
  }
};

// TsTopkMeanOp: Calculate mean of X values corresponding to top k values in Y
class TsTopkMeanOp : public TsTopkOp<TsTopkMeanOp, TsTopkMeanOpState> {
public:
  using TsTopkOp::TsTopkOp;
  void PushState(double value, int index) {
    GetState().topk_sums[index] += value;
    GetState().topk_counts[index]++;
  }
  void PopState(double value, int index) {
    GetState().topk_sums[index] -= value;
    GetState().topk_counts[index]--;
  }
  void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &topk_sums = GetState().topk_sums;
    auto &topk_counts = GetState().topk_counts;

    int nstock = Nstock();
    for (int i = 0; i < nstock; ++i) {
      if (topk_counts[i] > 0) {
        result(i) = topk_sums[i] / static_cast<double>(topk_counts[i]);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

  std::string ToString() const override {
    return "ts_topk_mean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTopkMean; }
};

struct TsBotkMeanOpState : public TsBotkState {
public:
  std::vector<double> botk_sums;
  std::vector<int> botk_counts;
  TsBotkMeanOpState(size_t window, double ratio, size_t nstock)
      : TsBotkState(window, ratio, nstock), botk_sums(nstock, 0),
        botk_counts(nstock, 0) {}
  template <class Archive> void serialize(Archive &ar) {
    TsBotkState::serialize(ar);
    ar(botk_sums, botk_counts);
  };

  void ExpandStockNumber(size_t nstock) override {
    TsBotkState::ExpandStockNumber(nstock);
    if (botk_sums.size() < nstock) {
      botk_sums.resize(nstock, 0);
      botk_counts.resize(nstock, 0);
    }
  }
};
// TsBotkMeanOp: Calculate mean of X values corresponding to bot k values in Y
class TsBotkMeanOp : public TsBotkOp<TsBotkMeanOp, TsBotkMeanOpState> {
public:
  using TsBotkOp::TsBotkOp;
  inline void PushState(double value, int index) {
    GetState().botk_sums[index] += value;
    GetState().botk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    GetState().botk_sums[index] -= value;
    GetState().botk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &botk_sums = GetState().botk_sums;
    auto &botk_counts = GetState().botk_counts;

    int nstock = Nstock();
    for (int i = 0; i < nstock; ++i) {
      if (botk_counts[i] > 0) {
        result(i) = botk_sums[i] / static_cast<double>(botk_counts[i]);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_botk_mean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsBotkMean; }
};

struct TsTopkStdOpState : public TsTopkState {
public:
  //   求std维护的内容
  std::vector<double> topk_sums;
  std::vector<double> topk_sum_of_squares;
  std::vector<int> topk_counts;

  TsTopkStdOpState(size_t window, double ratio, size_t nstock)
      : TsTopkState(window, ratio, nstock), topk_sums(nstock, 0),
        topk_sum_of_squares(nstock, 0), topk_counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsTopkState::serialize(ar);
    ar(topk_sums, topk_sum_of_squares, topk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsTopkState::ExpandStockNumber(nstock);
    if (topk_sums.size() < nstock) {
      topk_sums.resize(nstock, 0);
      topk_sum_of_squares.resize(nstock, 0);
      topk_counts.resize(nstock, 0);
    }
  }
};

class TsTopkStdOp : public TsTopkOp<TsTopkStdOp, TsTopkStdOpState> {
public:
  using TsTopkOp::TsTopkOp;
  inline void PushState(double value, int index) {
    auto &topk_sums = GetState().topk_sums;
    auto &topk_sum_of_squares = GetState().topk_sum_of_squares;
    auto &topk_counts = GetState().topk_counts;
    topk_sums[index] += value;
    topk_sum_of_squares[index] += value * value;
    topk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &topk_sums = GetState().topk_sums;
    auto &topk_sum_of_squares = GetState().topk_sum_of_squares;
    auto &topk_counts = GetState().topk_counts;
    topk_sums[index] -= value;
    topk_sum_of_squares[index] -= value * value;
    topk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &topk_sums = GetState().topk_sums;
    auto &topk_sum_of_squares = GetState().topk_sum_of_squares;
    auto &topk_counts = GetState().topk_counts;
    // 计算结果
    for (size_t i = 0; i < Nstock(); ++i) {
      if (topk_counts[i] > 0) {
        double mean = topk_sums[i] / topk_counts[i];
        double variance =
            (topk_sum_of_squares[i] / topk_counts[i]) - (mean * mean);
        // 避免数值不稳定性
        result(i) = std::sqrt(variance);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_topk_std(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTopkStd; }
};

struct TsBotkStdOpState : public TsBotkState {
public:
  //   求std维护的内容
  std::vector<double> botk_sums;
  std::vector<double> botk_sum_of_squares;
  std::vector<int> botk_counts;

  TsBotkStdOpState(size_t window, double ratio, size_t nstock)
      : TsBotkState(window, ratio, nstock), botk_sums(nstock, 0),
        botk_sum_of_squares(nstock, 0), botk_counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBotkState::serialize(ar);
    ar(botk_sums, botk_sum_of_squares, botk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBotkState::ExpandStockNumber(nstock);
    if (botk_sums.size() < nstock) {
      botk_sums.resize(nstock, 0);
      botk_sum_of_squares.resize(nstock, 0);
      botk_counts.resize(nstock, 0);
    }
  }
};

class TsBotkStdOp : public TsBotkOp<TsBotkStdOp, TsBotkStdOpState> {
public:
  using TsBotkOp::TsBotkOp;
  inline void PushState(double value, int index) {
    auto &botk_sums = GetState().botk_sums;
    auto &botk_sum_of_squares = GetState().botk_sum_of_squares;
    auto &botk_counts = GetState().botk_counts;
    botk_sums[index] += value;
    botk_sum_of_squares[index] += value * value;
    botk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &botk_sums = GetState().botk_sums;
    auto &botk_sum_of_squares = GetState().botk_sum_of_squares;
    auto &botk_counts = GetState().botk_counts;
    botk_sums[index] -= value;
    botk_sum_of_squares[index] -= value * value;
    botk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &botk_sums = GetState().botk_sums;
    auto &botk_sum_of_squares = GetState().botk_sum_of_squares;
    auto &botk_counts = GetState().botk_counts;

    // 计算结果
    for (size_t i = 0; i < Nstock(); ++i) {
      if (botk_counts[i] > 0) {
        double mean = botk_sums[i] / botk_counts[i];
        double variance =
            (botk_sum_of_squares[i] / botk_counts[i]) - (mean * mean);
        result(i) = std::sqrt(variance);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_botk_std(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsBotkStd; }
};

struct TsTopkRmsOpState : public TsTopkState {
public:
  //   求rms维护的内容
  std::vector<double> sum_of_squares;
  std::vector<int> counts;

  TsTopkRmsOpState(size_t window, double ratio, size_t nstock)
      : TsTopkState(window, ratio, nstock), sum_of_squares(nstock, 0),
        counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsTopkState::serialize(ar);
    ar(sum_of_squares, counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsTopkState::ExpandStockNumber(nstock);
    if (sum_of_squares.size() < nstock) {
      sum_of_squares.resize(nstock, 0);
      counts.resize(nstock, 0);
    }
  }
};

class TsTopkRmsOp : public TsTopkOp<TsTopkRmsOp, TsTopkRmsOpState> {
public:
  using TsTopkOp::TsTopkOp;
  inline void PushState(double value, int index) {
    auto &topk_sum_of_squares = GetState().sum_of_squares;
    auto &topk_counts = GetState().counts;
    topk_sum_of_squares[index] += value * value;
    topk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &topk_sum_of_squares = GetState().sum_of_squares;
    auto &topk_counts = GetState().counts;
    topk_sum_of_squares[index] -= value * value;
    topk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &sum_of_squares = GetState().sum_of_squares;
    auto &counts = GetState().counts;
    // 计算结果
    for (size_t i = 0; i < Nstock(); ++i) {
      if (counts[i] > 0) {
        double square_mean = sum_of_squares[i] / counts[i];
        result(i) = std::sqrt(square_mean);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_topk_rms(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTopkRms; }
};

struct TsBotkRmsOpState : public TsBotkState {
public:
  //   求rms维护的内容
  std::vector<double> sum_of_squares;
  std::vector<int> counts;

  TsBotkRmsOpState(size_t window, double ratio, size_t nstock)
      : TsBotkState(window, ratio, nstock), sum_of_squares(nstock, 0),
        counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBotkState::serialize(ar);
    ar(sum_of_squares, counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBotkState::ExpandStockNumber(nstock);
    if (sum_of_squares.size() < nstock) {
      sum_of_squares.resize(nstock, 0);
      counts.resize(nstock, 0);
    }
  }
};

class TsBotkRmsOp : public TsBotkOp<TsBotkRmsOp, TsBotkRmsOpState> {
public:
  using TsBotkOp::TsBotkOp;
  inline void PushState(double value, int index) {
    auto &botk_sum_of_squares = GetState().sum_of_squares;
    auto &botk_counts = GetState().counts;
    botk_sum_of_squares[index] += value * value;
    botk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &botk_sum_of_squares = GetState().sum_of_squares;
    auto &botk_counts = GetState().counts;
    botk_sum_of_squares[index] -= value * value;
    botk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &sum_of_squares = GetState().sum_of_squares;
    auto &counts = GetState().counts;

    // 计算结果
    for (size_t i = 0; i < Nstock(); ++i) {
      if (counts[i] > 0) {
        double square_mean = sum_of_squares[i] / counts[i];
        result(i) = std::sqrt(square_mean);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_botk_rms(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsBotkRms; }
};

struct TsFilterTopRatioOpState : public TsBinaryState {

  std::vector<RankRedBlackTree> rank_trees; // 每只股票一棵红黑树

  TsFilterTopRatioOpState(size_t window, double ratio, size_t nstock)
      : TsBinaryState(window, nstock), rank_trees(nstock) {}

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    if (rank_trees.size() < nstock) {
      rank_trees.resize(nstock);
    }
  }
  template <class Archive> void serialize(Archive &ar) {
    ar(left_buffer, right_buffer);
    if (typename Archive::is_loading()) {
      size_t nstock = rank_trees.size();
      size_t size = right_buffer.size();
      size_t first_idx = right_buffer.first_index();
      for (size_t i = 0; i < nstock; ++i) {
        rank_trees[i].clear();
        for (size_t j = 0; j < size; ++j) {
          double value = right_buffer.data((first_idx + j) % size)(i);
          if (!std::isnan(value)) {
            rank_trees[i].insert(value);
          }
        }
      }
    }
  };
};
// TsFilterTopRatioOp: Filter X values if Y is in top ratio% among previous
// window of Y
class TsFilterTopRatioOp
    : public TsBinaryTwoParamOp<TsFilterTopRatioOp, TsFilterTopRatioOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();
    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &rank_trees = GetState().rank_trees;

    // 如果窗口已满，移除最旧的Y值
    if (right_buffer.is_full()) {
      auto old_right = right_buffer.data(right_buffer.oldest_index());
      for (size_t i = 0; i < Nstock(); ++i) {
        if (!std::isnan(old_right(i))) {
          rank_trees[i].remove(old_right(i));
        }
      }
    }

    // 更新buffer
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    // 处理新数据前先准备结果数组
    result.fill(std::numeric_limits<double>::quiet_NaN()); // 默认为NaN

    // 将新数据添加到树中并处理
    for (size_t i = 0; i < Nstock(); ++i) {
      // 跳过NaN值
      if (std::isnan(right_output(i))) {
        continue;
      }

      // 插入当前Y值到红黑树
      rank_trees[i].insert(right_output(i));

      // 获取树中节点总数
      size_t total_nodes = rank_trees[i].size();

      if (total_nodes > 0) {
        // 计算top ratio的排名位置（从1开始）
        // ratio = 0.2表示取前20%的数据，所以我们需要计算在80%位置的阈值
        size_t threshold_rank = std::max(
            size_t(1), static_cast<size_t>((1.0 - GetRatio()) * total_nodes));

        // 使用get_value获取阈值
        double threshold = rank_trees[i].get_value(threshold_rank);

        // 如果当前Y值大于等于阈值，保留X值
        if (FloatUtils::isGreaterOrEqual(right_output(i), threshold)) {
          result(i) = left_output(i);
        }
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_filter_top_ratio(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override {
    return OperatorType::TsFilterTopRatio;
  }

  using TsBinaryTwoParamOp::TsBinaryTwoParamOp;
};

struct TsFilterBotRatioOpState : public TsBinaryState {

  std::vector<RankRedBlackTree> rank_trees; // 每只股票一棵红黑树

  TsFilterBotRatioOpState(size_t window, double ratio, size_t nstock)
      : TsBinaryState(window, nstock), rank_trees(nstock) {}

  void ExpandStockNumber(size_t nstock) override final {
    TsBinaryState::ExpandStockNumber(nstock);
    if (rank_trees.size() < nstock) {
      rank_trees.resize(nstock);
    }
  }

  template <class Archive> void serialize(Archive &ar) {
    ar(left_buffer, right_buffer);
    if (typename Archive::is_loading()) {
      size_t nstock = rank_trees.size();
      size_t size = right_buffer.size();
      size_t first_idx = right_buffer.first_index();
      for (size_t i = 0; i < nstock; ++i) {
        rank_trees[i].clear();
        for (size_t j = 0; j < size; ++j) {
          double value = right_buffer.data((first_idx + j) % size)(i);
          if (!std::isnan(value)) {
            rank_trees[i].insert(value);
          }
        }
      }
    }
  };
};
// TsFilterBotRatioOp: Filter X values if Y is in bot ratio% among previous
// window of Y
class TsFilterBotRatioOp
    : public TsBinaryTwoParamOp<TsFilterBotRatioOp, TsFilterBotRatioOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();
    auto &left_buffer = GetState().left_buffer;
    auto &right_buffer = GetState().right_buffer;
    auto &rank_trees = GetState().rank_trees;

    // 如果窗口已满，移除最旧的Y值
    if (right_buffer.is_full()) {
      auto old_right = right_buffer.data(right_buffer.oldest_index());
      for (size_t i = 0; i < Nstock(); ++i) {
        if (!std::isnan(old_right(i))) {
          rank_trees[i].remove(old_right(i));
        }
      }
    }

    // 更新buffer
    left_buffer.push(left_output);
    right_buffer.push(right_output);

    // 处理新数据前先准备结果数组
    result.fill(std::numeric_limits<double>::quiet_NaN()); // 默认为NaN

    // 将新数据添加到树中并处理
    for (size_t i = 0; i < Nstock(); ++i) {
      // 跳过NaN值
      if (std::isnan(right_output(i))) {
        continue;
      }

      // 插入当前Y值到红黑树
      rank_trees[i].insert(right_output(i));

      // 获取树中节点总数
      size_t total_nodes = rank_trees[i].size();

      if (total_nodes > 0) {
        // 计算top ratio的排名位置（从1开始）
        // ratio = 0.2表示取前20%的数据，所以我们需要计算在80%位置的阈值
        size_t threshold_rank =
            std::max(size_t(1), static_cast<size_t>(GetRatio() * total_nodes));

        // 使用get_value获取阈值
        double threshold = rank_trees[i].get_value(threshold_rank);

        if (FloatUtils::isLessOrEqual(right_output(i), threshold)) {
          result(i) = left_output(i);
        }
      }
    }
  }

public:
  std::string ToString() const override {
    return "ts_filter_bot_ratio(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override {
    return OperatorType::TsFilterBotRatio;
  }

  using TsBinaryTwoParamOp::TsBinaryTwoParamOp;
};

struct TsFilterUpOpState : public TsBinaryState {
  TsFilterUpOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock) {}
};

// TsFilterUpOp: Filter X values if Y is bigger than previous window value
class TsFilterUpOp : public TsBinaryOp<TsFilterUpOp, TsFilterUpOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;

    result.fill(std::numeric_limits<double>::quiet_NaN()); // Default to NaN

    // Only proceed if we have at least `window_` values in buffer
    if (right_buffer.size() >= GetWindow()) {
      for (size_t i = 0; i < Nstock(); ++i) {
        double curr_y = right_output(i);

        // Skip if current Y is NaN
        if (std::isnan(curr_y)) {
          continue;
        }

        // Find previous window value
        double prev_y = std::numeric_limits<double>::quiet_NaN();
        if (GetWindow() <= right_buffer.size()) {
          size_t prev_idx = (right_buffer.last_index() +
                             right_buffer.capacity() - GetWindow() + 1) %
                            right_buffer.capacity();
          prev_y = right_buffer.data(prev_idx)(i);
        }

        // Only keep X if Y is up compared to previous window value
        if (!std::isnan(prev_y) && FloatUtils::isGreater(curr_y, prev_y)) {
          result(i) = left_output(i);
        }
      }
    }

    // Push new values to buffer after comparison
    left_buffer.push(left_output);
    right_buffer.push(right_output);
  }

public:
  std::string ToString() const override final {
    return "ts_filter_up(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsFilterUp; }

  using TsBinaryOp::TsBinaryOp;
};
struct TsFilterDownOpState : public TsBinaryState {
  TsFilterDownOpState(size_t window, size_t nstock)
      : TsBinaryState(window, nstock) {}
};

// TsFilterDownOp: Filter X values if Y is smaller than previous window value
class TsFilterDownOp : public TsBinaryOp<TsFilterDownOp, TsFilterDownOpState> {
public:
  inline void Update(OpInput &inputs, OpOutput &output) {
    auto &result = output.GetColumn();
    const auto &left_output = *inputs.GetLeftColumnData();
    const auto &right_output = *inputs.GetRightColumnData();

    auto &state = GetState();
    auto &left_buffer = state.left_buffer;
    auto &right_buffer = state.right_buffer;

    result.fill(std::numeric_limits<double>::quiet_NaN()); // Default to NaN

    // Only proceed if we have at least `window_` values in buffer
    if (right_buffer.size() >= GetWindow()) {
      for (size_t i = 0; i < Nstock(); ++i) {
        double curr_y = right_output(i);

        // Skip if current Y is NaN
        if (std::isnan(curr_y)) {
          continue;
        }

        // Find previous window value
        double prev_y = std::numeric_limits<double>::quiet_NaN();
        if (GetWindow() <= right_buffer.size()) {
          size_t prev_idx = (right_buffer.last_index() +
                             right_buffer.capacity() - GetWindow() + 1) %
                            right_buffer.capacity();
          prev_y = right_buffer.data(prev_idx)(i);
        }

        // Only keep X if Y is down compared to previous window value
        if (!std::isnan(prev_y) && FloatUtils::isLess(curr_y, prev_y)) {
          result(i) = left_output(i);
        }
      }
    }

    // Push new values to buffer after comparison
    left_buffer.push(left_output);
    right_buffer.push(right_output);
  }

public:
  std::string ToString() const override final {
    return "ts_filter_down(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           ")";
  }

  OperatorType GetType() const override { return OperatorType::TsFilterDown; }

  using TsBinaryOp::TsBinaryOp;
};

// combined operators

class TsMinMaxCpsOp : public UnaryCombOp2<TsMinMaxCpsOp> {
public:
  using UnaryCombOp2::UnaryCombOp2;
  std::string ToString() const override {
    return "ts_min_max_cps(" + GetChildOp()->ToString() + "," +
           std::to_string(GetParam()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsMinMaxCps; }

  std::string GetOpExpression() const override {
    return "divide(subtract(ts_max(@child_data, {param}), "
           "ts_min(@child_data, {param})), @child_data)";
  }
};

// 定义宏，用于生成 UnaryCombOp2 类型的算子
#define ADD_UNARY_COMB_OP2(OpName, OpType, Expression, UsageName)              \
  class OpName : public UnaryCombOp2<OpName> {                                 \
  public:                                                                      \
    using UnaryCombOp2::UnaryCombOp2;                                          \
    std::string ToString() const override {                                    \
      return UsageName "(" + GetChildOp()->ToString() + "," +                  \
             std::to_string(GetParam()) + ")";                                 \
    }                                                                          \
                                                                               \
    OperatorType GetType() const override { return OperatorType::OpType; }     \
    std::string GetOpExpression() const override { return Expression; }        \
  };

// 定义宏，用于生成 BinaryCombOp2 类型的算子
#define ADD_BINARY_COMB_OP2(OpName, OpType, Expression, UsageName)             \
  class OpName : public BinaryCombOp2<OpName> {                                \
  public:                                                                      \
    using BinaryCombOp2::BinaryCombOp2;                                        \
    std::string ToString() const override {                                    \
      return UsageName "(" + GetLeftChild()->ToString() + "," +                \
             GetRightChild()->ToString() + "," + std::to_string(GetParam()) +  \
             ")";                                                              \
    }                                                                          \
                                                                               \
    OperatorType GetType() const override { return OperatorType::OpType; }     \
    std::string GetOpExpression() const override { return Expression; }        \
  };

// clang-format off

// 使用宏定义生成算子,<算子名, 算子类名, 表达式, 算子使用名>
ADD_UNARY_COMB_OP2(
    TsAbsMaxOp, TsAbsMax,
    "divide(@child_data,ts_max(abs(@child_data),{param}))",
    "ts_absmax")
ADD_UNARY_COMB_OP2(
    TsDemeanMaxOp, TsDemeanMax,
    "ts_absmax(ts_demean(@child_data,{param}),{param})",
    "ts_demeanmax")

ADD_UNARY_COMB_OP2(
    TsSquareMeanOp, TsSquareMean,
    "ts_mean(power2(@child_data),{param})",
    "ts_squaremean")

ADD_UNARY_COMB_OP2(
    TsRmsOp, TsRms,
    "sqrt(ts_squaremean(@child_data,{param}))",
    "ts_rms")

ADD_UNARY_COMB_OP2(
    TsAutoCorrOp, TsAutoCorr,
    "ts_corr(@child_data,ts_delay(@child_data,1),{param})",
    "ts_autocorr")

ADD_UNARY_COMB_OP2(
    TsRsOp, TsRs,
    "divide(ts_mean(relu(ts_diff(@child_data,1)),{param}),ts_mean(abs(ts_diff(@child_data,1)),{param}))",
    "ts_rs")

ADD_UNARY_COMB_OP2(
    TsRsiOp, TsRsi,
    "divide(ts_mean(relu(ts_ret(@child_data,1)),{param}),ts_mean(abs(ts_ret(@child_data,1)),{param}))",
    "ts_rsi")

ADD_UNARY_COMB_OP2(
    TsWaveOp, TsWave,
    "divide(ts_squaremean(ts_diff(@child_data,1),{param}),ts_squaremean(@child_data,{param}))",
    "ts_wave")

ADD_UNARY_COMB_OP2(
    TsGammaalphaOp, TsGammaalpha,
    "power2(divide(ts_mean(@child_data,{param}),ts_std(@child_data,{param})))",
    "ts_gammaalpha")

ADD_UNARY_COMB_OP2(
    TsGammabetaOp, TsGammabeta,
    "divide(ts_mean(@child_data,{param}),power2(ts_std(@child_data,{param})))",
    "ts_gammabeta")

ADD_UNARY_COMB_OP2(
    TsDownvarpctOp, TsDownvarpct,
    "divide(ts_squaremean(relu(@child_data),{param}),ts_squaremean(@child_data,{param}))",
    "ts_downvarpct")

// 原始偏度操作符 - 计算滑动窗口的原始偏度
ADD_UNARY_COMB_OP2(
    TsRawSkewOp, TsRawSkew,
    "divide(ts_mean(power3(@child_data),{param}),power3(ts_std(@child_data,{param})))",
    "ts_rawskew")

// 原始峰度操作符 - 计算滑动窗口的原始峰度
ADD_UNARY_COMB_OP2(
    TsRawKurtOp, TsRawKurt,
    "divide(ts_mean(power4(@child_data),{param}),power4(ts_std(@child_data,{param})))",
    "ts_rawkurt")

ADD_UNARY_COMB_OP2(
    TsMinMaxOp, TsMinMax,
    "divide(subtract(@child_data,ts_min(@child_data,{param})),subtract(ts_max(@child_data,{param}),ts_min(@child_data,{param})))",
    "ts_minmax")

// child_data1必须是high,child_data2必须是low
ADD_BINARY_COMB_OP2(
    TsAtrOp, TsAtr,
    "ts_mean(subtract(@child_data1,@child_data2),{param})",
    "ts_atr")
// childdata1必须是close,childdata2必须是volume
ADD_BINARY_COMB_OP2(
    TsObvOp, TsObv,
    "ts_sum(if(ts_diff(@child_data1,1),@child_data2,minus(@child_data2)),{param})",
    "ts_obv")
// clang-format on

struct TsTopkSquareMeanOpState : public TsTopkState {
public:
  //   求squaremean维护的内容
  std::vector<double> topk_sum_of_squares;
  std::vector<int> topk_counts;

  TsTopkSquareMeanOpState(size_t window, double ratio, size_t nstock)
      : TsTopkState(window, ratio, nstock), topk_sum_of_squares(nstock, 0),
        topk_counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsTopkState::serialize(ar);
    ar(topk_sum_of_squares, topk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsTopkState::ExpandStockNumber(nstock);
    if (topk_sum_of_squares.size() < nstock) {
      topk_sum_of_squares.resize(nstock, 0);
      topk_counts.resize(nstock, 0);
    }
  }
};

class TsTopkSquareMeanOp
    : public TsTopkOp<TsTopkSquareMeanOp, TsTopkSquareMeanOpState> {
public:
  using TsTopkOp::TsTopkOp;
  inline void PushState(double value, int index) {
    GetState().topk_sum_of_squares[index] += value * value;
    GetState().topk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    GetState().topk_sum_of_squares[index] -= value * value;
    GetState().topk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &topk_sum_of_squares = GetState().topk_sum_of_squares;
    auto &topk_counts = GetState().topk_counts;

    // 计算结果
    for (size_t i = 0; i < Nstock(); ++i) {
      if (topk_counts[i] > 0) {
        result(i) =
            topk_sum_of_squares[i] / static_cast<double>(topk_counts[i]);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
  std::string ToString() const override {
    return "ts_topk_squaremean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override {
    return OperatorType::TsTopkSquareMean;
  }
};

struct TsBotkSquareMeanOpState : public TsBotkState {
public:
  std::vector<double> botk_sum_of_squares;
  std::vector<int> botk_counts;

  TsBotkSquareMeanOpState(size_t window, double ratio, size_t nstock)
      : TsBotkState(window, ratio, nstock), botk_sum_of_squares(nstock, 0),
        botk_counts(nstock, 0) {}

  template <class Archive> void serialize(Archive &ar) {
    TsBotkState::serialize(ar);
    ar(botk_sum_of_squares, botk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBotkState::ExpandStockNumber(nstock);
    if (botk_sum_of_squares.size() < nstock) {
      botk_sum_of_squares.resize(nstock, 0);
      botk_counts.resize(nstock, 0);
    }
  }
};

class TsBotkSquareMeanOp
    : public TsBotkOp<TsBotkSquareMeanOp, TsBotkSquareMeanOpState> {
public:
  using TsBotkOp::TsBotkOp;
  inline void PushState(double value, int index) {
    GetState().botk_sum_of_squares[index] += value * value;
    GetState().botk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    GetState().botk_sum_of_squares[index] -= value * value;
    GetState().botk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &botk_sum_of_squares = GetState().botk_sum_of_squares;
    auto &botk_counts = GetState().botk_counts;
    // 计算结果
    for (size_t i = 0; i < Nstock(); ++i) {
      if (botk_counts[i] > 0) {
        result(i) =
            botk_sum_of_squares[i] / static_cast<double>(botk_counts[i]);
      } else {
        result(i) = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
  std::string ToString() const override {
    return "ts_botk_squaremean(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override {
    return OperatorType::TsBotkSquareMean;
  }
};

struct TsTopkSkewOpState : public TsTopkState {
public:
  // 求skew维护的内容
  std::vector<double> topk_sum_x;  // Sum of X
  std::vector<double> topk_sum_x2; // Sum of X^2
  std::vector<double> topk_sum_x3; // Sum of X^3
  std::vector<int> topk_counts;    // Count of valid elements

  TsTopkSkewOpState(size_t window, double ratio, size_t nstock)
      : TsTopkState(window, ratio, nstock), topk_sum_x(nstock, 0),
        topk_sum_x2(nstock, 0), topk_sum_x3(nstock, 0), topk_counts(nstock, 0) {
  }

  template <class Archive> void serialize(Archive &ar) {
    TsTopkState::serialize(ar);
    ar(topk_sum_x, topk_sum_x2, topk_sum_x3, topk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsTopkState::ExpandStockNumber(nstock);
    if (topk_sum_x.size() < nstock) {
      topk_sum_x.resize(nstock, 0);
      topk_sum_x2.resize(nstock, 0);
      topk_sum_x3.resize(nstock, 0);
      topk_counts.resize(nstock, 0);
    }
  }
};

class TsTopkSkewOp : public TsTopkOp<TsTopkSkewOp, TsTopkSkewOpState> {
public:
  using TsTopkOp::TsTopkOp;
  inline void PushState(double value, int index) {
    auto &topk_sum_x = GetState().topk_sum_x;
    auto &topk_sum_x2 = GetState().topk_sum_x2;
    auto &topk_sum_x3 = GetState().topk_sum_x3;
    auto &topk_counts = GetState().topk_counts;
    topk_sum_x[index] += value;
    topk_sum_x2[index] += value * value;
    topk_sum_x3[index] += value * value * value;
    topk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &topk_sum_x = GetState().topk_sum_x;
    auto &topk_sum_x2 = GetState().topk_sum_x2;
    auto &topk_sum_x3 = GetState().topk_sum_x3;
    auto &topk_counts = GetState().topk_counts;
    topk_sum_x[index] -= value;
    topk_sum_x2[index] -= value * value;
    topk_sum_x3[index] -= value * value * value;
    topk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &topk_sum_x = GetState().topk_sum_x;
    auto &topk_sum_x2 = GetState().topk_sum_x2;
    auto &topk_sum_x3 = GetState().topk_sum_x3;
    auto &topk_counts = GetState().topk_counts;
    // 计算偏度
    for (size_t i = 0; i < Nstock(); ++i) {
      if (topk_counts[i] >= 2) {
        double mean = topk_sum_x[i] / topk_counts[i];
        double variance = (topk_sum_x2[i] / topk_counts[i]) - (mean * mean);

        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (topk_sum_x3[i] / topk_counts[i]) -
                      3 * mean * (topk_sum_x2[i] / topk_counts[i]) +
                      2 * mean * mean * mean;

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
  std::string ToString() const override {
    return "ts_topk_skew(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTopkSkew; }
};

struct TsBotkSkewOpState : public TsBotkState {
public:
  std::vector<double> botk_sum_x;  // Sum of X
  std::vector<double> botk_sum_x2; // Sum of X^2
  std::vector<double> botk_sum_x3; // Sum of X^3
  std::vector<int> botk_counts;    // Count of valid elements

  TsBotkSkewOpState(size_t window, double ratio, size_t nstock)
      : TsBotkState(window, ratio, nstock), botk_sum_x(nstock, 0),
        botk_sum_x2(nstock, 0), botk_sum_x3(nstock, 0), botk_counts(nstock, 0) {
  }

  template <class Archive> void serialize(Archive &ar) {
    TsBotkState::serialize(ar);
    ar(botk_sum_x, botk_sum_x2, botk_sum_x3, botk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBotkState::ExpandStockNumber(nstock);
    if (botk_sum_x.size() < nstock) {
      botk_sum_x.resize(nstock, 0);
      botk_sum_x2.resize(nstock, 0);
      botk_sum_x3.resize(nstock, 0);
      botk_counts.resize(nstock, 0);
    }
  }
};

class TsBotkSkewOp : public TsBotkOp<TsBotkSkewOp, TsBotkSkewOpState> {
public:
  using TsBotkOp::TsBotkOp;
  inline void PushState(double value, int index) {
    auto &botk_sum_x = GetState().botk_sum_x;
    auto &botk_sum_x2 = GetState().botk_sum_x2;
    auto &botk_sum_x3 = GetState().botk_sum_x3;
    auto &botk_counts = GetState().botk_counts;
    botk_sum_x[index] += value;
    botk_sum_x2[index] += value * value;
    botk_sum_x3[index] += value * value * value;
    botk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &botk_sum_x = GetState().botk_sum_x;
    auto &botk_sum_x2 = GetState().botk_sum_x2;
    auto &botk_sum_x3 = GetState().botk_sum_x3;
    auto &botk_counts = GetState().botk_counts;
    botk_sum_x[index] -= value;
    botk_sum_x2[index] -= value * value;
    botk_sum_x3[index] -= value * value * value;
    botk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &botk_sum_x = GetState().botk_sum_x;
    auto &botk_sum_x2 = GetState().botk_sum_x2;
    auto &botk_sum_x3 = GetState().botk_sum_x3;
    auto &botk_counts = GetState().botk_counts;

    // 计算偏度
    for (size_t i = 0; i < Nstock(); ++i) {
      if (botk_counts[i] >= 2) {
        double mean = botk_sum_x[i] / botk_counts[i];
        double variance = (botk_sum_x2[i] / botk_counts[i]) - (mean * mean);

        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (botk_sum_x3[i] / botk_counts[i]) -
                      3 * mean * (botk_sum_x2[i] / botk_counts[i]) +
                      2 * mean * mean * mean;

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
  std::string ToString() const override {
    return "ts_botk_skew(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsBotkSkew; }
};

struct TsTopkRawSkewOpState : public TsTopkState {
public:
  // 求skew维护的内容
  std::vector<double> topk_sum_x;  // Sum of X
  std::vector<double> topk_sum_x2; // Sum of X^2
  std::vector<double> topk_sum_x3; // Sum of X^3
  std::vector<int> topk_counts;    // Count of valid elements

  TsTopkRawSkewOpState(size_t window, double ratio, size_t nstock)
      : TsTopkState(window, ratio, nstock), topk_sum_x(nstock, 0),
        topk_sum_x2(nstock, 0), topk_sum_x3(nstock, 0), topk_counts(nstock, 0) {
  }

  template <class Archive> void serialize(Archive &ar) {
    TsTopkState::serialize(ar);
    ar(topk_sum_x, topk_sum_x2, topk_sum_x3, topk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsTopkState::ExpandStockNumber(nstock);
    if (topk_sum_x.size() < nstock) {
      topk_sum_x.resize(nstock, 0);
      topk_sum_x2.resize(nstock, 0);
      topk_sum_x3.resize(nstock, 0);
      topk_counts.resize(nstock, 0);
    }
  }
};

class TsTopkRawSkewOp : public TsTopkOp<TsTopkRawSkewOp, TsTopkRawSkewOpState> {
public:
  using TsTopkOp::TsTopkOp;
  inline void PushState(double value, int index) {
    auto &topk_sum_x = GetState().topk_sum_x;
    auto &topk_sum_x2 = GetState().topk_sum_x2;
    auto &topk_sum_x3 = GetState().topk_sum_x3;
    auto &topk_counts = GetState().topk_counts;
    topk_sum_x[index] += value;
    topk_sum_x2[index] += value * value;
    topk_sum_x3[index] += value * value * value;
    topk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &topk_sum_x = GetState().topk_sum_x;
    auto &topk_sum_x2 = GetState().topk_sum_x2;
    auto &topk_sum_x3 = GetState().topk_sum_x3;
    auto &topk_counts = GetState().topk_counts;
    topk_sum_x[index] -= value;
    topk_sum_x2[index] -= value * value;
    topk_sum_x3[index] -= value * value * value;
    topk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &topk_sum_x = GetState().topk_sum_x;
    auto &topk_sum_x2 = GetState().topk_sum_x2;
    auto &topk_sum_x3 = GetState().topk_sum_x3;
    auto &topk_counts = GetState().topk_counts;
    // 计算偏度
    for (size_t i = 0; i < Nstock(); ++i) {
      if (topk_counts[i] >= 2) {
        double mean = topk_sum_x[i] / topk_counts[i];
        double variance = (topk_sum_x2[i] / topk_counts[i]) - (mean * mean);

        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (topk_sum_x3[i] / topk_counts[i]);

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
  std::string ToString() const override {
    return "ts_topk_rawskew(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsTopkRawSkew; }
};

struct TsBotkRawSkewOpState : public TsBotkState {
public:
  // 求skew维护的内容
  std::vector<double> botk_sum_x;  // Sum of X
  std::vector<double> botk_sum_x2; // Sum of X^2
  std::vector<double> botk_sum_x3; // Sum of X^3
  std::vector<int> botk_counts;    // Count of valid elements

  TsBotkRawSkewOpState(size_t window, double ratio, size_t nstock)
      : TsBotkState(window, ratio, nstock), botk_sum_x(nstock, 0),
        botk_sum_x2(nstock, 0), botk_sum_x3(nstock, 0), botk_counts(nstock, 0) {
  }

  template <class Archive> void serialize(Archive &ar) {
    TsBotkState::serialize(ar);
    ar(botk_sum_x, botk_sum_x2, botk_sum_x3, botk_counts);
  }

  void ExpandStockNumber(size_t nstock) override {
    TsBotkState::ExpandStockNumber(nstock);
    if (botk_sum_x.size() < nstock) {
      botk_sum_x.resize(nstock, 0);
      botk_sum_x2.resize(nstock, 0);
      botk_sum_x3.resize(nstock, 0);
      botk_counts.resize(nstock, 0);
    }
  }
};

class TsBotkRawSkewOp : public TsBotkOp<TsBotkRawSkewOp, TsBotkRawSkewOpState> {
public:
  using TsBotkOp::TsBotkOp;
  inline void PushState(double value, int index) {
    auto &botk_sum_x = GetState().botk_sum_x;
    auto &botk_sum_x2 = GetState().botk_sum_x2;
    auto &botk_sum_x3 = GetState().botk_sum_x3;
    auto &botk_counts = GetState().botk_counts;
    botk_sum_x[index] += value;
    botk_sum_x2[index] += value * value;
    botk_sum_x3[index] += value * value * value;
    botk_counts[index]++;
  }
  inline void PopState(double value, int index) {
    auto &botk_sum_x = GetState().botk_sum_x;
    auto &botk_sum_x2 = GetState().botk_sum_x2;
    auto &botk_sum_x3 = GetState().botk_sum_x3;
    auto &botk_counts = GetState().botk_counts;
    botk_sum_x[index] -= value;
    botk_sum_x2[index] -= value * value;
    botk_sum_x3[index] -= value * value * value;
    botk_counts[index]--;
  }
  inline void CalculateResult(OpOutput &output) {
    auto &result = output.GetColumn();
    auto &botk_sum_x = GetState().botk_sum_x;
    auto &botk_sum_x2 = GetState().botk_sum_x2;
    auto &botk_sum_x3 = GetState().botk_sum_x3;
    auto &botk_counts = GetState().botk_counts;
    // 计算偏度
    for (size_t i = 0; i < Nstock(); ++i) {
      if (botk_counts[i] >= 2) {
        double mean = botk_sum_x[i] / botk_counts[i];
        double variance = (botk_sum_x2[i] / botk_counts[i]) - (mean * mean);

        if (FloatUtils::isGreater(variance, 0.0)) {
          double stddev = std::sqrt(variance);
          double m3 = (botk_sum_x3[i] / botk_counts[i]);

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
  std::string ToString() const override {
    return "ts_botk_rawskew(" + GetLeftChild()->ToString() + "," +
           GetRightChild()->ToString() + "," + std::to_string(GetWindow()) +
           "," + StringUtils::ToString(GetRatio()) + ")";
  }

  OperatorType GetType() const override { return OperatorType::TsBotkRawSkew; }
};

} // namespace factor_compute
