#pragma once

#include <cstddef>
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>

#include "xtensor/xtensor_forward.hpp"

// 导入cereal库
#include <cereal/archives/binary.hpp>
#include <cereal/types/deque.hpp>
#include <cereal/types/vector.hpp>

// First, define serialization functions for xtensor
namespace cereal {
template <class Archive>
void save(Archive &ar, const xt::xtensor<double, 2> &tensor)
{
  std::vector<size_t> shape = {tensor.shape()[0], tensor.shape()[1]};
  std::vector<double> data(tensor.begin(), tensor.end());
  ar(shape);
  ar(data);
}

template <class Archive>
void load(Archive &ar, xt::xtensor<double, 2> &tensor)
{
  std::vector<size_t> shape;
  std::vector<double> data;
  ar(shape);
  ar(data);
  tensor.resize({shape[0], shape[1]});
  std::copy(data.begin(), data.end(), tensor.begin());
}

template <class Archive>
void save(Archive &ar, const xt::xtensor<double, 1> &tensor)
{
  size_t length = {tensor.size()};
  std::vector<double> data(tensor.begin(), tensor.end());
  ar(length);
  ar(data);
}

template <class Archive>
void load(Archive &ar, xt::xtensor<double, 1> &tensor)
{
  size_t length;
  std::vector<double> data;
  ar(length);
  ar(data);
  tensor.resize({length});
  std::copy(data.begin(), data.end(), tensor.begin());
}

template <class Archive>
void save(Archive &ar, const xt::xtensor<int, 1> &tensor)
{
  size_t length = {tensor.size()};
  std::vector<int> data(tensor.begin(), tensor.end());
  ar(length);
  ar(data);
}

template <class Archive>
void load(Archive &ar, xt::xtensor<int, 1> &tensor)
{
  size_t length;
  std::vector<int> data;
  ar(length);
  ar(data);
  tensor.resize({length});
  std::copy(data.begin(), data.end(), tensor.begin());
}

template <class Archive>
void save(Archive &ar, const std::pair<double, size_t> &pair)
{
  ar(pair.first);
  ar(pair.second);
}

template <class Archive>
void load(Archive &ar, std::pair<double, size_t> &pair)
{
  ar(pair.first);
  ar(pair.second);
}

}  // namespace cereal
template <typename T, size_t N,
          typename std::enable_if<N == 1 || N == 2, int>::type = 0>
inline void expand_tensor(xt::xtensor<T, N> &tensor, size_t new_size,
                          T fill_value = 0)
{
  if constexpr (N == 1) {
    if (new_size > tensor.shape()[0]) {
      xt::xtensor<T, 1> new_tensor = xt::empty<T>({new_size});
      new_tensor.fill(fill_value);
      std::copy(tensor.begin(), tensor.end(), new_tensor.begin());
      tensor = std::move(new_tensor);
    }
  } else if constexpr (N == 2) {
    if (new_size > tensor.shape()[1]) {
      // Create a new tensor with the new size
      xt::xtensor<T, N> new_tensor =
          xt::empty<T>({tensor.shape()[0], new_size});
      new_tensor.fill(fill_value);
      // Copy existing data to the new tensor
      for (size_t i = 0; i < tensor.shape()[0]; ++i) {
        xt::view(new_tensor, i, xt::range(0, tensor.shape()[1])) =
            xt::view(tensor, i, xt::range(0, tensor.shape()[1]));
      }
      // Update the original tensor to the new one
      tensor = std::move(new_tensor);
    }
  }
}

namespace factor_compute {

class RingBuffer {
public:
  RingBuffer(size_t window_size, size_t nstock) :
      buffer_(xt::empty<double>({window_size, nstock})),
      window_size_(window_size), buffer_index_(-1), buffer_size_(0)
  {
    buffer_.fill(std::numeric_limits<double>::quiet_NaN());
  }

  void expand_stock_number(size_t nstock)
  {
    if (nstock > buffer_.shape()[1]) {
      expand_tensor(buffer_, nstock, std::numeric_limits<double>::quiet_NaN());
    }
  }

  // Push new data into buffer
  void push(const xt::xtensor<double, 1> &data)
  {
    buffer_index_ = (buffer_index_ + 1) % window_size_;
    xt::view(buffer_, static_cast<size_t>(buffer_index_), xt::all()) = data;
    if (buffer_size_ < window_size_) {
      buffer_size_ += 1;
    }
  }

  // Reset buffer
  void reset()
  {
    buffer_index_ = -1;
    buffer_size_ = 0;
    buffer_.fill(std::numeric_limits<double>::quiet_NaN());
  }

  template <class Archive>
  void serialize(Archive &ar)
  {
    ar(window_size_);
    ar(buffer_index_);
    ar(buffer_size_);
    ar(buffer_);  // 使用自定义的 xtensor 序列化
  }

  // Getters
  size_t size() const { return buffer_size_; }
  size_t capacity() const { return window_size_; }
  size_t last_index() const { return buffer_index_; }
  size_t next_index() const { return (buffer_index_ + 1) % window_size_; }

  size_t oldest_index() const
  {
    if (this->is_full()) {
      return (buffer_index_ + 1) % window_size_;
    } else {
      return 0;
    }
  }

  size_t first_index() const
  {
    if (this->is_full()) {
      return (buffer_index_ + 1) % window_size_;
    } else {
      return 0;
    }
  }
  bool is_full() const { return buffer_size_ == window_size_; }

  // Get underlying buffer data
  const xt::xtensor<double, 2> &data() const { return buffer_; }

  //   use xt::view to get a specific slice of the buffer
  auto data(size_t n) const { return xt::view(buffer_, n, xt::all()); }

  // Access a specific element by position and feature index
  double at(size_t position, size_t feature_index) const
  {
    return buffer_(position, feature_index);
  }

private:
  xt::xtensor<double, 2> buffer_;
  size_t window_size_;
  int buffer_index_;
  size_t buffer_size_;
};

}  // namespace factor_compute
