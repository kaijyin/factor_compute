#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <cereal/archives/binary.hpp>
#include <cereal/types/vector.hpp>

namespace factor_compute {

template <typename T>
inline void expand_vector(std::vector<T> &values, std::size_t new_size,
                          T fill_value = T{})
{
  if (new_size > values.size()) values.resize(new_size, fill_value);
}

class RingBuffer {
public:
  RingBuffer(std::size_t window_size, std::size_t nstock) :
      buffer_(window_size * nstock, NaN()), window_size_(window_size),
      stock_capacity_(nstock), buffer_index_(-1), buffer_size_(0)
  {
  }

  void expand_stock_number(std::size_t nstock)
  {
    if (nstock <= stock_capacity_) return;
    std::vector<double> expanded(window_size_ * nstock, NaN());
    for (std::size_t row = 0; row < window_size_; ++row) {
      std::copy_n(buffer_.data() + row * stock_capacity_, stock_capacity_,
                  expanded.data() + row * nstock);
    }
    buffer_ = std::move(expanded);
    stock_capacity_ = nstock;
  }

  void push(std::span<const double> values)
  {
    if (values.size() > stock_capacity_) {
      throw std::invalid_argument("ring buffer row exceeds stock capacity");
    }
    buffer_index_ = (buffer_index_ + 1) % static_cast<int>(window_size_);
    auto destination = mutable_row(static_cast<std::size_t>(buffer_index_));
    std::copy(values.begin(), values.end(), destination.begin());
    std::fill(destination.begin() + values.size(), destination.end(), NaN());
    if (buffer_size_ < window_size_) ++buffer_size_;
  }

  template <typename Container>
  void push(const Container &values)
  {
    push(std::span<const double>(values.data(), values.size()));
  }

  void reset()
  {
    buffer_index_ = -1;
    buffer_size_ = 0;
    std::fill(buffer_.begin(), buffer_.end(), NaN());
  }

  template <class Archive> void serialize(Archive &archive)
  {
    archive(window_size_, stock_capacity_, buffer_index_, buffer_size_, buffer_);
  }

  std::size_t size() const { return buffer_size_; }
  std::size_t capacity() const { return window_size_; }
  std::size_t columns() const { return stock_capacity_; }
  std::size_t last_index() const { return static_cast<std::size_t>(buffer_index_); }
  std::size_t next_index() const
  { return static_cast<std::size_t>((buffer_index_ + 1) % static_cast<int>(window_size_)); }
  std::size_t oldest_index() const { return is_full() ? next_index() : 0; }
  std::size_t first_index() const { return oldest_index(); }
  bool is_full() const { return buffer_size_ == window_size_; }

  const std::vector<double> &data() const { return buffer_; }
  std::span<const double> data(std::size_t row) const
  { return {buffer_.data() + row * stock_capacity_, stock_capacity_}; }
  double at(std::size_t row, std::size_t column) const
  { return buffer_[row * stock_capacity_ + column]; }

private:
  static double NaN() { return std::numeric_limits<double>::quiet_NaN(); }
  std::span<double> mutable_row(std::size_t row)
  { return {buffer_.data() + row * stock_capacity_, stock_capacity_}; }

  std::vector<double> buffer_;
  std::size_t window_size_;
  std::size_t stock_capacity_;
  int buffer_index_;
  std::size_t buffer_size_;
};

}  // namespace factor_compute
