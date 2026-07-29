#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <utility>

namespace factor_compute {

class Buffer {
public:
  Buffer() = default;

  explicit Buffer(size_t size) :
      data_(size == 0 ? nullptr : new double[size]), size_(size)
  {
  }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  Buffer(Buffer &&other) noexcept :
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0))
  {
  }

  Buffer &operator=(Buffer &&other) noexcept
  {
    if (this == &other) {
      return *this;
    }
    delete[] data_;
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    return *this;
  }

  ~Buffer() { delete[] data_; }

  void Resize(size_t size)
  {
    if (size == size_) {
      return;
    }
    double *new_data = size == 0 ? nullptr : new double[size];
    delete[] data_;
    data_ = new_data;
    size_ = size;
  }

  void Fill(double value)
  {
    if (size_ != 0) {
      std::fill(data_, data_ + size_, value);
    }
  }

  std::span<double> Get() { return std::span<double>(data_, size_); }
  std::span<const double> Get() const
  {
    return std::span<const double>(data_, size_);
  }

  size_t size() const { return size_; }

private:
  double *data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace factor_compute
