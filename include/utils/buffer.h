#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace factor_compute {

class Buffer {
public:
  Buffer() = default;

  explicit Buffer(size_t size) : data_(size) {}

  void Resize(size_t size)
  {
    data_.resize(size);
  }

  void Fill(double value)
  {
    std::fill(data_.begin(), data_.end(), value);
  }

  std::span<double> Get() { return data_; }
  std::span<const double> Get() const
  {
    return data_;
  }

  size_t size() const { return data_.size(); }

private:
  std::vector<double> data_;
};

}  // namespace factor_compute
