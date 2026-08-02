#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace factor_compute {

template <typename T> class MatrixView {
public:
  MatrixView(std::span<T> data, std::size_t rows, std::size_t columns) :
      data_(data), rows_(rows), columns_(columns)
  {
    if (rows * columns != data.size()) {
      throw std::invalid_argument("matrix dimensions do not match storage");
    }
  }

  std::size_t rows() const { return rows_; }
  std::size_t columns() const { return columns_; }
  std::size_t size() const { return data_.size(); }
  T &operator()(std::size_t row, std::size_t column) const
  { return data_[row * columns_ + column]; }
  std::span<T> row(std::size_t row) const
  { return data_.subspan(row * columns_, columns_); }

private:
  std::span<T> data_;
  std::size_t rows_;
  std::size_t columns_;
};

template <typename T>
MatrixView<T> MakeMatrixView(std::vector<T> &data, std::size_t rows,
                             std::size_t columns)
{ return MatrixView<T>(data, rows, columns); }

template <typename T>
MatrixView<const T> MakeMatrixView(const std::vector<T> &data,
                                   std::size_t rows, std::size_t columns)
{ return MatrixView<const T>(data, rows, columns); }

}  // namespace factor_compute
