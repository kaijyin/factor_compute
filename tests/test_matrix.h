#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "utils/matrix_view.h"

class TestRow {
public:
  using value_type = double;
  TestRow(double *data, std::size_t size) : data_(data), size_(size) {}
  std::size_t size() const { return size_; }
  double *data() const { return data_; }
  double *begin() const { return data_; }
  double *end() const { return data_ + size_; }
  double &operator[](std::size_t i) const { return data_[i]; }
  operator std::span<double>() const { return {data_, size_}; }
  operator std::span<const double>() const { return {data_, size_}; }
  operator std::vector<double>() const { return {begin(), end()}; }
  TestRow first(std::size_t count) const { return {data_, count}; }
  TestRow subspan(std::size_t offset, std::size_t count) const
  { return {data_ + offset, count}; }
private:
  double *data_;
  std::size_t size_;
};

class TestMatrix {
public:
  using value_type = double;
  TestMatrix() = default;
  TestMatrix(std::size_t rows, std::size_t columns) :
      values_(rows * columns), rows_(rows), columns_(columns) {}
  TestMatrix(std::initializer_list<std::initializer_list<double>> rows) :
      rows_(rows.size()), columns_(rows.size() ? rows.begin()->size() : 0)
  {
    values_.reserve(rows_ * columns_);
    for (const auto &row : rows) values_.insert(values_.end(), row.begin(), row.end());
  }
  double &operator()(std::size_t row, std::size_t column)
  { return values_[row * columns_ + column]; }
  double operator()(std::size_t row, std::size_t column) const
  { return values_[row * columns_ + column]; }
  TestRow row(std::size_t row)
  { return {values_.data() + row * columns_, columns_}; }
  std::span<const double> row(std::size_t row) const
  { return std::span<const double>(values_).subspan(row * columns_, columns_); }
  factor_compute::MatrixView<const double> window(std::size_t first,
                                                   std::size_t last) const
  {
    return {{values_.data() + first * columns_, (last - first) * columns_},
            last - first, columns_};
  }
  std::array<std::size_t, 2> shape() const { return {rows_, columns_}; }
  std::size_t shape(std::size_t dimension) const
  { return dimension == 0 ? rows_ : columns_; }
  std::size_t size() const { return values_.size(); }
  void resize(std::initializer_list<std::size_t> shape)
  {
    rows_ = *shape.begin(); columns_ = *(shape.begin() + 1);
    values_.resize(rows_ * columns_);
  }
  auto begin() { return values_.begin(); }
  auto end() { return values_.end(); }
  auto begin() const { return values_.begin(); }
  auto end() const { return values_.end(); }
private:
  std::vector<double> values_;
  std::size_t rows_ = 0;
  std::size_t columns_ = 0;
};

namespace test_support {

struct All {};
inline All all() { return {}; }
struct Range { std::size_t first; std::size_t last; };
inline Range range(std::size_t first, std::size_t last) { return {first, last}; }
inline TestRow view(TestMatrix &matrix, std::size_t row, All)
{ return matrix.row(row); }
inline std::span<const double> view(const TestMatrix &matrix, std::size_t row, All)
{ return matrix.row(row); }
inline TestRow view(TestMatrix &matrix, std::size_t row, Range columns)
{ return matrix.row(row).subspan(columns.first, columns.last - columns.first); }
inline std::span<const double> view(const TestMatrix &matrix, std::size_t row, Range columns)
{ return matrix.row(row).subspan(columns.first, columns.last - columns.first); }
inline auto view(const TestMatrix &matrix, Range rows, All)
{ return matrix.window(rows.first, rows.last); }
inline auto view(TestMatrix &matrix, Range rows, All)
{ return static_cast<const TestMatrix &>(matrix).window(rows.first, rows.last); }

namespace random {
inline std::mt19937_64 &engine()
{ static std::mt19937_64 value(0x5eed); return value; }
inline double normal_scalar(double mean = 0.0, double stddev = 1.0)
{ return std::normal_distribution<double>(mean, stddev)(engine()); }
inline double uniform_scalar(double lower = 0.0, double upper = 1.0)
{ return std::uniform_real_distribution<double>(lower, upper)(engine()); }
inline TestMatrix randn(std::initializer_list<std::size_t> shape,
                        double mean = 0.0, double stddev = 1.0)
{
  if (shape.size() != 2) throw std::invalid_argument("random matrix must be rank 2");
  const auto it = shape.begin();
  TestMatrix result(it[0], it[1]);
  std::normal_distribution<double> distribution(mean, stddev);
  for (double &value : result) value = distribution(engine());
  return result;
}
}  // namespace random

template <typename E, typename F> auto map(const E &input, F operation)
{
  using T = std::remove_cvref_t<decltype(operation(input[0]))>;
  std::vector<T> result(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) result[i] = operation(input[i]);
  return result;
}
template <typename L, typename R, typename F> auto zip(const L &left, const R &right, F operation)
{
  using T = std::remove_cvref_t<decltype(operation(left[0], right[0]))>;
  std::vector<T> result(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) result[i] = operation(left[i], right[i]);
  return result;
}
template <typename E> auto abs(const E &v) { return map(v, [](auto x){return std::abs(x);}); }
template <typename T> auto zeros(std::initializer_list<std::size_t> shape)
{ return std::vector<T>(*shape.begin(), T{}); }
template <typename E, typename T> auto full_like(const E &v, T value)
{ return std::vector<T>(v.size(), value); }
template <typename E> auto log1p(const E &v) { return map(v, [](auto x){return std::log1p(x);}); }
template <typename E> auto sqrt(const E &v) { return map(v, [](auto x){return std::sqrt(x);}); }
template <typename E> auto expm1(const E &v) { return map(v, [](auto x){return std::expm1(x);}); }
template <typename E, typename P> auto pow(const E &v, P p) { return map(v, [p](auto x){return std::pow(x,p);}); }
template <typename L, typename R> auto less(const L &a,const R &b){return zip(a,b,[](auto x,auto y){return static_cast<double>(x<y);});}
template <typename L, typename R> auto greater(const L &a,const R &b){return zip(a,b,[](auto x,auto y){return static_cast<double>(x>y);});}
template <typename E, typename S> auto maximum(const E &v,S s){return map(v,[s](auto x){return std::max(x,s);});}
template <typename E> auto isnan(const E &v){return map(v,[](auto x){return std::isnan(x);});}
template <typename E> bool any(const E &v){return std::any_of(v.begin(),v.end(),[](auto x){return static_cast<bool>(x);});}
template <typename M, typename A, typename B>
requires requires(const A&a,const B&b){a[0];b[0];}
auto where(const M&m,const A&a,const B&b)
{ std::vector<double> out(m.size()); for(std::size_t i=0;i<m.size();++i) out[i]=m[i]?a[i]:b[i]; return out; }
template <typename M, typename A, typename S> requires std::is_arithmetic_v<S>
auto where(const M&m,const A&a,S b)
{ std::vector<double> out(m.size()); for(std::size_t i=0;i<m.size();++i) out[i]=m[i]?a[i]:b; return out; }
template <typename M, typename S, typename B> requires std::is_arithmetic_v<S>
auto where(const M&m,S a,const B&b)
{ std::vector<double> out(m.size()); for(std::size_t i=0;i<m.size();++i) out[i]=m[i]?a:b[i]; return out; }
template <typename E> struct Scalar { double value; double operator()()const{return value;} };
template <typename E> auto nanmean(const E&v){double s=0;std::size_t n=0;for(auto x:v)if(!std::isnan(x)){s+=x;++n;}return Scalar<E>{n?s/n:std::numeric_limits<double>::quiet_NaN()};}
template <typename E> auto nanstd(const E&v){double m=nanmean(v)(),s=0;std::size_t n=0;for(auto x:v)if(!std::isnan(x)){s+=(x-m)*(x-m);++n;}return Scalar<E>{n?std::sqrt(s/n):std::numeric_limits<double>::quiet_NaN()};}

}  // namespace test_support

template <typename L, typename R> requires requires(const L&l,const R&r){l.size();r.size();l[0];r[0];}
auto operator+(const L&a,const R&b){return test_support::zip(a,b,[](auto x,auto y){return x+y;});}
template <typename L, typename R> requires requires(const L&l,const R&r){l.size();r.size();l[0];r[0];}
auto operator-(const L&a,const R&b){return test_support::zip(a,b,[](auto x,auto y){return x-y;});}
template <typename L, typename R> requires requires(const L&l,const R&r){l.size();r.size();l[0];r[0];}
auto operator*(const L&a,const R&b){return test_support::zip(a,b,[](auto x,auto y){return x*y;});}
template <typename L, typename R> requires requires(const L&l,const R&r){l.size();r.size();l[0];r[0];}
auto operator/(const L&a,const R&b){return test_support::zip(a,b,[](auto x,auto y){return x/y;});}
template <typename E, typename S>
requires (std::is_arithmetic_v<S> && requires(const E&e){e.size();e[0];})
auto operator-(const E&a,S b){return test_support::map(a,[b](auto x){return x-b;});}
template <typename E, typename S>
requires (std::is_arithmetic_v<S> && requires(const E&e){e.size();e[0];})
auto operator/(const E&a,S b){return test_support::map(a,[b](auto x){return x/b;});}
template <typename E> requires requires(const E&e){e.size();e[0];} auto operator-(const E&a){return test_support::map(a,[](auto x){return -x;});}
template <typename E> requires requires(const E&e){e.size();e[0];}
auto operator!(const E&a){return test_support::map(a,[](auto x){return !x;});}
