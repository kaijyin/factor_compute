#pragma once
#include <cereal/archives/binary.hpp>
#include <cereal/types/memory.hpp>
#include <cstdlib>
#include <memory>
#include <typeinfo>
#include <xtensor/xarray.hpp>
#include <xtensor/xio.hpp>
#include <xtensor/xtensor.hpp>

class Checkpoint {
private:
  enum class ArchiveType { None, BinaryOutput, BinaryInput };

  union ArchiveData {
    std::shared_ptr<cereal::BinaryOutputArchive> output_archive;
    std::shared_ptr<cereal::BinaryInputArchive> input_archive;

    ArchiveData() {}  // union需要默认构造函数
    ~ArchiveData() {}  // union不能有非平凡析构函数
  };

  ArchiveData ar_data_;
  ArchiveType ar_type_;

  void cleanup()
  {
    switch (ar_type_) {
      case ArchiveType::BinaryOutput:
        ar_data_.output_archive.~shared_ptr();
        break;
      case ArchiveType::BinaryInput:
        ar_data_.input_archive.~shared_ptr();
        break;
      case ArchiveType::None:
        break;
    }
    ar_type_ = ArchiveType::None;
  }

public:
  Checkpoint() : ar_type_(ArchiveType::None) {}

  ~Checkpoint() { cleanup(); }

  // 拷贝构造函数
  Checkpoint(const Checkpoint &other) : ar_type_(other.ar_type_)
  {
    switch (ar_type_) {
      case ArchiveType::BinaryOutput:
        new (&ar_data_.output_archive)
            std::shared_ptr<cereal::BinaryOutputArchive>(
                other.ar_data_.output_archive);
        break;
      case ArchiveType::BinaryInput:
        new (&ar_data_.input_archive)
            std::shared_ptr<cereal::BinaryInputArchive>(
                other.ar_data_.input_archive);
        break;
      case ArchiveType::None:
        break;
    }
  }

  // 赋值操作符
  Checkpoint &operator=(const Checkpoint &other)
  {
    if (this != &other) {
      cleanup();
      ar_type_ = other.ar_type_;
      switch (ar_type_) {
        case ArchiveType::BinaryOutput:
          new (&ar_data_.output_archive)
              std::shared_ptr<cereal::BinaryOutputArchive>(
                  other.ar_data_.output_archive);
          break;
        case ArchiveType::BinaryInput:
          new (&ar_data_.input_archive)
              std::shared_ptr<cereal::BinaryInputArchive>(
                  other.ar_data_.input_archive);
          break;
        case ArchiveType::None:
          break;
      }
    }
    return *this;
  }

  template <typename T>
  void set_archive(const T &value)
  {
    cleanup();
    if (std::is_same<T, std::shared_ptr<cereal::BinaryOutputArchive>>::value) {
      ar_type_ = ArchiveType::BinaryOutput;
      new (&ar_data_.output_archive)
          std::shared_ptr<cereal::BinaryOutputArchive>(
              reinterpret_cast<
                  const std::shared_ptr<cereal::BinaryOutputArchive> &>(value));
    } else if (std::is_same<
                   T, std::shared_ptr<cereal::BinaryInputArchive>>::value) {
      ar_type_ = ArchiveType::BinaryInput;
      new (&ar_data_.input_archive) std::shared_ptr<cereal::BinaryInputArchive>(
          reinterpret_cast<const std::shared_ptr<cereal::BinaryInputArchive> &>(
              value));
    }
  }

  template <typename T>
  T get_archive() const
  {
    if (std::is_same<T, std::shared_ptr<cereal::BinaryOutputArchive>>::value) {
      if (ar_type_ != ArchiveType::BinaryOutput) {
        std::exit(EXIT_FAILURE);
      }
      return reinterpret_cast<const T &>(ar_data_.output_archive);
    } else if (std::is_same<
                   T, std::shared_ptr<cereal::BinaryInputArchive>>::value) {
      if (ar_type_ != ArchiveType::BinaryInput) {
        std::exit(EXIT_FAILURE);
      }
      return reinterpret_cast<const T &>(ar_data_.input_archive);
    }
    std::exit(EXIT_FAILURE);
  }

  bool isSameType(const std::type_info &type) const
  {
    if (type == typeid(std::shared_ptr<cereal::BinaryOutputArchive>)) {
      return ar_type_ == ArchiveType::BinaryOutput;
    } else if (type == typeid(std::shared_ptr<cereal::BinaryInputArchive>)) {
      return ar_type_ == ArchiveType::BinaryInput;
    }
    return false;
  }

  template <class Object>
  void ar(Object &obj)
  {
    switch (ar_type_) {
      case ArchiveType::BinaryOutput:
        (*ar_data_.output_archive)(obj);
        break;
      case ArchiveType::BinaryInput:
        (*ar_data_.input_archive)(obj);
        break;
      case ArchiveType::None:
        std::exit(EXIT_FAILURE);
        break;
    }
  }
};
