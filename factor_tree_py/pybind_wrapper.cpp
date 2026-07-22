#include "factortree.h"
#include <memory>
#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace factor_tree {
namespace py = pybind11;

// 将xtensor转换为numpy数组
template <typename T>
py::array_t<T> xtensor_to_numpy(const xt::xtensor<T, 1> &tensor) {
  // 创建numpy数组，使用完整的构造函数参数
  size_t size = tensor.shape()[0];
  std::vector<size_t> shape = {size};
  std::vector<size_t> strides = {sizeof(T)};

  // 分配新的内存并复制数据
  T *data = new T[size];
  std::copy(tensor.begin(), tensor.end(), data);

  // 创建numpy数组，让numpy管理内存
  py::capsule free_when_done(
      data, [](void *f) { delete[] reinterpret_cast<T *>(f); });

  return py::array_t<T>(shape, strides, data, free_when_done);
}

// 将numpy数组转换为xtensor
template <typename T>
xt::xtensor<T, 1> numpy_to_xtensor(const py::array_t<T> &array) {
  py::buffer_info info = array.request();
  xt::xtensor<T, 1> tensor = xt::empty<T>({info.shape[0]});
  std::memcpy(tensor.data(), info.ptr, sizeof(T) * info.shape[0]);
  return tensor;
}

// 将xtensor指针转换为numpy数组
template <typename T>
py::array_t<T>
xtensorptr_to_numpy(const std::shared_ptr<xt::xtensor<T, 1>> &tensor) {
  if (!tensor) {
    throw std::runtime_error(
        "Cannot convert null xtensor pointer to numpy array");
  }

  // 创建numpy数组，使用完整的构造函数参数
  size_t size = tensor->shape()[0];
  std::vector<size_t> shape = {size};
  std::vector<size_t> strides = {sizeof(T)};

  // 分配新的内存并复制数据
  T *data = new T[size];
  std::copy(tensor->begin(), tensor->end(), data);

  // 创建numpy数组，让numpy管理内存
  py::capsule free_when_done(
      data, [](void *f) { delete[] reinterpret_cast<T *>(f); });

  py::array_t<T> numpy_array(shape, strides, data, free_when_done);

  return numpy_array;
}

// 将numpy数组转换为xtensor指针
template <typename T>
std::shared_ptr<xt::xtensor<T, 1>>
numpy_to_xtensorptr(const py::array_t<T> &array) {
  py::buffer_info info = array.request();

  // 创建xtensor的shared_ptr
  auto tensor_ptr =
      std::make_shared<xt::xtensor<T, 1>>(xt::empty<T>({info.shape[0]}));

  // 复制数据
  std::memcpy(tensor_ptr->data(), info.ptr, sizeof(T) * info.shape[0]);

  return tensor_ptr;
}

PYBIND11_MODULE(factor_tree_py, m) {
  m.doc() = "Python bindings for FactorTree library";

  // 全局设置 C++ stdout/stderr 重定向到 Python
  // 使用 add_ostream_redirect 在模块级别启用输出重定向
  py::add_ostream_redirect(m, "ostream_redirect");

  // 定义InitArgs类
  py::class_<InitArgs>(m, "InitArgs")
      .def(py::init<>(), "Default constructor")
      .def(py::init<size_t>(), py::arg("stock_num"),
           "Constructor with stock_num parameter")
      .def(py::init<size_t, size_t, size_t>(), py::arg("stock_num"),
           py::arg("batch_size"), py::arg("thread_num") = 1,
           "Constructor with stock_num, batch_size and thread_num")
      .def_readwrite("stock_num", &InitArgs::stock_num,
                     "Number of stocks to process")
      .def_property(
          "nstock", [](const InitArgs &args) { return args.stock_num; },
          [](InitArgs &args, size_t value) { args.stock_num = value; },
          "Deprecated alias for stock_num")
      .def_readwrite("batch_size", &InitArgs::batch_size,
                     "Cross-sections processed by one Execute call")
      .def_readwrite("thread_num", &InitArgs::thread_num,
                     "Configured worker thread count")
      .def_readwrite("batch_per_day", &InitArgs::batch_per_day,
                     "Number of intraday slots used by ad operators");

  // 定义FactorTree类
  py::class_<FactorTree>(m, "FactorTree")
      .def(py::init<size_t>(), py::arg("nstock"),
           "Create a factor tree with specified number of stocks")
      .def(py::init<const InitArgs &>(), py::arg("init_args"),
           "Create a factor tree with initialization arguments")
      .def(py::init<const std::string &, const InitArgs &>(),
           py::arg("expression"), py::arg("init_args"),
           "Create a factor tree with expression and initialization arguments")
      .def_static("parse_expression", &FactorTree::ParseExpression,
                  py::arg("expression"),
                  "Parse an expression and return its standardized form")
      .def_static(
          "get_input_names", &FactorTree::GetInputNames, py::arg("expression"),
          "Get names of input variables used in an expression without @ prefix")
      .def("build", &FactorTree::Build, py::arg("expression"),
           py::arg("fields"),
           "Build one factor expression with ordered input fields")
      .def("create_tree", &FactorTree::CreateTree, py::arg("expression"),
           "Create a calculation tree from the given expression. "
           "Example: \"ts_mean(@open, 5)\"")
      .def(
          "update",
          [](FactorTree &self, const py::dict &data_dict) {
            // 将Python字典转换为C++的unordered_map，并处理numpy数组为指针形式
            std::unordered_map<std::string, ColumnPtr> input_data;
            for (auto item : data_dict) {
              std::string key = py::cast<std::string>(item.first);
              py::array_t<double> array =
                  py::cast<py::array_t<double>>(item.second);
              input_data.emplace(key, numpy_to_xtensorptr<double>(array));
            }
            // 调用使用指针的Update方法
            auto result_ptr = self.Update(input_data);
            // 将xtensor指针结果转换为numpy数组返回
            return xtensorptr_to_numpy<double>(result_ptr);
          },
          py::arg("data"),
          "Update with new data and return the calculation result. "
          "data: Dict[str, numpy.ndarray] - Keys are variable names, values "
          "are stock data arrays")
      .def("to_string", &FactorTree::ToString,
           "Get the string representation of the tree")
      .def("on_day_begin", &FactorTree::OnDayBegin,
           "Called at the beginning of a trading day")
      .def("on_day_end", &FactorTree::OnDayEnd,
           "Called at the end of a trading day")
      .def("save_checkpoint", &FactorTree::SaveCheckpoint, py::arg("filename"),
           "Save the current state to a checkpoint file")
      .def("load_checkpoint", &FactorTree::LoadCheckpoint, py::arg("filename"),
           "Load state from a checkpoint file");
}
} // namespace factor_tree
