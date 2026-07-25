#include "factor_graph.h"
#include "factor_tree.h"

#include <span>
#include <stdexcept>
#include <vector>

#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace factor_compute {
namespace py = pybind11;

PYBIND11_MODULE(factor_tree_py, m) {
  m.doc() = "Python bindings for the FactorTree library";

  // 全局设置 C++ stdout/stderr 重定向到 Python
  // 使用 add_ostream_redirect 在模块级别启用输出重定向
  py::add_ostream_redirect(m, "ostream_redirect");

  py::class_<ParsedExpression>(m, "ParsedExpression")
      .def_readonly("normalized_expression",
                    &ParsedExpression::normalized_expression)
      .def_readonly("fields", &ParsedExpression::fields);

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
      .def_static(
          "parse_expression", &FactorTree::ParseExpression,
          py::arg("expression"),
          "Parse an expression and return its normalized form and fields")
      .def("build", &FactorTree::Build, py::arg("expression"),
           py::arg("fields"),
           "Build one factor expression with ordered input fields")
      .def(
          "execute",
          [](FactorTree &self,
             const std::vector<
                 py::array_t<double, py::array::c_style | py::array::forcecast>>
                 &input_arrays) {
            std::vector<std::span<const double>> columns;
            columns.reserve(input_arrays.size());
            for (const auto &array : input_arrays) {
              const py::buffer_info info = array.request();
              if (info.ndim != 1) {
                throw std::invalid_argument("input columns must be 1-D");
              }
              columns.emplace_back(static_cast<const double *>(info.ptr),
                                   static_cast<size_t>(info.size));
            }

            py::array_t<double> output(
                static_cast<py::ssize_t>(self.GetOutputSize()));
            py::buffer_info output_info = output.request();
            self.SetInput(FactorTreeInput(std::move(columns)));
            self.SetOutput(FactorTreeOutput(
                std::span<double>(static_cast<double *>(output_info.ptr),
                                  static_cast<size_t>(output_info.size))));
            self.Execute();
            return output;
          },
          py::arg("input_columns"),
          "Execute ordered input columns and return one factor column")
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

  py::class_<FactorGraph>(m, "FactorGraph")
      .def(py::init<const InitArgs &>(), py::arg("init_args"),
           "Create a factor graph with initialization arguments")
      .def("build", &FactorGraph::Build, py::arg("fields"),
           py::arg("factor_expressions"), py::arg("nicknames") =
                                                  std::map<std::string,
                                                           std::string>{},
           "Build multiple factor expressions with shared subexpressions")
      .def(
          "execute",
          [](FactorGraph &self,
             const std::vector<
                 py::array_t<double, py::array::c_style | py::array::forcecast>>
                 &input_arrays) {
            std::vector<std::span<const double>> input_columns;
            input_columns.reserve(input_arrays.size());
            for (const auto &array : input_arrays) {
              const py::buffer_info info = array.request();
              if (info.ndim != 1) {
                throw std::invalid_argument("input columns must be 1-D");
              }
              input_columns.emplace_back(
                  static_cast<const double *>(info.ptr),
                  static_cast<size_t>(info.size));
            }

            const size_t column_size = self.GetOutputColumnSize();
            const size_t factor_count = self.GetFactorExpressions().size();
            py::array_t<double> output(
                {static_cast<py::ssize_t>(factor_count),
                 static_cast<py::ssize_t>(column_size)});
            py::buffer_info output_info = output.request();
            auto *output_data = static_cast<double *>(output_info.ptr);

            std::vector<std::span<double>> output_columns;
            output_columns.reserve(factor_count);
            for (size_t factor = 0; factor < factor_count; ++factor) {
              output_columns.emplace_back(output_data + factor * column_size,
                                          column_size);
            }

            self.SetInput(FactorGraphInput(std::move(input_columns)));
            self.SetOutput(FactorGraphOutput(std::move(output_columns)));
            self.Execute();
            return output;
          },
          py::arg("input_columns"),
          "Execute ordered input columns and return a factor-by-value array")
      .def_property_readonly("fields", &FactorGraph::GetFields,
                             "Ordered input field names")
      .def_property_readonly("factor_expressions",
                             &FactorGraph::GetFactorExpressions,
                             "Ordered factor expressions")
      .def("on_day_begin", &FactorGraph::OnDayBegin,
           "Called at the beginning of a trading day")
      .def("on_day_end", &FactorGraph::OnDayEnd,
           "Called at the end of a trading day")
      .def("save_checkpoint", &FactorGraph::SaveCheckpoint,
           py::arg("filename"), "Save the current state to a checkpoint file")
      .def("load_checkpoint", &FactorGraph::LoadCheckpoint,
           py::arg("filename"), "Load state from a checkpoint file");
}
} // namespace factor_compute
