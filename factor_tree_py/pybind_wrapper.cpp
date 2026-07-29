#include <map>
#include <memory>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "executor.h"
#include "factor_graph.h"

namespace factor_compute {
namespace py = pybind11;
namespace {

using InputArray = py::array_t<double, py::array::c_style>;
using OutputArray = py::array_t<double, py::array::c_style>;

InputColumns MakeInputColumns(const std::vector<InputArray> &arrays)
{
  InputColumns columns;
  columns.reserve(arrays.size());
  for (const InputArray &array : arrays) {
    const py::buffer_info info = array.request();
    if (info.ndim != 1) {
      throw std::invalid_argument("input columns must be 1-D");
    }
    columns.emplace_back(static_cast<const double *>(info.ptr),
                         static_cast<size_t>(info.size));
  }
  return columns;
}

OutputColumns MakeOutputColumns(const std::vector<OutputArray> &arrays)
{
  OutputColumns columns;
  columns.reserve(arrays.size());
  for (const OutputArray &array : arrays) {
    const py::buffer_info info = array.request();
    if (info.ndim != 1) {
      throw std::invalid_argument("output columns must be 1-D");
    }
    columns.emplace_back(static_cast<double *>(info.ptr),
                         static_cast<size_t>(info.size));
  }
  return columns;
}

}  // namespace

PYBIND11_MODULE(factor_tree_py, module)
{
  module.doc() = "Python bindings for factor graph executors";

  py::class_<InitArgs>(module, "InitArgs")
      .def(py::init<>())
      .def(py::init<size_t>(), py::arg("stock_num"))
      .def(py::init<size_t, size_t>(), py::arg("stock_num"),
           py::arg("thread_num"))
      .def_readwrite("stock_num", &InitArgs::stock_num)
      .def_readwrite("thread_num", &InitArgs::thread_num)
      .def_readwrite("batch_per_day", &InitArgs::batch_per_day);

  py::enum_<ExecutorStrategy>(module, "ExecutorStrategy")
      .value("kAuto", ExecutorStrategy::kAuto)
      .value("kSequential", ExecutorStrategy::kSequential)
      .value("kParallel", ExecutorStrategy::kParallel)
      .value("kSubgraph", ExecutorStrategy::kSubgraph);

  py::class_<SubgraphPartitionOptions>(module, "SubgraphPartitionOptions")
      .def(py::init<>())
      .def_readwrite("partition_count",
                     &SubgraphPartitionOptions::partition_count)
      .def_readwrite("solver_time_limit_seconds",
                     &SubgraphPartitionOptions::solver_time_limit_seconds)
      .def_readwrite("solver_worker_count",
                     &SubgraphPartitionOptions::solver_worker_count);

  py::class_<ExecutorConfig>(module, "ExecutorConfig")
      .def(py::init<>())
      .def_readwrite("init_args", &ExecutorConfig::init_args)
      .def_readwrite("strategy", &ExecutorConfig::strategy)
      .def_readwrite("subgraph_partition_options",
                     &ExecutorConfig::subgraph_partition_options);

  py::class_<FactorGraph, std::shared_ptr<FactorGraph>>(module, "FactorGraph")
      .def("GetFields", &FactorGraph::GetFields)
      .def("GetFactorCount", &FactorGraph::GetFactorCount)
      .def("GetNodeCount", &FactorGraph::GetNodeCount)
      .def("GetFactorExpressions", &FactorGraph::GetFactorExpressions);

  module.def(
      "BuildFactorGraph",
      [](const std::vector<std::string> &fields,
         const std::vector<std::string> &factor_expressions,
         const std::map<std::string, std::string> &nicknames)
      { return BuildFactorGraph(fields, factor_expressions, nicknames); },
      py::arg("fields"), py::arg("factor_expressions"),
      py::arg("nicknames") = std::map<std::string, std::string>{});

  module.def(
      "CreateExecutor",
      [](const std::shared_ptr<FactorGraph> &graph,
         const ExecutorConfig &config)
      { return CreateExecutor(graph, config); },
      py::arg("graph"), py::arg("config"));

  py::class_<Executor>(module, "Executor")
      .def(
          "SetInput", [](Executor &self, const std::vector<InputArray> &arrays)
          { self.SetInput(MakeInputColumns(arrays)); }, py::arg("columns"),
          py::keep_alive<1, 2>())
      .def(
          "SetOutput",
          [](Executor &self, const std::vector<OutputArray> &arrays)
          { self.SetOutput(MakeOutputColumns(arrays)); }, py::arg("columns"),
          py::keep_alive<1, 2>())
      .def(
          "Execute",
          [](Executor &self, const std::vector<InputArray> &input_arrays)
          {
            const InputColumns input_columns = MakeInputColumns(input_arrays);
            const size_t column_size = self.GetOutputColumnSize();
            const size_t factor_count = self.GetGraph().GetFactorCount();
            py::array_t<double> output({static_cast<py::ssize_t>(factor_count),
                                        static_cast<py::ssize_t>(column_size)});
            py::buffer_info output_info = output.request();
            auto *output_data = static_cast<double *>(output_info.ptr);

            OutputColumns output_columns;
            output_columns.reserve(factor_count);
            for (size_t factor = 0; factor < factor_count; ++factor) {
              output_columns.emplace_back(output_data + factor * column_size,
                                          column_size);
            }

            self.SetInput(input_columns);
            self.SetOutput(output_columns);
            self.Execute();
            return output;
          },
          py::arg("input_columns"))
      .def("OnDayBegin", &Executor::OnDayBegin)
      .def("OnDayEnd", &Executor::OnDayEnd)
      .def("SaveCheckpoint",
           [](const Executor &self, const std::string &filepath)
           { self.SaveCheckpoint(filepath); })
      .def("LoadCheckpoint", [](Executor &self, const std::string &filepath)
           { self.LoadCheckpoint(filepath); })
      .def("ExpandStockNumber", &Executor::ExpandStockNumber)
      .def("GetOutputColumnSize", &Executor::GetOutputColumnSize)
      .def("GetOutputSize", &Executor::GetOutputSize)
      .def("GetFields", &Executor::GetFields)
      .def("GetFactorExpressions", &Executor::GetFactorExpressions)
      .def("GetGraph", &Executor::GetGraph,
           py::return_value_policy::reference_internal);
}

}  // namespace factor_compute
