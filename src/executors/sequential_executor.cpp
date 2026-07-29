#include "executors/sequential_executor.h"

#include <cassert>
#include <utility>

namespace factor_compute {
namespace {

using executors_internal::BindRuntimeOutputs;
using executors_internal::BuildRuntimeGraph;
using executors_internal::ExecuteRuntimeNode;
using executors_internal::ExpandRuntimeGraph;
using executors_internal::LoadRuntimeGraph;
using executors_internal::OnRuntimeDayBegin;
using executors_internal::OnRuntimeDayEnd;
using executors_internal::SaveRuntimeGraph;
using executors_internal::SetRuntimeInput;

}  // namespace

SequentialExecutor::SequentialExecutor(FactorGraphPtr graph,
                                       InitArgsPtr init_args) :
    Executor(std::move(graph), init_args),
    executor_init_args_(std::move(init_args))
{
}

SequentialExecutor::~SequentialExecutor() = default;

void SequentialExecutor::Build()
{
  runtime_graph_ = BuildRuntimeGraph(GetGraph(), executor_init_args_);
  built_ = true;
}

void SequentialExecutor::SetInput(const InputColumns &columns)
{
  assert(built_);
  SetRuntimeInput(runtime_graph_, columns);
}

void SequentialExecutor::SetOutput(const OutputColumns &columns)
{
  assert(built_);
  BindRuntimeOutputs(runtime_graph_, columns);
}

void SequentialExecutor::Execute()
{
  assert(built_);
  for (size_t index = 0; index < runtime_graph_.execution_nodes.size();
       ++index) {
    ExecuteRuntimeNode(runtime_graph_, index);
  }
}

void SequentialExecutor::OnDayBegin()
{
  assert(built_);
  OnRuntimeDayBegin(runtime_graph_);
}

void SequentialExecutor::OnDayEnd()
{
  assert(built_);
  OnRuntimeDayEnd(runtime_graph_);
}

void SequentialExecutor::SaveCheckpointToArchive(
    cereal::BinaryOutputArchive &archive) const
{
  SaveRuntimeGraph(runtime_graph_, archive);
}

void SequentialExecutor::LoadCheckpointFromArchive(
    cereal::BinaryInputArchive &archive)
{
  LoadRuntimeGraph(runtime_graph_, archive);
}

void SequentialExecutor::ExpandStockNumber(size_t stock_num)
{
  executor_init_args_->stock_num = stock_num;
  ExpandRuntimeGraph(runtime_graph_, stock_num);
}

}  // namespace factor_compute
