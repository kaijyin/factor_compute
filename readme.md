# Factor Tree

Factor Tree 是一个高性能因子计算库，支持通过表达式构建多种金融时间序列计算。本项目同时提供 C++ 和 Python 接口。

## 1. 编译

```bash
# 首次使用时安装 Conan 2
pip install "conan>=2"
# build.sh 会在缺少默认 profile 时自动执行 conan profile detect

# 默认使用 Release 模式编译
./build.sh

# debug 模式编译
./build.sh --debug

# 清理构建目录并重新编译
# 如果修改后需要安装库到系统，最好是clean编译，这样会保证安装的是最新的库
./build.sh --clean

```

`build.sh` 会先根据 `conanfile.py` 安装 cereal、xtensor/xtl、GoogleTest
和 pybind11，再调用 CMake 编译；仓库不再内置第三方源码。

## 2. 安装

```bash
# 系统级安装（需要 sudo 权限）
./install.sh
```
_安装脚本会：_

_将 C++ 库文件安装到系统库目录_

_将头文件安装到系统包含目录_

_将 Python 模块安装到 Python 的 site-packages 目录_

_更新动态链接器缓存_

## 3.demo

### c++
```bash
# 进入演示目录
cd demo
# 编译 C++ 演示程序
g++ -std=c++20 -o demo demo.cpp -lFactorTree
# 运行演示
./demo
```
### python
```bash
# 进入演示目录
cd demo
# 运行 Python 演示程序
python demo.py
```

## 4. C++ span API

`Input` 按 `Build()` 的字段顺序保存列，每列长度为 `stock_num`。
`FactorTree` 当前只计算一个因子，因此 `Output` 是一个相同长度的
`std::span<double>`。

```cpp
#include "factor_tree/factor_tree.h"

#include <span>
#include <vector>

factor_compute::InitArgs args(3, 4);
factor_compute::FactorTree tree(args);
tree.Build("@open + @close", {"open", "close"});

std::vector<double> open = {1, 2, 3};
std::vector<double> close = {10, 20, 30};
std::vector<double> result(3);

tree.SetInput(factor_compute::FactorTreeInput({
    std::span<const double>(open),
    std::span<const double>(close),
}));
tree.SetOutput(factor_compute::FactorTreeOutput(std::span<double>(result)));
tree.Execute();
```

每次 `Execute()` 计算一个截面，时序算子状态随调用推进一次。`Input` 和
`Output` 不拥有内存，底层数组必须至少存活到 `Execute()` 返回。
`thread_num` 是可同时执行的算子或因子子图上限；设为 1 时使用顺序执行器。

`FactorTree::Build()` 和 `FactorGraph::Build()` 生成逻辑 DAG，并把它交给
`Executor::Build()`。执行器保存节点依赖并生成执行计划；算子本身只保存输入
绑定、输出绑定和自身计算状态，不保存子节点。节点输出缓存和结果 span 由
Executor 持有并管理。`FactorTree::ToString()` 也由逻辑 DAG 递归生成，不
依赖运行时算子。

## 5. FactorGraph

`FactorGraph` 可以一次构建并执行多个因子，相同的中间表达式只会创建和执行
一次。nickname 中既可以使用 `@amount`，也可以直接使用字段名 `amount`。

```cpp
#include "factor_tree/factor_graph.h"

factor_compute::FactorGraph graph(args);
graph.Build(
    {"amount", "volume"},
    {"ts_mean(vwap,5)", "ts_std(vwap,10)"},
    {{"vwap", "amount / volume"}});
```

`FactorGraphInput` 和 `FactorGraphOutput` 都按列接收 span 数组。输入列按照
`fields` 排列，输出列按照 `factor_expressions` 排列；每列包含
`stock_num` 个值。`SetOutput()` 会将每个根算子的输出缓存直接绑定到对应
输出列，`Execute()` 不会再统一复制因子结果。规范化后完全相同的重复因子
表达式会在 `Build()` 时被拒绝。

## 6. Benchmark

```bash
# 参数依次为元素数量和迭代次数；省略时使用 1048576 和 20
./build_release/build/Release/benchmark/xtensor_bench [elements] [iterations]
```

该基准比较 xtensor 表达式、直接 xsimd 和相同编译选项下的直接循环，并在
计时前校验三种实现的计算结果。

FactorTree 执行性能基准：

```bash
# 参数依次为股票数、迭代次数、采样次数和预热次数
./build_release/build/Release/benchmark/performance_bench \
  [stock_num] [iterations] [samples] [warmup_iterations]
```

该基准比较连续矩阵、固定独立列和每次重新分配独立列三种输入内存模式，
覆盖 1 个和 5 个同类算子节点，以及 15 个混合算子节点的表达式。输出纯
`Execute()` 耗时、单股票平均耗时、动态内存准备耗时和执行吞吐量。固定矩阵
 和固定列模式的内存准备耗时记为 0。

Executor 对比基准：

```bash
# 参数依次为迭代次数、采样次数、预热次数、线程数、stock 数和 factor 数
./build_release/build/Release/benchmark/executor_bench \
  20 3 5 2 5000 1000 > executor_results.csv
```

该基准在相同 DAG 和输入上比较 `SequentialExecutor`、
`ParallelExecutor` 与 `SubgraphExecutor`。输出每次 `Execute()` 的耗时、
每个输出值耗时以及相对顺序执行器的加速比。构图、内存分配、输入输出绑定和
子图划分不计入执行时间。

## 6. 测试

```bash
#运行所有系统测试
./run_all_test.sh
```
