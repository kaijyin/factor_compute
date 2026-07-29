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

## 4. C++ Executor API

`BuildFactorGraph()` 编译表达式并返回不可变 `FactorGraph`。
`CreateExecutor()` 根据图、线程数和策略返回已经构建完成的执行器。
这是仅有的两个公开构建函数，不使用静态构建方法。

```cpp
#include "factor_tree/executor.h"
#include "factor_tree/factor_graph.h"

#include <span>
#include <vector>

auto graph = factor_compute::BuildFactorGraph(
    {"open", "close"}, {"open + close"});
auto executor = factor_compute::CreateExecutor(
    graph,
    factor_compute::ExecutorConfig{
        .init_args = factor_compute::InitArgs(3, 4),
    });

std::vector<double> open = {1, 2, 3};
std::vector<double> close = {10, 20, 30};
std::vector<double> result(3);

executor->SetInput({
    std::span<const double>(open),
    std::span<const double>(close),
});
executor->SetOutput({std::span<double>(result)});
executor->Execute();
```

每次 `Execute()` 计算一个截面，时序算子状态随调用推进一次。`Input` 和
`Output` 不拥有内存，底层数组必须至少存活到 `Execute()` 返回。
`thread_num` 是可同时执行的算子或因子子图上限；设为 1 时使用顺序执行器。

Executor 负责输入输出绑定、执行、日切生命周期、扩容和 checkpoint。
单因子多线程时自动选择节点级并行执行器，多因子多线程时自动选择子图执行器；
可通过 `ExecutorConfig::strategy` 显式覆盖。

## 5. 多因子 DAG

多个因子共享的中间表达式只创建和执行一次。nickname 中既可以使用
`@amount`，也可以直接使用字段名 `amount`。

```cpp
#include "factor_tree/factor_graph.h"

auto graph = factor_compute::BuildFactorGraph(
    {"amount", "volume"},
    {"ts_mean(vwap,5)", "ts_std(vwap,10)"},
    {{"vwap", "amount / volume"}});
```

输入列按照 `fields` 排列，输出列按照 `factor_expressions` 排列；每列包含
`stock_num` 个值。规范化后完全相同的重复因子表达式会在构图时被拒绝。

Python 使用同名的 `BuildFactorGraph`、`CreateExecutor` 和 Executor
方法；输入和输出通过 `SetInput`、`SetOutput` 绑定，`Execute` 不接受参数：

```python
config = factor_compute.ExecutorConfig()
config.init_args = factor_compute.InitArgs(3, 4)
graph = factor_compute.BuildFactorGraph(
    ["open", "close"], ["open + close"]
)
executor = factor_compute.CreateExecutor(graph, config)
result = np.empty((graph.GetFactorCount(), config.init_args.stock_num))
executor.SetInput([open, close])
executor.SetOutput(list(result))
executor.Execute()
```

## 6. Benchmark

```bash
# 参数依次为元素数量和迭代次数；省略时使用 1048576 和 20
./build_release/build/Release/benchmark/xtensor_bench [elements] [iterations]
```

该基准比较 xtensor 表达式、直接 xsimd 和相同编译选项下的直接循环，并在
计时前校验三种实现的计算结果。

Executor 对比基准：

```bash
# 参数依次为迭代次数、采样次数、预热次数、线程数、stock 数和 factor 数
./build_release/build/Release/benchmark/executor_bench \
  20 3 5 2 5000 1000 > executor_results.csv
```

该基准在相同图和输入上比较 sequential、parallel 与 subgraph
三种内部执行策略。输出每次 `Execute()` 的耗时、
每个输出值耗时以及相对顺序执行器的加速比。构图、内存分配、输入输出绑定和
子图划分不计入执行时间。

## 6. 测试

```bash
#运行所有系统测试
./run_all_test.sh
```
