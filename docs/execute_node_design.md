# 基于 ExecNode 的扁平化执行计划设计

## 1. 背景

当前 `FactorTree` 在 `Build()` 阶段把表达式构造成由
`BaseOperator` 派生对象组成的计算树，在 `Update()` 阶段从根节点调用
`GetResult()`，递归拉取子节点结果。

该实现具有以下优点：

- 算子封装完整，表达式构建和状态管理直观。
- CRTP 允许具体算子的 `Update()` 在对应 `GetResult()` 模板中内联。
- `RequestIdx` 缓存可以避免共享子表达式在同一批次内重复计算。
- checkpoint、日界处理和股票池扩容都由算子对象负责。

但递归执行路径还包含一些与实际数值计算无关的工作：

- 通过 `BaseOperator` 进行虚函数调用和递归跳转。
- 每个节点都检查 `RequestIdx` 缓存。
- 频繁复制 `shared_ptr<Column>`，更新引用计数。
- 二元和三元算子在执行时构造临时 `vector<ColumnPtr>`。
- 构造临时 `OpInput` 和 `OpOutput` 包装对象。
- 对象分散分配，拓扑相邻节点在内存中不一定相邻。

本设计在保留现有表达式和算子体系的基础上，增加一个构建后生成的
`ExecutionPlan`。实时执行不再递归访问计算树，而是顺序遍历拓扑排序后的
`ExecNode` 数组。

## 2. 目标

### 2.1 主要目标

1. 每次 `Update()` 中，每个需要计算的算子节点只执行一次。
2. 使用连续的拓扑执行序列替代递归 pull 执行。
3. 消除热路径中的临时容器分配和不必要的 `shared_ptr` 拷贝。
4. 将构建期对象模型与运行期执行模型分离。
5. 保持现有因子计算结果、状态更新顺序和 checkpoint 行为不变。
6. 为后续 buffer 复用、算子融合和子图并行提供稳定的执行表示。

### 2.2 非目标

第一阶段不处理以下事项：

- 不删除 `BaseOperator` 和现有具体算子类。
- 不修改表达式语法和算子注册方式。
- 不改变公开的 `FactorTree::Update()` 接口。
- 不在同一个 `ExecutionPlan` 内并行执行节点。
- 不立即实现中间 buffer 生命周期复用。
- 不立即融合多个数学算子。

## 3. 核心判断

扁平化执行的收益主要来自执行结构变化，而不是把虚函数替换成
`std::function`。

`std::function` 同样使用类型擦除和间接调用，捕获对象较大时还可能在构建
执行计划时分配内存。它不会天然比虚函数快，也不利于保持 `ExecNode` 紧凑。

推荐使用普通函数指针加 `void* state`：

```cpp
using KernelFn = void (*)(
    void* state,
    const Column* const* inputs,
    size_t input_count,
    Column* output);
```

函数指针仍是间接调用，但具有以下优势：

- 表示紧凑，复制成本固定。
- 不涉及 `std::function` 的类型擦除对象和小对象优化规则。
- 可以由模板生成适配函数，在适配函数内部恢复具体算子类型。
- 执行计划可以连续存放，便于 CPU 缓存和预取。

## 4. 总体架构

```text
expression
    |
    v
现有解析器和算子工厂
    |
    v
BaseOperator 对象图
    |
    | ExecutionPlanBuilder
    v
拓扑排序后的 vector<ExecNode>
    |
    | FactorTree::Update()
    v
顺序执行各节点 KernelFn
```

系统拆分为两个层次。

### 4.1 构建层

构建层继续使用现有 `BaseOperator` 对象，负责：

- 表达式解析和规范化。
- 算子类型检查及参数解析。
- 时序状态和窗口状态创建。
- `ToString()` 和算子元数据。
- checkpoint 序列化与反序列化。
- `OnDayBegin()`、`OnDayEnd()` 和股票池扩容。

### 4.2 执行层

执行层由 `ExecutionPlan` 负责，只保存运行一批数据所需的信息：

- 已经排好拓扑序的计算节点。
- 节点输入和输出的 `BufferId`。
- 算子状态地址。
- 对应具体算子的 kernel 函数指针。
- 输入字段名到输入 buffer 的映射。
- 根节点输出 buffer。

第一阶段中，对象图的生命周期必须覆盖 `ExecutionPlan`，因此 `ExecNode` 可以
非拥有地保存具体算子对象地址。

## 5. 数据结构

### 5.1 标识类型

```cpp
using NodeId = uint32_t;
using BufferId = uint32_t;

inline constexpr BufferId kInvalidBufferId =
    std::numeric_limits<BufferId>::max();
```

节点编号和 buffer 编号分开。未来多个节点可以通过生命周期分析复用同一个
buffer，因此不能假设 `NodeId == BufferId`。

### 5.2 ExecNode

当前算子最多有三个输入，可以使用固定容量数组，避免执行期间分配容器：

```cpp
using KernelFn = void (*)(
    void* state,
    const Column* const* inputs,
    size_t input_count,
    Column* output);

struct ExecNode {
  KernelFn kernel = nullptr;
  void* state = nullptr;

  std::array<BufferId, 3> inputs{
      kInvalidBufferId,
      kInvalidBufferId,
      kInvalidBufferId,
  };
  uint8_t input_count = 0;
  BufferId output = kInvalidBufferId;

  NodeId node_id = 0;
  OperatorType type = OperatorType::Data;
};
```

`state` 指向构建层创建的具体算子对象或独立状态对象。`ExecNode` 不负责释放
该地址。

`node_id` 和 `type` 不一定是最终热路径必需字段，但第一阶段保留它们有利于
错误定位、profiling 和结果比对。确认不需要后可以放到单独的调试元数据中。

### 5.3 BufferSlot

输入字段需要在每次 `Update()` 时重新绑定，而中间结果通常使用预分配
`Column`。因此 buffer 表需要同时支持拥有和非拥有数据：

```cpp
struct BufferSlot {
  ColumnPtr owner;
  Column* data = nullptr;
};
```

中间结果：

```cpp
slot.owner = std::make_shared<Column>(
    xt::xtensor<double, 1>::from_shape({nstock}));
slot.data = slot.owner.get();
```

输入字段绑定：

```cpp
slot.owner = input_column;
slot.data = input_column.get();
```

输入绑定会产生一次 `shared_ptr` 赋值，但不会在每个算子节点中重复复制。

### 5.4 ExecutionPlan

```cpp
class ExecutionPlan {
 public:
  void BindInput(
      const std::string& field_name,
      const ColumnPtr& input);

  ColumnPtr Execute();

 private:
  std::vector<ExecNode> nodes_;
  std::vector<BufferSlot> buffers_;
  std::unordered_map<std::string, BufferId> input_buffers_;
  BufferId output_buffer_ = kInvalidBufferId;

  // 保证 ExecNode::state 在执行计划生命周期内有效。
  std::vector<OperatorPtr> operator_owners_;
};
```

如果 `FactorTree` 继续拥有完整对象图，`operator_owners_` 可以暂时省略；但必须
明确 `ExecutionPlan` 不能比 `root_` 和其他算子对象活得更久。独立持有所有
算子更容易保证共享子图不会因根节点关系变化而提前释放。

## 6. Kernel 适配

### 6.1 推荐的最终接口

具体算子的数值部分应逐步改造成不依赖 `OpInput`、`OpOutput` 和
`shared_ptr` 的局部接口。例如二元算子：

```cpp
class AddOp {
 public:
  void Compute(
      const Column& left,
      const Column& right,
      Column& output) {
    output = left + right;
  }
};
```

模板适配函数负责从通用执行接口恢复具体类型：

```cpp
template <typename Op>
void ExecuteBinary(
    void* state,
    const Column* const* inputs,
    size_t input_count,
    Column* output) {
  assert(state != nullptr);
  assert(input_count == 2);
  assert(inputs[0] != nullptr);
  assert(inputs[1] != nullptr);
  assert(output != nullptr);

  static_cast<Op*>(state)->Compute(
      *inputs[0], *inputs[1], *output);
}
```

时序算子的状态仍然属于具体算子对象：

```cpp
class TsMeanOp {
 public:
  void Compute(const Column& input, Column& output) {
    // 更新当前实例持有的 RingBuffer、sum 和 count。
  }
};
```

因此扁平化执行不会改变时序状态的存放方式和更新顺序。

### 6.2 第一阶段兼容方式

为了降低一次性迁移风险，可以先为现有算子增加非虚的局部执行入口，在内部
继续调用原来的 `Update()`。此时即使仍然构造少量兼容包装对象，也已经可以
验证：

- 拓扑序是否正确。
- 每个节点是否只执行一次。
- 状态更新顺序是否与递归实现一致。
- 共享子表达式是否得到正确复用。

在结果一致后，再逐类移除 `OpInput`、`OpOutput` 和执行期 `shared_ptr` 拷贝。

## 7. 执行流程

### 7.1 构建执行计划

`Build()` 完成现有对象图构建后，调用 `ExecutionPlanBuilder`：

1. 从根节点遍历全部依赖节点。
2. 使用 `OperatorId` 或对象地址对节点去重。
3. 检查依赖关系不存在环。
4. 生成后序遍历或使用 Kahn 算法得到拓扑序。
5. 为输入节点、常量节点和计算节点分配 `BufferId`。
6. 为每个计算节点选择对应的 `KernelFn`。
7. 生成连续的 `vector<ExecNode>`。
8. 保存字段名到输入 buffer 的映射和根输出 buffer。

生成后的 `nodes_` 必须满足：任意节点的所有输入 buffer 都已经由输入绑定、
常量初始化或更早的节点产生。

### 7.2 每批数据执行

```cpp
ColumnPtr ExecutionPlan::Execute() {
  std::array<const Column*, 3> inputs{};

  for (const ExecNode& node : nodes_) {
    for (size_t i = 0; i < node.input_count; ++i) {
      inputs[i] = buffers_[node.inputs[i]].data;
    }

    Column* output = buffers_[node.output].data;
    node.kernel(
        node.state,
        inputs.data(),
        node.input_count,
        output);
  }

  return buffers_[output_buffer_].owner;
}
```

这里的 `std::array` 在栈上创建，不产生堆分配。进一步优化时可以让
`KernelFn` 直接接收 `ExecutionContext` 和 `ExecNode`，省略每次复制输入
指针；是否值得需要用基准测试决定。

### 7.3 FactorTree::Update

公开接口保持不变：

```cpp
ColumnPtr FactorTree::Update(
    const std::unordered_map<std::string, ColumnPtr>& data) {
  for (const auto& [field_name, column] : data) {
    execution_plan_->BindInput(field_name, column);
  }
  return execution_plan_->Execute();
}
```

当执行计划保证每个节点只出现一次后，热路径不再需要 `next_req_idx_` 和
`GetOpCacheIdx()`。迁移期间可以保留这些字段用于新旧执行器结果比对，确认
稳定后再删除。

## 8. 特殊节点处理

### 8.1 DataOp

`DataOp` 不进入计算节点序列，只在 `input_buffers_` 中占用一个 buffer slot。
每次 `Update()` 将调用方传入的 `ColumnPtr` 绑定到该 slot。

需要明确缺失输入字段的行为。推荐每次执行前验证全部必需字段均已绑定，避免
无意中复用上一批输入。

### 8.2 ConstantOp

`ConstantOp` 在构建执行计划时初始化一次 buffer，不进入每批计算序列。股票池
扩容后必须重新调整常量 buffer 大小并填充值。

### 8.3 Stateful Operator

时序算子和日内聚合算子的状态地址存放在 `ExecNode::state` 中，每批执行时只
更新一次。拓扑计划必须保证共享的状态节点只生成一个 `ExecNode`。

checkpoint 仍然序列化构建层算子对象，因此 `ExecNode::state` 指向的必须是同一
个状态实例，不能另外复制一份状态。

### 8.4 Combined Operator

组合算子应在构建执行计划前展开为其内部真实算子图。`GeneralCombOp` 自身不
产生额外的执行节点，根 buffer 直接映射到内部表达式根节点的 buffer。

## 9. 生命周期和所有权

必须满足以下销毁顺序：

```text
停止执行
  -> 销毁 ExecutionPlan
  -> 销毁 BaseOperator 对象图和状态
```

如果 `ExecutionPlan` 自己持有 `operator_owners_`，则它在销毁 `nodes_` 后释放
算子对象。`ExecNode` 中只允许保存非拥有指针，不能单独 `delete state`。

输入 `ColumnPtr` 的所有权由对应 `BufferSlot::owner` 持有，保证一次
`Execute()` 期间输入地址稳定。调用方下一次更新输入不会影响已经完成的计算。

当前 `Update()` 返回 `ColumnPtr`，因此输出 buffer 不能在下一次更新前被释放。
如果调用方需要长期保存历史结果，需要自行复制；是否允许下一次 `Update()`
覆盖同一个输出 buffer，应作为公开接口契约说明。

## 10. 日界、checkpoint 和扩容

第一阶段只替换高频 `Update()` 路径：

- `OnDayBegin()` 和 `OnDayEnd()` 继续调用现有对象树。
- `SaveCheckpoint()` 和 `LoadCheckpoint()` 继续使用现有 cereal 实现。
- `ExpandStockNumber()` 继续由现有对象树更新状态。
- 完成扩容或加载 checkpoint 后，刷新 `BufferSlot::data` 地址。

不能同时从根节点递归调用生命周期方法，又在拓扑计划中逐节点调用同一方法，
否则共享节点或子节点可能被处理多次。

后续如果要将生命周期操作也扁平化，需要为算子增加只处理本地状态、不递归
访问子节点的接口，然后按照唯一节点序列逐个调用。

## 11. 错误处理

执行计划构建阶段应检查：

- 节点 ID 和 buffer ID 是否有效。
- 每个计算节点是否有对应 kernel。
- 输入数量是否符合算子要求。
- 拓扑序是否覆盖所有可达节点。
- 是否存在环或未解析依赖。
- 根节点是否具有有效输出 buffer。

实时执行阶段不应依赖异常处理正常控制流程。可以在 Debug 构建中保留完整
检查，在 Release 构建中只保留会导致越界或数据损坏的必要检查。

如果 kernel 抛出异常，`ExecutionPlan::Execute()` 可以补充 `node_id`、算子类型
和表达式等上下文后重新抛出，便于定位具体失败节点。

## 12. 性能预期

虚函数或函数指针本身通常只占很小一部分时间。预期收益主要来自：

1. 消除递归遍历和重复缓存检查。
2. 消除二元、三元节点的临时 `vector`。
3. 减少 `shared_ptr` 引用计数更新。
4. 提高执行节点和元数据的内存局部性。
5. 为后续 buffer 复用和算子融合提供基础。

对于 `ts_rank`、截面排序、相关系数等重算子，调度优化占比可能很低；对于短
数学表达式和较小 `nstock`，调度开销占比会更明显。

数学算子链的主要瓶颈通常是中间数组的读写。例如：

```text
relu(add(@a, multiply(@b, @c)))
```

扁平化后仍然会写入多个中间 buffer。后续可以把连续、无共享、无状态的逐元素
算子融合为一个循环，这类优化通常比虚函数和函数指针之间的差异更大。

## 13. 测试方案

### 13.1 正确性测试

在迁移阶段同时保留旧执行器和新执行器，对相同输入逐批比较：

- 简单一元、二元和三元数学表达式。
- 多层嵌套表达式。
- 共享子表达式。
- 含 NaN、无穷值和除零的数据。
- 所有有状态时序算子经过多个窗口后的结果。
- 日初和日终前后的状态变化。
- checkpoint 保存、恢复后的连续计算结果。
- 股票池扩容前后的结果。
- Combined Operator 展开后的结果。

浮点结果应采用与现有测试一致的容差，同时单独检查 NaN 位置完全一致。

### 13.2 性能测试

至少覆盖以下维度：

- `nstock`: 1、32、500、5000。
- 节点数量：10、100、1000。
- 算子组成：纯数学、纯时序、混合表达式。
- 图结构：链、平衡树、高共享 DAG。

记录：

- 每批总耗时。
- 每节点平均耗时。
- 每秒执行批次数。
- 执行阶段堆分配次数。
- CPU cycles、branch misses 和 cache misses。

性能验收不能只测试大型时序算子，否则执行框架的差异会被算子计算成本掩盖。

## 14. 分阶段实施

### 阶段一：建立基准

- 为现有递归执行器增加稳定 benchmark。
- 记录典型因子、节点数和不同 `nstock` 下的基线。
- 确认执行阶段当前的堆分配和 `shared_ptr` 操作数量。

### 阶段二：生成拓扑计划

- 增加 `ExecutionPlanBuilder`。
- 从现有对象图生成唯一节点拓扑序。
- 保持现有算子状态和 buffer 所有权。
- 使用兼容 kernel 验证新旧执行结果一致。

### 阶段三：精简 kernel 接口

- 为具体算子增加基于 `Column&` 或原始数据指针的计算入口。
- 移除执行阶段的 `OpInput`、`OpOutput` 和临时 `vector`。
- 将 `shared_ptr` 限制在对象和 buffer 生命周期边界。

### 阶段四：buffer 规划

- 统计每个中间结果最后一次被消费的位置。
- 对生命周期不重叠的中间结果复用 buffer。
- 禁止复用根输出、外部可见输出和时序状态 buffer。

### 阶段五：算子融合

- 识别连续的无状态逐元素数学算子链。
- 只融合没有跨链共享输出的节点。
- 保持 NaN 和特殊浮点值语义与原实现一致。
- 分别评估模板融合、表达式模板和代码生成方案。

## 15. 决策总结

1. 保留现有 `BaseOperator` 作为构建和状态管理对象。
2. `Build()` 后生成独立的 `ExecutionPlan`。
3. `Update()` 顺序遍历 `vector<ExecNode>`，不再递归调用 `GetResult()`。
4. `ExecNode` 使用函数指针和非拥有状态指针，不使用 `std::function`。
5. 输入和中间结果通过 `BufferId` 访问，buffer 由执行计划统一管理。
6. 第一阶段不改 checkpoint 和日界处理，降低迁移风险。
7. 扁平化只是基础优化，后续重点是减少中间内存访问和实现数学算子融合。
