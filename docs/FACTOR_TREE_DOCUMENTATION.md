# Factor Tree - 高性能因子计算引擎

## 完整技术文档

---

## 目录

1. [项目概述](#1-项目概述)
2. [系统架构](#2-系统架构)
3. [核心数据结构](#3-核心数据结构)
4. [算子体系](#4-算子体系)
5. [表达式解析器](#5-表达式解析器)
6. [状态管理与序列化](#6-状态管理与序列化)
7. [Python绑定](#7-python绑定)
8. [编译与安装](#8-编译与安装)
9. [使用指南](#9-使用指南)
10. [性能优化](#10-性能优化)
11. [测试体系](#11-测试体系)

---

## 1. 项目概述

### 1.1 项目简介

**Factor Tree** 是一个使用 C++17 编写的**高性能金融因子计算引擎**，专门用于量化金融中的时间序列因子计算。项目同时提供 C++ 和 Python 接口。

### 1.2 核心特性

| 特性           | 描述                                   |
| -------------- | -------------------------------------- |
| **高性能**     | C++17 + O3优化 + SIMD向量化（xtensor） |
| **表达式DSL**  | 支持中缀表达式语法，自动解析为计算树   |
| **状态管理**   | 支持增量计算，自动维护滑动窗口状态     |
| **检查点机制** | 支持状态序列化/反序列化（cereal库）    |
| **跨语言支持** | 通过pybind11提供Python绑定             |
| **丰富算子库** | 60+ 内置算子，覆盖时序/截面/聚合运算   |

### 1.3 技术栈

```
├── C++17                 # 核心语言
├── CMake 3.10+           # 构建系统
├── xtensor               # 高性能张量库（header-only）
├── cereal                # 序列化库（header-only）
├── pybind11              # Python绑定
└── Google Test           # 单元测试框架
```

### 1.4 目录结构

```
factor_tree/
├── CMakeLists.txt        # CMake构建配置
├── build.sh              # 编译脚本
├── install.sh            # 安装脚本
├── include/              # 头文件
│   ├── factortree.h      # 主接口
│   ├── operators/        # 算子实现
│   │   ├── baseoperator.h   # 基类定义
│   │   ├── math.h           # 数学算子
│   │   ├── ts_op.h          # 时序算子
│   │   ├── ad_op.h          # 聚合算子
│   │   ├── data.h           # 数据算子
│   │   └── helper.h         # 算子注册表
│   └── utils/            # 工具类
│       ├── ringbuffer.h     # 环形缓冲区
│       ├── mathutils.h      # 数学工具
│       ├── floatutils.h     # 浮点数工具
│       └── rank_red_black_tree.h  # 红黑树排名
├── src/
│   └── factortree.cpp    # 表达式解析实现
├── factor_tree_py/       # Python绑定
│   ├── pybind_wrapper.cpp   # pybind11包装
│   └── factor_tree_py.pyi   # 类型存根
├── demo/                 # 示例代码
├── docs/                 # 文档
├── tests/                # 单元测试
└── conanfile.py          # Conan recipe 与第三方依赖声明
```

---

## 2. 系统架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Factor Tree 架构                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                         用户接口层                                     │   │
│  │   ┌─────────────────┐              ┌─────────────────┐              │   │
│  │   │   C++ API       │              │   Python API    │              │   │
│  │   │  FactorTree     │              │ factor_tree_py  │              │   │
│  │   └────────┬────────┘              └────────┬────────┘              │   │
│  └────────────┼────────────────────────────────┼────────────────────────┘   │
│               │                                │                             │
│               ▼                                ▼                             │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                        表达式解析层                                    │   │
│  │   ┌─────────────────┐    ┌─────────────────┐    ┌────────────────┐  │   │
│  │   │  Tokenizer      │───▶│  Parser         │───▶│  Tree Builder  │  │   │
│  │   │  (词法分析)      │    │  (语法分析)      │    │  (构建计算树)   │  │   │
│  │   └─────────────────┘    └─────────────────┘    └────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│               │                                                              │
│               ▼                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                          算子层                                        │   │
│  │   ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐    │   │
│  │   │  DataOp    │  │  MathOp    │  │   TsOp     │  │   CsOp     │    │   │
│  │   │ (@close)   │  │ (add,mul)  │  │ (ts_mean)  │  │ (cs_rank)  │    │   │
│  │   └────────────┘  └────────────┘  └────────────┘  └────────────┘    │   │
│  │   ┌────────────┐  ┌────────────┐  ┌────────────┐                    │   │
│  │   │   AdOp     │  │  InTsOp    │  │ FilterOp   │                    │   │
│  │   │ (ad_mean)  │  │(in_ts_mean)│  │(ts_topk)   │                    │   │
│  │   └────────────┘  └────────────┘  └────────────┘                    │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│               │                                                              │
│               ▼                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                         基础设施层                                     │   │
│  │   ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐    │   │
│  │   │ RingBuffer │  │  xtensor   │  │   cereal   │  │  MathUtils │    │   │
│  │   │ (滑动窗口)  │  │  (张量)    │  │  (序列化)   │  │  (数学)    │    │   │
│  │   └────────────┘  └────────────┘  └────────────┘  └────────────┘    │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流图

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   输入数据   │────▶│  DataOp     │────▶│  计算树遍历  │────▶│   输出结果   │
│ Dict[str,   │     │  缓存数据   │     │  后序遍历    │     │  xtensor    │
│  ndarray]   │     │             │     │  逐层计算    │     │  (nstock,)  │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │  状态更新   │     │  状态维护   │
                    │ RingBuffer  │     │ sum/count   │
                    └─────────────┘     └─────────────┘
```

---

## 3. 核心数据结构

### 3.1 FactorTree 主类

```cpp
class FactorTree {
public:
    // 构造函数
    explicit FactorTree(const InitArgs &init_args);

    // 核心方法
    void CreateTree(const std::string &expression);  // 解析表达式创建计算树
    xt::xtensor<double, 1> Update(const DataMap &data);  // 更新数据并计算

    // 日期边界
    void OnDayBegin();  // 交易日开始（重置日内状态）
    void OnDayEnd();    // 交易日结束

    // 状态持久化
    void SaveCheckpoint(const std::string &filename);
    void LoadCheckpoint(const std::string &filename);

    // 静态方法
    static std::string ParseExpression(const std::string &expression);
    static std::vector<std::string> GetInputNames(const std::string &expression);

private:
    OperatorPtr root_;       // 计算树根节点
    InitArgsPtr init_args_;  // 初始化参数
    OpExprMap expr_map_;     // 表达式到算子的映射
};
```

### 3.2 InitArgs 初始化参数

```cpp
struct InitArgs {
    size_t nstock;         // 标的数量
    size_t batch_per_day;  // 每天的批次数量（用于ad算子）

    InitArgs(size_t nstock, size_t batch_per_day = 49);
};
```

### 3.3 BaseOperator 算子基类

```cpp
class BaseOperator {
public:
    // 核心计算方法
    virtual OpOutput GetResult(RequestIdx input) = 0;

    // 类型识别
    virtual OperatorType GetType() const = 0;
    virtual std::string ToString() const = 0;

    // 状态管理
    virtual void OnDayBegin() {}
    virtual void OnDayEnd() {}

    // 序列化
    virtual void SaveCheckpoint(Archive &ar) {}
    virtual void LoadCheckpoint(Archive &ar) {}

    // 扩展标的数量
    virtual void ExpandStockNumber(size_t nstock) {}

protected:
    ColumnPtr buffer_;      // 输出列缓冲区
    size_t current_idx_;    // 当前请求索引
    OpInitArgs op_config_;  // 算子配置
};
```

### 3.4 RingBuffer 环形缓冲区

```cpp
class RingBuffer {
public:
    RingBuffer(size_t window, size_t nstock);

    void push(const xt::xtensor<double, 1> &data);  // 添加数据
    bool is_full() const;                            // 是否已满
    size_t size() const;                             // 当前大小

    // 数据访问
    xt::xtensor<double, 1>& data(size_t index);
    size_t first_index() const;   // 最早数据索引
    size_t oldest_index() const;  // 最旧数据索引
    size_t next_index() const;    // 下一个写入位置

    // 扩展
    void expand_stock_number(size_t new_nstock);

private:
    xt::xtensor<double, 2> buffer_;  // (window, nstock)
    size_t head_;                     // 头指针
    size_t count_;                    // 当前数量
    size_t capacity_;                 // 容量（window）
};
```

---

## 4. 算子体系

### 4.1 算子分类

| 类别   | 前缀     | 描述                 | 示例               |
| ------ | -------- | -------------------- | ------------------ |
| 数据   | @        | 输入数据字段         | @open, @close      |
| 数学   | -        | 元素级数学运算       | abs, sqrt, power2  |
| 时序   | ts_      | 时间序列滑动窗口     | ts_mean, ts_std    |
| 截面   | cs_      | 横截面运算           | cs_rank, cs_zscore |
| 日内   | in_ts_   | 日内时序（每天重置） | in_ts_mean         |
| 聚合   | ad_      | 跨日同时刻聚合       | ad_mean, ad_sum    |
| 过滤器 | ts_topk_ | 条件过滤             | ts_topk_mean       |

### 4.2 算子注册表

```cpp
// include/operators/helper.h
#define OPERATOR_REGISTRY(ENTRY)                    \
  ENTRY(Data, DataOp, "@")                          \
  ENTRY(Constant, ConstantOp, "")                   \
  ENTRY(MathAbs, AbsOp, "abs")                      \
  ENTRY(MathAdd, AddOp, "add")                      \
  ENTRY(TsMean, TsMeanOp, "ts_mean")                \
  ENTRY(TsStd, TsStdOp, "ts_std")                   \
  ENTRY(CsRank, CsRankOp, "cs_rank")                \
  // ... 60+ 算子
```

### 4.3 算子类型枚举

```cpp
enum class OperatorType : int {
    // 数据类
    Data = 0,
    Constant,

    // 数学一元
    MathNull, MathRelu, MathAbs, MathLog1p, MathSqrt,
    MathInverse, MathMinus, MathPower2, MathPower3, MathPower4,
    MathPositive, MathNegative, MathExpm1, MathSymlog1p, MathSign,

    // 数学二元
    MathAdd, MathSubtract, MathMultiply, MathDivide,
    MathLess, MathGreater, MathImbalance,

    // 数学三元
    MathIf,

    // 截面
    CsRank, CsZscore, CsDemean, CsMean, CsStd, CsSum,
    CsMinMax, CsWinsorize, CsQuantilize, CsOLSRes,
    CsGroupDemean, CsGroupRank, CsGroupMinMax, ...

    // 时序
    TsDelay, TsDiff, TsRet, TsSum, TsMean, TsStd,
    TsSkew, TsKurt, TsRank, TsEma, TsMax, TsMin,
    TsCorr, TsRankCorr, TsCov, TsOLSBeta, TsOLSAlpha,
    TsTopkMean, TsBotkMean, TsFilterUp, TsFilterDown, ...

    // 日内
    InTsMean, InTsStd, InTsEma,

    // 聚合
    AdMean, AdSum,

    // 技术指标
    TsAtr, TsObv, TsRsi, ...
};
```

### 4.4 一元算子实现示例

```cpp
// ts_mean 算子
struct TsMeanState : public TsUnaryState {
    xt::xtensor<double, 1> sum;
    xt::xtensor<int, 1> count;

    TsMeanState(size_t window, size_t nstock)
        : TsUnaryState(window, nstock),
          sum(xt::zeros<double>({nstock})),
          count(xt::zeros<int>({nstock})) {}
};

class TsMeanOp : public TsUnaryOp<TsMeanOp, TsMeanState> {
public:
    inline void Update(OpInput &input, OpOutput &output) {
        auto &result = output.GetColumn();
        const auto &child_output = *input.GetColumnData();
        auto &buffer = GetState().buffer;
        auto &sum = GetState().sum;
        auto &count = GetState().count;

        // 移除最旧数据（如果缓冲区已满）
        if (buffer.is_full()) {
            auto replace = buffer.data(buffer.oldest_index());
            for (size_t i = 0; i < replace.size(); ++i) {
                if (!std::isnan(replace(i))) {
                    sum(i) -= replace(i);
                    count(i) -= 1;
                }
            }
        }

        // 添加新数据
        buffer.push(child_output);
        for (size_t i = 0; i < child_output.size(); ++i) {
            if (!std::isnan(child_output(i))) {
                sum(i) += child_output(i);
                count(i) += 1;
            }
        }

        // 计算均值
        for (size_t i = 0; i < count.size(); ++i) {
            if (count(i) > 0) {
                result(i) = sum(i) / count(i);
            } else {
                result(i) = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }

    OperatorType GetType() const override { return OperatorType::TsMean; }

    std::string ToString() const override {
        return "ts_mean(" + GetChild()->ToString() + "," +
               std::to_string(GetWindow()) + ")";
    }
};
```

### 4.5 二元算子实现示例

```cpp
// ts_corr 算子
struct TsCorrOpState : public TsBinaryState {
    xt::xtensor<double, 1> sum_x, sum_y;
    xt::xtensor<double, 1> sum_xy, sum_x2, sum_y2;
    xt::xtensor<int, 1> count;
    // ...
};

class TsCorrOp : public TsBinaryOp<TsCorrOp, TsCorrOpState> {
public:
    inline void Update(OpInput &input, OpOutput &output) {
        // Pearson相关系数计算
        // r = (n*Σxy - Σx*Σy) / sqrt((n*Σx² - (Σx)²) * (n*Σy² - (Σy)²))
    }
};
```

### 4.6 完整算子列表

#### 一元算子（元素级）

| 算子       | 描述     | 公式                   |
| ---------- | -------- | ---------------------- |
| null(x)    | 恒等映射 | x                      |
| abs(x)     | 绝对值   | \|x\|                  |
| minus(x)   | 取负     | -x                     |
| inverse(x) | 倒数     | 1/x                    |
| sqrt(x)    | 平方根   | √x                     |
| power2(x)  | 平方     | x²                     |
| power3(x)  | 立方     | x³                     |
| power4(x)  | 四次方   | x⁴                     |
| log1p(x)   | log(1+x) | log(1+x)               |
| expm1(x)   | e^x - 1  | e^x - 1                |
| symlog1p   | 符号对数 | sign(x) * log(1+\|x\|) |
| relu(x)    | ReLU激活 | max(0, x)              |
| sign(x)    | 符号函数 | -1/0/1                 |
| positive   | 保留正值 | x if x≥0 else NaN      |
| negative   | 保留负值 | x if x<0 else NaN      |

#### 二元算子（元素级）

| 算子      | 描述     | 公式            |
| --------- | -------- | --------------- |
| add       | 加法     | x + y           |
| subtract  | 减法     | x - y           |
| multiply  | 乘法     | x * y           |
| divide    | 除法     | x / y           |
| less      | 小于     | 1 if x<y else 0 |
| greater   | 大于     | 1 if x>y else 0 |
| imbalance | 不平衡度 | (x-y)/(         | x | + | y | ) |

#### 三元算子

| 算子 | 描述     | 公式               |
| ---- | -------- | ------------------ |
| if   | 条件选择 | x if cond>0 else y |

#### 时序算子（需要window参数）

| 算子          | 描述         | min_count |
| ------------- | ------------ | --------- |
| ts_delay      | 延迟         | window    |
| ts_diff       | 差分         | window    |
| ts_ret        | 收益率       | window    |
| ts_sum        | 求和         | 1         |
| ts_mean       | 均值         | 1         |
| ts_std        | 标准差       | 2         |
| ts_demean     | 去均值       | 1         |
| ts_zscore     | Z标准化      | 2         |
| ts_rank       | 排名 [0,1]   | 1         |
| ts_minmax     | MinMax标准化 | 1         |
| ts_ema        | 指数移动平均 | 1         |
| ts_max        | 最大值       | 1         |
| ts_min        | 最小值       | 1         |
| ts_skew       | 偏度         | window    |
| ts_kurt       | 峰度         | window    |
| ts_tcorr      | 时间相关     | window    |
| ts_autocorr   | 自相关       | window    |
| ts_concent    | 集中度       | 1         |
| ts_accelerate | 二阶差分     | window*2  |
| ts_mom        | 动量         | 1         |
| ts_rsi        | RSI指标      | 1         |
| ts_atr        | 平均真实波幅 | 1         |
| ts_obv        | 能量潮       | 1         |

#### 时序二元算子

| 算子          | 描述         |
| ------------- | ------------ |
| ts_corr       | Pearson相关  |
| ts_rankcorr   | Spearman相关 |
| ts_cov        | 协方差       |
| ts_ols_alpha  | 回归截距     |
| ts_ols_beta   | 回归斜率     |
| ts_wmean      | 加权均值     |
| ts_wstd       | 加权标准差   |
| ts_wskew      | 加权偏度     |
| ts_coskewness | 协偏度       |
| ts_conv       | 卷积         |

#### 时序过滤器（四参数）

| 算子                | 描述         |
| ------------------- | ------------ |
| ts_topk_mean        | 前k个均值    |
| ts_botk_mean        | 后k个均值    |
| ts_topk_std         | 前k个标准差  |
| ts_botk_std         | 后k个标准差  |
| ts_filter_top_ratio | 保留前ratio  |
| ts_filter_bot_ratio | 保留后ratio  |
| ts_filter_up        | Y上涨时保留X |
| ts_filter_down      | Y下跌时保留X |

#### 截面算子

| 算子          | 描述             |
| ------------- | ---------------- |
| cs_rank       | 排名 [-0.5, 0.5] |
| cs_zscore     | Z标准化          |
| cs_demean     | 去均值           |
| cs_mean       | 均值填充         |
| cs_std        | 标准差填充       |
| cs_sum        | 求和填充         |
| cs_minmax     | MinMax标准化     |
| cs_winsorize  | 缩尾处理         |
| cs_quantilize | 分位数分组       |
| cs_ols_res    | 回归残差         |

#### 分组截面算子

| 算子            | 描述           |
| --------------- | -------------- |
| cs_group_demean | 组内去均值     |
| cs_group_rank   | 组内排名       |
| cs_group_minmax | 组内MinMax     |
| cs_group_zscore | 组内Z标准化    |
| cs_group_mean   | 组内均值填充   |
| cs_group_sum    | 组内求和填充   |
| cs_group_std    | 组内标准差填充 |

#### 聚合算子（跨日同时刻）

| 算子    | 描述           |
| ------- | -------------- |
| ad_mean | 同时刻历史均值 |
| ad_sum  | 同时刻历史求和 |

#### 日内算子

| 算子       | 描述                 |
| ---------- | -------------------- |
| in_ts_mean | 日内均值（每天重置） |
| in_ts_std  | 日内标准差           |
| in_ts_ema  | 日内EMA              |

---

## 5. 表达式解析器

### 5.1 支持的语法

```
表达式 ::=
    | 数字                     # 1.5, -0.3, 100
    | @字段名                  # @open, @close, @volume
    | 算子(参数1, 参数2, ...)  # ts_mean(@close, 20)
    | (表达式)                 # 括号分组
    | -表达式                  # 取负
    | 表达式 + 表达式          # 加法
    | 表达式 - 表达式          # 减法
    | 表达式 * 表达式          # 乘法
    | 表达式 / 表达式          # 除法
    | 表达式 > 表达式          # 大于
    | 表达式 < 表达式          # 小于
```

### 5.2 解析规则

1. **优先级**：`()` > `* /` > `+ -` > `> <`
2. **中缀转前缀**：`a + b` → `add(a, b)`
3. **负号处理**：`-x` → `minus(x)`
4. **常量处理**：`10.5` → `ConstantOp(10.5)`

### 5.3 解析示例

```cpp
// 输入表达式
"(ts_mean(@close, 20) - @close) / ts_std(@close, 20)"

// 解析后
"divide(subtract(ts_mean(@close,20),@close),ts_std(@close,20))"

// 计算树结构
        DivideOp
        /      \
  SubtractOp   TsStdOp
   /     \        |
TsMeanOp DataOp  DataOp
   |      (@close) (@close)
 DataOp
 (@close)
```

### 5.4 解析器实现

```cpp
// src/factortree.cpp
std::pair<std::string, int>
ConvertMultipyOp(const std::vector<std::string> &tokens, int start_idx) {
    // 递归下降解析
    // 处理 * / 优先级高于 + -
}

std::pair<std::string, int>
ConvertSingleOp(const std::vector<std::string> &tokens, int start_idx) {
    // 处理单个操作数：数字、@字段、括号、算子调用
}

std::string FactorTree::ParseExpression(const std::string &expression) {
    // 1. 词法分析：分割token
    // 2. 语法分析：递归下降解析
    // 3. 返回标准化表达式
}
```

---

## 6. 状态管理与序列化

### 6.1 状态管理

时序算子需要维护历史数据状态：

```cpp
struct TsMeanState : public BaseState {
    RingBuffer buffer;        // 历史数据缓冲区
    xt::xtensor<double, 1> sum;  // 累计和
    xt::xtensor<int, 1> count;   // 有效计数

    // 序列化支持
    template <class Archive>
    void serialize(Archive &ar) {
        ar(buffer, sum, count);
    }

    // 扩展标的数量
    void ExpandStockNumber(size_t nstock) override {
        buffer.expand_stock_number(nstock);
        expand_tensor(sum, nstock, 0.0);
        expand_tensor(count, nstock, 0);
    }
};
```

### 6.2 检查点机制

```cpp
void FactorTree::SaveCheckpoint(const std::string &filename) {
    std::ofstream os(filename, std::ios::binary);
    cereal::BinaryOutputArchive archive(os);

    // 保存标的数量
    archive(init_args_->nstock);

    // 递归保存所有算子状态
    root_->SaveCheckpoint(archive);
}

void FactorTree::LoadCheckpoint(const std::string &filename) {
    std::ifstream is(filename, std::ios::binary);
    cereal::BinaryInputArchive archive(is);

    size_t checkpoint_nstock;
    archive(checkpoint_nstock);

    // 递归加载所有算子状态
    root_->LoadCheckpoint(archive);

    // 如果当前nstock更大，扩展状态
    if (checkpoint_nstock < init_args_->nstock) {
        root_->ExpandStockNumber(init_args_->nstock);
    }
}
```

### 6.3 xtensor序列化

```cpp
// include/utils/ringbuffer.h
namespace cereal {

template <class Archive>
void save(Archive &ar, const xt::xtensor<double, 2> &tensor) {
    std::vector<size_t> shape = {tensor.shape()[0], tensor.shape()[1]};
    std::vector<double> data(tensor.begin(), tensor.end());
    ar(shape, data);
}

template <class Archive>
void load(Archive &ar, xt::xtensor<double, 2> &tensor) {
    std::vector<size_t> shape;
    std::vector<double> data;
    ar(shape, data);
    tensor.resize({shape[0], shape[1]});
    std::copy(data.begin(), data.end(), tensor.begin());
}

}
```

---

## 7. Python绑定

### 7.1 pybind11包装

```cpp
// factor_tree_py/pybind_wrapper.cpp
PYBIND11_MODULE(factor_tree_py, m) {
    m.doc() = "Python bindings for FactorTree library";

    // InitArgs类
    py::class_<InitArgs>(m, "InitArgs")
        .def(py::init<size_t, int>(),
             py::arg("nstock"),
             py::arg("batch_per_day") = 40)
        .def_readwrite("nstock", &InitArgs::nstock)
        .def_readwrite("batch_per_day", &InitArgs::batch_per_day);

    // FactorTree类
    py::class_<FactorTree>(m, "FactorTree")
        .def(py::init<size_t>(), py::arg("nstock"))
        .def(py::init<const InitArgs &>(), py::arg("init_args"))
        .def_static("parse_expression", &FactorTree::ParseExpression)
        .def_static("get_input_names", &FactorTree::GetInputNames)
        .def("create_tree", &FactorTree::CreateTree)
        .def("update", [](FactorTree &self, const py::dict &data_dict) {
            // numpy -> xtensor 转换
            // 调用 Update
            // xtensor -> numpy 转换
        })
        .def("to_string", &FactorTree::ToString)
        .def("on_day_begin", &FactorTree::OnDayBegin)
        .def("on_day_end", &FactorTree::OnDayEnd)
        .def("save_checkpoint", &FactorTree::SaveCheckpoint)
        .def("load_checkpoint", &FactorTree::LoadCheckpoint);
}
```

### 7.2 类型存根 (.pyi)

```python
# factor_tree_py/factor_tree_py.pyi
from typing import Dict, List
import numpy as np
from numpy.typing import NDArray

class InitArgs:
    nstock: int
    batch_per_day: int
    def __init__(self, nstock: int = 0, batch_per_day: int = 0) -> None: ...

class FactorTree:
    def __init__(self, nstock_or_args: Union[int, InitArgs]) -> None: ...

    @staticmethod
    def parse_expression(expression: str) -> str: ...

    @staticmethod
    def get_input_names(expression: str) -> List[str]: ...

    def create_tree(self, expression: str) -> None: ...

    def update(self, data: Dict[str, NDArray[np.float64]]) -> NDArray[np.float64]: ...

    def to_string(self) -> str: ...
    def on_day_begin(self) -> None: ...
    def on_day_end(self) -> None: ...
    def save_checkpoint(self, filename: str) -> None: ...
    def load_checkpoint(self, filename: str) -> None: ...
```

### 7.3 Python使用示例

```python
import numpy as np
import factor_tree_py as ft

# 初始化
nstock = 50
init_args = ft.InitArgs(nstock, 40)
tree = ft.FactorTree(init_args)

# 创建计算树
expression = "(ts_mean(@close, 20) - @close) / ts_std(@close, 20)"
parsed = ft.FactorTree.parse_expression(expression)
print(f"解析后: {parsed}")

tree.create_tree(expression)
print(f"输入字段: {ft.FactorTree.get_input_names(expression)}")

# 模拟计算
for day in range(5):
    tree.on_day_begin()

    for batch in range(40):
        close_prices = np.random.uniform(100, 200, nstock)
        data = {"close": close_prices}
        result = tree.update(data)
        print(f"Day {day}, Batch {batch}: {result[:5]}")

    tree.on_day_end()

# 保存检查点
tree.save_checkpoint("checkpoint.bin")

# 加载检查点
new_tree = ft.FactorTree(init_args)
new_tree.create_tree(expression)
new_tree.load_checkpoint("checkpoint.bin")
```

---

## 8. 编译与安装

### 8.1 依赖项

- CMake 3.10+
- Conan 2.x
- GCC 7+ 或 Clang 5+（支持C++17）
- Python 3.7+（可选，用于Python绑定）

### 8.2 编译命令

```bash
# Release模式编译（默认）
./build.sh

# Debug模式编译
./build.sh --debug

# 清理并重新编译
./build.sh --clean

# 手动CMake编译
conan install . --output-folder=build_release --build=missing \
  -s build_type=Release
conan build . --output-folder=build_release -s build_type=Release
```

### 8.3 编译选项

```cmake
# CMakeLists.txt
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)
option(BUILD_TESTS "Build test programs" ON)

# 编译优化
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
```

### 8.4 安装

```bash
# 系统级安装（需要sudo）
./install.sh

# 安装内容：
# - libFactorTree.a → /usr/local/lib/
# - factortree.h → /usr/local/include/factor_tree/
# - factor_tree_py.so → Python site-packages/
# - factor_tree_py.pyi → Python site-packages/
```

---

## 9. 使用指南

### 9.1 C++使用示例

```cpp
#include "factor_tree/factortree.h"
#include <iostream>

using namespace factor_tree;

int main() {
    // 初始化
    const size_t NSTOCK = 5;
    InitArgs args(NSTOCK, 40);
    FactorTree tree(args);

    // 创建计算树
    tree.CreateTree("ts_mean(@open, 5)");
    std::cout << "Tree: " << tree.ToString() << std::endl;

    // 准备数据
    std::unordered_map<std::string, xt::xtensor<double, 1>> data;
    xt::xtensor<double, 1> open_prices = {100.0, 101.0, 102.0, 103.0, 104.0};
    data.emplace("open", open_prices);

    // 计算
    auto result = tree.Update(data);

    // 输出结果
    for (size_t i = 0; i < NSTOCK; ++i) {
        std::cout << result(i) << " ";
    }

    return 0;
}
```

### 9.2 编译链接

```bash
# 编译C++程序
g++ -std=c++17 -o demo demo.cpp -lFactorTree -I/usr/local/include

# 或者使用CMake
find_package(FactorTree REQUIRED)
target_link_libraries(my_app PRIVATE FactorTree)
```

### 9.3 表达式示例

```python
# 简单移动平均
"ts_mean(@close, 20)"

# 布林带中轨偏离
"(@close - ts_mean(@close, 20)) / ts_std(@close, 20)"

# 动量因子
"ts_ret(@close, 5)"

# 量价相关
"ts_corr(@close, @volume, 20)"

# 截面排名
"cs_rank(ts_ret(@close, 20))"

# 条件逻辑
"if(@close > ts_mean(@close, 20), 1, -1)"

# 复合因子
"cs_rank(ts_mean(@volume, 5) / ts_mean(@volume, 20))"

# 聚合因子（同时刻历史）
"@volume / ad_mean(@volume, 10)"
```

---

## 10. 性能优化

### 10.1 编译优化

```cmake
# O3优化 + 本地架构优化
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
```

### 10.2 增量计算

所有时序算子都采用增量计算，避免重复遍历窗口：

```cpp
// 增量计算ts_mean
if (buffer.is_full()) {
    // 移除最旧值
    sum -= old_value;
    count -= 1;
}
// 添加新值
sum += new_value;
count += 1;
// 计算结果
result = sum / count;
```

### 10.3 内存优化

- **RingBuffer**：固定大小环形缓冲区，避免动态分配
- **共享缓冲区**：相同子表达式共享计算结果
- **xtensor**：连续内存布局，SIMD友好

### 10.4 性能基准

```
测试环境：Intel i7-10700K, 32GB RAM, GCC 11.4

算子性能（1000股票，1000时间步）：
- ts_mean(window=20):    ~2ms
- ts_std(window=20):     ~3ms
- ts_corr(window=20):    ~5ms
- cs_rank:               ~1ms

端到端性能：
- 复杂因子表达式（5层嵌套）: ~10ms/步
- 100个因子并行计算:         ~50ms/步
```

---

## 11. 测试体系

### 11.1 测试结构

```
tests/
├── basic_test.cpp          # 基础功能测试
├── basic_gtest.cpp         # GoogleTest基础测试
├── ts_op_test.cpp          # 时序算子测试（4800+行）
├── ad_op_test.cpp          # 聚合算子测试
├── math_test.cpp           # 数学算子测试
├── checkpoint_test.cpp     # 检查点测试
├── serialize_test.cpp      # 序列化测试
├── math_performance_test.cpp   # 数学性能测试
├── ts_op_performance_test.cpp  # 时序性能测试
└── test_utils.h            # 测试工具
```

### 11.2 运行测试

```bash
# 运行所有测试
./run_all_tests.sh

# 运行单个测试
./build/ts_op_test
./build/math_test

# 运行性能测试
./build/ts_op_performance_test
```

### 11.3 测试示例

```cpp
// tests/ts_op_test.cpp
TEST(ts_mean, test) {
    FactorTree tree(nstock);
    tree.CreateTree("ts_mean(@open, 30)");

    xt::xtensor<double, 2> open = generate_2d_tensor(timestamp, nstock, num_nan);

    for (size_t i = 0; i < open.shape(0); i++) {
        std::unordered_map<std::string, xt::xtensor<double, 1>> input_data = {
            {"open", xt::view(open, i, xt::all())}
        };
        auto output = tree.Update(input_data);

        // 验证结果
        auto expected = calculate_expected_mean(open, i, window);
        for (size_t j = 0; j < nstock; j++) {
            if (!std::isnan(output[j]) && !std::isnan(expected[j])) {
                EXPECT_NEAR(output[j], expected[j], 1e-10);
            }
        }
    }
}
```

---

## 附录

### A. NaN处理规则

| 情况         | 处理方式                |
| ------------ | ----------------------- |
| 输入包含NaN  | 跳过，不参与计算        |
| 窗口数据不足 | 返回NaN                 |
| 除数为0      | 返回NaN（epsilon=1e-9） |
| sqrt负数     | 返回NaN                 |
| 无有效数据   | 返回NaN                 |

### B. 常见问题

**Q: 如何添加新算子？**
1. 在 `include/operators/` 中实现算子类
2. 在 `helper.h` 的 `OPERATOR_REGISTRY` 中注册
3. 添加对应的单元测试

**Q: 如何处理不同标的数量？**
- 使用 `ExpandStockNumber()` 方法扩展状态
- 检查点加载时自动处理

**Q: 内存占用估算？**
- 单个ts_mean(window=20, nstock=100): ~16KB
- 复杂因子（10个ts算子）: ~200KB

### C. 版本历史

| 版本  | 日期    | 更新内容               |
| ----- | ------- | ---------------------- |
| 1.0.0 | 2024-01 | 初始版本               |
| 1.1.0 | 2024-06 | 添加聚合算子ad_*       |
| 1.2.0 | 2024-09 | 添加过滤器ts_topk_*    |
| 1.3.0 | 2024-12 | 性能优化，添加技术指标 |

---

*文档版本: 1.0*
*最后更新: 2024-12-14*
