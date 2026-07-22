#include "factortree.h"
#include "operators/baseoperator.h"
#include "operators/helper.h"

#include <cctype>
#include <cereal/archives/binary.hpp>
#include <cereal/types/string.hpp>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace factor_tree {
namespace {
// clang-format off
// *解析表达式
// 1. [0-9]T     : 正数
// 2. -[0-9]T    : 负数
// 3. @T     : @close  输入数据
// 4. (A)    : 括号单独解析
// 5. T(A1,A2,A3)  : 一般算子
// 6. -A     : 求负,可以是对算子求负("-" "relu(@open)" => "minus(relu(@open))",也可以表示负数 "-" "1.2" => "-1.2"
// 7. A1+A2  : 加法
// 8. A1-A2  : 减法
// 9. A1*A2  : 乘法
// 10. A1/A2 : 除法
// !注意递归解析的先后顺序不能乱,先解析规则清晰的,再解析复杂的
// clang-format on

std::pair<std::string, int>
ConvertMultipyOp(const std::vector<std::string> &tokens, int start_idx);

std::pair<std::string, int>
ConvertSingleOp(const std::vector<std::string> &tokens, int start_idx) {

  if (start_idx >= tokens.size()) {
    throw std::runtime_error("expression parse error");
  }
  std::string token = tokens[start_idx];

  //   case 1:正的数字 参数 window,ratio
  if (std::isdigit(token[0])) {
    // 是一个参数,window,ratio
    return {token, start_idx};
  }
  //   case 2:负的数字
  if (token == "-" && start_idx + 1 < tokens.size() &&
      std::isdigit(tokens[start_idx + 1][0])) { // 是一个负数
    std::string expr = "-" + tokens[start_idx + 1];
    return {expr, start_idx + 1};
  }

  if (start_idx + 1 >= tokens.size()) {
    throw std::runtime_error("expression parse error,unexpected token");
  }

  //   case3：输入数据
  if (token == "@") {
    std::string expr = "@" + tokens[start_idx + 1];
    return {expr, start_idx + 1};
  }

  // case 4:括号单独解析
  if (token == "(") {
    auto [op, end] = ConvertMultipyOp(tokens, start_idx + 1);
    if (end + 1 >= tokens.size() || tokens[end + 1] != ")") {
      throw std::runtime_error("expression parse error,unexpected token");
    }
    return {op, end + 1};
  }

  //   case 5: 一般算子
  int next_idx = start_idx + 1;
  if (tokens[next_idx] == "(") {
    // 是一个正常算子,alpha(arg1,arg2,arg3)
    std::vector<std::string> args;
    next_idx++;
    while (next_idx < tokens.size() && tokens[next_idx] != ")") {
      // 递归解析
      int start = next_idx;
      auto [op, end] = ConvertMultipyOp(tokens, start);
      args.push_back(op);
      next_idx = end + 1;
      if (next_idx < tokens.size()) {
        if (tokens[next_idx] == ",") {
          next_idx++;
        } else if (tokens[next_idx] == ")") {
          break;
        } else {
          throw std::runtime_error("missing , or )");
        }
      } else {
        throw std::runtime_error("missing )");
      }
    }
    if (next_idx == tokens.size() || tokens[next_idx] != ")") {
      throw std::runtime_error("missing )");
    }
    std::string expr = token + "(";
    for (size_t i = 0; i < args.size(); ++i) {
      expr += args[i];
      if (i != args.size() - 1) {
        expr += ",";
      }
    }
    expr += ")";
    return {expr, next_idx};
  }

  throw std::runtime_error("expression parse error,unknown token");
}

std::pair<std::string, int>
ConvertMultipyOp(const std::vector<std::string> &tokens, int start_idx) {
  if (start_idx >= tokens.size()) {
    throw std::runtime_error("expression parse error");
  }

  bool minus = false;
  //   case 6:求负
  if (tokens[start_idx] == "-" && start_idx + 1 < tokens.size() &&
      (!std::isdigit(tokens[start_idx + 1][0]))) {
    minus = true;
    start_idx++;
  }

  int next_idx = start_idx + 1;
  auto [left, end] = ConvertSingleOp(tokens, start_idx);
  if (minus) {
    left = "minus(" + left + ")";
  }

  std::string prev_expr = "";
  std::string prev_op = "";

  next_idx = end + 1;
  while (next_idx < tokens.size()) {
    if (tokens[next_idx] == "*") {
      // case 9: 乘法
      auto [right, end] = ConvertSingleOp(tokens, next_idx + 1);
      std::string expr = "multiply(" + left + "," + right + ")";
      left = expr;
      next_idx = end + 1;
    } else if (tokens[next_idx] == "/") {
      // case 10: 除法
      auto [right, end] = ConvertSingleOp(tokens, next_idx + 1);
      std::string expr = "divide(" + left + "," + right + ")";
      left = expr;
      next_idx = end + 1;
    }
    // case 7: 加法
    else if (tokens[next_idx] == "+") {
      auto [cur, end] = ConvertSingleOp(tokens, next_idx + 1);
      if (prev_op == "+") {
        prev_expr = "add(" + prev_expr + "," + left + ")";
      } else if (prev_op == "-") {
        prev_expr = "subtract(" + prev_expr + "," + left + ")";
      } else if (prev_op == ">" || prev_op == "<") {
        std::string expr = "add(" + left + "," + cur + ")";
        left = expr;
        next_idx = end + 1;
        continue;
      } else {
        prev_expr = left;
      }
      left = cur;
      next_idx = end + 1;
      prev_op = "+";
    }
    // case 8: 减法
    else if (tokens[next_idx] == "-") {
      auto [cur, end] = ConvertSingleOp(tokens, next_idx + 1);
      if (prev_op == "+") {
        prev_expr = "add(" + prev_expr + "," + left + ")";
      } else if (prev_op == "-") {
        prev_expr = "subtract(" + prev_expr + "," + left + ")";
      } else if (prev_op == ">" || prev_op == "<") {
        std::string expr = "subtract(" + left + "," + cur + ")";
        left = expr;
        next_idx = end + 1;
        continue;
      } else {
        prev_expr = left;
      }
      left = cur;
      next_idx = end + 1;
      prev_op = "-";
    }
    // case 11: 大于
    else if (tokens[next_idx] == ">") {
      auto [cur, end] = ConvertSingleOp(tokens, next_idx + 1);
      if (prev_op == "+") {
        prev_expr = "add(" + prev_expr + "," + left + ")";
      } else if (prev_op == "-") {
        prev_expr = "subtract(" + prev_expr + "," + left + ")";
      } else if (prev_op == ">" || prev_op == "<") {
        throw std::runtime_error(
            "expression parse error, cannot mix > with < ");
      } else {
        prev_expr = left;
      }
      left = cur;
      next_idx = end + 1;
      prev_op = ">";
    }
    // case 12: 小于
    else if (tokens[next_idx] == "<") {
      auto [cur, end] = ConvertSingleOp(tokens, next_idx + 1);
      if (prev_op == "+") {
        prev_expr = "add(" + prev_expr + "," + left + ")";
      } else if (prev_op == "-") {
        prev_expr = "subtract(" + prev_expr + "," + left + ")";
      } else if (prev_op == ">" || prev_op == "<") {
        throw std::runtime_error("expression parse error, cannot mix > with <");
      } else {
        prev_expr = left;
      }
      left = cur;
      next_idx = end + 1;
      prev_op = "<";
    } else {
      break;
    }
  }

  if (prev_op == "+") {
    left = "add(" + prev_expr + "," + left + ")";
  } else if (prev_op == "-") {
    left = "subtract(" + prev_expr + "," + left + ")";
  } else if (prev_op == ">") {
    left = "greater(" + prev_expr + "," + left + ")";
  } else if (prev_op == "<") {
    left = "less(" + prev_expr + "," + left + ")";
  }

  return {left, next_idx - 1};
}

// 将中缀表达式解析为我们的函数调用表达式
// 例如：a + b * c -> add(a, multiply(b, c))
// "(relu(@open)+(ts_mean( @close,3 ) * 100))"->
// add(relu(@open), multiply(ts_mean(@close, 3), 100))
std::string NormalizeExpression(const std::string &expression) {
  // 分隔符包含括号、运算符和空格等
  std::regex tokenRegex("([\\(\\)\\+\\-\\*\\/,@])|([^ "
                        "\\t\\n\\r\\f\\v\\(\\)\\+\\-\\*\\/,@]+)");
  // 提取所有标记
  std::vector<std::string> tokens;
  auto words_begin =
      std::sregex_iterator(expression.begin(), expression.end(), tokenRegex);
  auto words_end = std::sregex_iterator();

  for (std::sregex_iterator i = words_begin; i != words_end; ++i) {
    std::smatch match = *i;
    std::string token = match.str();
    if (!token.empty() && token != " ") {
      tokens.push_back(token);
    }
  }
  auto result = ConvertMultipyOp(tokens, 0);
  if (result.second != tokens.size() - 1) {
    throw std::runtime_error("expression parse error, unfinished token");
  }
  return result.first;
}

std::vector<std::string> split(const std::string &str) {
  std::vector<std::string> tokens;
  std::regex re("[ \\t\\n\\r\\f\\v(),]");
  std::sregex_token_iterator it(str.begin(), str.end(), re, -1);
  std::sregex_token_iterator reg_end;
  for (; it != reg_end; ++it) {
    if (!it->str().empty()) {
      if (it->str()[0] == '@') {
        auto token = it->str();
        tokens.push_back("@");
        tokens.push_back(token.substr(1));
      } else {
        tokens.push_back(it->str());
      }
    }
  }
  return tokens;
}

std::pair<OperatorPtr, OpExprMap> FromExpression(const std::string &expression,
                                                 InitArgsPtr config,
                                                 OperatorId &next_op_id,
                                                 const OpExprMap &data_op_map) {
  OpExprMap expr_map;
  try {
    // 分裂，将表达式分解成先序遍历
    auto tokens = split(expression);

    std::function<OperatorPtr(const std::vector<std::string> &, int &)>
        recursive = [&recursive, config = config, &expr_map, &next_op_id,
                     &data_op_map](const std::vector<std::string> &tokens,
                                   int &idx) -> OperatorPtr {
      if (size_t(idx) >= tokens.size()) {
        throw std::runtime_error(
            "parse expression failed ,please check the opertor document");
      }
      auto op_name = tokens[idx];
      idx++;

      OperatorType op_type = OperatorHelper::StrToOp(op_name);
      if (op_type == OperatorType::Constant) {
        idx--;
      }
      auto argtypes = OperatorHelper::GetArgTypes(op_type);

      std::vector<Arg> args;
      for (auto argtype : argtypes) {
        if (size_t(idx) >= tokens.size()) {
          throw std::runtime_error(
              "parse expression failed ,please check the opertor document");
        }
        if (argtype == ArgType::Operator) {
          auto child = recursive(tokens, idx);
          args.emplace_back(child);
        } else if (argtype == ArgType::Integer) {
          args.emplace_back(std::stoi(tokens[idx]));
          idx++;
        } else if (argtype == ArgType::Double) {
          args.emplace_back(std::stod(tokens[idx]));
          idx++;
        } else if (argtype == ArgType::String) {
          args.emplace_back(tokens[idx]);
          idx++;
        } else {
          throw std::runtime_error("Unknown argtype");
        }
      }
      OpInitArgs args_init;
      args_init.config = config;
      args_init.op_id = next_op_id++;
      auto op = OperatorHelper::Create(args, args_init, op_type);
      std::string expr = op->ToString();
      if (op->IsCombinedOp()) {
        // 如果是combined算子,则根据表达式构建
        op->BuildFromExpression(FromExpression, next_op_id);
      }

      //   如果算子已经存在，则直接返回,避免重复创建算子
      auto it = expr_map.find(expr);
      if (it != expr_map.end()) {
        return it->second;
      }

      if (op->IsInputDataOp()) {
        auto it = data_op_map.find(expr);
        if (it != data_op_map.end()) {
          // 可能是combined算子的输入节点,直接映射起来
          expr_map[expr] = it->second;
          return it->second;
        }
      }
      //   缓存算子结果
      expr_map[expr] = op;
      return op;
    };
    int idx = 0;
    auto root = recursive(tokens, idx);
    return {root, expr_map};
  } catch (std::exception &e) {
    std::ostringstream ss;
    ss << "something wrong while parsing expression:" << expression
       << " please check the operator document.";
    ss << "err msg:" << e.what() << std::endl;
    throw std::runtime_error(ss.str());
  }
}

} // namespace

FactorTree::FactorTree(const InitArgs &init_args)
    : next_req_idx_(0), root_(nullptr), next_op_id_(0),
      init_args_(std::make_shared<InitArgs>(init_args)) {
  if (init_args_->stock_num == 0) {
    throw std::invalid_argument("stock_num must be greater than zero");
  }
  if (init_args_->batch_size == 0) {
    throw std::invalid_argument("batch_size must be greater than zero");
  }
  if (init_args_->thread_num == 0) {
    throw std::invalid_argument("thread_num must be greater than zero");
  }
  if (init_args_->batch_per_day == 0) {
    throw std::invalid_argument("batch_per_day must be greater than zero");
  }
}

FactorTree::~FactorTree() {
  if (root_) {
    root_ = nullptr;
  }
}

void FactorTree::Build(const std::string &expression,
                       const std::vector<std::string> &fields) {
  if (expression.empty()) {
    throw std::invalid_argument("expression must not be empty");
  }

  std::unordered_set<std::string> unique_fields;
  for (const std::string &field : fields) {
    if (field.empty()) {
      throw std::invalid_argument("field name must not be empty");
    }
    if (!unique_fields.insert(field).second) {
      throw std::invalid_argument("duplicate field name: " + field);
    }
  }

  std::string converted_expression = NormalizeExpression(expression);
  OperatorId next_op_id = 0;
  auto [root, expr_map] = FromExpression(converted_expression, init_args_,
                                         next_op_id, OpExprMap());

  for (const auto &[name, op] : expr_map) {
    if (!op->IsInputDataOp()) {
      continue;
    }
    const std::string field_name = name.substr(1);
    if (!unique_fields.contains(field_name)) {
      throw std::invalid_argument("missing field in Build(): " + field_name);
    }
  }

  expression_ = expression;
  root_ = root;
  expr_map_ = expr_map;
  next_op_id_ = next_op_id;
  fields_ = fields;
  next_req_idx_ = 0;
  input_columns_.clear();
  input_columns_.reserve(fields_.size());
  for (size_t i = 0; i < fields_.size(); ++i) {
    input_columns_.push_back(std::make_shared<Column>(
        xt::xtensor<double, 1>::from_shape({init_args_->stock_num})));
  }
  input_ = Input();
  output_ = Output();
  built_ = true;
  input_set_ = false;
  output_set_ = false;
}

void FactorTree::CreateTree(const std::string &expression) {
  Build(expression, GetInputNames(expression));
}

void FactorTree::SetInput(Input input) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }

  const auto &columns = input.GetColumns();
  if (columns.size() != fields_.size()) {
    throw std::invalid_argument("input field count does not match Build()");
  }

  if (init_args_->stock_num >
      std::numeric_limits<size_t>::max() / init_args_->batch_size) {
    throw std::overflow_error("batch_size * stock_num overflows size_t");
  }
  const size_t expected_size =
      init_args_->batch_size * init_args_->stock_num;
  for (size_t i = 0; i < columns.size(); ++i) {
    if (columns[i].size() != expected_size) {
      throw std::invalid_argument("input column size mismatch for field: " +
                                  fields_[i]);
    }
  }

  input_ = std::move(input);
  input_set_ = true;
}

void FactorTree::SetOutput(Output output) {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }

  if (init_args_->stock_num >
      std::numeric_limits<size_t>::max() / init_args_->batch_size) {
    throw std::overflow_error("batch_size * stock_num overflows size_t");
  }
  const size_t expected_size =
      init_args_->batch_size * init_args_->stock_num;
  if (output.GetValues().size() != expected_size) {
    throw std::invalid_argument("output size must equal batch_size * stock_num");
  }

  output_ = output;
  output_set_ = true;
}

void FactorTree::Execute() {
  if (!built_) {
    throw std::runtime_error("FactorTree is not built");
  }
  if (!input_set_) {
    throw std::runtime_error("input is not set");
  }
  if (!output_set_) {
    throw std::runtime_error("output is not set");
  }

  const auto &input_columns = input_.GetColumns();
  std::span<double> output_values = output_.GetValues();

  for (size_t batch = 0; batch < init_args_->batch_size; ++batch) {
    ++next_req_idx_;
    const size_t offset = batch * init_args_->stock_num;

    for (size_t field = 0; field < fields_.size(); ++field) {
      auto op_it = expr_map_.find("@" + fields_[field]);
      if (op_it == expr_map_.end()) {
        continue;
      }

      const auto source = input_columns[field].subspan(
          offset, init_args_->stock_num);
      std::copy(source.begin(), source.end(), input_columns_[field]->begin());
      op_it->second->SetOpCache(next_req_idx_, input_columns_[field]);
    }

    const ColumnPtr result = root_->GetResult(next_req_idx_).GetColumnPtr();
    std::copy(result->begin(), result->end(),
              output_values.begin() + static_cast<std::ptrdiff_t>(offset));
  }
}

Column FactorTree::Update(
    const std::unordered_map<std::string, Column> &data) {
  next_req_idx_++;
  for (auto &[input_op_name, input_data] : data) {
    auto it = expr_map_.find("@" + input_op_name);
    if (it == expr_map_.end()) {
      continue;
    }
    auto op = it->second;
    op->SetOpCache(next_req_idx_, std::make_shared<Column>(input_data));
  }
  return *root_->GetResult(next_req_idx_).GetColumnPtr();
}

ColumnPtr
FactorTree::Update(const std::unordered_map<std::string, ColumnPtr> &data) {
  next_req_idx_++;
  for (auto &[input_op_name, input_data] : data) {
    auto it = expr_map_.find("@" + input_op_name);
    if (it == expr_map_.end()) {
      continue;
    }
    auto op = it->second;
    op->SetOpCache(next_req_idx_, input_data);
  }
  return root_->GetResult(next_req_idx_).GetColumnPtr();
}

void FactorTree::SaveCheckpoint(const std::string &filename) {
  std::ofstream os(filename, std::ios::binary);
  ::cereal::BinaryOutputArchive archive(os);
  this->serialize(archive);
}

void FactorTree::LoadCheckpoint(const std::string &filename) {
  std::ifstream is(filename, std::ios::binary);
  ::cereal::BinaryInputArchive archive(is);
  this->serialize(archive);
}

std::string FactorTree::ParseExpression(const std::string &expression) {
  OperatorId next_op_id = 0;
  std::string normalized_expression = NormalizeExpression(expression);
  auto [root, _] =
      FromExpression(normalized_expression, std::make_shared<InitArgs>(),
                     next_op_id, OpExprMap());
  return root->ToString();
}

std::vector<std::string>
FactorTree::GetInputNames(const std::string &expression) {
  OperatorId next_op_id = 0;
  std::string normalized_expression = NormalizeExpression(expression);
  auto [root, expr_map] =
      FromExpression(normalized_expression, std::make_shared<InitArgs>(),
                     next_op_id, OpExprMap());
  std::vector<std::string> input_names;
  for (auto &[key, op] : expr_map) {
    if (op->IsInputDataOp()) {
      input_names.push_back(key.substr(1));
    }
  }
  return input_names;
}

} // namespace factor_tree
