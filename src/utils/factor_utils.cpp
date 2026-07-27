#include "utils/factor_utils.h"

#include "operators/op_factor.h"

#include <cctype>

#include <functional>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace factor_compute::FactorUtils {
namespace {

bool IsIdentifierStart(char value) {
  const unsigned char character = static_cast<unsigned char>(value);
  return std::isalpha(character) || value == '_';
}

bool IsIdentifierCharacter(char value) {
  const unsigned char character = static_cast<unsigned char>(value);
  return std::isalnum(character) || value == '_';
}

bool IsIdentifier(const std::string &value) {
  if (value.empty() || !IsIdentifierStart(value.front())) {
    return false;
  }
  for (const char character : value) {
    if (!IsIdentifierCharacter(character)) {
      return false;
    }
  }
  return true;
}

std::pair<std::string, int>
ConvertMultiplyOp(const std::vector<std::string> &tokens, int start_index);

std::pair<std::string, int>
ConvertSingleOp(const std::vector<std::string> &tokens, int start_index) {
  if (start_index >= static_cast<int>(tokens.size())) {
    throw std::runtime_error("expression parse error");
  }
  const std::string token = tokens[start_index];

  if (std::isdigit(static_cast<unsigned char>(token[0]))) {
    return {token, start_index};
  }
  if (token == "-" && start_index + 1 < static_cast<int>(tokens.size()) &&
      std::isdigit(static_cast<unsigned char>(tokens[start_index + 1][0]))) {
    return {"-" + tokens[start_index + 1], start_index + 1};
  }

  if (start_index + 1 >= static_cast<int>(tokens.size())) {
    throw std::runtime_error("expression parse error,unexpected token");
  }

  if (token == "@") {
    return {"@" + tokens[start_index + 1], start_index + 1};
  }

  if (token == "(") {
    auto [op, end] = ConvertMultiplyOp(tokens, start_index + 1);
    if (end + 1 >= static_cast<int>(tokens.size()) || tokens[end + 1] != ")") {
      throw std::runtime_error("expression parse error,unexpected token");
    }
    return {op, end + 1};
  }

  int next_index = start_index + 1;
  if (tokens[next_index] == "(") {
    std::vector<std::string> arguments;
    ++next_index;
    while (next_index < static_cast<int>(tokens.size()) &&
           tokens[next_index] != ")") {
      auto [op, end] = ConvertMultiplyOp(tokens, next_index);
      arguments.push_back(op);
      next_index = end + 1;
      if (next_index >= static_cast<int>(tokens.size())) {
        throw std::runtime_error("missing )");
      }
      if (tokens[next_index] == ",") {
        ++next_index;
      } else if (tokens[next_index] != ")") {
        throw std::runtime_error("missing , or )");
      }
    }
    if (next_index == static_cast<int>(tokens.size()) ||
        tokens[next_index] != ")") {
      throw std::runtime_error("missing )");
    }

    std::string result = token + "(";
    for (size_t index = 0; index < arguments.size(); ++index) {
      result += arguments[index];
      if (index + 1 != arguments.size()) {
        result += ",";
      }
    }
    result += ")";
    return {result, next_index};
  }

  throw std::runtime_error("expression parse error,unknown token");
}

std::pair<std::string, int>
ConvertMultiplyOp(const std::vector<std::string> &tokens, int start_index) {
  if (start_index >= static_cast<int>(tokens.size())) {
    throw std::runtime_error("expression parse error");
  }

  bool negate = false;
  if (tokens[start_index] == "-" &&
      start_index + 1 < static_cast<int>(tokens.size()) &&
      !std::isdigit(static_cast<unsigned char>(tokens[start_index + 1][0]))) {
    negate = true;
    ++start_index;
  }

  auto [left_value, end] = ConvertSingleOp(tokens, start_index);
  if (negate) {
    left_value = "minus(" + left_value + ")";
  }

  std::string previous_expression;
  std::string previous_operator;
  int next_index = end + 1;
  while (next_index < static_cast<int>(tokens.size())) {
    const std::string &current_operator = tokens[next_index];
    if (current_operator == "*" || current_operator == "/") {
      auto [right_value, right_end] = ConvertSingleOp(tokens, next_index + 1);
      const std::string function_name =
          current_operator == "*" ? "multiply" : "divide";
      left_value = function_name + "(" + left_value + "," + right_value + ")";
      next_index = right_end + 1;
      continue;
    }

    if (current_operator != "+" && current_operator != "-" &&
        current_operator != ">" && current_operator != "<") {
      break;
    }

    auto [current_value, current_end] = ConvertSingleOp(tokens, next_index + 1);
    if (previous_operator == "+") {
      previous_expression =
          "add(" + previous_expression + "," + left_value + ")";
    } else if (previous_operator == "-") {
      previous_expression =
          "subtract(" + previous_expression + "," + left_value + ")";
    } else if (previous_operator == ">" || previous_operator == "<") {
      if (current_operator == ">" || current_operator == "<") {
        throw std::runtime_error(
            "expression parse error, cannot mix comparisons");
      }
      const std::string function_name =
          current_operator == "+" ? "add" : "subtract";
      left_value = function_name + "(" + left_value + "," + current_value + ")";
      next_index = current_end + 1;
      continue;
    } else {
      previous_expression = left_value;
    }

    left_value = current_value;
    previous_operator = current_operator;
    next_index = current_end + 1;
  }

  if (previous_operator == "+") {
    left_value = "add(" + previous_expression + "," + left_value + ")";
  } else if (previous_operator == "-") {
    left_value = "subtract(" + previous_expression + "," + left_value + ")";
  } else if (previous_operator == ">") {
    left_value = "greater(" + previous_expression + "," + left_value + ")";
  } else if (previous_operator == "<") {
    left_value = "less(" + previous_expression + "," + left_value + ")";
  }

  return {left_value, next_index - 1};
}

std::vector<std::string> SplitExpression(const std::string &expression) {
  std::vector<std::string> tokens;
  const std::regex separator("[ \\t\\n\\r\\f\\v(),]");
  std::sregex_token_iterator iterator(expression.begin(), expression.end(),
                                      separator, -1);
  const std::sregex_token_iterator end;
  for (; iterator != end; ++iterator) {
    if (iterator->str().empty()) {
      continue;
    }
    if (iterator->str()[0] == '@') {
      tokens.push_back("@");
      tokens.push_back(iterator->str().substr(1));
    } else {
      tokens.push_back(iterator->str());
    }
  }
  return tokens;
}

} // namespace

void ValidateInitArgs(const InitArgs &init_args) {
  if (init_args.stock_num == 0) {
    throw std::invalid_argument("stock_num must be greater than zero");
  }
  if (init_args.batch_size == 0) {
    throw std::invalid_argument("batch_size must be greater than zero");
  }
  if (init_args.thread_num == 0) {
    throw std::invalid_argument("thread_num must be greater than zero");
  }
  if (init_args.batch_per_day == 0) {
    throw std::invalid_argument("batch_per_day must be greater than zero");
  }
}

void ValidateFields(const std::vector<std::string> &fields) {
  std::unordered_set<std::string> unique_fields;
  for (const std::string &field : fields) {
    if (field.empty()) {
      throw std::invalid_argument("field name must not be empty");
    }
    if (!unique_fields.insert(field).second) {
      throw std::invalid_argument("duplicate field name: " + field);
    }
  }
}

std::string NormalizeExpression(const std::string &expression) {
  const std::regex token_regex("([\\(\\)\\+\\-\\*\\/<>,@])|([^ "
                               "\\t\\n\\r\\f\\v\\(\\)\\+\\-\\*\\/<>,@]+)");
  std::vector<std::string> tokens;
  const auto words_begin =
      std::sregex_iterator(expression.begin(), expression.end(), token_regex);
  const auto words_end = std::sregex_iterator();
  for (auto iterator = words_begin; iterator != words_end; ++iterator) {
    const std::string token = iterator->str();
    if (!token.empty() && token != " ") {
      tokens.push_back(token);
    }
  }
  if (tokens.empty()) {
    throw std::runtime_error("expression must not be empty");
  }

  auto [result, end] = ConvertMultiplyOp(tokens, 0);
  if (end != static_cast<int>(tokens.size()) - 1) {
    throw std::runtime_error("expression parse error, unfinished token");
  }
  return result;
}

std::vector<std::string> ExtractInputFields(std::string_view expression) {
  std::vector<std::string> fields;
  std::unordered_set<std::string> seen;

  size_t position = 0;
  while ((position = expression.find('@', position)) !=
         std::string_view::npos) {
    const size_t name_begin = position + 1;
    size_t name_end = name_begin;
    while (name_end < expression.size()) {
      const char character = expression[name_end];
      if (character == '(' || character == ')' || character == ',' ||
          character == '+' || character == '-' || character == '*' ||
          character == '/' || character == '<' || character == '>' ||
          std::isspace(static_cast<unsigned char>(character))) {
        break;
      }
      ++name_end;
    }

    if (name_end > name_begin) {
      std::string field(expression.substr(name_begin, name_end - name_begin));
      if (seen.insert(field).second) {
        fields.push_back(std::move(field));
      }
    }
    position = name_end;
  }
  return fields;
}

std::string
ExpandExpression(const std::string &expression,
                 const std::vector<std::string> &fields,
                 const std::map<std::string, std::string> &nicknames) {
  const std::unordered_set<std::string> field_names(fields.begin(),
                                                    fields.end());
  for (const auto &[name, nickname_expression] : nicknames) {
    if (!IsIdentifier(name)) {
      throw std::invalid_argument("invalid nickname: " + name);
    }
    if (nickname_expression.empty()) {
      throw std::invalid_argument("nickname expression must not be empty: " +
                                  name);
    }
    if (field_names.contains(name)) {
      throw std::invalid_argument("nickname conflicts with field: " + name);
    }
  }

  std::unordered_map<std::string, int> states;
  std::unordered_map<std::string, std::string> expanded_nicknames;
  std::function<std::string(const std::string &)> expand_text;
  std::function<std::string(const std::string &)> expand_nickname;

  expand_nickname = [&](const std::string &name) -> std::string {
    if (states[name] == 1) {
      throw std::invalid_argument("cyclic nickname definition: " + name);
    }
    if (states[name] == 2) {
      return expanded_nicknames.at(name);
    }
    states[name] = 1;
    const std::string expanded = expand_text(nicknames.at(name));
    states[name] = 2;
    expanded_nicknames[name] = expanded;
    return expanded;
  };

  expand_text = [&](const std::string &text) {
    std::string result;
    size_t position = 0;
    while (position < text.size()) {
      if (!IsIdentifierStart(text[position])) {
        result += text[position++];
        continue;
      }

      const size_t name_begin = position;
      while (position < text.size() && IsIdentifierCharacter(text[position])) {
        ++position;
      }
      const std::string name = text.substr(name_begin, position - name_begin);
      size_t next = position;
      while (next < text.size() &&
             std::isspace(static_cast<unsigned char>(text[next]))) {
        ++next;
      }
      const bool is_function = next < text.size() && text[next] == '(';
      const bool is_explicit_field =
          name_begin > 0 && text[name_begin - 1] == '@';

      if (!is_function && !is_explicit_field && nicknames.contains(name)) {
        result += "(" + expand_nickname(name) + ")";
      } else if (!is_function && !is_explicit_field &&
                 field_names.contains(name)) {
        result += "@" + name;
      } else {
        result += name;
      }
    }
    return result;
  };

  for (const auto &[name, nickname_expression] : nicknames) {
    static_cast<void>(nickname_expression);
    expand_nickname(name);
  }
  return expand_text(expression);
}

std::pair<OperatorPtr, OpExprMap>
CreateOperatorFromExpression(const std::string &expression,
                             InitArgsPtr config,
                             const OpExprMap &reusable_op_map) {
  OpExprMap expression_map = reusable_op_map;
  try {
    const std::vector<std::string> tokens = SplitExpression(expression);
    std::function<OperatorPtr(const std::vector<std::string> &, int &)>
        recursive = [&recursive, config = std::move(config), &expression_map,
                     &reusable_op_map](const std::vector<std::string> &values,
                                       int &index) -> OperatorPtr {
      if (index < 0 || static_cast<size_t>(index) >= values.size()) {
        throw std::runtime_error(
            "parse expression failed, please check the operator document");
      }
      std::string operator_name = values[index++];
      const OperatorType operator_type = OperatorFactor::StrToOp(operator_name);
      if (operator_type == OperatorType::Constant) {
        --index;
      }

      const std::vector<ArgType> argument_types =
          OperatorFactor::GetArgTypes(operator_type);
      std::vector<Arg> arguments;
      for (const ArgType argument_type : argument_types) {
        if (static_cast<size_t>(index) >= values.size()) {
          throw std::runtime_error(
              "parse expression failed, please check the operator document");
        }
        if (argument_type == ArgType::Operator) {
          arguments.emplace_back(recursive(values, index));
        } else if (argument_type == ArgType::Integer) {
          arguments.emplace_back(std::stoi(values[index++]));
        } else if (argument_type == ArgType::Double) {
          arguments.emplace_back(std::stod(values[index++]));
        } else if (argument_type == ArgType::String) {
          arguments.emplace_back(values[index++]);
        } else {
          throw std::runtime_error("unknown argument type");
        }
      }

      OpInitArgs init_args{.config = config};
      OperatorPtr op =
          OperatorFactor::Create(arguments, init_args, operator_type);
      const std::string normalized_expression = op->ToString();
      if (op->IsCombinedOp()) {
        op->BuildFromExpression(CreateOperatorFromExpression);
      }

      const auto existing = expression_map.find(normalized_expression);
      if (existing != expression_map.end()) {
        return existing->second;
      }
      if (op->IsInputDataOp()) {
        const auto reusable = reusable_op_map.find(normalized_expression);
        if (reusable != reusable_op_map.end()) {
          expression_map[normalized_expression] = reusable->second;
          return reusable->second;
        }
      }
      expression_map[normalized_expression] = op;
      return op;
    };

    int index = 0;
    OperatorPtr root = recursive(tokens, index);
    if (index != static_cast<int>(tokens.size())) {
      throw std::runtime_error("expression contains unused tokens");
    }
    return {root, std::move(expression_map)};
  } catch (const std::exception &error) {
    std::ostringstream message;
    message << "something wrong while parsing expression:" << expression
            << " please check the operator document."
            << "err msg:" << error.what();
    throw std::runtime_error(message.str());
  }
}

std::vector<OperatorPtr>
CollectExecutionNodes(const std::vector<OperatorPtr> &roots) {
  std::vector<OperatorPtr> execution_nodes;
  std::unordered_set<const BaseOperator *> visited;
  std::function<void(const OperatorPtr &)> visit = [&](const OperatorPtr &op) {
    if (!op || !visited.insert(op.get()).second) {
      return;
    }
    std::vector<OperatorPtr> children;
    op->GetChildren(children);
    for (const OperatorPtr &child : children) {
      visit(child);
    }
    if (!op->IsInputDataOp() && !op->IsConstantOp()) {
      execution_nodes.push_back(op);
    }
  };
  for (const OperatorPtr &root : roots) {
    visit(root);
  }
  return execution_nodes;
}

DagGraph BuildDagGraph(const std::vector<std::string>& fields,
                       const std::vector<std::string>& factor_expressions) {
  std::vector<DagNode> nodes;
  std::unordered_map<std::string, DagNodeId> node_ids;
  std::function<std::pair<DagNodeId, std::string>(
      const std::vector<std::string>&, int&)>
      parse = [&](const std::vector<std::string>& values,
                  int& index) -> std::pair<DagNodeId, std::string> {
    if (index < 0 || static_cast<size_t>(index) >= values.size()) {
      throw std::runtime_error(
          "parse expression failed, please check the operator document");
    }

    const std::string operator_name = values[index++];
    const OperatorType operator_type = OperatorFactor::StrToOp(operator_name);
    if (operator_type == OperatorType::Constant) {
      --index;
    }

    std::vector<DagArgument> arguments;
    std::vector<DagNodeId> dependencies;
    std::string structural_key =
        std::to_string(static_cast<int>(operator_type)) + "(";
    for (const ArgType argument_type :
         OperatorFactor::GetArgTypes(operator_type)) {
      if (static_cast<size_t>(index) >= values.size()) {
        throw std::runtime_error(
            "parse expression failed, please check the operator document");
      }
      if (argument_type == ArgType::Operator) {
        auto [dependency, dependency_key] = parse(values, index);
        arguments.emplace_back(dependency);
        dependencies.push_back(dependency);
        structural_key += "o" + dependency_key;
      } else if (argument_type == ArgType::Integer) {
        const int value = std::stoi(values[index++]);
        arguments.emplace_back(value);
        structural_key += "i" + std::to_string(value);
      } else if (argument_type == ArgType::Double) {
        const double value = std::stod(values[index++]);
        arguments.emplace_back(value);
        std::ostringstream value_stream;
        value_stream.precision(std::numeric_limits<double>::max_digits10);
        value_stream << value;
        structural_key += "d" + value_stream.str();
      } else if (argument_type == ArgType::String) {
        const std::string value = values[index++];
        arguments.emplace_back(value);
        structural_key +=
            "s" + std::to_string(value.size()) + ":" + value;
      } else {
        throw std::runtime_error("unknown argument type");
      }
      structural_key += ",";
    }
    structural_key += ")";

    const auto existing = node_ids.find(structural_key);
    if (existing != node_ids.end()) {
      return {existing->second, structural_key};
    }
    const DagNodeId node_id = nodes.size();
    node_ids.emplace(structural_key, node_id);
    const bool is_executable =
        operator_type != OperatorType::Data &&
        operator_type != OperatorType::Constant;
    nodes.push_back(DagNode{
        .operator_type = operator_type,
        .arguments = std::move(arguments),
        .dependencies = std::move(dependencies),
        .estimated_cost = is_executable ? 1 : 0,
        .is_executable = is_executable,
    });
    return {node_id, structural_key};
  };

  std::vector<DagNodeId> factor_roots;
  factor_roots.reserve(factor_expressions.size());
  for (const std::string& expression : factor_expressions) {
    try {
      const std::vector<std::string> tokens = SplitExpression(expression);
      int index = 0;
      const auto [root, structural_key] = parse(tokens, index);
      static_cast<void>(structural_key);
      if (index != static_cast<int>(tokens.size())) {
        throw std::runtime_error("expression contains unused tokens");
      }
      factor_roots.push_back(root);
    } catch (const std::exception& error) {
      std::ostringstream message;
      message << "something wrong while parsing expression:" << expression
              << " please check the operator document."
              << "err msg:" << error.what();
      throw std::runtime_error(message.str());
    }
  }
  return DagGraph(fields, std::move(nodes), std::move(factor_roots));
}

}  // namespace factor_compute::FactorUtils
