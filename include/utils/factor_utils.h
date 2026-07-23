#pragma once

#include "operators/baseoperator.h"

#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace factor_compute::FactorUtils {

void ValidateInitArgs(const InitArgs &init_args);
void ValidateFields(const std::vector<std::string> &fields);

std::string NormalizeExpression(const std::string &expression);
std::vector<std::string> ExtractInputFields(std::string_view expression);

// Expands nickname references and bare field names. Nicknames may refer to
// other nicknames, but cycles are rejected.
std::string
ExpandExpression(const std::string &expression,
                 const std::vector<std::string> &fields,
                 const std::map<std::string, std::string> &nicknames);

// Builds one expression and reuses structurally identical operators already
// present in reusable_op_map. The returned map contains both existing and new
// operators.
std::pair<OperatorPtr, OpExprMap>
FromExpression(const std::string &expression, InitArgsPtr config,
               OperatorId &next_op_id, const OpExprMap &reusable_op_map);

std::vector<OperatorPtr>
CollectExecutionNodes(const std::vector<OperatorPtr> &roots);

} // namespace factor_compute::FactorUtils
