#pragma once

#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "factor_graph.h"
#include "operators/baseoperator.h"

namespace factor_compute::FactorUtils {

void ValidateInitArgs(const InitArgs &init_args);
void ValidateFields(const std::vector<std::string> &fields);

std::string NormalizeExpression(const std::string &expression);
std::vector<std::string> ExtractInputFields(std::string_view expression);

// Expands nickname references and bare field names. Nicknames may refer to
// other nicknames, but cycles are rejected.
std::string ExpandExpression(
    const std::string &expression, const std::vector<std::string> &fields,
    const std::map<std::string, std::string> &nicknames);

FactorGraph CompileFactorGraph(
    const std::vector<std::string> &fields,
    const std::vector<std::string> &factor_expressions);

}  // namespace factor_compute::FactorUtils
