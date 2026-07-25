#include "factor_tree.h"
#include "test_utils.h"

#include <algorithm>
#include <cassert>
#include <iostream>

using namespace factor_compute;

int main() {
  FactorTree tree(5);
  std::string expression = "add( relu(@open) , ts_mean( @close,3 ))";

  BuildTree(tree, expression);

  expression.erase(std::remove(expression.begin(), expression.end(), ' '),
                   expression.end());
  if (tree.ToString() != expression) {
    std::cout << "Expected: " << expression << ", but got: " << tree.ToString();
    return 1;
  }
  std::cout<<"all tests passed!"<<std::endl;
  return 0;
}
