#!/bin/bash
# filepath: \root\code\ML_STOCK\factor_tree\run_all_test.sh

if ! command -v conan >/dev/null 2>&1; then
  echo "Conan 2 is required."
  exit 1
fi

if ! conan profile path default >/dev/null 2>&1; then
  conan profile detect
fi

# 通过 Conan recipe 安装依赖并构建
echo "Installing Conan dependencies..."
conan install . --output-folder=build_release --build=missing \
  -s build_type=Release
if [ $? -ne 0 ]; then
  echo "Conan install failed. Exiting..."
  exit 1
fi

echo "Building..."
conan build . --output-folder=build_release -s build_type=Release

# 检查编译是否成功
if [ $? -ne 0 ]; then
  echo "Build failed. Exiting..."
  exit 1
fi

# 查找 tests 文件夹下所有以 test.cpp 结尾的测试文件对应的可执行文件
echo "Running all tests..."
BUILD_OUTPUT_DIR="build_release/build/Release"
TEST_OUTPUT_DIR="${BUILD_OUTPUT_DIR}/tests"
for test_file in $(find tests -name "*test.cpp"); do
  # 获取测试文件的文件名（不带路径和扩展名）
  test_name=$(basename "$test_file" .cpp)

  # 检查对应的可执行文件是否存在
  if [ -f "${TEST_OUTPUT_DIR}/$test_name" ]; then
    echo "Running $test_name..."
    "${TEST_OUTPUT_DIR}/$test_name"

    # 检查测试是否成功
    if [ $? -ne 0 ]; then
      echo "$test_name failed."
      exit 1
    fi
  else
    echo "Executable for $test_name not found. Skipping..."
  fi
done

echo "All tests passed successfully."
