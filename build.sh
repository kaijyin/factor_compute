#!/bin/bash
# filepath: \root\code\ML_STOCK\factor_tree\build.sh

# 显示彩色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 解析命令行参数
BUILD_TYPE="Release"
CLEAN_BUILD=false

function display_help {
    echo "factor_compute 编译脚本"
    echo "用法: $0 [选项]"
    echo
    echo "选项:"
    echo "  -h, --help        显示帮助信息"
    echo "  -d, --debug       使用 Debug 模式编译"
    echo "  -r, --release     使用 Release 模式编译（默认）"
    echo "  -c, --clean       清理构建目录后重新构建"
    echo
}

# 解析参数
for arg in "$@"; do
    case $arg in
        -h|--help)
            display_help
            exit 0
            ;;
        -d|--debug)
            BUILD_TYPE="Debug"
            ;;
        -r|--release)
            BUILD_TYPE="Release"
            ;;
        -c|--clean)
            CLEAN_BUILD=true
            ;;
        *)
            echo -e "${RED}未知参数: $arg${NC}"
            display_help
            exit 1
            ;;
    esac
done

echo -e "${YELLOW}配置:${NC}"
echo -e "  编译类型: ${GREEN}${BUILD_TYPE}${NC}"
echo -e "  清理构建: ${GREEN}${CLEAN_BUILD}${NC}"
echo

if ! command -v conan >/dev/null 2>&1; then
    echo -e "${RED}未找到 Conan，请先安装 Conan 2。${NC}"
    exit 1
fi

if ! conan profile path default >/dev/null 2>&1; then
    echo -e "${YELLOW}创建 Conan 默认 profile...${NC}"
    conan profile detect
fi

# 设置构建目录
BUILD_DIR="build_${BUILD_TYPE,,}"  # 转为小写

# 如果指定了清理，删除旧的构建目录
if [ "$CLEAN_BUILD" = true ]; then
    echo -e "${YELLOW}清理构建目录: ${BUILD_DIR}${NC}"
    rm -rf ${BUILD_DIR}
fi

# 安装依赖并通过 recipe 构建项目
echo -e "${YELLOW}安装 Conan 依赖...${NC}"
conan install . \
    --output-folder="${BUILD_DIR}" \
    --build=missing \
    -s build_type="${BUILD_TYPE}" \
    -s compiler.cppstd=20

if [ $? -ne 0 ]; then
    echo -e "${RED}Conan 依赖安装失败！${NC}"
    exit 1
fi

echo -e "${YELLOW}编译项目...${NC}"
conan build . \
    --output-folder="${BUILD_DIR}" \
    -s build_type="${BUILD_TYPE}" \
    -s compiler.cppstd=20

# 检查编译是否成功
if [ $? -ne 0 ]; then
    echo -e "${RED}编译失败！${NC}"
    exit 1
fi

echo -e "${GREEN}编译成功！${NC}"
BUILD_OUTPUT_DIR="${BUILD_DIR}/build/${BUILD_TYPE}"
echo -e "${YELLOW}编译结果位于: ${GREEN}${BUILD_OUTPUT_DIR}${NC}"

# 列出生成的可执行文件
echo -e "${YELLOW}生成的可执行文件:${NC}"
find "${BUILD_OUTPUT_DIR}" -type f -executable -not -path "*/\.*" | grep -v "CMake" | sort | while read file; do
    echo -e "  ${GREEN}${file}${NC}"
done

# 列出生成的库文件
echo -e "${YELLOW}生成的库文件:${NC}"
find "${BUILD_OUTPUT_DIR}" \( -name "*.so" -o -name "*.a" -o -name "*.dylib" \) | sort | while read file; do
    echo -e "  ${GREEN}${file}${NC}"
done

echo -e "${GREEN}所有编译操作已完成！${NC}"
