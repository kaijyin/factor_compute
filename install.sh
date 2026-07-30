#!/bin/bash

# 显示彩色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 固定使用 Release 版本
BUILD_TYPE="Release"
# 默认为系统安装
INSTALL_PREFIX="/usr/local"
INSTALL_TYPE="系统级安装"

# 检查是否为 root 用户
if [ "$EUID" -eq 0 ]; then
    # 已经是 root 用户，不需要 sudo
    NEED_SUDO=false
else
    # 默认可能需要 sudo
    NEED_SUDO=true
fi

function display_help {
    echo "factor_compute 安装脚本 (使用 Release 版本)"
    echo "用法: $0 [选项]"
    echo
    echo "选项:"
    echo "  -h, --help                 显示帮助信息"
    echo "  -u, --user                 安装到用户目录 (~/.local)"
    echo "  --prefix=<安装路径>        指定安装目录路径"
    echo
}

# 解析参数
for arg in "$@"; do
    case $arg in
        -h|--help)
            display_help
            exit 0
            ;;
        -u|--user)
            INSTALL_PREFIX="$HOME/.local"
            INSTALL_TYPE="用户级安装"
            NEED_SUDO=false
            shift
            ;;
        --prefix=*)
            INSTALL_PREFIX="${arg#*=}"
            INSTALL_TYPE="自定义目录安装"

            # 如果不是 root 用户，检查是否需要 sudo
            if [ "$EUID" -ne 0 ]; then
                if [[ "$INSTALL_PREFIX" == "$HOME"* ]] || [[ "$INSTALL_PREFIX" == "~"* ]]; then
                    NEED_SUDO=false
                else
                    EXPANDED_PATH=$(eval echo "$INSTALL_PREFIX")
                    if [[ "$EXPANDED_PATH" == "$HOME"* ]]; then
                        NEED_SUDO=false
                    else
                        NEED_SUDO=true
                    fi
                fi
            else
                # root 用户不需要 sudo
                NEED_SUDO=false
            fi
            shift
            ;;
        *)
            echo -e "${RED}未知参数: $arg${NC}"
            display_help
            exit 1
            ;;
    esac
done

# 获取Python版本和site-packages目录
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [ "$INSTALL_PREFIX" = "/usr/local" ] || [ "$INSTALL_PREFIX" = "/usr" ]; then
    # 系统级安装 - 使用系统Python路径
    PYTHON_SITE_PACKAGES=$(python3 -c 'import site; print(site.getsitepackages()[0])')
else
    # 用户级或自定义安装 - 构建预计路径
    PYTHON_SITE_PACKAGES="${INSTALL_PREFIX}/lib/python${PYTHON_VERSION}/site-packages"
fi

echo -e "${YELLOW}安装配置:${NC}"
echo -e "  版本类型: ${GREEN}${BUILD_TYPE}${NC}"
echo -e "  安装类型: ${GREEN}${INSTALL_TYPE}${NC}"
echo -e "  C++库安装位置:"
echo -e "    • 库文件: ${GREEN}${INSTALL_PREFIX}/lib/libfactor_compute.a${NC}"
echo -e "    • 头文件: ${GREEN}${INSTALL_PREFIX}/include/factor_tree/${NC}"
echo -e "  Python模块安装位置:"
echo -e "    • 模块文件: ${GREEN}${PYTHON_SITE_PACKAGES}/factor_compute.*.so${NC}"
echo -e "    • 类型提示: ${GREEN}${PYTHON_SITE_PACKAGES}/factor_compute.pyi${NC}"
echo

# 设置构建目录
BUILD_DIR="build_${BUILD_TYPE,,}"  # 转为小写
BUILD_OUTPUT_DIR="${BUILD_DIR}/build/${BUILD_TYPE}"

# 删除旧的构建目录，确保全新构建
if [ -d "${BUILD_DIR}" ]; then
    echo -e "${YELLOW}删除旧的构建目录 ${BUILD_DIR}...${NC}"
    rm -rf "${BUILD_DIR}"
fi

# 自动运行 build.sh 进行编译
echo -e "${YELLOW}开始全新编译...${NC}"
if [ ! -f "build.sh" ]; then
    echo -e "${RED}错误: 找不到 build.sh 脚本!${NC}"
    exit 1
fi

echo -e "${YELLOW}执行: ./build.sh${NC}"
./build.sh

if [ $? -ne 0 ]; then
    echo -e "${RED}编译失败！${NC}"
    exit 1
fi

# 检查构建目录是否成功创建
if [ ! -d "${BUILD_OUTPUT_DIR}" ]; then
    echo -e "${RED}错误: 编译后构建目录 ${BUILD_OUTPUT_DIR} 不存在!${NC}"
    exit 1
fi

echo -e "${GREEN}编译完成！${NC}"
echo

# 确认是否继续
if [ "$NEED_SUDO" = true ]; then
    echo -e "${YELLOW}即将安装到上述位置，需要 sudo 权限。${NC}"
else
    echo -e "${YELLOW}即将安装到上述位置${NC}"
fi

read -p "是否继续? [y/N] " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${RED}安装已取消${NC}"
    exit 1
fi

# 进入构建目录
cd "${BUILD_OUTPUT_DIR}"

# 配置 CMAKE_INSTALL_PREFIX
echo -e "${YELLOW}配置安装路径: ${INSTALL_PREFIX}${NC}"
# 获取当前使用的Python路径
CURRENT_PYTHON_PATH=$(which python3)
echo -e "${YELLOW}使用Python解释器: ${CURRENT_PYTHON_PATH}${NC}"

# 在 install.sh 中的安装部分之前添加
echo -e "${YELLOW}删除旧的Python模块...${NC}"
if [ "$NEED_SUDO" = true ]; then
    sudo rm -f "${PYTHON_SITE_PACKAGES}/factor_compute*.so"
    sudo rm -f "${PYTHON_SITE_PACKAGES}/factor_compute.pyi"
    sudo rm -f "${PYTHON_SITE_PACKAGES}/factor_tree_py*.so"
    sudo rm -f "${PYTHON_SITE_PACKAGES}/factor_tree_py.pyi"
else
    rm -f "${PYTHON_SITE_PACKAGES}/factor_compute*.so"
    rm -f "${PYTHON_SITE_PACKAGES}/factor_compute.pyi"
    rm -f "${PYTHON_SITE_PACKAGES}/factor_tree_py*.so"
    rm -f "${PYTHON_SITE_PACKAGES}/factor_tree_py.pyi"
fi

# 使用-DPython_EXECUTABLE指定Python解释器路径
cmake -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DPython_EXECUTABLE="${CURRENT_PYTHON_PATH}" ../../..
# 安装项目
echo -e "${YELLOW}正在安装...${NC}"
if [ "$NEED_SUDO" = true ]; then
    sudo make install

    # 更新动态链接器缓存 (仅系统目录需要)
    if [ "$INSTALL_PREFIX" = "/usr/local" ] || [ "$INSTALL_PREFIX" = "/usr" ]; then
        echo -e "${YELLOW}更新动态链接器缓存...${NC}"
        sudo ldconfig
    fi
else
    make install
fi

if [ $? -ne 0 ]; then
    echo -e "${RED}安装失败！${NC}"
    exit 1
fi

cd ..


# 清理不必要的文件
echo -e "${YELLOW}清理不必要的文件...${NC}"
if [ "$NEED_SUDO" = true ]; then
    # 删除cmake目录
    if [ -d "${INSTALL_PREFIX}/lib/cmake" ]; then
        echo -e "  删除: ${GREEN}${INSTALL_PREFIX}/lib/cmake${NC}"
        sudo rm -rf "${INSTALL_PREFIX}/lib/cmake"
    fi

else
    # 删除cmake目录
    if [ -d "${INSTALL_PREFIX}/lib/cmake" ]; then
        echo -e "  删除: ${GREEN}${INSTALL_PREFIX}/lib/cmake${NC}"
        rm -rf "${INSTALL_PREFIX}/lib/cmake"
    fi


fi

# 安装完成
echo -e "${GREEN}安装完成！${NC}"
echo -e "${GREEN}C++库安装到: ${INSTALL_PREFIX}/lib${NC}"
echo -e "${GREEN}Python模块安装到: ${PYTHON_SITE_PACKAGES}${NC}"
echo

# 显示使用说明
echo -e "${YELLOW}使用说明:${NC}"
echo "在 Python 中导入模块:"
echo -e "${GREEN}import factor_compute as ft${NC}"
echo

# 如果不是系统安装，添加环境变量设置说明
if [ "$INSTALL_PREFIX" != "/usr/local" ] && [ "$INSTALL_PREFIX" != "/usr" ]; then
    echo -e "${YELLOW}环境变量设置:${NC}"
    echo "请将以下内容添加到您的 ~/.bashrc 或 ~/.zshrc 文件中:"
    echo -e "${GREEN}export LD_LIBRARY_PATH=${INSTALL_PREFIX}/lib:\$LD_LIBRARY_PATH${NC}"
    echo -e "${GREEN}export PYTHONPATH=${PYTHON_SITE_PACKAGES}:\$PYTHONPATH${NC}"
    echo
    echo "然后执行:"
    echo -e "${GREEN}source ~/.bashrc${NC} (或 ${GREEN}source ~/.zshrc${NC})"
    echo
fi

echo "示例代码:"
echo -e "${GREEN}init_args = ft.InitArgs(10, 40)  # 10只股票, 每日40批数据${NC}"
echo -e "${GREEN}config = ft.ExecutorConfig(); config.init_args = init_args${NC}"
echo -e "${GREEN}graph = ft.BuildFactorGraph([\"open\"], [\"ts_mean(open, 5)\"])${NC}"
echo -e "${GREEN}executor = ft.CreateExecutor(graph, config)${NC}"
echo -e "${GREEN}result = executor.Execute([data])  # data是numpy数组${NC}"
echo

# C++编译示例，根据安装位置提供不同命令
echo "C++ 编译示例:"
if [ "$INSTALL_PREFIX" = "/usr/local" ] || [ "$INSTALL_PREFIX" = "/usr" ]; then
    echo -e "${GREEN}g++ -o demo demo.cpp -lFactorTree${NC}"
else
    echo -e "${GREEN}g++ -o demo demo.cpp -I${INSTALL_PREFIX}/include -L${INSTALL_PREFIX}/lib -lFactorTree${NC}"
    echo -e "${GREEN}export LD_LIBRARY_PATH=${INSTALL_PREFIX}/lib:\$LD_LIBRARY_PATH && ./demo${NC}"
fi
