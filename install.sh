#!/bin/bash

set -euo pipefail

VERSION="${FACTOR_COMPUTE_VERSION:-0.1.0}"

display_help()
{
    echo "factor_compute Conan 打包脚本"
    echo "用法: $0 [--version=<版本>] [额外 conan create 参数]"
    echo
    echo "示例:"
    echo "  $0"
    echo "  $0 --version=1.0.0"
    echo "  $0 -o '&:with_python=False' -o '&:with_tests=False'"
}

CONAN_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        -h|--help)
            display_help
            exit 0
            ;;
        --version=*)
            VERSION="${arg#*=}"
            ;;
        *)
            CONAN_ARGS+=("${arg}")
            ;;
    esac
done

echo "创建 Conan 包 factor_compute/${VERSION}"
conan create . \
    --version="${VERSION}" \
    -s compiler.cppstd=20 \
    --build=missing \
    "${CONAN_ARGS[@]}"
