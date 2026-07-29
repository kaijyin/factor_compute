import factor_compute as ft
import inspect
import os
import time
from datetime import datetime


def print_module_info():
    """打印 factor_compute 模块的地址和信息"""
    print("Factor Tree Python 模块信息")
    print("=" * 50)

    # 1. 模块文件路径
    try:
        module_file = inspect.getfile(ft)
        print(f"模块文件路径: {module_file}")

        # 添加文件时间信息
        if os.path.exists(module_file):
            # 文件创建时间（在某些系统上可能不可用）
            try:
                creation_time = os.path.getctime(module_file)
                creation_datetime = datetime.fromtimestamp(creation_time)
                print(
                    f"文件创建时间: {creation_datetime.strftime('%Y-%m-%d %H:%M:%S')}"
                )
            except (OSError, AttributeError):
                print("文件创建时间: 无法获取")

            # 文件修改时间
            try:
                modification_time = os.path.getmtime(module_file)
                modification_datetime = datetime.fromtimestamp(modification_time)
                print(
                    f"文件修改时间: {modification_datetime.strftime('%Y-%m-%d %H:%M:%S')}"
                )
            except OSError:
                print("文件修改时间: 无法获取")

            # 文件访问时间
            try:
                access_time = os.path.getatime(module_file)
                access_datetime = datetime.fromtimestamp(access_time)
                print(f"文件访问时间: {access_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
            except OSError:
                print("文件访问时间: 无法获取")

            # 文件大小
            try:
                file_size = os.path.getsize(module_file)
                print(f"文件大小: {file_size:,} 字节")
            except OSError:
                print("文件大小: 无法获取")

    except TypeError:
        print("模块文件路径: 内置模块或C扩展")

    # 2. 模块对象的内存地址
    print(f"模块对象内存地址: {hex(id(ft))}")

    # 3. 模块所在目录
    if hasattr(ft, "__file__"):
        module_dir = os.path.dirname(ft.__file__)
        print(f"模块所在目录: {module_dir}")

    # 4. 模块的其他属性
    if hasattr(ft, "__version__"):
        print(f"模块版本: {ft.__version__}")

    if hasattr(ft, "__path__"):
        print(f"包路径: {ft.__path__}")

    print(f"模块名称: {ft.__name__}")
    print(f"模块类型: {type(ft)}")

    # 5. 模块导入时间
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 6. 查看模块的主要组件
    print("\n模块主要组件:")
    print("-" * 30)
    for attr_name in dir(ft):
        if not attr_name.startswith("_"):
            attr = getattr(ft, attr_name)
            print(f"{attr_name}: {type(attr).__name__} at {hex(id(attr))}")


if __name__ == "__main__":
    print_module_info()
