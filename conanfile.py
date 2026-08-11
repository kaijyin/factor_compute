import os

from conan import ConanFile
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.build import check_min_cppstd
from conan.tools.files import copy


class FactorComputeConan(ConanFile):
    required_conan_version = ">=2.0"
    name = "factor_compute"
    description = "Expression-based financial factor calculation library."
    license = "Proprietary"
    topics = ("quant", "factor", "time-series")

    package_type = "static-library"
    settings = "os", "compiler", "arch", "build_type"
    options = {
        "with_benchmarks": [True, False],
        "with_python": [True, False],
        "with_tests": [True, False],
        "with_ortools": [True, False],
        "with_lto": [True, False],
    }
    default_options = {
        "with_benchmarks": True,
        "with_python": True,
        "with_tests": True,
        "with_ortools": True,
        "with_lto": True,
    }
    exports_sources = (
        "CMakeLists.txt",
        "benchmark/**",
        "factor_compute/**",
        "include/**",
        "src/**",
        "tests/**",
    )

    def requirements(self):
        self.requires("cereal/1.3.2")
        if self.options.with_python:
            self.requires("pybind11/2.10.0")
        if self.options.with_tests:
            self.requires("gtest/1.17.0")

    def validate(self):
        check_min_cppstd(self, "20")

    def generate(self):
        toolchain = CMakeToolchain(self)
        toolchain.cache_variables["BUILD_BENCHMARKS"] = (
            self.options.with_benchmarks
        )
        toolchain.cache_variables["BUILD_PYTHON_BINDINGS"] = (
            self.options.with_python
        )
        toolchain.cache_variables["BUILD_TESTS"] = self.options.with_tests
        toolchain.cache_variables["FACTOR_COMPUTE_WITH_ORTOOLS"] = (
            self.options.with_ortools
        )
        toolchain.cache_variables["FACTOR_COMPUTE_ENABLE_LTO"] = (
            self.options.with_lto
        )
        toolchain.generate()

        dependencies = CMakeDeps(self)
        dependencies.generate()

    def layout(self):
        cmake_layout(self)

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        copy(
            self,
            "*.h",
            src=os.path.join(self.source_folder, "include"),
            dst=os.path.join(self.package_folder, "include", "factor_compute"),
        )
        copy(
            self,
            "libfactor_compute.a",
            src=self.build_folder,
            dst=os.path.join(self.package_folder, "lib"),
            keep_path=False,
        )
        if self.options.with_python:
            python_package = os.path.join(
                self.package_folder, "lib", "python"
            )
            copy(
                self,
                "factor_compute*.so",
                src=self.build_folder,
                dst=python_package,
                keep_path=False,
            )

            copy(
                self,
                "factor_compute*.pyd",
                src=self.build_folder,
                dst=python_package,
                keep_path=False,
            )
            copy(
                self,
                "factor_compute.pyi",
                src=os.path.join(self.source_folder, "factor_compute"),
                dst=python_package,
                keep_path=False,
            )

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "factor_compute")
        self.cpp_info.set_property(
            "cmake_target_name", "factor_compute::factor_compute"
        )
        self.cpp_info.includedirs = ["include/factor_compute"]
        self.cpp_info.libs = ["factor_compute"]
        self.cpp_info.cxxflags = ["-march=native"]
        if self.settings.build_type == "Release" and self.options.with_lto:
            self.cpp_info.cxxflags.append("-flto=auto")
            self.cpp_info.exelinkflags = ["-flto=auto"]
            self.cpp_info.sharedlinkflags = ["-flto=auto"]
        if self.options.with_python:
            self.runenv_info.prepend_path(
                "PYTHONPATH", os.path.join(self.package_folder, "lib", "python")
            )
