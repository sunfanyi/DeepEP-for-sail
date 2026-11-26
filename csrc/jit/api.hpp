#pragma once

#include "compiler.hpp"
#include "include_parser.hpp"
#include "kernel_runtime.hpp"

namespace deep_ep::jit {

static void init(const std::string& library_root_path,
                 const std::string& sdk_home_path_by_python,
                 const std::string& pccl_root_path_by_python,
                 const std::string& hgobjdump_path_by_python) {
    Compiler::prepare_init(library_root_path, sdk_home_path_by_python, pccl_root_path_by_python, hgobjdump_path_by_python);
    KernelRuntime::prepare_init(hgobjdump_path_by_python);
    IncludeParser::prepare_init(library_root_path);
}

static void register_apis(pybind11::module_& m) {
    m.def("init_jit", &init);
}

}  // namespace deep_ep::jit
