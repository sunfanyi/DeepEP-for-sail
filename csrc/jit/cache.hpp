#pragma once

#include <filesystem>
#include <memory>
#include <unordered_map>

#include "kernel_runtime.hpp"

namespace deep_ep::jit {

class KernelRuntimeCache {
    std::unordered_map<std::string, std::shared_ptr<KernelRuntime>> cache;

public:
    KernelRuntimeCache() = default;

    void clear() {
        cache.clear();
    }

    std::shared_ptr<KernelRuntime> get(const std::filesystem::path& dir_path, bool init_sailshmem = false) {
        // Hit the runtime cache
        if (const auto iterator = cache.find(dir_path); iterator != cache.end())
            return iterator->second;

        if (KernelRuntime::check_validity(dir_path))
            return cache[dir_path] = std::make_shared<KernelRuntime>(dir_path, init_sailshmem);
        return nullptr;
    }
};

inline auto kernel_runtime_cache = std::make_shared<KernelRuntimeCache>();

} // namespace deep_ep::jit
